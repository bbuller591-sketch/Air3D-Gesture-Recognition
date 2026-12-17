"""Strict-causal architecture benchmark on IPN HandS train30 -> fresh_mp15_val.
Zero official test access; identical 169D Carry-Over features, AugmentedCrops,
AdamW, checkpoint selection, and DualSemanticGate / LegacyGate evaluation as M1.
"""
import sys, os, json, time, math, random, argparse
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score

V2 = Path(__file__).resolve().parents[1]
ROOT = V2.parents[1]
OUT_ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(V2), str(ROOT)]

import common, train_v2, eval_v2
from train_suite import CausalBlock, WIN

# MediaPipe 21-joint hand skeleton edges (parent -> child, rooted at wrist=0)
HAND_EDGES = [
    (0,1),(1,2),(2,3),(3,4),       # Thumb
    (0,5),(5,6),(6,7),(7,8),       # Index
    (0,9),(9,10),(10,11),(11,12),  # Middle
    (0,13),(13,14),(14,15),(15,16),# Ring
    (0,17),(17,18),(18,19),(19,20),# Pinky
    (5,9),(9,13),(13,17)           # Palm bridge
]

def build_hand_adj():
    # 3 spatial partitions: self, inward (child->parent), outward (parent->child)
    V = 21
    A_self = np.eye(V, dtype=np.float32)
    A_in = np.zeros((V, V), dtype=np.float32)
    A_out = np.zeros((V, V), dtype=np.float32)
    for p, c in HAND_EDGES:
        A_out[c, p] = 1.0  # parent -> child
        A_in[p, c] = 1.0   # child -> parent
    def norm(A):
        deg = A.sum(axis=1, keepdims=True)
        return A / np.maximum(deg, 1.0)
    return np.stack([A_self, norm(A_in), norm(A_out)], axis=0)  # (3, 21, 21)

class CausalLSTM(nn.Module):
    """3-layer unidirectional LSTM (IPN HandS paper baseline adapted to 169D causal stream)."""
    def __init__(self, hidden=128, layers=3):
        super().__init__()
        self.proj = nn.Sequential(nn.LayerNorm(169), nn.Linear(169, hidden), nn.GELU(), nn.Dropout(0.1))
        self.rnn = nn.LSTM(hidden, hidden, num_layers=layers, batch_first=True, dropout=0.1)
        self.norm = nn.LayerNorm(hidden)
        self.head = nn.Linear(hidden, 15)
        self.boundary = nn.Linear(hidden, 2)
    def forward(self, x):
        h = self.norm(self.rnn(self.proj(x))[0])
        return self.head(h), self.boundary(h)

class CausalGRU(nn.Module):
    """2-layer unidirectional GRU under identical v2 augmentation & gating."""
    def __init__(self, hidden=128, layers=2):
        super().__init__()
        self.proj = nn.Sequential(nn.LayerNorm(169), nn.Linear(169, hidden), nn.GELU(), nn.Dropout(0.1))
        self.rnn = nn.GRU(hidden, hidden, num_layers=layers, batch_first=True, dropout=0.1)
        self.norm = nn.LayerNorm(hidden)
        self.head = nn.Linear(hidden, 15)
        self.boundary = nn.Linear(hidden, 2)
    def forward(self, x):
        h = self.norm(self.rnn(self.proj(x))[0])
        return self.head(h), self.boundary(h)

class CausalSTGCNBlock(nn.Module):
    def __init__(self, cin, cout, dilation, A):
        super().__init__()
        self.K = A.shape[0]
        self.register_buffer('A', torch.from_numpy(A))
        self.PA = nn.Parameter(torch.zeros_like(self.A))
        self.gcn = nn.Conv2d(cin, cout * self.K, kernel_size=1)
        self.norm1 = nn.LayerNorm(cout)
        self.pad = 2 * dilation
        self.tcn = nn.Conv2d(cout, cout, kernel_size=(3, 1), dilation=(dilation, 1))
        self.norm2 = nn.LayerNorm(cout)
        self.drop = nn.Dropout(0.1)
        self.res = nn.Identity() if cin == cout else nn.Conv2d(cin, cout, kernel_size=1)

    def forward(self, x):
        # x: (B, C, T, V)
        B, C, T, V = x.shape
        A = self.A + self.PA
        z = self.gcn(x).view(B, self.K, -1, T, V)
        z = torch.einsum('nkctv,kvw->nctw', z, A)
        z = self.norm1(z.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        z = F.gelu(z)
        z = F.pad(z, (0, 0, self.pad, 0))
        z = self.drop(self.tcn(z))
        z = z + self.res(x)
        z = self.norm2(z.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        return F.gelu(z)

class CausalSTGCN(nn.Module):
    """21-joint Hand Skeleton ST-GCN with strictly causal dilated temporal convs."""
    def __init__(self, hidden=64):
        super().__init__()
        A = build_hand_adj()
        self.in_norm = nn.LayerNorm(9)
        self.in_proj = nn.Linear(9, hidden)
        self.blocks = nn.ModuleList([
            CausalSTGCNBlock(hidden, hidden, 1, A),
            CausalSTGCNBlock(hidden, hidden, 2, A),
            CausalSTGCNBlock(hidden, hidden, 4, A),
            CausalSTGCNBlock(hidden, hidden, 8, A),
        ])
        self.out_proj = nn.Sequential(nn.LayerNorm(hidden * 2), nn.Linear(hidden * 2, 96), nn.GELU(), nn.Dropout(0.1))
        self.head = nn.Linear(96, 15)
        self.boundary = nn.Linear(96, 2)

    def forward(self, x):
        # Reshape exact 169D vector into 21 nodes x 9 features: (x,y,vx,vy,rx,ry,rvx,rvy,presence)
        B, T, _ = x.shape
        raw = x[:, :, 0:42].view(B, T, 21, 2)
        vel = x[:, :, 42:84].view(B, T, 21, 2)
        rel = x[:, :, 84:126].view(B, T, 21, 2)
        rvel = x[:, :, 126:168].view(B, T, 21, 2)
        pres = x[:, :, 168:169].unsqueeze(2).expand(B, T, 21, 1)
        nodes = torch.cat([raw, vel, rel, rvel, pres], dim=-1)  # (B, T, 21, 9)
        h = F.gelu(self.in_proj(self.in_norm(nodes))).permute(0, 3, 1, 2)  # (B, C, T, 21)
        for blk in self.blocks:
            h = blk(h)
        h_mean = h.mean(dim=-1)
        h_max = h.max(dim=-1).values
        feat = self.out_proj(torch.cat([h_mean, h_max], dim=1).transpose(1, 2))  # (B, T, 96)
        return self.head(feat), self.boundary(feat)

class CausalTransformerBlock(nn.Module):
    def __init__(self, d=96, heads=4, ff=192, drop=0.1, conformer=False):
        super().__init__()
        self.conformer = conformer
        self.ln1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=drop, batch_first=True)
        self.drop = nn.Dropout(drop)
        if conformer:
            self.ln_c = nn.LayerNorm(d)
            self.pw1 = nn.Conv1d(d, d * 2, 1)
            self.dw = nn.Conv1d(d, d, kernel_size=7, groups=d)
            self.ln_dw = nn.LayerNorm(d)
            self.pw2 = nn.Conv1d(d, d, 1)
        self.ln2 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Dropout(drop), nn.Linear(ff, d), nn.Dropout(drop))

    def forward(self, x, mask):
        h = self.ln1(x)
        a = self.attn(h, h, h, attn_mask=mask, need_weights=False)[0]
        x = x + self.drop(a)
        if self.conformer:
            c = self.ln_c(x).transpose(1, 2)
            u, v = self.pw1(c).chunk(2, dim=1)
            c = u * torch.sigmoid(v)
            c = self.dw(F.pad(c, (6, 0)))
            c = F.gelu(self.ln_dw(c.transpose(1, 2)).transpose(1, 2))
            c = self.drop(self.pw2(c)).transpose(1, 2)
            x = x + c
        x = x + self.ffn(self.ln2(x))
        return x

class CausalAttnNet(nn.Module):
    """Strictly causal Transformer or Conformer over 128-frame streaming window."""
    def __init__(self, conformer=False, d=96, layers=4, heads=4):
        super().__init__()
        self.proj = nn.Sequential(nn.LayerNorm(169), nn.Linear(169, d), nn.GELU(), nn.Dropout(0.1))
        self.pos = nn.Parameter(torch.randn(1, WIN, d) * 0.02)
        self.blocks = nn.ModuleList([CausalTransformerBlock(d, heads, d * 2, 0.1, conformer) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, 15)
        self.boundary = nn.Linear(d, 2)
        mask = torch.triu(torch.full((WIN, WIN), float('-inf')), diagonal=1)
        self.register_buffer('causal_mask', mask)

    def forward(self, x):
        T = x.size(1)
        assert T <= WIN, f"Window {T} > {WIN}"
        h = self.proj(x) + self.pos[:, :T, :]
        mask = self.causal_mask[:T, :T]
        for blk in self.blocks:
            h = blk(h, mask)
        h = self.norm(h)
        return self.head(h), self.boundary(h)

def build_arch(name):
    if name == 'causal_lstm':
        return CausalLSTM(hidden=128, layers=3)
    if name == 'causal_gru':
        return CausalGRU(hidden=128, layers=2)
    if name == 'causal_stgcn':
        return CausalSTGCN(hidden=64)
    if name == 'causal_transformer':
        return CausalAttnNet(conformer=False, d=96, layers=4, heads=4)
    if name == 'causal_conformer':
        return CausalAttnNet(conformer=True, d=96, layers=4, heads=4)
    raise ValueError(f"Unknown arch: {name}")

def is_conv_only(name):
    return name in ('causal_stgcn',)

@torch.inference_mode()
def check_causality(name):
    net = build_arch(name).eval().cuda()
    x1 = torch.randn(2, WIN, 169, device='cuda')
    max_err = 0.0
    for cut in [1, 15, 64, 100, 126]:
        x2 = x1.clone()
        x2[:, cut:, :] = torch.randn_like(x2[:, cut:, :])
        o1, b1 = net(x1)
        o2, b2 = net(x2)
        err = max((o1[:, :cut] - o2[:, :cut]).abs().max().item(),
                  (b1[:, :cut] - b2[:, :cut]).abs().max().item())
        max_err = max(max_err, err)
    assert max_err < 1e-5, f"{name} failed causality test: max_err={max_err}"
    return max_err

@torch.inference_mode()
def infer_arch(net, data, name):
    net.eval()
    dev = next(net.parameters()).device
    prob = {}
    conv = is_conv_only(name)
    for v, (x, y, fr) in data.items():
        xt = torch.from_numpy(x).to(dev)
        if conv:
            logits = net(F.pad(xt, (0, 0, WIN - 1, 0))[None])[0][0, WIN - 1:]
            prob[v] = logits.float().softmax(-1).cpu().numpy()
        else:
            padded = F.pad(xt, (0, 0, WIN - 1, 0))
            windows = padded.unfold(0, WIN, 1).transpose(1, 2)  # (N, WIN, 169)
            parts = []
            for s in range(0, len(x), 128):
                out = net(windows[s:s+128].contiguous())[0][:, -1]
                parts.append(out.float().softmax(-1).cpu().numpy())
            prob[v] = np.concatenate(parts, axis=0)
    return prob

@torch.inference_mode()
def bench_cpu_ms(net):
    cpu_net = net.cpu().eval()
    torch.set_num_threads(1)
    x = torch.randn(1, WIN, 169)
    for _ in range(10):
        cpu_net(x)
    times = []
    for _ in range(60):
        t0 = time.perf_counter()
        cpu_net(x)
        times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(times)), float(np.percentile(times, 95))

def train_and_eval(name, seed=42):
    run_dir = OUT_ROOT / f"{name}_s{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    res_path = run_dir / 'benchmark_result.json'
    if res_path.exists():
        print(f"SKIP {name}_s{seed} (exists)", flush=True)
        return json.loads(res_path.read_text())

    caus_err = check_causality(name)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    raw = {n: common.read_video(n) for n in common.TRAIN}
    cnt = np.bincount(np.concatenate([v[1] for v in raw.values()]), minlength=15)
    ds = train_v2.AugmentedCrops(raw)
    val_mp = common.val_data(carry=True, fresh=False)
    val_fresh = common.val_data(carry=True, fresh=True)
    loader = DataLoader(ds, batch_size=64, shuffle=True, num_workers=0, pin_memory=True)

    net = build_arch(name).cuda()
    params = sum(p.numel() for p in net.parameters())
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-3)
    weights = torch.tensor(np.clip(np.sqrt(cnt.max() / cnt), 1, 10), dtype=torch.float32, device='cuda')
    pos_weight = torch.tensor([8., 8.], device='cuda')

    best, bad, hist = -1.0, 0, []
    best_path = run_dir / 'best_model.pt'
    t_start = time.time()
    print(f"=== START {name} s{seed} | params={params} | causality_err={caus_err:.2e} ===", flush=True)
    for ep in range(1, 17):
        if bad >= 4:
            break
        net.train()
        losses = []
        for x, y, b in loader:
            x, y, b = x.cuda(), y.cuda(), b.cuda()
            mask = y != -100
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits, bound = net(x)
                loss = (F.cross_entropy(logits.float().reshape(-1, 15), y.reshape(-1), weight=weights, ignore_index=-100)
                        + 0.15 * F.binary_cross_entropy_with_logits(bound.float()[mask], b[mask], pos_weight=pos_weight))
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            losses.append(loss.detach())
        pred = infer_arch(net, val_mp, name)
        yref = np.concatenate([v[1] for v in val_mp.values()])
        yh = np.concatenate(list(pred.values())).argmax(1)
        f1 = float(f1_score(yref, yh, labels=list(range(15)), average='macro', zero_division=0))
        hist.append(dict(epoch=ep, loss=torch.stack(losses).mean().item(), macro_frame_f1=f1))
        print(f"  [{name} ep={ep:02d}] loss={hist[-1]['loss']:.4f} val_frame_f1={100*f1:.2f}%", flush=True)
        if f1 > best:
            best, bad = f1, 0
            torch.save(net.state_dict(), best_path)
        else:
            bad += 1

    train_s = time.time() - t_start
    net.load_state_dict(torch.load(best_path, map_location='cuda', weights_only=True))
    prob_fresh = infer_arch(net, val_fresh, name)
    ann = eval_v2.annotations()

    # Evaluate dual gate & original gate at tol=0 and tol=36, plus 13-class compatible LA (excl GRB=14)
    evals = {}
    for gkind in ('dual', 'original'):
        events = eval_v2.gate_events(prob_fresh, val_fresh, gkind)
        r0 = eval_v2.evaluate(events, ann, 0)['summary']
        r36 = eval_v2.evaluate(events, ann, 36)['summary']
        # 13-class LA (IPN Hand original 13 classes: 1..13)
        la13_list = []
        for v in common.VAL:
            ref = [s['class_id'] for s in ann[v] if 1 <= s['class_id'] <= 13]
            hyp = [c for _, c in events[v] if 1 <= c <= 13]
            la13_list.append(1.0 - eval_v2.edit_distance(ref, hyp) / len(ref))
        r0['la13'] = float(np.mean(la13_list))
        r36['la13'] = float(np.mean(la13_list))
        evals[gkind] = dict(tol0=r0, tol36=r36)

    p50_ms, p95_ms = bench_cpu_ms(net)
    result = dict(
        arch=name, seed=seed, params=params, causality_err=caus_err,
        train_seconds=round(train_s, 1), best_val_frame_f1=best,
        epochs_run=len(hist), cpu_p50_ms=round(p50_ms, 2), cpu_p95_ms=round(p95_ms, 2),
        history=hist, evals=evals
    )
    common.dump(res_path, result)
    d0 = evals['dual']['tol0']
    print(f"DONE {name}_s{seed} | MicroF1={100*d0['micro_f1']:.2f}% Macro9={100*d0['macro9']:.2f}% LA14={100*d0['la14']:.2f}% LA13={100*d0['la13']:.2f}% LA9={100*d0['la9']:.2f}% FP/m={d0['fp_min']:.2f} lat={d0['median_ms']:.0f}ms cpu={p50_ms:.2f}ms", flush=True)
    return result

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--archs', nargs='+', default=['causal_lstm', 'causal_gru', 'causal_stgcn', 'causal_transformer', 'causal_conformer'])
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()
    all_res = []
    for a in args.archs:
        all_res.append(train_and_eval(a, args.seed))
    common.dump(OUT_ROOT / f'summary_s{args.seed}.json', all_res)
