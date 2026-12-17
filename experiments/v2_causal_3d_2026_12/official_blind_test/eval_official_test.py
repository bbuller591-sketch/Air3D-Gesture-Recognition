"""ONE-TIME frozen evaluation on the official 13-subject (52-video) IPN HandS test set.
Zero threshold tuning, zero model selection, zero gradient updates.
Outputs IPN HandS 14-class metrics, 13-class original IPN Hand LA, and Core-9 metrics.
"""
from collections import Counter
from pathlib import Path
import sys, json, time, zipfile
import numpy as np
import torch
import torch.nn.functional as F

OUT_DIR = Path(__file__).resolve().parent
V2 = OUT_DIR.parent
AB = V2 / 'arch_benchmarks'
ROOT = V2.parents[1]
sys.path[:0] = [str(AB), str(V2), str(ROOT)]

import common, eval_v2, run_arch_bench
from src.dual_semantic_gate import DualSemanticGate
from src.reliability_gate import ReliabilityGate, GateConfig
from scripts.evaluate_command_events import read_segments

CORE = {1, 2, 5, 6, 7, 8, 9, 12, 13}
ALL14 = set(range(1, 15))
ORIG13 = set(range(1, 14))  # IPN Hand original 13 classes (excluding GRB=14)
NAMES = {1:'P1F',2:'P2F',3:'C1F',4:'C2F',5:'TUP',6:'TDN',7:'TLT',8:'TRT',9:'OP2',10:'2C1',11:'2C2',12:'ZIN',13:'ZOT',14:'GRB'}
FAST = GateConfig(enter_threshold=.60, exit_threshold=.40, no_gesture_threshold=.30,
                  min_margin=0., confirm_frames=3, release_frames=3, cooldown_frames=12,
                  min_quality=.5, require_no_gesture_rearm=False)

def load_test_ann():
    with zipfile.ZipFile(ROOT / 'data/raw/IPN_HandS_annotations.zip') as z:
        vids = sorted(ln.strip() for ln in z.read('splits/test_list.txt').decode().splitlines() if ln.strip())
        names = z.namelist()
        ann = {v: sorted(read_segments(z, names, v), key=lambda g: g['start']) for v in vids}
    assert len(vids) == 52 and len(set(v.split('_#')[0] for v in vids)) == 13
    return vids, ann

def load_test_data(vids, carry):
    out = {}
    for v in vids:
        with np.load(OUT_DIR / 'fresh_mp15_test' / f'{v}.npz', allow_pickle=False) as z:
            raw = z['X'].astype(np.float32, copy=False)
            y = z['y'].reshape(-1).astype(np.int64)
            fr = z['end_frames'].astype(np.int64)
        out[v] = (common.features(raw, carry), y, fr)
    return out

def gate_events(prob, data, vids, gkind):
    events = {}
    for v in vids:
        gate = DualSemanticGate() if gkind == 'dual' else ReliabilityGate(FAST)
        x, y, fr = data[v]
        events[v] = []
        for p, f, q in zip(prob[v], fr, x[:, -1]):
            e = gate.update(p, int(f), float(q))
            if e['triggered']:
                events[v].append([int(e['frame_idx']), int(e['class_id'])])
    return events

def evaluate_test(events, ann, vids, tol):
    total_frames = sum(max(s['end'] for s in ann[v]) for v in vids)
    tallies = {c: Counter() for c in range(1, 15)}
    fp_type = Counter(dict(dup_same_cls=0, wrong_cls=0, in_NOG=0))
    delay = []
    ed = Counter()
    video_la = {'la14': [], 'la13': [], 'la9': []}
    for v in vids:
        gt = [s for s in ann[v] if s['class_id'] > 0]
        matched = set()
        for s in gt:
            tallies[s['class_id']]['gt'] += 1
        for frame, c in events[v]:
            tallies[c]['pred'] += 1
            cands = [(frame - s['start'], i) for i, s in enumerate(gt)
                     if s['class_id'] == c and i not in matched and s['start'] <= frame <= s['end'] + tol]
            if cands:
                lat, i = min(cands)
                matched.add(i)
                tallies[c]['tp'] += 1
                delay.append(1000.0 * lat / 30.0)
            else:
                cur = [s['class_id'] for s in gt if s['start'] <= frame <= s['end']]
                cause = 'dup_same_cls' if c in cur else 'wrong_cls' if cur else 'in_NOG'
                fp_type[cause] += 1
        for key, cls_set in [('la14', ALL14), ('la13', ORIG13), ('la9', CORE)]:
            ref = [s['class_id'] for s in gt if s['class_id'] in cls_set]
            hyp = [c for _, c in events[v] if c in cls_set]
            dist = eval_v2.edit_distance(ref, hyp)
            assert len(ref) > 0
            video_la[key].append(1.0 - dist / len(ref))
            ed[key] += dist
            ed[key + '_gt'] += len(ref)

    per = {}
    for c, a in tallies.items():
        tp, n, m = a['tp'], a['pred'], a['gt']
        per[c] = dict(code=NAMES[c], gt=m, tp=tp, fp=n - tp, fn=m - tp,
                      precision=tp / max(1, n), recall=tp / max(1, m), f1=2 * tp / max(1, n + m))
    tp = sum(a['tp'] for a in per.values())
    fp = sum(a['fp'] for a in per.values())
    fn = sum(a['fn'] for a in per.values())
    gt_n = sum(a['gt'] for a in per.values())
    dur_min = total_frames / 1800.0
    summary = dict(
        tolerance=tol, gt=gt_n, tp=tp, fp=fp, fn=fn,
        precision=tp / max(1, tp + fp), recall=tp / max(1, tp + fn),
        micro_f1=2 * tp / max(1, 2 * tp + fp + fn),
        macro14=float(np.mean([a['f1'] for a in per.values()])),
        macro13=float(np.mean([per[c]['f1'] for c in ORIG13])),
        macro9=float(np.mean([per[c]['f1'] for c in CORE])),
        duration_min=dur_min, fp_min=fp / dur_min, **fp_type,
        median_ms=float(np.median(delay)) if delay else None,
        p90_ms=float(np.percentile(delay, 90)) if delay else None,
        la14=float(np.mean(video_la['la14'])),
        la13=float(np.mean(video_la['la13'])),
        la9=float(np.mean(video_la['la9'])),
        la14_pooled=1.0 - ed['la14'] / ed['la14_gt'],
        la13_pooled=1.0 - ed['la13'] / ed['la13_gt'],
        la9_pooled=1.0 - ed['la9'] / ed['la9_gt'],
    )
    return dict(summary=summary, per_class=per)

def main():
    vids, ann = load_test_ann()
    data_c0 = load_test_data(vids, carry=False)
    data_c1 = load_test_data(vids, carry=True)

    configs = [
        # (tag, loader_type, arch_or_kind, ckpt_path, carry, gate)
        ('M0_s42_orig',         'v2',   'M0', ROOT/'experiments/ppt_online_2026_11_25/runs/tcn_15fps_s42_aux1/best_model.pt', False, 'original'),
        ('M0_s42_carry_dual',   'v2',   'M0', ROOT/'experiments/ppt_online_2026_11_25/runs/tcn_15fps_s42_aux1/best_model.pt', True,  'dual'),
        ('M1_s42_dual',         'v2',   'M1', V2/'runs/M1_s42/best_model.pt', True, 'dual'),
        ('M1_s123_dual',        'v2',   'M1', V2/'runs/M1_s123/best_model.pt', True, 'dual'),
        ('M1_s2026_dual',       'v2',   'M1', V2/'runs/M1_s2026/best_model.pt', True, 'dual'),
        ('M2_s42_orig',         'v2',   'M2', V2/'runs/M2_s42/best_model.pt', True, 'original'),
        ('M3_s42_dual',         'v2',   'M2', V2/'runs/M2_s42/best_model.pt', True, 'dual'),
        ('CausalGRU_s42_dual',  'arch', 'causal_gru', AB/'causal_gru_s42/best_model.pt', True, 'dual'),
        ('CausalGRU_s123_dual', 'arch', 'causal_gru', AB/'causal_gru_s123/best_model.pt', True, 'dual'),
        ('CausalGRU_s2026_dual','arch', 'causal_gru', AB/'causal_gru_s2026/best_model.pt', True, 'dual'),
        ('CausalLSTM_s42_dual', 'arch', 'causal_lstm', AB/'causal_lstm_s42/best_model.pt', True, 'dual'),
        ('CausalSTGCN_s42_dual','arch', 'causal_stgcn', AB/'causal_stgcn_s42/best_model.pt', True, 'dual'),
        ('CausalTrans_s42_dual','arch', 'causal_transformer', AB/'causal_transformer_s42/best_model.pt', True, 'dual'),
        ('CausalConf_s42_dual', 'arch', 'causal_conformer', AB/'causal_conformer_s42/best_model.pt', True, 'dual'),
    ]

    all_out = {}
    prob_cache = {}
    for tag, ltype, kind, ckpt, carry, gkind in configs:
        data = data_c1 if carry else data_c0
        cache_key = (str(ckpt), carry)
        if cache_key not in prob_cache:
            net = (common.model(kind) if ltype == 'v2' else run_arch_bench.build_arch(kind)).cuda()
            net.load_state_dict(torch.load(ckpt, map_location='cuda', weights_only=True))
            net.eval()
            if ltype == 'v2':
                prob_cache[cache_key] = common.infer(net, data)
            else:
                prob_cache[cache_key] = run_arch_bench.infer_arch(net, data, kind)
        probs = prob_cache[cache_key]
        events = gate_events(probs, data, vids, gkind)
        r0 = evaluate_test(events, ann, vids, 0)
        r36 = evaluate_test(events, ann, vids, 36)
        all_out[tag] = dict(tol0=r0, tol36=r36)
        s = r0['summary']
        print(f"TEST {tag:<22} | MicroF1={100*s['micro_f1']:5.2f}% Macro9={100*s['macro9']:5.2f}% | LA14={100*s['la14']:5.2f}% LA13={100*s['la13']:5.2f}% LA9={100*s['la9']:5.2f}% | FP/m={s['fp_min']:.2f} lat={s['median_ms']:.0f}ms", flush=True)

    # Compute 3-seed summaries for M1 and CausalGRU
    multi = {}
    for grp, tags in [('M1_3seed', ['M1_s42_dual','M1_s123_dual','M1_s2026_dual']),
                      ('CausalGRU_3seed', ['CausalGRU_s42_dual','CausalGRU_s123_dual','CausalGRU_s2026_dual'])]:
        multi[grp] = {}
        for tk in ['tol0', 'tol36']:
            ms = [all_out[t][tk]['summary'] for t in tags]
            agg = {}
            for k in ['precision','recall','micro_f1','macro14','macro13','macro9','la14','la13','la9','la14_pooled','la13_pooled','la9_pooled','fp_min','median_ms','p90_ms']:
                arr = np.array([m[k] for m in ms], dtype=float)
                agg[k] = dict(mean=float(arr.mean()), sd=float(arr.std(ddof=1)))
            multi[grp][tk] = agg

    final_json = dict(split='official_test_13subjects_52videos', n_videos=52, n_subjects=13,
                      results=all_out, multiseed=multi)
    (OUT_DIR / 'official_test_results.json').write_text(json.dumps(final_json, indent=2))
    print("\n=== 3-SEED OFFICIAL BLIND TEST SUMMARY (tol=0) ===", flush=True)
    for grp in ['M1_3seed', 'CausalGRU_3seed']:
        a = multi[grp]['tol0']
        print(f"{grp:<16} | MicroF1={100*a['micro_f1']['mean']:.2f}±{100*a['micro_f1']['sd']:.2f}% | Macro9={100*a['macro9']['mean']:.2f}±{100*a['macro9']['sd']:.2f}% | LA14={100*a['la14']['mean']:.2f}±{100*a['la14']['sd']:.2f}% | LA13={100*a['la13']['mean']:.2f}±{100*a['la13']['sd']:.2f}% | LA9={100*a['la9']['mean']:.2f}±{100*a['la9']['sd']:.2f}% | FP/m={a['fp_min']['mean']:.2f}±{a['fp_min']['sd']:.2f} | lat={a['median_ms']['mean']:.0f}±{a['median_ms']['sd']:.0f}ms", flush=True)

if __name__ == '__main__':
    main()
