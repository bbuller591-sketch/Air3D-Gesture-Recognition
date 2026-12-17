"""Exact reproduction & fair head-to-head evaluation of official IPN Hand
2-stage 3D-CNN (ResNetLight-10 + ResNeXt-101, RGB) on the 52 official test videos.
Evaluates on BOTH:
  1. Original IPN Hand 2020 test annotations (vallistall.txt, exact online_test.py LA)
  2. IPN HandS 2025 refined test annotations (13-class / 14-class / Core-9 Event F1, FP/min, Latency, LA)
Per-video JSON cache makes it fully resumable across Slurm job handoffs.
"""
import sys, os, csv, json, time, zipfile
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn.functional as F

OBT = Path(__file__).resolve().parent
V2 = OBT.parent
ROOT = V2.parents[1]
EXT = V2 / 'external_ipn_hand'
sys.path[:0] = [str(EXT), str(V2), str(ROOT)]

from collections import Counter
from models import resnetl, resnext
from mean import get_mean
from scripts.evaluate_command_events import read_segments

class Queue:
    """Exact copy of GibranBenitez/IPN-hand utils.Queue."""
    def __init__(self, max_size, n_classes):
        self.queue = list(np.zeros((max_size, n_classes), dtype=float).tolist())
        self.max_size = max_size
        self.ma = None
    def enqueue(self, data):
        self.queue.insert(0, data)
        self.ma = np.array(self.queue[:self.max_size]).mean(axis=0)
        return True

def LevenshteinDistance(a, b):
    """Exact copy of GibranBenitez/IPN-hand utils.LevenshteinDistance."""
    n, m = len(a), len(b)
    if n > m:
        a, b = b, a
        n, m = m, n
    current = list(range(n + 1))
    for i in range(1, m + 1):
        previous, current = current, [i] + [0] * n
        for j in range(1, n + 1):
            add, delete = previous[j] + 1, current[j - 1] + 1
            change = previous[j - 1] + (0 if a[j - 1] == b[i - 1] else 1)
            current[j] = min(add, delete, change)
    return current[n]

CORE = {1, 2, 5, 6, 7, 8, 9, 12, 13}
ALL14 = set(range(1, 15))
ORIG13 = set(range(1, 14))
NAMES = {1:'P1F',2:'P2F',3:'C1F',4:'C2F',5:'TUP',6:'TDN',7:'TLT',8:'TRT',9:'OP2',10:'2C1',11:'2C2',12:'ZIN',13:'ZOT',14:'GRB'}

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
            dist = LevenshteinDistance(ref, hyp)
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

CACHE_DIR = OBT / 'resnext101_rgb_cache'
CACHE_DIR.mkdir(parents=True, exist_ok=True)

def weighting_func(x):
    return 1.0 / (1.0 + np.exp(-0.2 * (x - 9)))

def strip_module(sd):
    return {k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}

def load_official_models():
    from model import _modify_first_conv_layer
    det = resnetl.resnetl10(num_classes=2, shortcut_type='A', sample_size=112, sample_duration=8)
    det = _modify_first_conv_layer(det, 3, 3)
    ck_det = torch.load(EXT / 'report_ipn/ipnDet_sc8b64_resnetl-10.pth', map_location='cpu', weights_only=False)
    det.load_state_dict(strip_module(ck_det['state_dict']))
    det = det.cuda().eval()

    clf = resnext.resnet101(num_classes=13, shortcut_type='B', cardinality=32, sample_size=112, sample_duration=32)
    clf = _modify_first_conv_layer(clf, 3, 3)
    ck_clf = torch.load(EXT / 'report_ipn/ipnClf_jes32rb32_resnext-101.pth', map_location='cpu', weights_only=False)
    clf.load_state_dict(strip_module(ck_clf['state_dict']))
    clf = clf.cuda().eval()
    return det, clf

def decode_video_112(avi_path):
    """Exact match to spatial_transforms: Scale(112) + CenterCrop(112), RGB [0..255] - mean."""
    cap = cv2.VideoCapture(str(avi_path))
    assert cap.isOpened(), avi_path
    frames = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        # Scale shorter edge (480) to 112 -> 640 becomes int(112*640/480)=149
        if h <= w:
            oh, ow = 112, int(round(112 * w / h))
        else:
            ow, oh = 112, int(round(112 * h / w))
        resized = cv2.resize(rgb, (ow, oh), interpolation=cv2.INTER_LINEAR)
        y0 = (oh - 112) // 2
        x0 = (ow - 112) // 2
        frames.append(resized[y0:y0+112, x0:x0+112])
    cap.release()
    arr = np.asarray(frames, dtype=np.uint8)  # (N, 112, 112, 3)
    return arr

@torch.inference_mode()
def run_video(vid, det, clf, mean_t):
    cache_p = CACHE_DIR / f'{vid}.json'
    if cache_p.exists():
        return json.loads(cache_p.read_text())

    t0 = time.time()
    avi = ROOT / 'data/raw/official_rgb_2026/videos' / f'{vid}.avi'
    arr_u8 = decode_video_112(avi)  # (N, 112, 112, 3)
    N = len(arr_u8)
    # Move entire video tensor to GPU once (~150MB for 4000 frames on 80GB A100!)
    vid_t = torch.from_numpy(arr_u8).cuda(non_blocking=True).permute(3, 0, 1, 2).float()  # (3, N, 112, 112)
    vid_t.sub_(mean_t)

    # Sliding window indices: i = 0 .. N-32, clip covers [i : i+32], frame_end = i+32 (1-based)
    M = N - 32 + 1
    assert M > 0, (vid, N)

    # Step 1: Batched detector over all M clips (last 8 frames of each 32-frame clip: [i+24 : i+32])
    det_probs = np.zeros((M, 2), dtype=np.float32)
    BS_DET = 256
    for s in range(0, M, BS_DET):
        e = min(M, s + BS_DET)
        # build batch of (B, 3, 8, 112, 112)
        clips = torch.stack([vid_t[:, j+24:j+32] for j in range(s, e)], dim=0)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            out = det(clips)
        det_probs[s:e] = F.softmax(out.float(), dim=1).cpu().numpy()

    # Step 2: Run detector MA queue (size=4) to find which frames trigger classifier
    q_det = Queue(4, n_classes=2)
    active_flags = np.zeros(M, dtype=bool)
    for i in range(M):
        q_det.enqueue(det_probs[i].tolist())
        if int(np.argmax(q_det.ma)) == 1:
            active_flags[i] = True

    # Step 3: Batched classifier ONLY on active_flags frames (exact match to online_test.py)
    clf_probs = np.zeros((M, 13), dtype=np.float32)
    act_idx = np.flatnonzero(active_flags)
    BS_CLF = 64
    for s in range(0, len(act_idx), BS_CLF):
        idxs = act_idx[s:s+BS_CLF]
        clips = torch.stack([vid_t[:, j:j+32] for j in idxs], dim=0)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            out = clf(clips)
        clf_probs[idxs] = F.softmax(out.float(), dim=1).cpu().numpy()

    # Step 4: Exact official online_test.py state machine
    q_clf = Queue(16, n_classes=13)
    cum_sum = np.zeros(13, dtype=np.float64)
    active_index = 0
    passive_count = 0
    active = False
    prev_active = False
    finished_prediction = False
    pre_predict = False
    prev_best1 = 13
    pred_start = []
    events = []  # list of [end_frame_1based, class_id_1to13, start_frame_1based, conf]

    for i in range(M):
        end_fr = i + 32  # 1-based frame index
        if active_flags[i]:
            pred_start.append(end_fr)
            q_clf.enqueue(clf_probs[i].tolist())
            clf_sel = q_clf.ma
            passive_count = 0
        else:
            q_clf.enqueue([0.0] * 13)
            clf_sel = np.zeros(13)
            passive_count += 1

        active = (passive_count < 2)  # det_counter=2
        if active:
            active_index += 1
            cum_sum = ((cum_sum * (active_index - 1)) + (weighting_func(active_index) * clf_sel)) / active_index
            best2, best1 = tuple(cum_sum.argsort()[-2:][::1])
            if float(cum_sum[best1] - cum_sum[best2]) > 0.15:
                finished_prediction = True
                pre_predict = True
        else:
            active_index = 0

        if (not active) and prev_active:
            finished_prediction = True
        elif active and (not prev_active):
            finished_prediction = False

        if finished_prediction:
            best2, best1 = tuple(cum_sum.argsort()[-2:][::1])
            if cum_sum[best1] > 0.15:
                emit = False
                if pre_predict:
                    if best1 != prev_best1:
                        emit = True
                else:
                    if best1 == prev_best1:
                        if cum_sum[best1] > 5:
                            emit = True
                    else:
                        emit = True
                if emit:
                    st_fr = int(pred_start[0]) if pred_start else int(end_fr)
                    events.append([int(end_fr), int(best1) + 1, st_fr, float(cum_sum[best1])])
                finished_prediction = False
                prev_best1 = best1
                pred_start = []
            cum_sum = np.zeros(13, dtype=np.float64)
            pred_start = []

        if (not active) and prev_active:
            pre_predict = False
        prev_active = active

    dt = time.time() - t0
    rec = dict(video=vid, n_frames=N, active_frames=int(active_flags.sum()), events=events, elapsed_s=round(dt, 2))
    tmp = cache_p.with_suffix('.tmp')
    tmp.write_text(json.dumps(rec))
    tmp.replace(cache_p)
    print(f"DONE {vid} | N={N} act={int(active_flags.sum())} events={len(events)} time={dt:.2f}s", flush=True)
    return rec

def main():
    det, clf = load_official_models()
    mean_v = get_mean(1)  # [114.7748, 107.7354, 99.4750]
    mean_t = torch.tensor(mean_v, dtype=torch.float32, device='cuda').view(3, 1, 1, 1)

    orig_gt = {}
    with open(EXT / 'annotation_ipnGesture/vallistall.txt') as f:
        for row in csv.reader(f, delimiter=' '):
            if not row: continue
            vid = row[0].split('/')[-1]
            cls = int(row[1])
            orig_gt.setdefault(vid, [])
            if cls != 1:
                orig_gt[vid].append(cls - 1)
    vids = sorted(orig_gt.keys())
    assert len(vids) == 52

    all_recs = {}
    for k, v in enumerate(vids, 1):
        all_recs[v] = run_video(v, det, clf, mean_t)

    # 1. Exact 2020 original IPN Hand LA
    tot_d = tot_g = 0
    la_2020_list = []
    for v in vids:
        ref = orig_gt[v]
        hyp = [e[1] for e in all_recs[v]['events']]
        d = LevenshteinDistance(ref, hyp)
        tot_d += d; tot_g += len(ref)
        la_2020_list.append(1.0 - d / len(ref))
    la_2020_w = 1.0 - tot_d / tot_g
    la_2020_u = float(np.mean(la_2020_list))

    # 2. IPN HandS 2025 evaluation (13-class, 14-class, Core-9, Event F1 tol=0/36, FP/min, Latency)
    with zipfile.ZipFile(ROOT / 'data/raw/IPN_HandS_annotations.zip') as z:
        names = z.namelist()
        ann25 = {v: sorted(read_segments(z, names, v), key=lambda g: g['start']) for v in vids}

    ev_map = {v: [[e[0], e[1]] for e in all_recs[v]['events']] for v in vids}
    r0 = evaluate_test(ev_map, ann25, vids, 0)
    r36 = evaluate_test(ev_map, ann25, vids, 36)

    # Also compute 13-class Event F1 (excluding GRB=14 since ResNeXt-101 only predicts 1..13)
    def f1_13(res_dict):
        pc = res_dict['per_class']
        tp = sum(pc[c]['tp'] for c in range(1, 14))
        fp = sum(pc[c]['fp'] for c in range(1, 14))
        fn = sum(pc[c]['fn'] for c in range(1, 14))
        return dict(tp=tp, fp=fp, fn=fn, p=tp/max(1,tp+fp), r=tp/max(1,tp+fn), f1=2*tp/max(1,2*tp+fp+fn))

    out = dict(
        model='Official IPN-Hand ResNetLight-10 + ResNeXt-101 (RGB, pretrained)',
        la_2020_weighted=la_2020_w, la_2020_unweighted=la_2020_u,
        ipn_hands_tol0=r0['summary'], ipn_hands_tol36=r36['summary'],
        ipn_hands_13cls_tol0=f1_13(r0), ipn_hands_13cls_tol36=f1_13(r36),
        per_class_tol0=r0['per_class']
    )
    (OBT / 'official_resnext101_rgb_results.json').write_text(json.dumps(out, indent=2))
    s0 = r0['summary']; f13 = out['ipn_hands_13cls_tol0']
    print(f"\n=== OFFICIAL ResNeXt-101 (RGB) 52-VIDEO BLIND TEST ===", flush=True)
    print(f"2020 Orig IPN-Hand LA (weighted)   = {100*la_2020_w:.2f}% | unweighted = {100*la_2020_u:.2f}%", flush=True)
    print(f"2025 IPN-HandS LA13={100*s0['la13']:.2f}% LA14={100*s0['la14']:.2f}% LA9={100*s0['la9']:.2f}%", flush=True)
    print(f"2025 IPN-HandS Event F1 (tol=0): 13cls={100*f13['f1']:.2f}% (P={100*f13['p']:.1f}% R={100*f13['r']:.1f}%) | 14cls={100*s0['micro_f1']:.2f}% | Core9={100*s0['macro9']:.2f}% | FP/m={s0['fp_min']:.2f} | lat={s0['median_ms']:.0f}ms", flush=True)

if __name__ == '__main__':
    main()
