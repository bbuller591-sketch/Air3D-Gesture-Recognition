"""ONE-TIME official 13-subject (52-video) blind test MediaPipe 0.10.21 extraction.
Authorized after model, architecture, feature, and gate freeze.
Matches val7 extraction protocol identically: 15 FPS (frames 1,3,5,...), complexity=0.
"""
from pathlib import Path
import sys, json, time, zipfile
from concurrent.futures import ProcessPoolExecutor
import cv2
import numpy as np
import mediapipe as mp

OUT_DIR = Path(__file__).resolve().parent
V2 = OUT_DIR.parent
ROOT = V2.parents[1]
sys.path[:0] = [str(ROOT)]
from scripts.evaluate_command_events import read_segments

assert mp.__version__ == '0.10.21', f"Expected mediapipe 0.10.21, got {mp.__version__}"

def load_test_manifest():
    with zipfile.ZipFile(ROOT / 'data/raw/IPN_HandS_annotations.zip') as z:
        test_vids = sorted(ln.strip() for ln in z.read('splits/test_list.txt').decode().splitlines() if ln.strip())
        names = z.namelist()
        segs = {v: sorted(read_segments(z, names, v), key=lambda g: g['start']) for v in test_vids}
    rgb_dir = ROOT / 'experiments/rgb_suite_2026_11_24/continuous_rgb_features'
    dev_vids = set(p.stem for p in (rgb_dir / 'train').glob('*.npz')) | set(p.stem for p in (rgb_dir / 'val').glob('*.npz'))
    assert len(test_vids) == 52, len(test_vids)
    assert len(set(v.split('_#')[0] for v in test_vids)) == 13
    assert set(test_vids).isdisjoint(dev_vids), "Overlap with dev split!"
    return test_vids, segs

def extract_one(args):
    name, seg_list = args
    cv2.setNumThreads(1)
    dst_dir = OUT_DIR / 'fresh_mp15_test'
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / f'{name}.npz'

    total_ann_frames = max(s['end'] for s in seg_list)
    y_full = np.zeros(total_ann_frames, dtype=np.int64)
    for s in seg_list:
        y_full[s['start'] - 1 : s['end']] = s['class_id']
    y_15 = y_full[::2]

    video = str(ROOT / 'data/raw/official_rgb_2026/videos' / f'{name}.avi')
    probe = cv2.VideoCapture(video)
    assert probe.isOpened(), f"Cannot open {video}"
    actual = int(probe.get(cv2.CAP_PROP_FRAME_COUNT))
    probe.release()

    usable = min(len(y_15), (actual + 1) // 2)
    assert usable > 0 and usable >= len(y_15) - 5, (name, actual, len(y_15))
    y = y_15[:usable].copy()
    frames = np.arange(1, 2 * len(y), 2, dtype=np.int64)

    if not dst.exists():
        raw = np.zeros((len(y), 42), np.float32)
        elapsed = []
        stream = cv2.VideoCapture(video)
        assert stream.isOpened()
        with mp.solutions.hands.Hands(
            static_image_mode=False, max_num_hands=1, model_complexity=0,
            min_detection_confidence=0.5, min_tracking_confidence=0.5
        ) as hands:
            for i in range(len(y)):
                advanced = (i == 0) or stream.grab()
                ok, img = stream.read() if advanced else (False, None)
                if not ok:
                    stream.set(cv2.CAP_PROP_POS_FRAMES, int(frames[i]) - 1)
                    ok, img = stream.read()
                assert ok, (name, i, frames[i], actual)
                t0 = time.perf_counter()
                res = hands.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                elapsed.append(1000.0 * (time.perf_counter() - t0))
                if res.multi_hand_landmarks:
                    raw[i] = np.array([(p.x, p.y) for p in res.multi_hand_landmarks[0].landmark], np.float32).ravel()
        stream.release()
        tmp = dst.with_suffix('.tmp.npz')
        np.savez_compressed(tmp, X=raw, y=y, end_frames=frames, detector_ms=np.asarray(elapsed, np.float32))
        tmp.replace(dst)

    with np.load(dst) as a:
        assert np.array_equal(a['y'].reshape(-1), y)
        assert np.array_equal(a['end_frames'], frames)
        assert a['X'].shape == (len(y), 42) and np.isfinite(a['X']).all()
        valid = np.any(a['X'] != 0, axis=1)
        pos = int((y > 0).sum())
        miss = int(((y > 0) & (~valid)).sum())
        print(f"EXTRACTED {name} | frames15={len(y)} | pos={pos} | pos_miss={miss} ({100*miss/max(1,pos):.1f}%)", flush=True)
        return dict(video=name, n_frames=len(y), positive=pos, missed=miss, mean_ms=float(a['detector_ms'].mean()))

if __name__ == '__main__':
    t0 = time.time()
    test_vids, segs = load_test_manifest()
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(extract_one, [(v, segs[v]) for v in test_vids]))
    tot_f = sum(r['n_frames'] for r in rows)
    tot_pos = sum(r['positive'] for r in rows)
    tot_miss = sum(r['missed'] for r in rows)
    summary = dict(
        n_videos=len(rows), n_subjects=13, total_15fps_frames=tot_f,
        total_positive_frames=tot_pos, positive_missed_frames=tot_miss,
        positive_miss_rate=tot_miss / max(1, tot_pos),
        elapsed_seconds=round(time.time() - t0, 1),
        videos=rows
    )
    (OUT_DIR / 'extraction_summary.json').write_text(json.dumps(summary, indent=2))
    print(f"ALL_DONE 52 test videos | frames={tot_f} | pos_miss_rate={100*summary['positive_miss_rate']:.2f}% | time={summary['elapsed_seconds']}s", flush=True)
