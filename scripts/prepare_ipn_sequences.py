#!/usr/bin/env python3
"""Build fixed-length IPN HandS skeleton windows from official ZIP archives.

No image/video labeling is performed. The script consumes the released temporal
annotations and landmark JSONs. It preserves the official video-level split.
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import re
import zipfile
from pathlib import Path

import numpy as np


FRAME_RE = re.compile(r"_(\d{6})\.jpg$", re.IGNORECASE)


def find_member(names: list[str], suffix: str) -> str:
    suffix = suffix.lower()
    hits = [name for name in names if name.lower().endswith(suffix)]
    if not hits:
        raise FileNotFoundError(f"Archive member ending with {suffix!r} not found")
    return hits[0]


def read_text(zf: zipfile.ZipFile, member: str) -> str:
    return zf.read(member).decode("utf-8-sig", errors="replace")


def read_split(zf: zipfile.ZipFile, names: list[str], suffix: str) -> list[str]:
    member = find_member(names, suffix)
    result = []
    for line in read_text(zf, member).splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            result.append(Path(line).stem)
    return result


def subject_id(video_stem: str) -> str:
    """IPN HandS groups each subject by the first two underscore-separated tokens."""
    parts = video_stem.split("_")
    if len(parts) < 3:
        raise ValueError(f"Unexpected IPN HandS video name: {video_stem}")
    return "_".join(parts[:2])


def read_segments(zf: zipfile.ZipFile, names: list[str], video_stem: str):
    suffix = f"temporal_annotations/{video_stem}.txt".lower()
    member = next((n for n in names if n.lower().endswith(suffix)), None)
    if member is None:
        raise FileNotFoundError(f"No temporal annotation for {video_stem}")
    segments = []
    for line in read_text(zf, member).splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        nums = re.findall(r"-?\d+", line)
        if len(nums) >= 3:
            class_id, start, end = map(int, nums[:3])
            if start < 1 or end < start:
                raise ValueError(f"Invalid segment in {member}: {line}")
            segments.append((class_id, start, end))
    return segments


def choose_hand(hands, previous_side=None, previous_wrist=None):
    """Choose one active hand with a continuity-first, deterministic heuristic."""
    candidates = []
    for hand in hands or []:
        lm = hand.get("landmarks", {})
        if len(lm) < 21:
            continue
        pts = []
        try:
            for i in range(21):
                value = lm.get(str(i))
                if value is None or len(value) < 2:
                    raise ValueError("missing keypoint")
                pts.append([float(value[0]), float(value[1])])
        except Exception:
            continue
        arr = np.asarray(pts, dtype=np.float32)
        wrist = arr[0]
        side = str(hand.get("handedness", "Unknown"))
        span = np.ptp(arr, axis=0)
        area = float(span[0] * span[1])
        distance = (
            float(np.linalg.norm(wrist - previous_wrist))
            if previous_wrist is not None else 0.0
        )
        same_side_bonus = 1 if previous_side is not None and side == previous_side else 0
        candidates.append((same_side_bonus, -distance, area, side, wrist, arr))
    if not candidates:
        return None
    if previous_wrist is None:
        chosen = max(candidates, key=lambda x: (x[2], x[0]))
    else:
        chosen = max(candidates, key=lambda x: (x[0], x[1], x[2]))
    return chosen[3], chosen[4], chosen[5]


def load_video_features(zf: zipfile.ZipFile, member: str):
    """Return frame-index -> 42D xy vector for one video JSON."""
    obj = json.loads(zf.read(member))
    frames = {}
    previous_side = None
    previous_wrist = None
    for frame_name, frame in obj.items():
        match = FRAME_RE.search(frame_name)
        if not match:
            continue
        frame_idx = int(match.group(1))
        chosen = choose_hand(frame.get("hand_landmarks", []), previous_side, previous_wrist)
        if chosen is None:
            frames[frame_idx] = np.zeros(42, dtype=np.float32)
            continue
        side, wrist, pts = chosen
        previous_side, previous_wrist = side, wrist
        frames[frame_idx] = pts[:, :2].reshape(-1).astype(np.float32)
    return frames


def pad_window(seq: np.ndarray, window_size: int):
    length = min(len(seq), window_size)
    out = np.zeros((window_size, 42), dtype=np.float32)
    if length:
        out[:length] = seq[:length]
    return out, length


def make_isolated_windows(features, segments, window_size, stride, include_nogesture):
    samples = []
    for class_id, start, end in segments:
        if class_id == 0 and not include_nogesture:
            continue
        seq = np.stack(
            [features.get(i, np.zeros(42, dtype=np.float32)) for i in range(start, end + 1)]
        )
        if len(seq) <= window_size:
            windows = [(0, seq)]
        else:
            starts = list(range(0, len(seq) - window_size + 1, stride))
            last = len(seq) - window_size
            if not starts or starts[-1] != last:
                starts.append(last)
            windows = [(s, seq[s:s + window_size]) for s in starts]
        for offset, window in windows:
            padded, length = pad_window(window, window_size)
            samples.append((padded, class_id, length, start + offset, min(end, start + offset + length - 1)))
    return samples


def make_continuous_windows(features, segments, window_size, stride, min_majority):
    if not features:
        return []
    max_frame = max(features)
    labels = np.zeros(max_frame + 1, dtype=np.int64)
    for class_id, start, end in segments:
        labels[start:end + 1] = class_id
    samples = []
    starts = list(range(1, max(2, max_frame - window_size + 2), stride))
    last = max(1, max_frame - window_size + 1)
    if not starts or starts[-1] != last:
        starts.append(last)
    for start in starts:
        end = min(max_frame, start + window_size - 1)
        seq = np.stack(
            [features.get(i, np.zeros(42, dtype=np.float32)) for i in range(start, end + 1)]
        )
        label_slice = labels[start:end + 1]
        counts = np.bincount(label_slice, minlength=15)
        class_id = int(counts.argmax())
        majority = float(counts[class_id] / max(1, len(label_slice)))
        if majority < min_majority:
            continue
        padded, length = pad_window(seq, window_size)
        samples.append((padded, class_id, length, start, end))
    return samples


def save_split(samples, video_ids, output_path):
    if not samples:
        raise RuntimeError(f"No windows generated for {output_path}")
    X = np.stack([s[0] for s in samples]).astype(np.float32)
    y = np.asarray([s[1] for s in samples], dtype=np.int64)
    lengths = np.asarray([s[2] for s in samples], dtype=np.int64)
    starts = np.asarray([s[3] for s in samples], dtype=np.int64)
    ends = np.asarray([s[4] for s in samples], dtype=np.int64)
    vids = np.asarray(video_ids, dtype=str)
    subjects = np.asarray([subject_id(v) for v in video_ids], dtype=str)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path, X=X, y=y, lengths=lengths, start_frames=starts,
        end_frames=ends, video_ids=vids, subject_ids=subjects
    )
    counts = collections.Counter(map(int, y))
    return {
        "windows": int(len(y)),
        "class_counts": dict(sorted(counts.items())),
        "shape": list(X.shape),
        "output": str(output_path),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotations-zip", type=Path, required=True)
    ap.add_argument("--landmarks-zip", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--protocol", choices=["isolated14", "continuous15"], default="isolated14")
    ap.add_argument("--window-size", type=int, default=64)
    ap.add_argument("--stride", type=int, default=32)
    ap.add_argument("--min-majority", type=float, default=0.6)
    ap.add_argument("--val-subjects", type=int, default=7,
                    help="Number of official-train subjects reserved for validation; 0 keeps all train subjects")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-videos", type=int, default=0, help="0 means all videos; for smoke tests only")
    args = ap.parse_args()

    with zipfile.ZipFile(args.annotations_zip) as az:
        anames = az.namelist()
        official_train = read_split(az, anames, "splits/train_list.txt")
        test_videos = read_split(az, anames, "splits/test_list.txt")
        by_subject = collections.defaultdict(list)
        for video in official_train:
            by_subject[subject_id(video)].append(video)
        subjects = sorted(by_subject)
        if args.val_subjects < 0 or args.val_subjects >= len(subjects):
            raise ValueError(f"val-subjects must be in [0, {len(subjects)-1}]")
        rng = random.Random(args.seed)
        val_subject_set = set(rng.sample(subjects, args.val_subjects)) if args.val_subjects else set()
        val_videos = [v for v in official_train if subject_id(v) in val_subject_set]
        train_videos = [v for v in official_train if subject_id(v) not in val_subject_set]
        all_videos = {"train": train_videos, "test": test_videos}
        if val_videos:
            all_videos = {"train": train_videos, "val": val_videos, "test": test_videos}
        with zipfile.ZipFile(args.landmarks_zip) as lz:
            lnames = lz.namelist()
            json_by_stem = {
                Path(n).stem.lower(): n for n in lnames if n.lower().endswith(".json")
            }
            summary = {
                "protocol": args.protocol,
                "window_size": args.window_size,
                "stride": args.stride,
                "seed": args.seed,
                "validation_subjects": sorted(val_subject_set),
            }
            for split_name, videos in all_videos.items():
                if args.max_videos:
                    videos = videos[:args.max_videos]
                split_samples = []
                split_video_ids = []
                missing = []
                for video in videos:
                    member = json_by_stem.get(video.lower())
                    if member is None:
                        missing.append(video)
                        continue
                    segments = read_segments(az, anames, video)
                    features = load_video_features(lz, member)
                    if args.protocol == "isolated14":
                        samples = make_isolated_windows(
                            features, segments, args.window_size, args.stride,
                            include_nogesture=False
                        )
                    else:
                        samples = make_continuous_windows(
                            features, segments, args.window_size, args.stride,
                            args.min_majority
                        )
                    split_samples.extend(samples)
                    split_video_ids.extend([video] * len(samples))
                out_path = args.output_dir / f"{args.protocol}_{split_name}.npz"
                summary[split_name] = save_split(split_samples, split_video_ids, out_path)
                summary[split_name]["videos"] = len(videos)
                summary[split_name]["subjects"] = len({subject_id(v) for v in videos})
                summary[split_name]["missing_landmark_json"] = missing
            summary_path = args.output_dir / f"{args.protocol}_summary.json"
            summary_path.parent.mkdir(parents=True, exist_ok=True)
            summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
            print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
