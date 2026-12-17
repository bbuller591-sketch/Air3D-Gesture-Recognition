#!/usr/bin/env python3
"""Evaluate event-level gesture commands from continuous-window predictions."""
from __future__ import annotations

import argparse
import collections
import csv
import json
from pathlib import Path
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT))

from src.reliability_gate import GateConfig, replay_gate


def read_segments(zf, names, video):
    suffix = f"temporal_annotations/{video}.txt".lower()
    member = next((n for n in names if n.lower().endswith(suffix)), None)
    if member is None:
        raise FileNotFoundError(f"Missing temporal annotation for {video}")
    rows = []
    for row in csv.reader(zf.read(member).decode("utf-8-sig").splitlines()):
        if len(row) < 3:
            continue
        try:
            class_id, start, end = map(lambda x: int(x.strip()), row[:3])
        except ValueError:
            continue
        rows.append({"class_id": class_id, "start": start, "end": end})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions-npz", type=Path, required=True)
    ap.add_argument("--annotations-zip", type=Path, required=True)
    ap.add_argument("--output-json", type=Path, required=True)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--stride", type=int, default=8)
    ap.add_argument("--strategy", choices=["argmax", "confidence", "gate"], default="gate")
    ap.add_argument("--enter-threshold", type=float, default=0.65)
    ap.add_argument("--enter-thresholds-json", type=Path, default=None,
                    help="Optional JSON map from class ID to class-specific entry threshold")
    ap.add_argument("--exit-threshold", type=float, default=0.40)
    ap.add_argument("--no-gesture-threshold", type=float, default=0.55)
    ap.add_argument("--min-margin", type=float, default=0.08)
    ap.add_argument("--confirm-frames", type=int, default=3)
    ap.add_argument("--release-frames", type=int, default=2)
    ap.add_argument("--cooldown-frames", type=int, default=12)
    ap.add_argument("--min-quality", type=float, default=0.0)
    ap.add_argument("--rearm-mode", choices=["no_gesture", "release"], default="no_gesture")
    ap.add_argument("--post-tolerance", type=int, default=-1,
                    help="Frames allowed after GT event end; default window_size+(confirm_frames-1)*stride")
    args = ap.parse_args()

    with np.load(args.predictions_npz, allow_pickle=False) as d:
        probs = d["probabilities"]
        quality_scores = (
            d["quality_scores"] if "quality_scores" in d.files
            else np.ones(len(probs), dtype=np.float32)
        )
        y = d["y"]
        videos = d["video_ids"].astype(str)
        starts = d["start_frames"]
        ends = d["end_frames"]
        window_size = int(d["window_size"][0])

    if probs.shape[1] != 15:
        raise ValueError(f"Expected 15 class probabilities, got {probs.shape[1]}")
    if args.enter_thresholds_json is not None:
        raw_thresholds = json.loads(args.enter_thresholds_json.read_text(encoding="utf-8"))
        enter_threshold = {int(k): float(v) for k, v in raw_thresholds.items()}
    else:
        enter_threshold = args.enter_threshold
    if args.post_tolerance < 0:
        extra_confirmation = (args.confirm_frames - 1) * args.stride if args.strategy == "gate" else 0
        post_tolerance = window_size + extra_confirmation
    else:
        post_tolerance = args.post_tolerance

    config = GateConfig(
        num_classes=15,
        no_gesture_id=0,
        enter_threshold=enter_threshold,
        exit_threshold=args.exit_threshold,
        no_gesture_threshold=args.no_gesture_threshold,
        min_margin=args.min_margin,
        confirm_frames=args.confirm_frames,
        release_frames=args.release_frames,
        cooldown_frames=args.cooldown_frames,
        min_quality=args.min_quality,
        require_no_gesture_rearm=(args.rearm_mode == "no_gesture"),
    )

    grouped = collections.defaultdict(list)
    for i, video in enumerate(videos):
        grouped[video].append(i)

    with zipfile.ZipFile(args.annotations_zip) as zf:
        names = zf.namelist()
        all_gt = {}
        total_frames = 0
        for video in grouped:
            all_segments = read_segments(zf, names, video)
            all_gt[video] = [seg for seg in all_segments if seg["class_id"] != 0]
            if all_segments:
                total_frames += max(seg["end"] for seg in all_segments)

    predicted_events = []
    for video, indices in grouped.items():
        indices = sorted(indices, key=lambda i: (int(ends[i]), int(starts[i])))
        local_probs = probs[indices]
        local_frames = ends[indices]
        local_quality = quality_scores[indices]

        if args.strategy == "gate":
            outputs = replay_gate(local_probs, local_frames, config, quality=local_quality)
            for output in outputs:
                if output.get("triggered"):
                    predicted_events.append({
                        "video": video,
                        "class_id": int(output["class_id"]),
                        "frame": int(output["frame_idx"]),
                        "confidence": float(output["confidence"]),
                    })
        else:
            previous_class = 0
            for row_probs, frame_idx, quality in zip(local_probs, local_frames, local_quality):
                order = np.argsort(row_probs)
                top_class = int(order[-1])
                confidence = float(row_probs[top_class])
                margin = confidence - float(row_probs[order[-2]])
                if args.strategy == "argmax":
                    accepted_class = top_class
                else:
                    accepted_class = (
                        top_class
                        if top_class != 0
                        and confidence >= args.enter_threshold
                        and margin >= args.min_margin
                        and quality >= args.min_quality
                        else 0
                    )
                if accepted_class != 0 and accepted_class != previous_class:
                    predicted_events.append({
                        "video": video,
                        "class_id": accepted_class,
                        "frame": int(frame_idx),
                        "confidence": confidence,
                    })
                previous_class = accepted_class

    matched_gt = set()
    matches = []
    false_positives = []
    gt_events = [
        {"video": video, **seg}
        for video, segments in all_gt.items()
        for seg in segments
    ]
    gt_by_video = collections.defaultdict(list)
    for idx, event in enumerate(gt_events):
        gt_by_video[event["video"]].append((idx, event))

    for pred in sorted(predicted_events, key=lambda x: (x["video"], x["frame"])):
        candidates = []
        for idx, gt in gt_by_video[pred["video"]]:
            if idx in matched_gt or gt["class_id"] != pred["class_id"]:
                continue
            if gt["start"] <= pred["frame"] <= gt["end"] + post_tolerance:
                delay = pred["frame"] - gt["start"]
                candidates.append((delay, idx, gt))
        if candidates:
            delay, idx, gt = min(candidates, key=lambda x: x[0])
            matched_gt.add(idx)
            matches.append({
                "video": pred["video"],
                "class_id": pred["class_id"],
                "gt_start": gt["start"],
                "gt_end": gt["end"],
                "trigger_frame": pred["frame"],
                "latency_frames": delay,
                "latency_ms": delay / args.fps * 1000.0,
                "confidence": pred["confidence"],
            })
        else:
            false_positives.append(pred)

    tp = len(matches)
    fp = len(false_positives)
    fn = len(gt_events) - tp
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-12, precision + recall)
    duration_minutes = total_frames / args.fps / 60.0

    per_class = {}
    for class_id in range(1, 15):
        class_gt = sum(e["class_id"] == class_id for e in gt_events)
        class_pred = sum(e["class_id"] == class_id for e in predicted_events)
        class_tp = sum(m["class_id"] == class_id for m in matches)
        class_fp = class_pred - class_tp
        class_fn = class_gt - class_tp
        per_class[str(class_id)] = {
            "gt_events": class_gt,
            "predicted_events": class_pred,
            "tp": class_tp,
            "fp": class_fp,
            "fn": class_fn,
            "precision": class_tp / max(1, class_tp + class_fp),
            "recall": class_tp / max(1, class_tp + class_fn),
        }

    latencies = [m["latency_ms"] for m in matches]
    result = {
        "protocol": "continuous15_event_level",
        "config": vars(args) | {"predictions_npz": str(args.predictions_npz),
                                "annotations_zip": str(args.annotations_zip),
                                "output_json": str(args.output_json),
                                "enter_thresholds_json": (
                                    str(args.enter_thresholds_json)
                                    if args.enter_thresholds_json is not None else None
                                ),
                                "post_tolerance_used": post_tolerance,
                                "window_size": window_size},
        "num_videos": len(grouped),
        "total_frames": total_frames,
        "duration_minutes": duration_minutes,
        "ground_truth_events": len(gt_events),
        "predicted_events": len(predicted_events),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "event_precision": precision,
        "event_recall": recall,
        "event_f1": f1,
        "false_activations_per_minute": fp / max(1e-12, duration_minutes),
        "latency_ms_mean": float(np.mean(latencies)) if latencies else None,
        "latency_ms_median": float(np.median(latencies)) if latencies else None,
        "per_class": per_class,
        "matches": matches,
        "false_positives": false_positives,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k not in {"matches", "false_positives", "per_class"}}, indent=2))


if __name__ == "__main__":
    main()
