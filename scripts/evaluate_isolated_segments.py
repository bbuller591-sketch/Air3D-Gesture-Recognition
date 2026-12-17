#!/usr/bin/env python3
"""Aggregate sliding-window probabilities into isolated gesture-instance scores."""
from __future__ import annotations

import argparse
import collections
import csv
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    recall_score,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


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
        if class_id != 0:
            rows.append((class_id, start, end))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions-npz", type=Path, required=True)
    ap.add_argument("--annotations-zip", type=Path, required=True)
    ap.add_argument("--output-json", type=Path, required=True)
    args = ap.parse_args()

    with np.load(args.predictions_npz, allow_pickle=False) as d:
        probs = d["probabilities"]
        y = d["y"].astype(np.int64)
        videos = d["video_ids"].astype(str)
        starts = d["start_frames"].astype(np.int64)
        ends = d["end_frames"].astype(np.int64)

    if probs.shape[1] != 14:
        raise ValueError(f"Expected 14 classes, got {probs.shape[1]}")
    if np.any(y < 1) or np.any(y > 14):
        raise ValueError("Expected original IPN HandS gesture IDs 1..14")

    video_set = sorted(set(videos))
    gt_by_video = {}
    with zipfile.ZipFile(args.annotations_zip) as zf:
        names = zf.namelist()
        for video in video_set:
            gt_by_video[video] = read_segments(zf, names, video)

    grouped = collections.defaultdict(list)
    unmatched_windows = []
    for i, video in enumerate(videos):
        class_id = int(y[i])
        candidates = [
            (s, e) for c, s, e in gt_by_video[video]
            if c == class_id and s <= int(starts[i]) and int(ends[i]) <= e
        ]
        if len(candidates) != 1:
            unmatched_windows.append({
                "index": int(i), "video": video, "class_id": class_id,
                "start": int(starts[i]), "end": int(ends[i]),
                "candidate_count": len(candidates),
            })
            continue
        s, e = candidates[0]
        grouped[(video, class_id, s, e)].append(i)

    true_labels, pred_labels, event_rows = [], [], []
    for (video, class_id, start, end), indices in grouped.items():
        mean_probs = probs[indices].mean(axis=0)
        pred = int(mean_probs.argmax()) + 1
        true_labels.append(class_id)
        pred_labels.append(pred)
        event_rows.append({
            "video": video,
            "true_class": class_id,
            "predicted_class": pred,
            "start_frame": start,
            "end_frame": end,
            "num_windows": len(indices),
            "confidence": float(mean_probs.max()),
        })

    labels = list(range(1, 15))
    metrics = {
        "num_gesture_instances": len(true_labels),
        "num_windows": len(y),
        "unmatched_windows": len(unmatched_windows),
        "accuracy": float(accuracy_score(true_labels, pred_labels)),
        "macro_f1": float(f1_score(true_labels, pred_labels, labels=labels, average="macro", zero_division=0)),
        "average_recall": float(recall_score(true_labels, pred_labels, labels=labels, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(true_labels, pred_labels)),
        "confusion_matrix": confusion_matrix(true_labels, pred_labels, labels=labels).tolist(),
        "classification_report": classification_report(
            true_labels, pred_labels, labels=labels, output_dict=True, zero_division=0
        ),
    }
    result = {
        "protocol": "isolated14_segment_level",
        "metrics": metrics,
        "events": event_rows,
        "unmatched_windows_sample": unmatched_windows[:50],
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
