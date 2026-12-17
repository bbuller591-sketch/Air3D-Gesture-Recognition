#!/usr/bin/env python3
"""Coordinate-descent calibration of class-specific entry thresholds.

This script must only be run with validation-subject predictions. It tunes
per-class confidence thresholds while holding the rest of the event gate fixed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile


def class_f1(row):
    p, r = row["precision"], row["recall"]
    return 2 * p * r / max(1e-12, p + r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions-npz", type=Path, required=True)
    ap.add_argument("--annotations-zip", type=Path, required=True)
    ap.add_argument("--output-json", type=Path, required=True)
    ap.add_argument("--base-threshold", type=float, default=0.90)
    ap.add_argument("--threshold-grid", type=float, nargs="+",
                    default=[0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.90, 0.95])
    ap.add_argument("--fp-budget-per-minute", type=float, default=3.0)
    ap.add_argument("--min-class-precision", type=float, default=0.60)
    ap.add_argument("--iterations", type=int, default=1)
    ap.add_argument("--stride", type=int, default=6)
    ap.add_argument("--exit-threshold", type=float, default=0.40)
    ap.add_argument("--no-gesture-threshold", type=float, default=0.30)
    ap.add_argument("--min-margin", type=float, default=0.0)
    ap.add_argument("--confirm-frames", type=int, default=3)
    ap.add_argument("--release-frames", type=int, default=2)
    ap.add_argument("--cooldown-frames", type=int, default=12)
    ap.add_argument("--min-quality", type=float, default=0.5)
    ap.add_argument("--post-tolerance", type=int, default=36)
    args = ap.parse_args()

    evaluator = Path(__file__).resolve().parent / "evaluate_command_events.py"
    thresholds = {str(c): args.base_threshold for c in range(1, 15)}
    history = []

    with tempfile.TemporaryDirectory(prefix="gesture_per_class_cal_") as tmp:
        tmp = Path(tmp)

        def evaluate(threshold_map, tag):
            threshold_file = tmp / f"thresholds_{tag}.json"
            output_file = tmp / f"metrics_{tag}.json"
            threshold_file.write_text(json.dumps(threshold_map, indent=2), encoding="utf-8")
            cmd = [
                sys.executable, str(evaluator),
                "--predictions-npz", str(args.predictions_npz),
                "--annotations-zip", str(args.annotations_zip),
                "--output-json", str(output_file),
                "--strategy", "gate",
                "--stride", str(args.stride),
                "--enter-thresholds-json", str(threshold_file),
                "--exit-threshold", str(args.exit_threshold),
                "--no-gesture-threshold", str(args.no_gesture_threshold),
                "--min-margin", str(args.min_margin),
                "--confirm-frames", str(args.confirm_frames),
                "--release-frames", str(args.release_frames),
                "--cooldown-frames", str(args.cooldown_frames),
                "--min-quality", str(args.min_quality),
                "--rearm-mode", "release",
                "--post-tolerance", str(args.post_tolerance),
            ]
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
            return json.loads(output_file.read_text(encoding="utf-8"))

        baseline = evaluate(thresholds, "baseline")
        history.append({
            "stage": "baseline",
            "thresholds": dict(thresholds),
            "event_f1": baseline["event_f1"],
            "event_precision": baseline["event_precision"],
            "event_recall": baseline["event_recall"],
            "fp_per_minute": baseline["false_activations_per_minute"],
        })

        for iteration in range(args.iterations):
            for class_id in range(1, 15):
                candidates = []
                for threshold in args.threshold_grid:
                    trial = dict(thresholds)
                    trial[str(class_id)] = float(threshold)
                    metrics = evaluate(trial, f"i{iteration}_c{class_id}_t{threshold:.2f}")
                    row = metrics["per_class"][str(class_id)]
                    candidates.append({
                        "threshold": float(threshold),
                        "class_precision": row["precision"],
                        "class_recall": row["recall"],
                        "class_f1": class_f1(row),
                        "event_f1": metrics["event_f1"],
                        "event_precision": metrics["event_precision"],
                        "event_recall": metrics["event_recall"],
                        "fp_per_minute": metrics["false_activations_per_minute"],
                    })

                feasible = [
                    c for c in candidates
                    if c["class_precision"] >= args.min_class_precision
                    and c["fp_per_minute"] <= args.fp_budget_per_minute
                ]
                if feasible:
                    chosen = max(
                        feasible,
                        key=lambda c: (c["class_f1"], c["event_f1"], -c["fp_per_minute"])
                    )
                    rule = "class F1 under class-precision and global FP/min constraints"
                else:
                    chosen = max(
                        candidates,
                        key=lambda c: (
                            c["class_f1"] - 0.03 * max(
                                0.0, c["fp_per_minute"] - args.fp_budget_per_minute
                            ),
                            c["event_f1"],
                        )
                    )
                    rule = "best class F1 with a penalty for exceeding global FP/min budget"

                thresholds[str(class_id)] = chosen["threshold"]
                history.append({
                    "stage": "coordinate_update",
                    "iteration": iteration + 1,
                    "class_id": class_id,
                    "selection_rule": rule,
                    "chosen": chosen,
                    "candidate_results": candidates,
                    "thresholds_after_update": dict(thresholds),
                })

        final_metrics = evaluate(thresholds, "final")
        output = {
            "note": "Thresholds calibrated on validation subjects only; do not use test predictions here.",
            "base_threshold": args.base_threshold,
            "threshold_grid": args.threshold_grid,
            "fixed_gate_config": {
                "exit_threshold": args.exit_threshold,
                "min_margin": args.min_margin,
                "confirm_frames": args.confirm_frames,
                "release_frames": args.release_frames,
                "cooldown_frames": args.cooldown_frames,
                "min_quality": args.min_quality,
                "rearm_mode": "release",
                "post_tolerance": args.post_tolerance,
            },
            "fp_budget_per_minute": args.fp_budget_per_minute,
            "min_class_precision": args.min_class_precision,
            "final_class_thresholds": thresholds,
            "final_validation_metrics": {
                "event_precision": final_metrics["event_precision"],
                "event_recall": final_metrics["event_recall"],
                "event_f1": final_metrics["event_f1"],
                "false_activations_per_minute": final_metrics["false_activations_per_minute"],
                "latency_ms_median": final_metrics["latency_ms_median"],
                "tp": final_metrics["tp"],
                "fp": final_metrics["fp"],
                "fn": final_metrics["fn"],
                "per_class": final_metrics["per_class"],
            },
            "history": history,
        }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps({
        "final_class_thresholds": thresholds,
        "final_validation_metrics": output["final_validation_metrics"],
    }, indent=2))


if __name__ == "__main__":
    main()
