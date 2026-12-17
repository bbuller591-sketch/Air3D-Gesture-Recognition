#!/usr/bin/env python3
"""Grid-search command-gate settings on validation subjects only."""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions-npz", type=Path, required=True)
    ap.add_argument("--annotations-zip", type=Path, required=True)
    ap.add_argument("--output-json", type=Path, required=True)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--stride", type=int, default=8)
    ap.add_argument("--fp-budget-per-minute", type=float, default=1.0)
    ap.add_argument("--enter-thresholds", type=float, nargs="+", default=[0.45, 0.55, 0.65, 0.75, 0.85])
    ap.add_argument("--min-margins", type=float, nargs="+", default=[0.0, 0.05, 0.10, 0.15])
    ap.add_argument("--confirm-frames", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--min-qualities", type=float, nargs="+", default=[0.0, 0.5])
    ap.add_argument("--no-gesture-thresholds", type=float, nargs="+", default=[0.35, 0.50, 0.65])
    ap.add_argument("--rearm-modes", choices=["no_gesture", "release"], nargs="+",
                    default=["no_gesture", "release"])
    args = ap.parse_args()

    evaluator = Path(__file__).resolve().parent / "evaluate_command_events.py"
    results = []
    with tempfile.TemporaryDirectory(prefix="gesture_gate_calibration_") as tmp:
        tmp = Path(tmp)
        for enter, margin, confirm, min_quality, no_threshold, rearm_mode in itertools.product(
            args.enter_thresholds, args.min_margins, args.confirm_frames,
            args.min_qualities, args.no_gesture_thresholds, args.rearm_modes
        ):
            out = tmp / f"e{enter:.2f}_m{margin:.2f}_c{confirm}_q{min_quality:.2f}_n{no_threshold:.2f}_{rearm_mode}.json"
            cmd = [
                sys.executable, str(evaluator),
                "--predictions-npz", str(args.predictions_npz),
                "--annotations-zip", str(args.annotations_zip),
                "--output-json", str(out),
                "--fps", str(args.fps),
                "--stride", str(args.stride),
                "--enter-threshold", str(enter),
                "--min-margin", str(margin),
                "--confirm-frames", str(confirm),
                "--min-quality", str(min_quality),
                "--no-gesture-threshold", str(no_threshold),
                "--rearm-mode", rearm_mode,
            ]
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
            metrics = json.loads(out.read_text(encoding="utf-8"))
            results.append({
                "enter_threshold": enter,
                "min_margin": margin,
                "confirm_frames": confirm,
                "min_quality": min_quality,
                "no_gesture_threshold": no_threshold,
                "rearm_mode": rearm_mode,
                "event_precision": metrics["event_precision"],
                "event_recall": metrics["event_recall"],
                "event_f1": metrics["event_f1"],
                "false_activations_per_minute": metrics["false_activations_per_minute"],
                "latency_ms_median": metrics["latency_ms_median"],
                "tp": metrics["tp"],
                "fp": metrics["fp"],
                "fn": metrics["fn"],
            })

    feasible = [
        r for r in results
        if r["false_activations_per_minute"] <= args.fp_budget_per_minute
    ]
    if feasible:
        best = max(
            feasible,
            key=lambda r: (
                r["event_f1"],
                r["event_recall"],
                -(r["latency_ms_median"] or float("inf")),
            ),
        )
        selection_rule = (
            f"Maximum event F1 among settings with false activations/minute "
            f"<= {args.fp_budget_per_minute}"
        )
    else:
        best = min(
            results,
            key=lambda r: (
                r["false_activations_per_minute"],
                -r["event_f1"],
            ),
        )
        selection_rule = "No setting met the FP budget; chose lowest FP/minute, then F1"

    results.sort(
        key=lambda r: (
            r["false_activations_per_minute"] > args.fp_budget_per_minute,
            -r["event_f1"],
            r["false_activations_per_minute"],
        )
    )
    output = {
        "note": "Calibration uses validation subjects only. Do not run this on test predictions.",
        "selection_rule": selection_rule,
        "fp_budget_per_minute": args.fp_budget_per_minute,
        "best_validation_config": best,
        "grid_results": results,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps({
        "selection_rule": selection_rule,
        "best_validation_config": best,
        "num_grid_points": len(results),
    }, indent=2))


if __name__ == "__main__":
    main()
