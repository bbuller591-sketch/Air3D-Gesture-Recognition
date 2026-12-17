#!/usr/bin/env python3
"""Benchmark temporal-model inference latency on a fixed skeleton window."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models import build_model


def benchmark(checkpoint: Path, window_size: int, device: torch.device, runs: int, warmup: int):
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = build_model(
        ckpt["model"],
        input_dim=ckpt["input_dim"],
        num_classes=ckpt["num_classes"],
        hidden_dim=ckpt["hidden_dim"],
        dropout=ckpt["dropout"],
    ).to(device).eval()
    params = sum(p.numel() for p in model.parameters())
    x = torch.randn(1, window_size, ckpt["input_dim"], device=device)

    with torch.inference_mode():
        for _ in range(warmup):
            model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        samples = []
        for _ in range(runs):
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            model(x)
            if device.type == "cuda":
                torch.cuda.synchronize()
            samples.append((time.perf_counter() - t0) * 1000.0)

    a = np.asarray(samples)
    return {
        "model": ckpt["model"],
        "protocol": ckpt["protocol"],
        "window_size": window_size,
        "device": str(device),
        "parameters": params,
        "runs": runs,
        "latency_ms_mean": float(a.mean()),
        "latency_ms_median": float(np.median(a)),
        "latency_ms_p95": float(np.quantile(a, 0.95)),
        "windows_per_second_median": float(1000.0 / np.median(a)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--window-size", type=int, required=True)
    ap.add_argument("--output-json", type=Path, required=True)
    ap.add_argument("--runs", type=int, default=1000)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = ap.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    torch.set_num_threads(1)
    device = torch.device(args.device)
    result = benchmark(args.checkpoint, args.window_size, device, args.runs, args.warmup)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
