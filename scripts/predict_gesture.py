#!/usr/bin/env python3
"""Run a trained temporal gesture model and save per-window probabilities."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models import build_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--input-npz", type=Path, required=True)
    ap.add_argument("--output-npz", type=Path, required=True)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = ap.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if args.device == "cpu":
        device = torch.device("cpu")
    elif args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        device = torch.device("cuda")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = build_model(
        ckpt["model"],
        input_dim=ckpt["input_dim"],
        num_classes=ckpt["num_classes"],
        hidden_dim=ckpt["hidden_dim"],
        dropout=ckpt["dropout"],
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    with np.load(args.input_npz, allow_pickle=False) as data:
        X = data["X"].astype(np.float32)
        y = data["y"].astype(np.int64)
        lengths = data["lengths"].astype(np.int64)
        video_ids = data["video_ids"].astype(str)
        start_frames = data["start_frames"].astype(np.int64)
        end_frames = data["end_frames"].astype(np.int64)

    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(X),
            torch.from_numpy(lengths),
        ),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    all_probs = []
    with torch.no_grad():
        for xb, lb in loader:
            logits = model(xb.to(device), lb)
            all_probs.append(torch.softmax(logits, dim=1).cpu().numpy())
    probs = np.concatenate(all_probs, axis=0)
    # Fraction of frames with at least one visible 21-point hand skeleton.
    # For GT landmarks this is an availability proxy; for a live detector it
    # can be replaced by detector confidence / keypoint quality.
    frame_has_hand = np.any(np.abs(X.reshape(len(X), X.shape[1], 21, 2)) > 1e-8, axis=(2, 3))
    quality_scores = frame_has_hand.mean(axis=1).astype(np.float32)

    args.output_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output_npz,
        probabilities=probs.astype(np.float32),
        quality_scores=quality_scores,
        y=y,
        video_ids=video_ids,
        start_frames=start_frames,
        end_frames=end_frames,
        window_size=np.asarray([X.shape[1]], dtype=np.int64),
    )
    print(
        f"Saved {len(y)} predictions, classes={probs.shape[1]}, "
        f"window={X.shape[1]} to {args.output_npz}"
    )


if __name__ == "__main__":
    main()
