#!/usr/bin/env python3
"""Train and evaluate LSTM/GRU/TCN models on prepared IPN HandS NPZ windows."""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    recall_score,
)
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.models import build_model


class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, weight: torch.Tensor | None = None):
        super().__init__()
        self.gamma = gamma
        self.register_buffer("weight", weight if weight is not None else None)

    def forward(self, logits, target):
        log_probs = torch.log_softmax(logits, dim=1)
        log_pt = log_probs.gather(1, target.unsqueeze(1)).squeeze(1)
        pt = log_pt.exp()
        loss = -((1.0 - pt) ** self.gamma) * log_pt
        if self.weight is not None:
            loss = loss * self.weight[target]
        return loss.mean()


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_npz(path: Path, protocol: str):
    with np.load(path, allow_pickle=False) as data:
        X = data["X"].astype(np.float32)
        y = data["y"].astype(np.int64)
        lengths = data["lengths"].astype(np.int64)
    if protocol == "isolated14":
        y = y - 1
    if X.ndim != 3 or X.shape[-1] != 42:
        raise ValueError(f"Expected X [N,T,42], got {X.shape} from {path}")
    if np.any(lengths <= 0) or np.any(lengths > X.shape[1]):
        raise ValueError(f"Invalid sequence lengths in {path}")
    return X, y, lengths


def make_loader(X, y, lengths, batch_size, shuffle, workers=0):
    ds = TensorDataset(
        torch.from_numpy(X),
        torch.from_numpy(y),
        torch.from_numpy(lengths),
    )
    return DataLoader(
        ds, batch_size=batch_size, shuffle=shuffle,
        num_workers=workers, pin_memory=torch.cuda.is_available(),
    )


def get_metrics(y_true, y_pred, num_classes):
    labels = list(range(num_classes))
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "classification_report": classification_report(
            y_true, y_pred, labels=labels, output_dict=True, zero_division=0
        ),
    }


@torch.no_grad()
def run_eval(model, loader, criterion, device, num_classes):
    model.eval()
    losses = []
    all_y, all_pred = [], []
    for X, y, lengths in loader:
        X = X.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(X, lengths)
        losses.append(float(criterion(logits, y).item()))
        all_y.extend(y.cpu().numpy().tolist())
        all_pred.extend(logits.argmax(dim=1).cpu().numpy().tolist())
    metrics = get_metrics(np.asarray(all_y), np.asarray(all_pred), num_classes)
    metrics["loss"] = float(np.mean(losses)) if losses else None
    return metrics, np.asarray(all_y), np.asarray(all_pred)


def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    losses = []
    for X, y, lengths in loader:
        X = X.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(X, lengths)
        loss = criterion(logits, y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        losses.append(float(loss.item()))
    return float(np.mean(losses)) if losses else float("nan")


def save_history(path: Path, history):
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for row in history for k in row})
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(history)


def maybe_plot_history(out_dir: Path, history):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        epochs = [r["epoch"] for r in history]
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(epochs, [r["train_loss"] for r in history], label="train")
        ax.plot(epochs, [r["val_loss"] for r in history], label="validation")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / "loss_curve.png", dpi=160)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(epochs, [r["val_macro_f1"] for r in history], label="validation Macro-F1")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Macro-F1")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / "val_macro_f1.png", dpi=160)
        plt.close(fig)
    except Exception as exc:
        (out_dir / "plot_warning.txt").write_text(repr(exc), encoding="utf-8")


def save_confusion_matrix(path: Path, matrix, class_names):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(9, 8))
        im = ax.imshow(np.asarray(matrix), interpolation="nearest")
        fig.colorbar(im, ax=ax)
        ax.set(
            xticks=np.arange(len(class_names)),
            yticks=np.arange(len(class_names)),
            xticklabels=class_names,
            yticklabels=class_names,
            xlabel="Predicted",
            ylabel="True",
        )
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
        fig.tight_layout()
        fig.savefig(path, dpi=180)
        plt.close(fig)
    except Exception as exc:
        path.with_suffix(".warning.txt").write_text(repr(exc), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-npz", type=Path, required=True)
    ap.add_argument("--val-npz", type=Path, required=True)
    ap.add_argument("--test-npz", type=Path, default=None)
    ap.add_argument("--protocol", choices=["isolated14", "continuous15"], default="isolated14")
    ap.add_argument("--model", choices=["lstm", "gru", "tcn"], default="lstm")
    ap.add_argument("--loss", choices=["ce", "weighted_ce", "focal"], default="ce")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden-dim", type=int, default=256)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--max-per-class", type=int, default=0,
                    help="Optional deterministic class cap for training only; 0 disables")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    ap.add_argument("--output-dir", type=Path, required=True)
    args = ap.parse_args()

    seed_everything(args.seed)
    num_classes = 14 if args.protocol == "isolated14" else 15
    if args.device == "cpu":
        device = torch.device("cpu")
    elif args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        device = torch.device("cuda")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    Xtr, ytr, ltr = load_npz(args.train_npz, args.protocol)
    Xv, yv, lv = load_npz(args.val_npz, args.protocol)
    if args.max_per_class > 0:
        rng = np.random.default_rng(args.seed)
        keep = []
        for class_id in range(num_classes):
            class_indices = np.flatnonzero(ytr == class_id)
            if len(class_indices) > args.max_per_class:
                class_indices = rng.choice(
                    class_indices, size=args.max_per_class, replace=False
                )
            keep.extend(class_indices.tolist())
        keep = np.asarray(sorted(keep), dtype=np.int64)
        Xtr, ytr, ltr = Xtr[keep], ytr[keep], ltr[keep]
    if set(np.unique(ytr)) - set(range(num_classes)):
        raise ValueError("Training labels are outside the expected class range")
    if set(np.unique(yv)) - set(range(num_classes)):
        raise ValueError("Validation labels are outside the expected class range")

    train_loader = make_loader(Xtr, ytr, ltr, args.batch_size, True)
    val_loader = make_loader(Xv, yv, lv, args.batch_size, False)

    counts = np.bincount(ytr, minlength=num_classes).astype(np.float32)
    weights = counts.sum() / np.maximum(counts, 1.0)
    weights = weights / weights.mean()
    weight_tensor = torch.tensor(weights, dtype=torch.float32, device=device)

    if args.loss == "weighted_ce":
        criterion = nn.CrossEntropyLoss(weight=weight_tensor)
    elif args.loss == "focal":
        criterion = FocalLoss(gamma=2.0, weight=weight_tensor)
    else:
        criterion = nn.CrossEntropyLoss()

    model = build_model(
        args.model, input_dim=42, num_classes=num_classes,
        hidden_dim=args.hidden_dim, dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    history = []
    best_score = -1.0
    best_epoch = 0
    patience_left = args.patience
    best_path = out_dir / "best_model.pt"

    for epoch in range(1, args.epochs + 1):
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device)
        val_metrics, _, _ = run_eval(model, val_loader, criterion, device, num_classes)
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
            "val_macro_recall": val_metrics["macro_recall"],
        }
        history.append(row)
        print(json.dumps(row, ensure_ascii=False))
        if val_metrics["macro_f1"] > best_score:
            best_score = val_metrics["macro_f1"]
            best_epoch = epoch
            patience_left = args.patience
            torch.save({
                "model_state": model.state_dict(),
                "model": args.model,
                "protocol": args.protocol,
                "num_classes": num_classes,
                "input_dim": 42,
                "hidden_dim": args.hidden_dim,
                "dropout": args.dropout,
                "seed": args.seed,
                "best_epoch": best_epoch,
                "best_val_metrics": val_metrics,
            }, best_path)
        else:
            patience_left -= 1
            if patience_left <= 0:
                print(f"Early stopping at epoch {epoch}; best epoch={best_epoch}")
                break

    save_history(out_dir / "history.csv", history)
    maybe_plot_history(out_dir, history)

    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    val_metrics, y_val, pred_val = run_eval(model, val_loader, criterion, device, num_classes)
    class_names = [f"class_{i}" for i in range(num_classes)]
    save_confusion_matrix(out_dir / "val_confusion_matrix.png", val_metrics["confusion_matrix"], class_names)
    (out_dir / "val_metrics.json").write_text(
        json.dumps(val_metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    summary = {
        "model": args.model,
        "protocol": args.protocol,
        "loss": args.loss,
        "seed": args.seed,
        "max_per_class": args.max_per_class,
        "device": str(device),
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_score,
        "train_windows": int(len(ytr)),
        "val_windows": int(len(yv)),
        "train_class_counts": counts.astype(int).tolist(),
        "val_metrics": val_metrics,
    }

    if args.test_npz is not None:
        Xt, yt, lt = load_npz(args.test_npz, args.protocol)
        test_loader = make_loader(Xt, yt, lt, args.batch_size, False)
        test_metrics, y_test, pred_test = run_eval(
            model, test_loader, criterion, device, num_classes
        )
        save_confusion_matrix(
            out_dir / "test_confusion_matrix.png",
            test_metrics["confusion_matrix"], class_names
        )
        (out_dir / "test_metrics.json").write_text(
            json.dumps(test_metrics, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        summary["test_windows"] = int(len(yt))
        summary["test_metrics"] = test_metrics

    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in summary.items() if k not in {"val_metrics", "test_metrics"}}, indent=2))


if __name__ == "__main__":
    main()
