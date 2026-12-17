#!/usr/bin/env python3
"""CPU smoke test for temporal gesture classifiers."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from src.models import build_model


def main():
    torch.manual_seed(7)
    batch, steps, features, classes = 4, 64, 42, 15
    x = torch.randn(batch, steps, features)
    lengths = torch.tensor([64, 53, 37, 21])
    labels = torch.tensor([0, 3, 7, 14])

    for name in ("lstm", "gru", "tcn"):
        model = build_model(name, input_dim=features, num_classes=classes)
        logits = model(x, lengths)
        loss = torch.nn.functional.cross_entropy(logits, labels)
        loss.backward()
        assert logits.shape == (batch, classes), (name, logits.shape)
        assert torch.isfinite(loss), (name, loss)
        print(f"{name}: logits={tuple(logits.shape)}, loss={loss.item():.4f}, params={sum(p.numel() for p in model.parameters()):,}")


if __name__ == "__main__":
    main()
