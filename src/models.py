"""Lightweight temporal models for IPN HandS skeleton sequences."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence


class RecurrentClassifier(nn.Module):
    """LSTM/GRU sequence classifier with optional variable-length batching."""

    def __init__(
        self,
        input_dim: int = 42,
        num_classes: int = 15,
        hidden_dim: int = 256,
        num_layers: int = 2,
        dropout: float = 0.3,
        cell: str = "lstm",
    ) -> None:
        super().__init__()
        cell = cell.lower()
        if cell not in {"lstm", "gru"}:
            raise ValueError(f"Unsupported recurrent cell: {cell}")
        rnn_cls = nn.LSTM if cell == "lstm" else nn.GRU
        self.rnn = rnn_cls(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=False,
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"Expected [B,T,F], got {tuple(x.shape)}")
        if lengths is None:
            _, state = self.rnn(x)
        else:
            lengths_cpu = lengths.detach().to("cpu", dtype=torch.long)
            packed = pack_padded_sequence(
                x, lengths_cpu, batch_first=True, enforce_sorted=False
            )
            _, state = self.rnn(packed)
        hidden = state[0] if isinstance(state, tuple) else state
        final = hidden[-1]
        return self.head(self.norm(final))


class TemporalBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        dilation: int = 1,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        padding = dilation * (kernel_size - 1) // 2
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size, padding=padding, dilation=dilation),
            nn.BatchNorm1d(out_channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(out_channels, out_channels, kernel_size, padding=padding, dilation=dilation),
            nn.BatchNorm1d(out_channels),
        )
        self.skip = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv1d(in_channels, out_channels, kernel_size=1)
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.net(x) + self.skip(x))


class TCNClassifier(nn.Module):
    """Temporal convolutional classifier with masked temporal pooling."""

    def __init__(
        self,
        input_dim: int = 42,
        num_classes: int = 15,
        channels: tuple[int, ...] = (96, 128, 128),
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        blocks = []
        in_ch = input_dim
        for i, out_ch in enumerate(channels):
            blocks.append(
                TemporalBlock(
                    in_ch, out_ch, kernel_size=3, dilation=2 ** i, dropout=dropout
                )
            )
            in_ch = out_ch
        self.backbone = nn.Sequential(*blocks)
        self.head = nn.Sequential(
            nn.LayerNorm(in_ch),
            nn.Dropout(dropout),
            nn.Linear(in_ch, num_classes),
        )

    def forward(self, x: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"Expected [B,T,F], got {tuple(x.shape)}")
        y = self.backbone(x.transpose(1, 2)).transpose(1, 2)
        if lengths is None:
            pooled = y.mean(dim=1)
        else:
            steps = torch.arange(y.shape[1], device=y.device).unsqueeze(0)
            mask = (steps < lengths.to(y.device).unsqueeze(1)).unsqueeze(-1)
            pooled = (y * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
        return self.head(pooled)


def build_model(
    name: str,
    input_dim: int = 42,
    num_classes: int = 15,
    hidden_dim: int = 256,
    dropout: float = 0.3,
) -> nn.Module:
    name = name.lower()
    if name == "lstm":
        return RecurrentClassifier(input_dim, num_classes, hidden_dim, 3, dropout, "lstm")
    if name == "gru":
        return RecurrentClassifier(input_dim, num_classes, hidden_dim, 2, dropout, "gru")
    if name == "tcn":
        return TCNClassifier(input_dim, num_classes, dropout=dropout)
    raise ValueError(f"Unknown model: {name}")
