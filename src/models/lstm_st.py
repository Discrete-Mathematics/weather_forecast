"""Spatio-temporal LSTM for multi-horizon marine meteorological prediction."""

from __future__ import annotations

import torch
from torch import nn


class TemporalAttention(nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden_size, 1)

    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        # sequence: (B, T, H)
        weights = torch.softmax(self.proj(sequence).squeeze(-1), dim=1)
        return torch.sum(sequence * weights.unsqueeze(-1), dim=1)


class SpatioTemporalLSTM(nn.Module):
    """Encoder LSTM + temporal attention + multi-horizon multi-task head.

    Spatial coupling is injected in the feature dimension: each timestep
    concatenates K station observations, geographic encodings and interaction
    terms. Temporal coupling is learned by the recurrent memory and attention.
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int,
        horizon: int,
        n_targets: int,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.horizon = horizon
        self.n_targets = n_targets
        self.encoder = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.attention = TemporalAttention(hidden_size)
        self.head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, horizon * n_targets),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        encoded, _ = self.encoder(x)
        context = self.attention(encoded)
        out = self.head(context)
        return out.view(-1, self.horizon, self.n_targets)
