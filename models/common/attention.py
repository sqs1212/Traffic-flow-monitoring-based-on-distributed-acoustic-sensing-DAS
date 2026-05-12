"""Shared attention modules such as ECA."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor


class ECA(nn.Module):
    """Efficient Channel Attention.

    This is migrated from the legacy trajectory-model utilities and is used by the
    paper-aligned trajectory decoder fusion blocks.
    """

    def __init__(self, k_size: int = 3):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(
            1,
            1,
            kernel_size=k_size,
            padding=(k_size - 1) // 2,
            bias=False,
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: Tensor) -> Tensor:
        y = self.avg_pool(x)
        y = self.conv(y.squeeze(-1).transpose(-1, -2)).transpose(-1, -2).unsqueeze(-1)
        y = self.sigmoid(y)
        return x * y.expand_as(x)
