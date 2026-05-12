"""Building blocks for DAS Vehicle Classifier Net."""

from __future__ import annotations

import torch
import torch.nn as nn


class DSSBlock(nn.Module):
    """Dual Stream Signal block.

    This block follows the paper design:
    - channel split
    - temporal branch with asymmetric lightweight convolution
    - spatial branch with asymmetric lightweight convolution
    - feature fusion
    - residual connection

    The lightweight convolution behavior is realized through partial-channel
    convolution inside each branch.
    """

    expansion = 1

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        fusion_mode: str = "cat",
        partial_ratio: float = 0.75,
    ):
        super().__init__()
        self.stride = stride
        self.fusion_mode = fusion_mode
        self.use_shortcut = stride != 1 or in_channels != out_channels

        branch_channels = in_channels // 2
        if in_channels % 2 != 0:
            raise ValueError("in_channels must be even for DSSBlock channel split")

        partial_channels_raw = int(branch_channels * partial_ratio)
        self.partial_channels = partial_channels_raw - (partial_channels_raw % 2)
        if self.partial_channels <= 0:
            raise ValueError("partial_ratio results in zero active channels")

        self.temporal_branch = nn.Sequential(
            nn.Conv2d(
                self.partial_channels,
                self.partial_channels,
                kernel_size=(1, 7),
                stride=stride,
                padding=(0, 3),
                groups=self.partial_channels,
                bias=False,
            ),
            nn.BatchNorm2d(self.partial_channels),
            nn.ReLU(inplace=True),
        )
        self.spatial_branch = nn.Sequential(
            nn.Conv2d(
                self.partial_channels,
                self.partial_channels,
                kernel_size=(7, 1),
                stride=stride,
                padding=(3, 0),
                groups=self.partial_channels,
                bias=False,
            ),
            nn.BatchNorm2d(self.partial_channels),
            nn.ReLU(inplace=True),
        )

        self.identity_downsample = nn.Identity()
        if stride > 1:
            self.identity_downsample = nn.AvgPool2d(
                kernel_size=stride,
                stride=stride,
                ceil_mode=True,
            )

        if fusion_mode == "cat":
            fusion_in_channels = in_channels
        else:
            fusion_in_channels = branch_channels

        self.fusion_conv = nn.Sequential(
            nn.Conv2d(
                fusion_in_channels,
                out_channels,
                kernel_size=1,
                stride=1,
                padding=0,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
        )

        self.shortcut = nn.Sequential()
        if self.use_shortcut:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = self.shortcut(x)
        x_temporal, x_spatial = torch.chunk(x, 2, dim=1)

        temporal_active = self.temporal_branch(x_temporal[:, : self.partial_channels, :, :])
        temporal_identity = self.identity_downsample(x_temporal[:, self.partial_channels :, :, :])
        temporal_out = torch.cat((temporal_active, temporal_identity), dim=1)

        spatial_active = self.spatial_branch(x_spatial[:, : self.partial_channels, :, :])
        spatial_identity = self.identity_downsample(x_spatial[:, self.partial_channels :, :, :])
        spatial_out = torch.cat((spatial_active, spatial_identity), dim=1)

        if self.fusion_mode == "cat":
            out = torch.cat((temporal_out, spatial_out), dim=1)
        elif self.fusion_mode == "add":
            out = temporal_out + spatial_out
        elif self.fusion_mode == "mul":
            out = temporal_out * spatial_out
        else:
            raise ValueError(f"Unsupported fusion mode: {self.fusion_mode}")

        out = self.fusion_conv(out)
        out = out + shortcut
        out = self.relu(out)
        return out
