"""Building blocks for DAS Trajectory Net.

"""

from __future__ import annotations

import torch
import torch.nn as nn

from das_traffic_monitoring.models.common.attention import ECA


class LConv2d(nn.Module):
    """Partial-channel lightweight convolution.

    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size,
        stride: int = 1,
        padding: int = 0,
        bias: bool = False,
        ratio: float = 0.25,
        depthwise: bool = True,
    ):
        super().__init__()
        if in_channels != out_channels:
            raise ValueError("LConv2d only supports in_channels == out_channels")

        self.in_ch = int(in_channels)
        self.partial_ch = max(1, int(round(self.in_ch * float(ratio))))
        self.identity_ch = self.in_ch - self.partial_ch

        groups = self.partial_ch if depthwise else 1
        self.conv = nn.Conv2d(
            self.partial_ch,
            self.partial_ch,
            kernel_size,
            stride,
            padding,
            groups=groups,
            bias=bias,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_conv = x[:, : self.partial_ch, :, :]
        x_id = x[:, self.partial_ch :, :, :] if self.identity_ch > 0 else None
        y_conv = self.conv(x_conv)
        return y_conv if x_id is None else torch.cat([y_conv, x_id], dim=1)


class AFEBlock(nn.Module):
    """Adaptive Feature Enhancement block.
    """

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        expand_ratio: float = 4.0,
        start_dw_kernel_size: int = 3,
        middle_dw_kernel_size: int = 3,
        activation: str = "relu",
        use_layer_scale: bool = False,
    ):
        super().__init__()
        mid_ch = int(round(in_ch * expand_ratio))
        act = nn.ReLU() if activation == "relu" else nn.GELU()

        self.pw_expand = nn.Sequential(
            nn.Conv2d(in_ch, mid_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid_ch),
            act,
        )

        def dw_block(ks: int):
            if ks and ks > 0:
                pad = ks // 2
                return nn.Sequential(
                    nn.Conv2d(
                        mid_ch,
                        mid_ch,
                        kernel_size=ks,
                        padding=pad,
                        groups=mid_ch,
                        bias=False,
                    ),
                    nn.BatchNorm2d(mid_ch),
                    act,
                )
            return nn.Identity()

        self.dw_start = dw_block(start_dw_kernel_size)
        self.dw_middle = dw_block(middle_dw_kernel_size)

        self.pw_project = nn.Sequential(
            nn.Conv2d(mid_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
        )

        self.use_residual = in_ch == out_ch
        self.use_layer_scale = use_layer_scale
        if use_layer_scale:
            self.gamma = nn.Parameter(torch.ones(out_ch) * 1e-6)
        else:
            self.register_parameter("gamma", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        x = self.pw_expand(x)
        x = self.dw_start(x)
        x = self.dw_middle(x)
        x = self.pw_project(x)
        if self.use_layer_scale:
            x = x * self.gamma.view(1, -1, 1, 1)
        if self.use_residual:
            x = x + identity
        return x


class DASTrajectoryEncoderBlock(nn.Module):
    """Encoder block for DAS Trajectory Net.

    Structure:
    ``Conv3x3 -> BN -> ReLU -> LConv3x3 -> BN -> ReLU -> MaxPool(return_indices=True)``
    """

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.relu1 = nn.ReLU()
        self.lconv = LConv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.relu2 = nn.ReLU()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2, return_indices=True)

    def forward(self, x: torch.Tensor):
        x = self.relu1(self.bn1(self.conv1(x)))
        x = self.relu2(self.bn2(self.lconv(x)))
        pre_pool_size = x.size()
        x_pooled, idx = self.pool(x)
        return x, x_pooled, idx, pre_pool_size


class DASTrajectoryDecoderBlock(nn.Module):
    """Decoder fusion block for DAS Trajectory Net.

    Paper-aligned interpretation: decoder fusion block with ``AFE + ECA``.
    """

    def __init__(
        self,
        in_ch: int,
        skip_ch: int,
        out_ch: int,
        expand_ratio: float = 4.0,
        dw_ks: int = 3,
    ):
        super().__init__()
        self.align = nn.Sequential(
            nn.Conv2d(in_ch, skip_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(skip_ch),
            nn.ReLU(),
        )
        self.fuse = AFEBlock(
            in_ch=skip_ch + skip_ch,
            out_ch=out_ch,
            expand_ratio=expand_ratio,
            start_dw_kernel_size=dw_ks,
            middle_dw_kernel_size=dw_ks,
        )
        self.eca = ECA()

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.align(x)
        x = torch.cat([x, skip], dim=1)
        x = self.fuse(x)
        return x + self.eca(x)
