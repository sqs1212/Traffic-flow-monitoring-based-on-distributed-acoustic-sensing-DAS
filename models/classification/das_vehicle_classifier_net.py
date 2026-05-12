"""Main DAS Vehicle Classifier Net definition."""

from __future__ import annotations

import torch
import torch.nn as nn

from .blocks import DSSBlock


class DASTrafficClassifierNet(nn.Module):
    """Vehicle classification network for local DAS vibration maps.

    Input convention follows the paper's standardized local vibration segment,
    e.g. ``4096 x 25`` with a single input channel.
    """

    def __init__(
        self,
        block=DSSBlock,
        num_blocks=None,
        num_classes: int = 5,
        input_channels: int = 1,
        fusion_mode: str = "cat",
        partial_ratio: float = 0.75,
    ):
        super().__init__()
        if num_blocks is None:
            num_blocks = [1, 1, 1, 1]

        self.in_channels = 64
        self.block_cls = block
        self.block_kwargs = {
            "fusion_mode": fusion_mode,
            "partial_ratio": partial_ratio,
        }

        self.conv1 = nn.Conv2d(
            input_channels,
            64,
            kernel_size=(64, 3),
            stride=(16, 1),
            padding=(1, 1),
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(64, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(256, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(512, num_blocks[3], stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * self.block_cls.expansion, num_classes)

    def _make_layer(self, out_channels: int, num_blocks: int, stride: int) -> nn.Sequential:
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        expansion = self.block_cls.expansion

        for s in strides:
            layers.append(
                self.block_cls(
                    self.in_channels,
                    out_channels,
                    stride=s,
                    **self.block_kwargs,
                )
            )
            self.in_channels = out_channels * expansion

        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor):
        if x.dim() == 3:
            x = x.unsqueeze(1)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.maxpool(out)

        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)

        out = self.avgpool(out)
        feature = out.view(out.size(0), -1)
        output = self.fc(feature)
        return feature, output
