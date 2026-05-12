"""Main DAS Trajectory Net definition."""

from __future__ import annotations

import torch
import torch.nn as nn

from .blocks import AFEBlock, DASTrajectoryDecoderBlock, DASTrajectoryEncoderBlock


class DASTrajectoryNet(nn.Module):
    """Paper-aligned trajectory recognition network.

    """

    def __init__(self, in_ch: int = 1, out_ch: int = 1, base_ch: int = 32):
        super().__init__()
        ch = [base_ch, base_ch * 2, base_ch * 4, base_ch * 8, base_ch * 16]

        self.en1 = DASTrajectoryEncoderBlock(in_ch, ch[0])
        self.en2 = DASTrajectoryEncoderBlock(ch[0], ch[1])
        self.en3 = DASTrajectoryEncoderBlock(ch[1], ch[2])
        self.en4 = DASTrajectoryEncoderBlock(ch[2], ch[3])
        self.en5 = DASTrajectoryEncoderBlock(ch[3], ch[4])

        self.unpool = nn.MaxUnpool2d(kernel_size=2, stride=2)

        self.bottleneck = nn.Sequential(
            AFEBlock(in_ch=ch[4], out_ch=ch[4], expand_ratio=4.0),
            AFEBlock(in_ch=ch[4], out_ch=ch[4], expand_ratio=4.0),
        )

        self.de1 = DASTrajectoryDecoderBlock(in_ch=ch[4], skip_ch=ch[4], out_ch=ch[3])
        self.de2 = DASTrajectoryDecoderBlock(in_ch=ch[3], skip_ch=ch[3], out_ch=ch[2])
        self.de3 = DASTrajectoryDecoderBlock(in_ch=ch[2], skip_ch=ch[2], out_ch=ch[1])
        self.de4 = DASTrajectoryDecoderBlock(in_ch=ch[1], skip_ch=ch[1], out_ch=ch[0])
        self.de5 = DASTrajectoryDecoderBlock(in_ch=ch[0], skip_ch=ch[0], out_ch=ch[0])

        self.head = nn.Sequential(
            nn.Conv2d(ch[0], ch[0], kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(ch[0], out_ch, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s1, p1, idx1, size1 = self.en1(x)
        s2, p2, idx2, size2 = self.en2(p1)
        s3, p3, idx3, size3 = self.en3(p2)
        s4, p4, idx4, size4 = self.en4(p3)
        s5, p5, idx5, size5 = self.en5(p4)

        b = self.bottleneck(p5)

        d5 = self.unpool(b, idx5, output_size=size5)
        d5 = self.de1(d5, s5)

        d4 = self.unpool(d5, idx4, output_size=size4)
        d4 = self.de2(d4, s4)

        d3 = self.unpool(d4, idx3, output_size=size3)
        d3 = self.de3(d3, s3)

        d2 = self.unpool(d3, idx2, output_size=size2)
        d2 = self.de4(d2, s2)

        d1 = self.unpool(d2, idx1, output_size=size1)
        d1 = self.de5(d1, s1)

        out = self.head(d1)
        return out

