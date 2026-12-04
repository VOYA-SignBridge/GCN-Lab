"""Multi-branch temporal unit shared by the paper-adapted graph models."""

from __future__ import annotations

import torch
from torch import nn


class MultiScaleTemporal(nn.Module):
    """Two dilated convolutions, max pooling, and a 1x1 temporal branch."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        if out_channels % 4:
            raise ValueError("out_channels must be divisible by four")
        branch_channels = out_channels // 4
        branches: list[nn.Module] = []
        for dilation in (1, 2):
            branches.append(nn.Sequential(
                nn.Conv2d(in_channels, branch_channels, 1),
                nn.BatchNorm2d(branch_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(
                    branch_channels, branch_channels, (5, 1),
                    stride=(stride, 1), padding=(2 * dilation, 0),
                    dilation=(dilation, 1),
                ),
                nn.BatchNorm2d(branch_channels),
            ))
        branches.append(nn.Sequential(
            nn.Conv2d(in_channels, branch_channels, 1),
            nn.BatchNorm2d(branch_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((3, 1), stride=(stride, 1), padding=(1, 0)),
            nn.BatchNorm2d(branch_channels),
        ))
        branches.append(nn.Sequential(
            nn.Conv2d(in_channels, branch_channels, 1, stride=(stride, 1)),
            nn.BatchNorm2d(branch_channels),
        ))
        self.branches = nn.ModuleList(branches)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([branch(x) for branch in self.branches], dim=1)


class SpatialTemporalUnit(nn.Module):
    """A graph unit followed by a multi-scale temporal unit and skip path."""

    def __init__(self, graph_unit: nn.Module, in_channels: int, out_channels: int,
                 stride: int = 1, residual: bool = True):
        super().__init__()
        self.graph = graph_unit
        self.temporal = MultiScaleTemporal(out_channels, out_channels, stride)
        if not residual:
            self.skip = None
        elif in_channels == out_channels and stride == 1:
            self.skip = nn.Identity()
        else:
            self.skip = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=(stride, 1)),
                nn.BatchNorm2d(out_channels),
            )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.skip(x) if self.skip is not None else 0
        return self.relu(self.temporal(self.graph(x)) + residual)


def channel_schedule(base: int) -> tuple[tuple[int, int], ...]:
    """Official ten-stage 4/3/3 schedule, with temporal stride at 5 and 8."""
    if base < 16 or base % 4:
        raise ValueError("base width must be >=16 and divisible by four")
    return (
        (base, 1), (base, 1), (base, 1), (base, 1),
        (2 * base, 2), (2 * base, 1), (2 * base, 1),
        (4 * base, 2), (4 * base, 1), (4 * base, 1),
    )
