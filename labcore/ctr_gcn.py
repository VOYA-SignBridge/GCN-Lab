"""CTR-GCN adapted from the authors' 25-body-joint model to 42 hand joints.

Retains three adaptive graph subsets, channel-wise topology refinement,
multi-scale temporal units, and the ten-stage 64/128/256-style schedule.
"""

from __future__ import annotations

import torch
from torch import nn

from .graph import NUM_JOINTS, directed_hand_graph
from .temporal import SpatialTemporalUnit, channel_schedule


class ChannelTopologyRefinement(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        relation_channels = max(8, in_channels // 8)
        self.query = nn.Conv2d(in_channels, relation_channels, 1)
        self.key = nn.Conv2d(in_channels, relation_channels, 1)
        self.value = nn.Conv2d(in_channels, out_channels, 1)
        self.refine = nn.Conv2d(relation_channels, out_channels, 1)

    def forward(self, x: torch.Tensor, shared: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
        query = self.query(x).mean(dim=2)
        key = self.key(x).mean(dim=2)
        correlations = torch.tanh(query.unsqueeze(-1) - key.unsqueeze(-2))
        topology = shared[None, None] + alpha * self.refine(correlations)
        return torch.einsum("bcuv,bctv->bctu", topology, self.value(x))


class CTRGraphUnit(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, adjacency: torch.Tensor):
        super().__init__()
        self.topology = nn.Parameter(adjacency.clone())
        self.alpha = nn.Parameter(torch.zeros(()))
        self.subsets = nn.ModuleList([
            ChannelTopologyRefinement(in_channels, out_channels)
            for _ in range(adjacency.shape[0])
        ])
        self.bn = nn.BatchNorm2d(out_channels)
        nn.init.constant_(self.bn.weight, 1e-6)
        self.skip = (
            nn.Identity() if in_channels == out_channels
            else nn.Sequential(nn.Conv2d(in_channels, out_channels, 1), nn.BatchNorm2d(out_channels))
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        aggregated = sum(
            subset(x, self.topology[index], self.alpha)
            for index, subset in enumerate(self.subsets)
        )
        return self.relu(self.bn(aggregated) + self.skip(x))


class CTRGCN(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, base_width: int = 16):
        super().__init__()
        if input_dim not in {84, 126}:
            raise ValueError("CTR-GCN expects 42 hand joints with 2 or 3 coordinates")
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.base_width = base_width
        channels = input_dim // NUM_JOINTS
        self.data_bn = nn.BatchNorm1d(channels * NUM_JOINTS)
        adjacency = directed_hand_graph()
        units = []
        in_channels = channels
        for index, (out_channels, stride) in enumerate(channel_schedule(base_width)):
            units.append(SpatialTemporalUnit(
                CTRGraphUnit(in_channels, out_channels, adjacency),
                in_channels, out_channels, stride=stride, residual=index != 0,
            ))
            in_channels = out_channels
        self.units = nn.Sequential(*units)
        self.dropout = nn.Dropout(0.3)
        self.classifier = nn.Linear(in_channels, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[-1] != self.input_dim:
            raise ValueError(f"Expected [batch,time,{self.input_dim}], got {tuple(x.shape)}")
        batch, frames, _ = x.shape
        channels = self.input_dim // NUM_JOINTS
        x = x.reshape(batch, frames, NUM_JOINTS, channels)
        x = x.permute(0, 2, 3, 1).reshape(batch, NUM_JOINTS * channels, frames)
        x = self.data_bn(x)
        x = x.reshape(batch, NUM_JOINTS, channels, frames).permute(0, 2, 3, 1).contiguous()
        x = self.units(x).mean(dim=(2, 3))
        return self.classifier(self.dropout(x))

    def get_config(self) -> dict:
        return {
            "model": "CTRGCN_42_hand",
            "input_dim": self.input_dim,
            "output_dim": self.output_dim,
            "base_width": self.base_width,
            "stages": 10,
            "graph_subsets": 3,
            "temporal_branches": 4,
            "num_joints": NUM_JOINTS,
            "num_person": 1,
        }
