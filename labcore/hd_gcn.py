"""HD-GCN adapted to the radial hierarchy of two MediaPipe hands.

Retains hierarchical graph decomposition, an EdgeConv branch per hierarchy,
attention-guided hierarchy aggregation, multi-scale temporal units, and the
authors' ten-stage channel schedule. This is a 42-hand-joint adaptation, not a
checkpoint-compatible copy of the NTU body-skeleton model.
"""

from __future__ import annotations

import torch
from torch import nn

from .graph import NUM_JOINTS, hierarchical_hand_graph
from .temporal import SpatialTemporalUnit, channel_schedule


class EdgeFeatureConv(nn.Module):
    """K-nearest-feature neighbors with (neighbor - center, center) edges."""

    def __init__(self, in_channels: int, out_channels: int, neighbors: int):
        super().__init__()
        self.neighbors = neighbors
        self.project = nn.Sequential(
            nn.Conv2d(2 * in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, frames, joints = x.shape
        pooled = x.mean(dim=2).transpose(1, 2).contiguous()  # [B,V,C]
        distances = torch.cdist(pooled, pooled)
        indices = distances.topk(min(self.neighbors, joints), dim=-1, largest=False).indices
        count = indices.shape[-1]
        candidates = pooled.unsqueeze(1).expand(-1, joints, -1, -1)
        neighbors = torch.gather(
            candidates, 2, indices.unsqueeze(-1).expand(-1, -1, -1, channels)
        )
        centers = pooled.unsqueeze(2).expand(-1, -1, count, -1)
        edges = torch.cat((neighbors - centers, centers), dim=-1).permute(0, 3, 1, 2)
        result = self.project(edges).amax(dim=-1)  # [B,C,V]
        return result.unsqueeze(2).expand(-1, -1, frames, -1)


class HierarchyAttention(nn.Module):
    """A-HA: joint groups summarize each hierarchy, then EdgeConv predicts weights."""

    def __init__(self, channels: int, levels: tuple[tuple[int, ...], ...]):
        super().__init__()
        self.pairs = [levels[index] + levels[index + 1] for index in range(len(levels) - 1)]
        reduced = max(4, channels // 4)
        self.reduce = nn.Sequential(
            nn.Conv2d(channels, reduced, 1),
            nn.BatchNorm2d(reduced),
            nn.ReLU(inplace=True),
        )
        self.edges = EdgeFeatureConv(reduced, reduced, neighbors=3)
        self.expand = nn.Conv1d(reduced, channels, 1)

    def forward(self, hierarchy: torch.Tensor) -> torch.Tensor:
        # hierarchy: [B,C,L,T,V]
        pooled = hierarchy.amax(dim=3)  # [B,C,L,V]
        reduced = self.reduce(pooled)
        sampled = torch.cat([
            reduced[:, :, index, joints].mean(dim=-1, keepdim=True).unsqueeze(2)
            for index, joints in enumerate(self.pairs)
        ], dim=2)  # [B,reduced,L,1]
        features = self.edges(sampled.transpose(2, 3)).squeeze(2)
        weights = torch.sigmoid(self.expand(features)).unsqueeze(-1).unsqueeze(-1)
        return (hierarchy * weights).sum(dim=2)


class HDGraphUnit(nn.Module):
    """Three directed subsets plus one feature-space edge branch per level."""

    def __init__(self, in_channels: int, out_channels: int, graph: torch.Tensor,
                 levels: tuple[tuple[int, ...], ...], attention: bool):
        super().__init__()
        if out_channels % 4:
            raise ValueError("HD-GCN channels must be divisible by four")
        reduced = out_channels // 4
        self.topology = nn.Parameter(graph.clone())
        self.down = nn.ModuleList([
            nn.Sequential(nn.Conv2d(in_channels, reduced, 1), nn.BatchNorm2d(reduced), nn.ReLU(inplace=True))
            for _ in range(graph.shape[0])
        ])
        self.branches = nn.ModuleList([
            nn.ModuleList([
                nn.Sequential(nn.Conv2d(reduced, reduced, 1), nn.BatchNorm2d(reduced))
                for _ in range(3)
            ])
            for _ in range(graph.shape[0])
        ])
        self.edge_branches = nn.ModuleList([
            EdgeFeatureConv(reduced, reduced, neighbors=5)
            for _ in range(graph.shape[0])
        ])
        self.attention = HierarchyAttention(out_channels, levels) if attention else None
        self.bn = nn.BatchNorm2d(out_channels)
        nn.init.constant_(self.bn.weight, 1e-6)
        self.skip = (
            nn.Identity() if in_channels == out_channels
            else nn.Sequential(nn.Conv2d(in_channels, out_channels, 1), nn.BatchNorm2d(out_channels))
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outputs = []
        for level in range(self.topology.shape[0]):
            reduced = self.down[level](x)
            branches = [
                self.branches[level][subset](
                    torch.einsum("bctu,vu->bctv", reduced, self.topology[level, subset])
                )
                for subset in range(3)
            ]
            branches.append(self.edge_branches[level](reduced))
            outputs.append(torch.cat(branches, dim=1))
        stacked = torch.stack(outputs, dim=2)  # [B,C,L,T,V]
        merged = self.attention(stacked) if self.attention is not None else stacked.sum(dim=2)
        return self.relu(self.bn(merged) + self.skip(x))


class HDGCN(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, base_width: int = 16):
        super().__init__()
        if input_dim not in {84, 126}:
            raise ValueError("HD-GCN expects 42 hand joints with 2 or 3 coordinates")
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.base_width = base_width
        channels = input_dim // NUM_JOINTS
        self.data_bn = nn.BatchNorm1d(channels * NUM_JOINTS)
        graph, levels = hierarchical_hand_graph()
        units = []
        in_channels = channels
        for index, (out_channels, stride) in enumerate(channel_schedule(base_width)):
            units.append(SpatialTemporalUnit(
                HDGraphUnit(in_channels, out_channels, graph, levels, attention=index != 0),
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
            "model": "HDGCN_42_hand",
            "input_dim": self.input_dim,
            "output_dim": self.output_dim,
            "base_width": self.base_width,
            "stages": 10,
            "hierarchy_levels": 4,
            "graph_subsets_per_level": 3,
            "edge_branch": True,
            "attention_guided_hierarchy": True,
            "temporal_branches": 4,
            "num_joints": NUM_JOINTS,
            "num_person": 1,
        }
