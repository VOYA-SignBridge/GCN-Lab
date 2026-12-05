"""Two-hand graphs for VOYA's MediaPipe landmark order.

The directed graph follows the three-subset CTR-GCN convention. The hierarchy
follows HD-GCN's consecutive radial groups, adapted to two disjoint hands.
"""

from __future__ import annotations

import torch


NUM_JOINTS = 42
HAND_CHAINS = (
    (0, 1, 2, 3, 4),
    (0, 5, 6, 7, 8),
    (0, 9, 10, 11, 12),
    (0, 13, 14, 15, 16),
    (0, 17, 18, 19, 20),
)


def _normalize_directed(matrix: torch.Tensor) -> torch.Tensor:
    # Column j represents all edges leaving source joint j.
    return matrix / matrix.sum(dim=0, keepdim=True).clamp_min(1.0)


def directed_hand_graph() -> torch.Tensor:
    """Identity, wrist-to-tip, and tip-to-wrist adjacency; [3,42,42]."""
    identity = torch.eye(NUM_JOINTS, dtype=torch.float32)
    outward = torch.zeros_like(identity)
    inward = torch.zeros_like(identity)
    for offset in (0, 21):
        for chain in HAND_CHAINS:
            for parent, child in zip(chain[:-1], chain[1:]):
                outward[child + offset, parent + offset] = 1
                inward[parent + offset, child + offset] = 1
    return torch.stack((identity, _normalize_directed(outward), _normalize_directed(inward)))


def hand_levels() -> tuple[tuple[int, ...], ...]:
    """Five radial levels from both wrists to fingertips."""
    levels: list[tuple[int, ...]] = []
    for depth in range(5):
        levels.append(tuple(
            chain[depth] + offset
            for offset in (0, 21)
            for chain in HAND_CHAINS
            if depth > 0 or chain == HAND_CHAINS[0]
        ))
    if tuple(len(level) for level in levels) != (2, 10, 10, 10, 10):
        raise AssertionError("Invalid two-hand hierarchy")
    if set().union(*(set(level) for level in levels)) != set(range(NUM_JOINTS)):
        raise AssertionError("Hierarchy does not cover all 42 joints")
    return tuple(levels)


def hierarchical_hand_graph() -> tuple[torch.Tensor, tuple[tuple[int, ...], ...]]:
    """Four hierarchy steps x (identity, outward, inward) x 42 x 42."""
    levels = hand_levels()
    graph = torch.zeros((4, 3, NUM_JOINTS, NUM_JOINTS), dtype=torch.float32)
    for depth in range(4):
        for joint in levels[depth] + levels[depth + 1]:
            graph[depth, 0, joint, joint] = 1.0
        for offset in (0, 21):
            near = [joint for joint in levels[depth] if offset <= joint < offset + 21]
            far = [joint for joint in levels[depth + 1] if offset <= joint < offset + 21]
            for source in near:
                for target in far:
                    graph[depth, 1, target, source] = 1.0
                    graph[depth, 2, source, target] = 1.0
        graph[depth, 1] = _normalize_directed(graph[depth, 1])
        graph[depth, 2] = _normalize_directed(graph[depth, 2])
    return graph, levels
