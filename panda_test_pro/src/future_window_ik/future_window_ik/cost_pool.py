from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Iterable, Sequence, Tuple, TypeVar

import numpy as np


LayerT = TypeVar("LayerT")
BranchT = TypeVar("BranchT")
EdgeKey = Tuple[int, int]
BranchKey = Tuple[int, int, int]
CandidateKey = Tuple[int, int]


@dataclass
class WindowCostPoolStats:
    layer_hits: int = 0
    layer_misses: int = 0
    edge_hits: int = 0
    edge_misses: int = 0
    branch_hits: int = 0
    branch_misses: int = 0
    candidate_collision_hits: int = 0
    candidate_collision_misses: int = 0
    pruned_layers: int = 0
    pruned_edges: int = 0
    pruned_branches: int = 0
    pruned_candidate_collisions: int = 0

    def as_dict(self) -> dict[str, int]:
        return {
            "layer_hits": int(self.layer_hits),
            "layer_misses": int(self.layer_misses),
            "edge_hits": int(self.edge_hits),
            "edge_misses": int(self.edge_misses),
            "branch_hits": int(self.branch_hits),
            "branch_misses": int(self.branch_misses),
            "candidate_collision_hits": int(self.candidate_collision_hits),
            "candidate_collision_misses": int(self.candidate_collision_misses),
            "pruned_layers": int(self.pruned_layers),
            "pruned_edges": int(self.pruned_edges),
            "pruned_branches": int(self.pruned_branches),
            "pruned_candidate_collisions": int(self.pruned_candidate_collisions),
        }


class WindowCostPool:
    """Cache candidate layers, branch expansions, and costs for a sliding window."""

    def __init__(self) -> None:
        self.layers: Dict[int, LayerT] = {}
        self.edges: Dict[EdgeKey, np.ndarray] = {}
        self.branches: Dict[BranchKey, BranchT] = {}
        self.candidate_collision_free: Dict[CandidateKey, bool] = {}
        self.stats = WindowCostPoolStats()

    def reset_stats(self) -> None:
        self.stats = WindowCostPoolStats()

    def begin_window(self, point_ids: Sequence[int]) -> None:
        active_ids = {int(v) for v in point_ids}
        active_edges = {
            (int(point_ids[i]), int(point_ids[i + 1]))
            for i in range(max(0, len(point_ids) - 1))
        }

        stale_layers = [key for key in self.layers if key not in active_ids]
        for key in stale_layers:
            del self.layers[key]
        self.stats.pruned_layers += len(stale_layers)

        stale_edges = [key for key in self.edges if key not in active_edges]
        for key in stale_edges:
            del self.edges[key]
        self.stats.pruned_edges += len(stale_edges)

        stale_branches = [
            key for key in self.branches if (int(key[0]), int(key[2])) not in active_edges
        ]
        for key in stale_branches:
            del self.branches[key]
        self.stats.pruned_branches += len(stale_branches)

        stale_candidate_collisions = [
            key for key in self.candidate_collision_free if int(key[0]) not in active_ids
        ]
        for key in stale_candidate_collisions:
            del self.candidate_collision_free[key]
        self.stats.pruned_candidate_collisions += len(stale_candidate_collisions)

    def get_or_build_layer(self, point_id: int, builder: Callable[[], LayerT]) -> LayerT:
        key = int(point_id)
        if key in self.layers:
            self.stats.layer_hits += 1
            return self.layers[key]
        self.stats.layer_misses += 1
        layer = builder()
        self.layers[key] = layer
        return layer

    def get_or_build_edge(self, from_id: int, to_id: int, builder: Callable[[], np.ndarray]) -> np.ndarray:
        key = (int(from_id), int(to_id))
        if key in self.edges:
            self.stats.edge_hits += 1
            return self.edges[key]
        self.stats.edge_misses += 1
        edge = np.asarray(builder(), dtype=float)
        self.edges[key] = edge
        return edge

    def get_or_build_branch(
        self,
        from_id: int,
        from_candidate_index: int,
        to_id: int,
        builder: Callable[[], BranchT],
    ) -> BranchT:
        key = (int(from_id), int(from_candidate_index), int(to_id))
        if key in self.branches:
            self.stats.branch_hits += 1
            return self.branches[key]
        self.stats.branch_misses += 1
        branch = builder()
        self.branches[key] = branch
        return branch

    def get_or_build_candidate_collision_free(
        self,
        point_id: int,
        candidate_index: int,
        builder: Callable[[], bool],
    ) -> bool:
        key = (int(point_id), int(candidate_index))
        if key in self.candidate_collision_free:
            self.stats.candidate_collision_hits += 1
            return bool(self.candidate_collision_free[key])
        self.stats.candidate_collision_misses += 1
        collision_free = bool(builder())
        self.candidate_collision_free[key] = collision_free
        return collision_free

    def clear_except(self, point_ids: Iterable[int]) -> None:
        self.begin_window(list(point_ids))
