from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence


@dataclass(frozen=True)
class TaskPoint:
    """One Cartesian task point.

    pose_xyzw is [x, y, z, qx, qy, qz, qw] in the MoveIt planning frame.
    point_id must remain stable across sliding windows so cached layers and
    edge costs can be reused when the window advances.
    """

    point_id: int
    pose_xyzw: Sequence[float]
    name: str = ""
    sample_index: int | None = None
    task_point_index: int | None = None


@dataclass(frozen=True)
class IKSolution:
    index: int
    point_id: int
    joint_names: Sequence[str]
    joint_positions: Sequence[float]
    sampled_seed: int
    condition_ratio: float
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CandidateLayer:
    point: TaskPoint
    candidates: Sequence[IKSolution]


@dataclass(frozen=True)
class FutureWindowIKConfig:
    window_size: int = 5
    candidate_count: int = 16
    max_attempts_per_point: int = 800
    ik_timeout_s: float = 0.001
    enable_uniqueness_filter: bool = False
    uniqueness_resolution_rad: float = 0.01
    random_seed: int = 7
    interpolation_steps: int = 6
    condition_ratio_min: float = 1e-4
    near_joint_limit_margin: float = 0.05
    w_col: float = 0.2
    w_sin: float = 0.05
    w_lim: float = 0.05
    enable_self_collision_filter: bool = False
    enable_self_collision_penalty: bool = False
    enable_singularity_penalty: bool = False
    enable_near_joint_limit_penalty: bool = False
    current_state_reuse_tolerance_rad: float = 1e-6
    require_collision_checker: bool = False
    require_singularity_check: bool = True


@dataclass(frozen=True)
class SelectedIKResult:
    solution: IKSolution
    selected_path: Sequence[IKSolution]
    selected_indices: Sequence[int]
    total_cost: float
    point_id: int
    window_point_ids: Sequence[int]
    cache_stats: Mapping[str, int]
