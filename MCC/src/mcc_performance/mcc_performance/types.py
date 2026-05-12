from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence


@dataclass(frozen=True)
class TaskPoint:
    """One Cartesian task point.

    pose_xyzw is [x, y, z, qx, qy, qz, qw] in the MoveIt planning frame.
    """

    point_id: int
    pose_xyzw: Sequence[float]
    name: str = ""


@dataclass(frozen=True)
class IKSolution:
    point_id: int
    joint_names: Sequence[str]
    joint_positions: Sequence[float]
    calculation_time_s: float
    metadata: Mapping[str, Any] = field(default_factory=dict)

