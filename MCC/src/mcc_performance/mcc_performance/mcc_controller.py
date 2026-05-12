from __future__ import annotations

import math
from dataclasses import dataclass
from time import perf_counter
from typing import Any, Sequence

import numpy as np

from .robot_context import RobotContext, make_robot_state
from .types import IKSolution, TaskPoint


@dataclass(frozen=True)
class IKResult:
    status: str
    solution: IKSolution | None
    calculation_time_s: float
    note: str = ""


class MoveItCartesianController:
    """Single-target MCC step: Trac-IK pose IK followed by joint target planning."""

    def __init__(
        self,
        ctx: RobotContext,
        *,
        ik_timeout_s: float = 0.05,
        max_ik_attempts: int = 100,
        random_seed: int = 7,
    ) -> None:
        self.ctx = ctx
        self.ik_timeout_s = float(ik_timeout_s)
        self.max_ik_attempts = max(1, int(max_ik_attempts))
        self._rng = np.random.default_rng(int(random_seed))

    def solve_ik(self, current_q: Sequence[float], point: TaskPoint) -> IKResult:
        q_seed = np.asarray(current_q, dtype=float)
        if q_seed.ndim != 1 or q_seed.shape[0] != int(self.ctx.dof):
            raise ValueError(f"current_q shape {q_seed.shape} does not match robot dof {self.ctx.dof}")
        if not np.all(np.isfinite(q_seed)):
            raise ValueError("current_q contains non-finite values")

        t0 = perf_counter()
        pose_msg = _pose_msg_from_xyzw(point.pose_xyzw)
        collision_rejections = 0
        bound_rejections = 0
        no_solution_count = 0

        for attempt in range(self.max_ik_attempts):
            seed = q_seed if attempt == 0 else self._sample_seed()
            state = make_robot_state(self.ctx, seed)

            try:
                ok = _call_set_from_ik(
                    state,
                    self.ctx.group,
                    pose_msg,
                    self.ctx.tip_link,
                    float(self.ik_timeout_s),
                )
            except Exception as exc:
                return IKResult(
                    status="failed",
                    solution=None,
                    calculation_time_s=float(perf_counter() - t0),
                    note=f"Trac-IK call failed on attempt {attempt + 1}: {exc}",
                )

            if not ok:
                no_solution_count += 1
                continue

            state.update()
            q = np.asarray(state.get_joint_group_positions(self.ctx.group), dtype=float)
            if q.shape != q_seed.shape:
                return IKResult(
                    status="failed",
                    solution=None,
                    calculation_time_s=float(perf_counter() - t0),
                    note=(
                        f"Trac-IK solution shape {q.shape} does not match "
                        f"seed shape {q_seed.shape}"
                    ),
                )
            if not _within_bounds(q, self.ctx.lower_bounds, self.ctx.upper_bounds):
                bound_rejections += 1
                continue

            colliding = self._is_self_colliding(state)
            if colliding is None:
                return IKResult(
                    status="failed",
                    solution=None,
                    calculation_time_s=float(perf_counter() - t0),
                    note="self-collision checker is unavailable for IK solution validation",
                )
            if bool(colliding):
                collision_rejections += 1
                continue

            calculation_time_s = float(perf_counter() - t0)
            return IKResult(
                status="ok",
                solution=IKSolution(
                    point_id=int(point.point_id),
                    joint_names=list(self.ctx.joint_names),
                    joint_positions=q.tolist(),
                    calculation_time_s=calculation_time_s,
                    metadata={
                        "point_name": str(point.name),
                        "ik_attempts": int(attempt + 1),
                        "collision_rejections": int(collision_rejections),
                        "bound_rejections": int(bound_rejections),
                        "no_solution_count": int(no_solution_count),
                    },
                ),
                calculation_time_s=calculation_time_s,
            )

        return IKResult(
            status="failed",
            solution=None,
            calculation_time_s=float(perf_counter() - t0),
            note=(
                "Trac-IK did not produce a collision-free solution after "
                f"{self.max_ik_attempts} attempts "
                f"(no_solution={no_solution_count}, "
                f"bound_rejections={bound_rejections}, "
                f"collision_rejections={collision_rejections})"
            ),
        )

    def _sample_seed(self) -> np.ndarray:
        return self._rng.uniform(self.ctx.lower_bounds, self.ctx.upper_bounds).astype(float)

    def _is_self_colliding(self, state: Any) -> bool | None:
        if self.ctx.collision_checker is None:
            return None
        state.update()
        colliding = self.ctx.collision_checker(state)
        if colliding is None:
            return None
        return bool(colliding)


def _pose_msg_from_xyzw(pose_xyzw: Sequence[float]):
    from geometry_msgs.msg import Pose

    values = [float(v) for v in pose_xyzw]
    if len(values) != 7:
        raise ValueError(f"pose must contain 7 values [x,y,z,qx,qy,qz,qw], got {len(values)}")
    qx, qy, qz, qw = _normalize_quat_xyzw(values[3:7])
    pose = Pose()
    pose.position.x = values[0]
    pose.position.y = values[1]
    pose.position.z = values[2]
    pose.orientation.x = qx
    pose.orientation.y = qy
    pose.orientation.z = qz
    pose.orientation.w = qw
    return pose


def _normalize_quat_xyzw(raw: Sequence[float]) -> tuple[float, float, float, float]:
    x, y, z, w = [float(v) for v in raw]
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n <= 1e-12 or not math.isfinite(n):
        return (0.0, 0.0, 0.0, 1.0)
    return (x / n, y / n, z / n, w / n)


def _within_bounds(q: Sequence[float], lower: Sequence[float], upper: Sequence[float]) -> bool:
    q_arr = np.asarray(q, dtype=float)
    lo = np.asarray(lower, dtype=float)
    hi = np.asarray(upper, dtype=float)
    eps = 1e-9
    return bool(np.all(q_arr >= lo - eps) and np.all(q_arr <= hi + eps))


def _call_set_from_ik(state: Any, group: str, pose_msg: Any, tip_link: str, timeout_s: float) -> bool:
    for method_name in ("set_from_ik", "setFromIK"):
        fn = getattr(state, method_name, None)
        if fn is None:
            continue
        candidates = [
            ((group, pose_msg, tip_link, timeout_s), {}),
            ((group, pose_msg, tip_link), {"timeout": timeout_s}),
            ((group, pose_msg), {"tip_link": tip_link, "timeout": timeout_s}),
        ]
        for args, kwargs in candidates:
            try:
                return bool(fn(*args, **kwargs))
            except TypeError:
                continue
    raise RuntimeError("RobotState does not expose set_from_ik/setFromIK")
