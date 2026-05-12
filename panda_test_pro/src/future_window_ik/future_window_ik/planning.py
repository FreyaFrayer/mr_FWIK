from __future__ import annotations

import math
from dataclasses import dataclass
from time import perf_counter
from typing import Any, Sequence

import numpy as np

from .robot_context import RobotContext, clamp_joint_positions, make_robot_state


@dataclass(frozen=True)
class JointPlanResult:
    status: str
    trajectory_time_s: float
    planning_elapsed_s: float
    final_joint_positions: Sequence[float]
    note: str = ""
    trajectory_msg: Any | None = None


@dataclass(frozen=True)
class PlanSelfCollisionReport:
    has_self_collision: bool
    checked_states: int
    collision_states: int
    note: str = ""


class JointTargetPlanner:
    """MoveItPy joint-to-joint planner wrapper used to measure execution time."""

    def __init__(self, ctx: RobotContext, *, goal_tolerance: float = 1e-9) -> None:
        self.ctx = ctx
        self.goal_tolerance = float(goal_tolerance)
        try:
            self._planning_component = ctx.moveit_py.get_planning_component(str(ctx.group))
        except Exception as exc:
            raise RuntimeError(
                f"cannot create planning component for group={ctx.group!r}: {exc}"
            ) from exc

    def plan(self, start_q: Sequence[float], goal_q: Sequence[float]) -> JointPlanResult:
        start_arr = np.asarray(start_q, dtype=float)
        goal_arr = np.asarray(goal_q, dtype=float)
        if start_arr.shape != goal_arr.shape:
            raise ValueError(f"start_q shape {start_arr.shape} != goal_q shape {goal_arr.shape}")
        if start_arr.shape[0] != int(self.ctx.dof):
            raise ValueError(f"joint vector length {start_arr.shape[0]} != dof {int(self.ctx.dof)}")

        start_arr = clamp_joint_positions(self.ctx, start_arr)
        goal_arr = clamp_joint_positions(self.ctx, goal_arr)

        if np.allclose(start_arr, goal_arr, atol=self.goal_tolerance, rtol=0.0):
            return JointPlanResult(
                status="ok",
                trajectory_time_s=0.0,
                planning_elapsed_s=0.0,
                final_joint_positions=goal_arr.tolist(),
                note="start and goal are equal",
            )

        start_state = make_robot_state(self.ctx, start_arr)
        goal_state = make_robot_state(self.ctx, goal_arr)

        t0 = perf_counter()
        try:
            _set_start_state(self._planning_component, start_state)
            _set_goal_state_from_robot_state(self._planning_component, goal_state)
            plan_result = self._planning_component.plan()
        except Exception as exc:
            return JointPlanResult(
                status="failed",
                trajectory_time_s=math.nan,
                planning_elapsed_s=float(perf_counter() - t0),
                final_joint_positions=start_arr.tolist(),
                note=f"planning call failed: {exc}",
            )

        planning_elapsed_s = float(perf_counter() - t0)
        trajectory = _extract_trajectory(plan_result)
        if trajectory is None:
            detail = _extract_plan_error_detail(plan_result)
            return JointPlanResult(
                status="failed",
                trajectory_time_s=math.nan,
                planning_elapsed_s=planning_elapsed_s,
                final_joint_positions=start_arr.tolist(),
                note=(
                    "plan result has no trajectory "
                    f"({_describe_plan_result(plan_result)}"
                    f"{', ' + detail if detail else ''})"
                ),
            )

        try:
            trajectory_time_s = float(_extract_trajectory_duration_s(trajectory))
        except Exception as exc:
            return JointPlanResult(
                status="failed",
                trajectory_time_s=math.nan,
                planning_elapsed_s=planning_elapsed_s,
                final_joint_positions=start_arr.tolist(),
                note=f"cannot read trajectory duration: {exc}",
            )

        trajectory_msg = _extract_trajectory_msg(trajectory)
        q_next = _extract_last_joint_positions(trajectory, self.ctx.joint_names)
        if q_next is None:
            q_next = goal_arr.tolist()
        q_next = clamp_joint_positions(self.ctx, q_next)

        return JointPlanResult(
            status="ok",
            trajectory_time_s=float(trajectory_time_s),
            planning_elapsed_s=planning_elapsed_s,
            final_joint_positions=[float(v) for v in q_next],
            trajectory_msg=trajectory_msg,
        )


def inspect_plan_self_collision(
    ctx: RobotContext,
    plan: JointPlanResult,
    start_q: Sequence[float],
    goal_q: Sequence[float],
    *,
    interpolation_steps: int = 3,
) -> PlanSelfCollisionReport:
    """Return whether a planned joint-space segment enters self-collision.

    The result is observational only: callers should log/count it without
    changing whether the planned segment is used.
    """

    if ctx.collision_checker is None:
        return PlanSelfCollisionReport(
            has_self_collision=False,
            checked_states=0,
            collision_states=0,
            note="collision checker unavailable",
        )

    try:
        waypoints = _extract_plan_joint_waypoints(
            plan=plan,
            ordered_joint_names=ctx.joint_names,
            start_q=start_q,
            goal_q=goal_q,
        )
    except Exception as exc:
        return PlanSelfCollisionReport(
            has_self_collision=False,
            checked_states=0,
            collision_states=0,
            note=f"cannot extract trajectory waypoints: {exc}",
        )

    checked_states = 0
    collision_states = 0
    for q in _iter_waypoints_with_interpolation(
        waypoints,
        interpolation_steps=max(0, int(interpolation_steps)),
    ):
        try:
            state = make_robot_state(ctx, q)
            colliding = ctx.collision_checker(state)
        except Exception as exc:
            return PlanSelfCollisionReport(
                has_self_collision=False,
                checked_states=int(checked_states),
                collision_states=int(collision_states),
                note=f"collision query failed: {exc}",
            )

        checked_states += 1
        if colliding is None:
            return PlanSelfCollisionReport(
                has_self_collision=False,
                checked_states=int(checked_states),
                collision_states=int(collision_states),
                note="collision checker returned None",
            )
        if bool(colliding):
            collision_states += 1
            return PlanSelfCollisionReport(
                has_self_collision=True,
                checked_states=int(checked_states),
                collision_states=int(collision_states),
            )

    return PlanSelfCollisionReport(
        has_self_collision=False,
        checked_states=int(checked_states),
        collision_states=int(collision_states),
    )


def _set_start_state(planning_component: Any, start_state: Any) -> None:
    fn = getattr(planning_component, "set_start_state", None)
    if fn is None:
        raise RuntimeError("PlanningComponent.set_start_state is not available")

    for kwargs in (
        {"robot_state": start_state},
        {"start_state": start_state},
        {},
    ):
        try:
            out = fn(start_state) if not kwargs else fn(**kwargs)
            if out is False:
                raise RuntimeError("set_start_state returned False")
            return
        except TypeError:
            continue
        except Exception as exc:
            raise RuntimeError(f"set_start_state failed: {exc}") from exc

    raise RuntimeError("set_start_state signature is unsupported")


def _set_goal_state_from_robot_state(planning_component: Any, goal_state: Any) -> None:
    fn = getattr(planning_component, "set_goal_state", None)
    if fn is None:
        raise RuntimeError("PlanningComponent.set_goal_state is not available")

    for kwargs in (
        {"robot_state": goal_state},
        {"goal_state": goal_state},
        {},
    ):
        try:
            out = fn(goal_state) if not kwargs else fn(**kwargs)
            if out is False:
                raise RuntimeError("set_goal_state returned False")
            return
        except TypeError:
            continue
        except Exception as exc:
            raise RuntimeError(f"set_goal_state failed: {exc}") from exc

    raise RuntimeError("set_goal_state(robot_state) signature is unsupported")


def _extract_plan_joint_waypoints(
    *,
    plan: JointPlanResult,
    ordered_joint_names: Sequence[str],
    start_q: Sequence[float],
    goal_q: Sequence[float],
) -> list[np.ndarray]:
    start_arr = np.asarray(start_q, dtype=float).reshape(-1)
    goal_arr = np.asarray(goal_q, dtype=float).reshape(-1)
    if start_arr.shape != goal_arr.shape:
        raise ValueError(f"start_q shape {start_arr.shape} != goal_q shape {goal_arr.shape}")

    out: list[np.ndarray] = [start_arr]
    traj_msg = plan.trajectory_msg
    joint_trajectory = getattr(traj_msg, "joint_trajectory", None) if traj_msg is not None else None
    if joint_trajectory is not None:
        joint_names = [str(value) for value in list(getattr(joint_trajectory, "joint_names", []))]
        for raw_point in list(getattr(joint_trajectory, "points", [])):
            q = _ordered_positions_from_trajectory_point(
                raw_point=raw_point,
                trajectory_joint_names=joint_names,
                ordered_joint_names=ordered_joint_names,
            )
            if q is not None:
                out.append(q)

    if len(out) == 1 or not np.allclose(out[-1], goal_arr, atol=1e-8, rtol=0.0):
        out.append(goal_arr)
    return _dedupe_joint_waypoints(out)


def _ordered_positions_from_trajectory_point(
    *,
    raw_point: Any,
    trajectory_joint_names: Sequence[str],
    ordered_joint_names: Sequence[str],
) -> np.ndarray | None:
    try:
        positions = [float(value) for value in list(getattr(raw_point, "positions", []))]
    except Exception:
        return None
    if not positions:
        return None

    if trajectory_joint_names and len(trajectory_joint_names) == len(positions):
        by_name = {str(name): float(value) for name, value in zip(trajectory_joint_names, positions)}
        if all(str(name) in by_name for name in ordered_joint_names):
            return np.asarray([by_name[str(name)] for name in ordered_joint_names], dtype=float)

    if len(positions) == len(ordered_joint_names):
        return np.asarray(positions, dtype=float)
    return None


def _dedupe_joint_waypoints(waypoints: Sequence[np.ndarray]) -> list[np.ndarray]:
    out: list[np.ndarray] = []
    for waypoint in waypoints:
        q = np.asarray(waypoint, dtype=float)
        if out and np.allclose(out[-1], q, atol=1e-12, rtol=0.0):
            continue
        out.append(q)
    return out


def _iter_waypoints_with_interpolation(
    waypoints: Sequence[np.ndarray],
    *,
    interpolation_steps: int,
):
    if not waypoints:
        return

    yield np.asarray(waypoints[0], dtype=float)
    for q_from, q_to in zip(waypoints[:-1], waypoints[1:]):
        q_from_arr = np.asarray(q_from, dtype=float)
        q_to_arr = np.asarray(q_to, dtype=float)
        for alpha in np.linspace(0.0, 1.0, int(interpolation_steps) + 2)[1:]:
            yield (1.0 - float(alpha)) * q_from_arr + float(alpha) * q_to_arr


def _extract_trajectory(plan_result: Any) -> Any | None:
    return _extract_trajectory_from_any(plan_result, visited=set())


def _extract_trajectory_from_any(value: Any, visited: set[int]) -> Any | None:
    if value is None:
        return None

    value_id = id(value)
    if value_id in visited:
        return None
    visited.add(value_id)

    if _is_robot_trajectory_or_msg(value):
        return value

    if isinstance(value, dict):
        for key in (
            "trajectory",
            "planned_trajectory",
            "robot_trajectory",
            "traj",
            "result",
            "plan_result",
            "motion_plan_response",
        ):
            if key in value:
                out = _extract_trajectory_from_any(value.get(key), visited)
                if out is not None:
                    return out
        for item in value.values():
            out = _extract_trajectory_from_any(item, visited)
            if out is not None:
                return out
        return None

    if isinstance(value, (list, tuple)):
        for item in value:
            out = _extract_trajectory_from_any(item, visited)
            if out is not None:
                return out
        return None

    for attr in (
        "trajectory",
        "planned_trajectory",
        "robot_trajectory",
        "traj",
        "result",
        "plan_result",
        "motion_plan_response",
    ):
        try:
            nested = getattr(value, attr)
        except Exception:
            continue
        if callable(nested):
            try:
                nested = nested()
            except TypeError:
                continue
            except Exception:
                continue
        out = _extract_trajectory_from_any(nested, visited)
        if out is not None:
            return out

    return None


def _is_robot_trajectory_or_msg(value: Any) -> bool:
    if value is None:
        return False
    try:
        if getattr(value, "joint_trajectory", None) is not None:
            return True
    except Exception:
        pass
    for method in ("get_robot_trajectory_msg", "getRobotTrajectoryMsg"):
        try:
            if callable(getattr(value, method, None)):
                return True
        except Exception:
            continue
    for attr in ("duration", "get_duration"):
        try:
            if getattr(value, attr, None) is not None:
                return True
        except Exception:
            continue
    return False


def _extract_trajectory_duration_s(robot_trajectory: Any) -> float:
    out_from_msg = _duration_from_msg_s(robot_trajectory)
    if out_from_msg is not None:
        return float(out_from_msg)

    for attr in ("duration", "get_duration"):
        try:
            value = getattr(robot_trajectory, attr)
            out = float(value() if callable(value) else value)
            if math.isfinite(out) and out >= 0.0:
                return float(out)
        except Exception:
            continue

    traj_msg = _extract_trajectory_msg(robot_trajectory)
    if traj_msg is None:
        raise RuntimeError("cannot access RobotTrajectory message to read duration")

    out_from_msg = _duration_from_msg_s(traj_msg)
    if out_from_msg is None:
        raise RuntimeError("trajectory message has no valid time_from_start")
    return float(out_from_msg)


def _extract_trajectory_msg(robot_trajectory: Any) -> Any | None:
    try:
        if getattr(robot_trajectory, "joint_trajectory", None) is not None:
            return robot_trajectory
    except Exception:
        pass

    for attr in ("robot_trajectory_msg", "trajectory_msg", "msg"):
        try:
            maybe_msg = getattr(robot_trajectory, attr)
            if maybe_msg is not None and getattr(maybe_msg, "joint_trajectory", None) is not None:
                return maybe_msg
        except Exception:
            continue

    for method in ("get_robot_trajectory_msg", "getRobotTrajectoryMsg"):
        fn = getattr(robot_trajectory, method, None)
        if fn is None:
            continue
        try:
            msg = fn()
            if msg is not None:
                return msg
        except Exception:
            continue
    return None


def _duration_from_msg_s(traj_msg: Any) -> float | None:
    try:
        joint_trajectory = getattr(traj_msg, "joint_trajectory")
        points = list(getattr(joint_trajectory, "points", []))
        if not points:
            return None
        time_from_start = getattr(points[-1], "time_from_start", None)
        if time_from_start is None:
            return None
        sec = float(getattr(time_from_start, "sec", 0.0))
        nanosec = float(getattr(time_from_start, "nanosec", 0.0))
        out = sec + nanosec * 1e-9
        if math.isfinite(out) and out >= 0.0:
            return float(out)
    except Exception:
        return None
    return None


def _extract_last_joint_positions(
    robot_trajectory: Any,
    ordered_joint_names: Sequence[str],
) -> list[float] | None:
    traj_msg = _extract_trajectory_msg(robot_trajectory)
    if traj_msg is None:
        return None

    try:
        joint_trajectory = getattr(traj_msg, "joint_trajectory")
        joint_names = [str(v) for v in list(getattr(joint_trajectory, "joint_names", []))]
        points = list(getattr(joint_trajectory, "points", []))
        if not points:
            return None

        positions = [float(v) for v in list(getattr(points[-1], "positions", []))]
        if not positions:
            return None

        if len(joint_names) == len(positions) and joint_names:
            by_name = {name: float(pos) for name, pos in zip(joint_names, positions)}
            if all(name in by_name for name in ordered_joint_names):
                return [float(by_name[name]) for name in ordered_joint_names]

        if len(positions) == len(ordered_joint_names):
            return [float(v) for v in positions]
    except Exception:
        return None
    return None


def _describe_plan_result(plan_result: Any) -> str:
    if plan_result is None:
        return "type=None"
    type_name = type(plan_result).__name__
    if isinstance(plan_result, (list, tuple)):
        elem_types = [type(v).__name__ for v in list(plan_result)[:4]]
        return f"type={type_name}, len={len(plan_result)}, elem_types={elem_types}"
    if isinstance(plan_result, dict):
        keys = [str(k) for k in list(plan_result.keys())[:8]]
        return f"type={type_name}, keys={keys}"

    known_attrs = []
    for name in (
        "trajectory",
        "planned_trajectory",
        "robot_trajectory",
        "traj",
        "result",
        "plan_result",
        "error_code",
        "planning_time",
    ):
        try:
            getattr(plan_result, name)
            known_attrs.append(name)
        except Exception:
            continue
    if known_attrs:
        return f"type={type_name}, attrs={known_attrs}"
    return f"type={type_name}"


def _extract_plan_error_detail(plan_result: Any) -> str:
    if plan_result is None:
        return ""

    try:
        if isinstance(plan_result, dict):
            err = plan_result.get("error_code", None)
            planning_time = plan_result.get("planning_time", None)
        else:
            err = getattr(plan_result, "error_code", None)
            planning_time = getattr(plan_result, "planning_time", None)
    except Exception:
        return ""

    parts: list[str] = []
    if err is not None:
        try:
            value = getattr(err, "val", None)
            if value is None:
                value = int(err)
            parts.append(f"error_code={int(value)}")
        except Exception:
            parts.append(f"error_code={type(err).__name__}")

    if planning_time is not None:
        try:
            parts.append(f"planning_time={float(planning_time):.6f}s")
        except Exception:
            pass
    return ", ".join(parts)
