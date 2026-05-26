from __future__ import annotations

import math
from dataclasses import dataclass
from time import perf_counter
from typing import Any, Sequence

import numpy as np

from .robot_context import RobotContext, make_robot_state


@dataclass(frozen=True)
class JointPlanResult:
    status: str
    trajectory_time_s: float
    planning_elapsed_s: float
    final_joint_positions: Sequence[float]
    note: str = ""
    trajectory_msg: Any | None = None
    trajectory: Any | None = None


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

        return JointPlanResult(
            status="ok",
            trajectory_time_s=float(trajectory_time_s),
            planning_elapsed_s=planning_elapsed_s,
            final_joint_positions=[float(v) for v in q_next],
            trajectory_msg=trajectory_msg,
            trajectory=trajectory,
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
