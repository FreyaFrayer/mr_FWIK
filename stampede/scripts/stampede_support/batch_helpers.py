from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from .dataset import TaskPointDataset
from .planning import JointPlanResult
from .robot_context import RobotContext, make_robot_state
from .types import TaskPoint


def validate_run_counts(
    *,
    dataset: TaskPointDataset,
    sample_start_index: int,
    num_sample: int,
    num_points: int,
) -> None:
    if int(sample_start_index) < 0 or int(sample_start_index) >= dataset.sample_count:
        raise ValueError(
            f"sample_start_index={sample_start_index} outside [0, {dataset.sample_count})"
        )
    if int(num_sample) <= 0:
        raise ValueError(f"num_sample must be positive, got {num_sample}")
    if int(sample_start_index) + int(num_sample) > dataset.sample_count:
        raise ValueError(
            f"sample range [{sample_start_index}, {sample_start_index + num_sample}) "
            f"exceeds dataset sample_count={dataset.sample_count}"
        )
    if int(num_points) <= 0 or int(num_points) > int(dataset.points_per_sample):
        raise ValueError(
            f"num_points must be in [1, {dataset.points_per_sample}], got {num_points}"
        )
    if not dataset.has_initial_joint_positions:
        raise RuntimeError("dataset must provide initial_joint_positions or samples[:,0,:]")


def sample_points(dataset: TaskPointDataset, sample_index: int, num_points: int) -> list[TaskPoint]:
    poses = dataset.poses(sample_index)[: int(num_points), :]
    names = dataset.names(sample_index)
    stride = max(int(dataset.points_per_sample), int(num_points), 50)
    point_id_base = int(sample_index) * stride
    out: list[TaskPoint] = []
    for local_idx, pose in enumerate(poses):
        name = names[local_idx] if local_idx < len(names) else f"p{local_idx + 1:02d}"
        out.append(
            TaskPoint(
                point_id=point_id_base + int(local_idx),
                pose_xyzw=np.asarray(pose, dtype=float).tolist(),
                name=f"s{sample_index + 1:03d}_{name}",
            )
        )
    return out


def validate_start_q(ctx: RobotContext, start_q: Sequence[float]) -> np.ndarray:
    q = np.asarray(start_q, dtype=float).reshape(-1)
    if q.shape != (ctx.dof,):
        raise ValueError(f"start joint vector shape {q.shape} does not match robot dof {ctx.dof}")
    if not np.all(np.isfinite(q)):
        raise ValueError("start joint vector contains non-finite values")
    tolerance = 1e-9
    if not np.all(q >= ctx.lower_bounds - tolerance) or not np.all(q <= ctx.upper_bounds + tolerance):
        raise ValueError("start joint vector is outside robot joint limits")
    return q


def state_self_colliding(ctx: RobotContext, q: Sequence[float]) -> bool | None:
    if ctx.collision_checker is None:
        return None
    try:
        value = ctx.collision_checker(make_robot_state(ctx, q))
    except Exception:
        return None
    if value is None:
        return None
    return bool(value)


def path_has_self_collision(
    *,
    ctx: RobotContext,
    plan: JointPlanResult,
    start_q: Sequence[float],
    goal_q: Sequence[float],
    interpolation_steps: int,
) -> bool:
    planning_scene_valid = _path_is_valid_with_planning_scene(ctx, plan)
    if planning_scene_valid is not None:
        return not bool(planning_scene_valid)
    return _sampled_path_has_self_collision(
        ctx=ctx,
        plan=plan,
        start_q=start_q,
        goal_q=goal_q,
        interpolation_steps=interpolation_steps,
    )


def _path_is_valid_with_planning_scene(
    ctx: RobotContext,
    plan: JointPlanResult,
) -> bool | None:
    checker = getattr(ctx, "path_validity_checker", None)
    if checker is None:
        return None
    trajectory = getattr(plan, "trajectory", None)
    if trajectory is None:
        return None
    try:
        value = checker(trajectory, str(ctx.group))
    except Exception:
        return None
    if value is None:
        return None
    return bool(value)


def _sampled_path_has_self_collision(
    *,
    ctx: RobotContext,
    plan: JointPlanResult,
    start_q: Sequence[float],
    goal_q: Sequence[float],
    interpolation_steps: int,
) -> bool:
    waypoints = _extract_trajectory_waypoints(
        plan=plan,
        ordered_joint_names=ctx.joint_names,
        start_q=start_q,
        goal_q=goal_q,
    )
    steps = max(2, int(interpolation_steps))
    for q_from, q_to in zip(waypoints[:-1], waypoints[1:]):
        for alpha in np.linspace(0.0, 1.0, steps + 2)[1:-1]:
            q = (1.0 - float(alpha)) * q_from + float(alpha) * q_to
            if state_self_colliding(ctx, q) is True:
                return True
    return False


def _extract_trajectory_waypoints(
    *,
    plan: JointPlanResult,
    ordered_joint_names: Sequence[str],
    start_q: Sequence[float],
    goal_q: Sequence[float],
) -> list[np.ndarray]:
    start_arr = np.asarray(start_q, dtype=float)
    goal_arr = np.asarray(goal_q, dtype=float)
    out: list[np.ndarray] = [start_arr]

    msg = plan.trajectory_msg
    joint_trajectory = getattr(msg, "joint_trajectory", None) if msg is not None else None
    raw_points = list(getattr(joint_trajectory, "points", [])) if joint_trajectory is not None else []
    joint_names = (
        [str(value) for value in list(getattr(joint_trajectory, "joint_names", []))]
        if joint_trajectory is not None
        else []
    )

    for raw_point in raw_points:
        q = _positions_for_ordered_joints(
            raw_point=raw_point,
            trajectory_joint_names=joint_names,
            ordered_joint_names=ordered_joint_names,
        )
        if q is not None:
            out.append(q)

    if not out or not np.allclose(out[0], start_arr, atol=1e-8, rtol=0.0):
        out.insert(0, start_arr)
    if not np.allclose(out[-1], goal_arr, atol=1e-8, rtol=0.0):
        out.append(goal_arr)
    return _dedupe_waypoints(out)


def _positions_for_ordered_joints(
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


def _dedupe_waypoints(waypoints: Sequence[np.ndarray]) -> list[np.ndarray]:
    out: list[np.ndarray] = []
    for waypoint in waypoints:
        q = np.asarray(waypoint, dtype=float)
        if out and np.allclose(out[-1], q, atol=1e-10, rtol=0.0):
            continue
        out.append(q)
    return out
