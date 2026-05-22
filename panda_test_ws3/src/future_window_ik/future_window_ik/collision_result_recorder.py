from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .planning import JointPlanResult
from .robot_context import RobotContext, make_robot_state
from .types import TaskPoint


class ResultCollisionH5Recorder:
    """Write chosen IK id and execution self-collision flags to HDF5."""

    dataset_name = "result_and_collision"

    def __init__(
        self,
        path: str | Path,
        *,
        num_samples: int,
        num_task_points: int,
    ) -> None:
        try:
            import h5py  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "Result/collision recording requires h5py. Install python3-h5py or pip install h5py."
            ) from exc

        raw_path = Path(path).expanduser()
        self.path = raw_path if raw_path.is_absolute() else Path.cwd() / raw_path
        self.path.parent.mkdir(parents=True, exist_ok=True)

        self.num_samples = max(1, int(num_samples))
        self.num_task_points = max(1, int(num_task_points))
        self.shape = (self.num_samples, self.num_task_points, 1, 1, 1)
        self.dtype = np.dtype(
            [
                ("chosen_ik_id", np.int32),
                ("ik_col", np.uint8),
                ("path_col", np.uint8),
            ]
        )

        self._h5 = h5py.File(str(self.path), "a")
        self._dataset = self._open_or_create_dataset()

    def close(self) -> None:
        self._h5.close()

    def __enter__(self) -> "ResultCollisionH5Recorder":
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    def record(
        self,
        point: TaskPoint,
        *,
        chosen_ik_id: int,
        ik_col: int,
        path_col: int,
    ) -> None:
        if point.sample_index is None or point.task_point_index is None:
            raise RuntimeError(
                "result/collision recording requires TaskPoint.sample_index and task_point_index"
            )

        sample_index = int(point.sample_index)
        task_point_index = int(point.task_point_index)
        if sample_index < 0 or sample_index >= self.num_samples:
            raise IndexError(
                f"sample_index={sample_index} outside [0, {self.num_samples})"
            )
        if task_point_index < 0 or task_point_index >= self.num_task_points:
            raise IndexError(
                f"task_point_index={task_point_index} outside [0, {self.num_task_points})"
            )

        value = np.zeros((), dtype=self.dtype)
        value["chosen_ik_id"] = int(chosen_ik_id)
        value["ik_col"] = np.uint8(1 if bool(ik_col) else 0)
        value["path_col"] = np.uint8(1 if bool(path_col) else 0)
        self._dataset[sample_index, task_point_index, 0, 0, 0] = value
        self._h5.flush()

    def _open_or_create_dataset(self):
        if self.dataset_name in self._h5:
            dataset = self._h5[self.dataset_name]
            if (
                tuple(int(v) for v in dataset.shape) == self.shape
                and np.dtype(dataset.dtype) == self.dtype
            ):
                self._write_attrs(dataset)
                return dataset
            del self._h5[self.dataset_name]

        dataset = self._h5.create_dataset(
            self.dataset_name,
            shape=self.shape,
            dtype=self.dtype,
        )
        dataset[...] = np.zeros((), dtype=self.dtype)
        self._write_attrs(dataset)
        return dataset

    def _write_attrs(self, dataset) -> None:
        dataset.attrs["axis_0"] = "sample_index"
        dataset.attrs["axis_1"] = "task_point_index"
        dataset.attrs["axis_2"] = "singleton"
        dataset.attrs["axis_3"] = "singleton"
        dataset.attrs["axis_4"] = "singleton"
        dataset.attrs["fields"] = "chosen_ik_id,ik_col,path_col"
        dataset.attrs["index_base"] = 0


def evaluate_execution_self_collision(
    *,
    ctx: RobotContext,
    start_q: Sequence[float],
    goal_q: Sequence[float],
    plan: JointPlanResult,
    interpolation_steps: int,
) -> tuple[int, int]:
    start_col = _state_self_colliding(ctx, start_q)
    goal_col = _state_self_colliding(ctx, goal_q)
    ik_col = 1 if goal_col is True else 0
    path_col = 0

    if start_col is False and goal_col is False and plan.status == "ok":
        path_col = 1 if _path_has_self_collision(
            ctx=ctx,
            plan=plan,
            start_q=start_q,
            goal_q=goal_q,
            interpolation_steps=interpolation_steps,
        ) else 0
    return ik_col, path_col


def _state_self_colliding(ctx: RobotContext, q: Sequence[float]) -> bool | None:
    if ctx.collision_checker is None:
        return None
    try:
        return _normalize_optional_bool(ctx.collision_checker(make_robot_state(ctx, q)))
    except Exception:
        return None


def _path_has_self_collision(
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
            if _state_self_colliding(ctx, q) is True:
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
    joint_names = [
        str(value) for value in list(getattr(joint_trajectory, "joint_names", []))
    ] if joint_trajectory is not None else []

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


def _normalize_optional_bool(value: object) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return bool(int(value))
    return bool(value)
