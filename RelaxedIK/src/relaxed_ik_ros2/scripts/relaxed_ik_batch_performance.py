#!/usr/bin/env python3

from __future__ import annotations

import csv
import importlib
import json
import math
import os
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Any, Callable, Optional, Sequence, Tuple

import numpy as np
import yaml
from ament_index_python.packages import get_package_share_directory


PACKAGE_SHARE = get_package_share_directory("relaxed_ik_ros2")
CORE_PATH = os.path.join(PACKAGE_SHARE, "relaxed_ik_core")
sys.path.insert(0, os.path.join(CORE_PATH, "wrappers"))
from python_wrapper import RelaxedIKRust  # noqa: E402


_PANDA_DESCRIPTION_PACKAGE = "moveit_resources_panda_description"
_PANDA_URDF_RELATIVE_PATH = Path("urdf") / "panda.urdf"
_PANDA_DYNAMICS = {
    "panda_joint1": (2.1750, 3.75),
    "panda_joint2": (2.1750, 1.875),
    "panda_joint3": (2.1750, 2.5),
    "panda_joint4": (2.1750, 3.125),
    "panda_joint5": (2.6100, 3.75),
    "panda_joint6": (2.6100, 5.0),
    "panda_joint7": (2.6100, 5.0),
}


SUMMARY_COLUMNS = [
    "sample_id",
    "sample_index",
    "num_points",
    "avg_ik_time_s",
    "ik_time_sum_s",
    "avg_calculation_time_s",
    "calculation_time_sum_s",
    "planning_elapsed_sum_s",
    "total_execution_time_s",
    "sample_wall_time_s",
    "total_collision_count",
    "ik_failure_count",
    "planning_failure_count",
    "failed_segment_count",
    "successful_segment_count",
]


DETAIL_COLUMNS = [
    "sample_id",
    "sample_index",
    "task_point_index",
    "ik_status",
    "ik_time_s",
    "calculation_time_s",
    "execution_status",
    "execution_time_s",
    "planning_elapsed_s",
    "start_col",
    "goal_col",
    "path_col",
    "segment_collision",
    "note",
]


@dataclass(frozen=True)
class TaskPoint:
    point_id: int
    pose_xyzw: Sequence[float]
    name: str = ""


@dataclass(frozen=True)
class JointLimit:
    min_position: float
    max_position: float
    max_velocity: float
    max_acceleration: float


@dataclass(frozen=True)
class RobotContext:
    moveit_py: Any
    robot_model: Any
    group: str
    tip_link: str
    joint_names: Sequence[str]
    joint_limits: Sequence[JointLimit]
    collision_checker: Optional[Callable[[Any], Optional[bool]]] = None
    path_validity_checker: Optional[Callable[[Any, str], Optional[bool]]] = None
    collision_checker_reason: str = ""
    path_validity_checker_reason: str = ""

    @property
    def dof(self) -> int:
        return int(len(self.joint_names))

    @property
    def lower_bounds(self) -> np.ndarray:
        return np.asarray([limit.min_position for limit in self.joint_limits], dtype=float)

    @property
    def upper_bounds(self) -> np.ndarray:
        return np.asarray([limit.max_position for limit in self.joint_limits], dtype=float)


@dataclass(frozen=True)
class RelaxedIKResult:
    status: str
    joint_positions: Sequence[float] | None
    calculation_time_s: float
    note: str = ""


@dataclass(frozen=True)
class JointPlanResult:
    status: str
    trajectory_time_s: float
    planning_elapsed_s: float
    final_joint_positions: Sequence[float]
    note: str = ""
    trajectory_msg: Any | None = None
    trajectory: Any | None = None


@dataclass(frozen=True)
class CollisionResult:
    start_col: bool | None
    goal_col: bool | None
    path_col: bool | None

    @property
    def segment_collision(self) -> bool:
        return self.start_col is True or self.goal_col is True or self.path_col is True


@dataclass(frozen=True)
class SegmentRow:
    sample_id: int
    sample_index: int
    task_point_index: int
    ik_status: str
    ik_time_s: float
    calculation_time_s: float
    execution_status: str
    execution_time_s: float
    planning_elapsed_s: float
    start_col: bool | None
    goal_col: bool | None
    path_col: bool | None
    segment_collision: int
    note: str = ""


@dataclass(frozen=True)
class SampleSummaryRow:
    sample_id: int
    sample_index: int
    num_points: int
    avg_ik_time_s: float
    ik_time_sum_s: float
    avg_calculation_time_s: float
    calculation_time_sum_s: float
    planning_elapsed_sum_s: float
    total_execution_time_s: float
    sample_wall_time_s: float
    total_collision_count: int
    ik_failure_count: int
    planning_failure_count: int
    failed_segment_count: int
    successful_segment_count: int


class TaskPointDataset:
    _INITIAL_JOINT_DATASETS = (
        "initial_joint_positions",
        "initial_q",
        "initial_configuration",
        "start_joint_positions",
        "start_q",
        "q0",
    )

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).expanduser().resolve()
        if not self.path.exists():
            raise FileNotFoundError(str(self.path))
        try:
            import h5py  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "TaskPointDataset requires h5py. Install python3-h5py or pip install h5py."
            ) from exc

        self._h5 = h5py.File(str(self.path), "r")
        self._pose_dataset_name, self._poses_are_embedded_in_samples = self._select_pose_dataset()
        self._initial_dataset_name, self._initial_embedded_in_samples = self._select_initial_dataset()
        self._validate_pose_dataset()
        self._validate_initial_dataset()

    def _select_pose_dataset(self) -> tuple[str, bool]:
        for name in ("task_poses", "poses"):
            if name in self._h5:
                return name, False
        if "samples" in self._h5:
            return "samples", True
        raise KeyError(
            f"missing task pose dataset in {self.path}; expected one of "
            "'task_poses', 'poses', or 'samples'"
        )

    def _select_initial_dataset(self) -> tuple[str | None, bool]:
        for name in self._INITIAL_JOINT_DATASETS:
            if name in self._h5:
                return name, False
        if "samples" in self._h5:
            return "samples", True
        return None, False

    def _validate_pose_dataset(self) -> None:
        shape = self._shape(self._pose_dataset_name)
        if len(shape) not in (2, 3):
            raise ValueError(f"'{self._pose_dataset_name}' must be 2D or 3D, got shape={shape}")
        if shape[-1] != 7:
            raise ValueError(
                f"'{self._pose_dataset_name}' last dimension must be 7 "
                f"[x,y,z,qx,qy,qz,qw], got {shape}"
            )
        if self._poses_are_embedded_in_samples:
            point_axis = 0 if len(shape) == 2 else 1
            if shape[point_axis] < 2:
                raise ValueError(
                    "'samples' must contain one initial q plus at least one task pose, "
                    f"got shape={shape}"
                )

    def _validate_initial_dataset(self) -> None:
        if self._initial_dataset_name is None:
            return
        shape = self._shape(self._initial_dataset_name)
        if self._initial_embedded_in_samples:
            if len(shape) not in (2, 3) or shape[-1] != 7:
                raise ValueError(
                    "'samples' initial configuration source must be 2D or 3D with "
                    f"last dimension 7, got shape={shape}"
                )
            return
        if len(shape) == 1 and shape[0] == 7:
            return
        if len(shape) == 2 and shape[-1] == 7 and shape[0] == self.sample_count:
            return
        raise ValueError(
            f"'{self._initial_dataset_name}' must have shape (7,) or (sample_count, 7), "
            f"got shape={shape}"
        )

    def close(self) -> None:
        self._h5.close()

    def __enter__(self) -> "TaskPointDataset":
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    @property
    def sample_count(self) -> int:
        poses = self._h5[self._pose_dataset_name]
        if len(poses.shape) == 2:
            return 1
        return int(poses.shape[0])

    @property
    def points_per_sample(self) -> int:
        poses = self._h5[self._pose_dataset_name]
        point_axis = 0 if len(poses.shape) == 2 else 1
        count = int(poses.shape[point_axis])
        return count - 1 if self._poses_are_embedded_in_samples else count

    @property
    def has_initial_joint_positions(self) -> bool:
        return self._initial_dataset_name is not None

    def poses(self, sample_index: int) -> np.ndarray:
        self._check_sample_index(sample_index)
        poses = self._h5[self._pose_dataset_name]
        if len(poses.shape) == 2:
            data = poses[1:, :] if self._poses_are_embedded_in_samples else poses[:, :]
            return np.asarray(data, dtype=np.float64)
        data = (
            poses[int(sample_index), 1:, :]
            if self._poses_are_embedded_in_samples
            else poses[int(sample_index), :, :]
        )
        return np.asarray(data, dtype=np.float64)

    def initial_joint_positions(self, sample_index: int) -> np.ndarray:
        if self._initial_dataset_name is None:
            raise KeyError(
                f"{self.path} has no initial joint configuration. Expected one of "
                f"{', '.join(self._INITIAL_JOINT_DATASETS)} or samples[:,0,:]."
            )
        self._check_sample_index(sample_index)
        dataset = self._h5[self._initial_dataset_name]
        if self._initial_embedded_in_samples:
            if len(dataset.shape) == 2:
                return np.asarray(dataset[0, :], dtype=np.float64)
            return np.asarray(dataset[int(sample_index), 0, :], dtype=np.float64)
        if len(dataset.shape) == 1:
            return np.asarray(dataset[:], dtype=np.float64)
        return np.asarray(dataset[int(sample_index), :], dtype=np.float64)

    def names(self, sample_index: int) -> list[str]:
        self._check_sample_index(sample_index)
        if "names" not in self._h5:
            return [f"p{i + 1:02d}" for i in range(self.points_per_sample)]
        names_ds = self._h5["names"]
        raw = names_ds[:] if len(names_ds.shape) == 1 else names_ds[int(sample_index), :]
        names: list[str] = []
        for item in raw:
            names.append(item.decode("utf-8") if isinstance(item, bytes) else str(item))
        if len(names) == self.points_per_sample + 1 and self.has_initial_joint_positions:
            names = names[1:]
        return names

    @property
    def joint_names(self) -> list[str]:
        raw = self._read_attr("joint_names_json", "[]")
        try:
            return [str(v) for v in json.loads(str(raw))]
        except Exception:
            return []

    def _check_sample_index(self, sample_index: int) -> None:
        if int(sample_index) < 0 or int(sample_index) >= self.sample_count:
            raise IndexError(f"sample_index {sample_index} outside [0, {self.sample_count})")

    def _shape(self, name: str) -> tuple[int, ...]:
        return tuple(int(v) for v in self._h5[name].shape)

    def _read_attr(self, name: str, default: Any) -> Any:
        value = self._h5.attrs.get(name, default)
        if isinstance(value, bytes):
            return value.decode("utf-8")
        return value


class JointTargetPlanner:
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

        q_next = _extract_last_joint_positions(trajectory, self.ctx.joint_names)
        if q_next is None:
            q_next = goal_arr.tolist()
        trajectory_msg = _extract_trajectory_msg(trajectory)

        return JointPlanResult(
            status="ok",
            trajectory_time_s=float(trajectory_time_s),
            planning_elapsed_s=planning_elapsed_s,
            final_joint_positions=[float(v) for v in q_next],
            trajectory_msg=trajectory_msg,
            trajectory=trajectory,
        )


def _resolve_setting_path(value: object) -> str:
    text = str(value or "").strip()
    if text:
        path = Path(os.path.expanduser(text))
        if path.is_absolute():
            return str(path)
        return str(Path(CORE_PATH) / "configs" / path)
    return str(Path(CORE_PATH) / "configs" / "settings.yaml")


def _load_settings(setting_file_path: str) -> dict[str, Any]:
    with open(setting_file_path, "r", encoding="utf-8") as setting_file:
        return dict(yaml.safe_load(setting_file) or {})


def _as_bool(value: object) -> bool:
    if isinstance(value, bool):
        return bool(value)
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def _format_default_output_name(
    *,
    num_sample: int,
    num_points: int,
    timestamp: str | None = None,
) -> str:
    stamp = timestamp or datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"RelaxedIK_pilz_summary_sample{int(num_sample):03d}_points{int(num_points):03d}_{stamp}.csv"


def _resolve_output_path(raw_path: str, *, default_name: str) -> Path:
    raw = str(raw_path or "").strip()
    path = Path(raw).expanduser() if raw else Path("csv_dir") / default_name
    if raw and (raw.endswith(("/", "\\")) or path.is_dir()):
        path = path / default_name
    return path if path.is_absolute() else Path.cwd() / path


def _resolve_input_path(raw_path: str) -> Path:
    path = Path(str(raw_path or "")).expanduser()
    return path if path.is_absolute() else Path.cwd() / path


def _resolve_detail_output_path(raw_path: str, *, summary_csv: Path) -> Path | None:
    raw = str(raw_path or "auto").strip()
    if raw.lower() in {"", "none", "false", "off", "0"}:
        return None
    default_name = f"{summary_csv.stem}_segments.csv"
    if raw.lower() == "auto":
        return summary_csv.with_name(default_name)
    path = Path(raw).expanduser()
    if raw.endswith(("/", "\\")) or path.is_dir():
        path = path / default_name
    return path if path.is_absolute() else Path.cwd() / path


def _validate_run_counts(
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
        raise ValueError(f"num_points must be in [1, {dataset.points_per_sample}], got {num_points}")
    if not dataset.has_initial_joint_positions:
        raise RuntimeError("dataset must provide initial_joint_positions or samples[:,0,:]")


def _sample_points(dataset: TaskPointDataset, sample_index: int, num_points: int) -> list[TaskPoint]:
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


def _validate_start_q(ctx: RobotContext, start_q: Sequence[float]) -> np.ndarray:
    q = np.asarray(start_q, dtype=float).reshape(-1)
    if q.shape != (ctx.dof,):
        raise ValueError(f"start joint vector shape {q.shape} does not match robot dof {ctx.dof}")
    if not np.all(np.isfinite(q)):
        raise ValueError("start joint vector contains non-finite values")
    tolerance = 1e-9
    if not np.all(q >= ctx.lower_bounds - tolerance) or not np.all(q <= ctx.upper_bounds + tolerance):
        raise ValueError("start joint vector is outside robot joint limits")
    return q


def _solve_relaxed_ik(
    *,
    solver: RelaxedIKRust,
    ctx: RobotContext,
    point: TaskPoint,
) -> RelaxedIKResult:
    pose = np.asarray(point.pose_xyzw, dtype=float).reshape(-1)
    if pose.shape != (7,):
        return RelaxedIKResult(
            status="failed",
            joint_positions=None,
            calculation_time_s=0.0,
            note=f"task pose shape {pose.shape} != (7,)",
        )
    positions = [float(pose[0]), float(pose[1]), float(pose[2])]
    orientations = [float(pose[3]), float(pose[4]), float(pose[5]), float(pose[6])]
    tolerances = [0.0] * 6

    t0 = perf_counter()
    try:
        raw_solution = solver.solve_position(positions, orientations, tolerances)
    except Exception as exc:
        return RelaxedIKResult(
            status="failed",
            joint_positions=None,
            calculation_time_s=float(perf_counter() - t0),
            note=f"RelaxedIK solve_position failed: {exc}",
        )

    calculation_time_s = float(perf_counter() - t0)
    q = np.asarray(raw_solution, dtype=float).reshape(-1)
    if q.shape != (ctx.dof,):
        return RelaxedIKResult(
            status="failed",
            joint_positions=None,
            calculation_time_s=calculation_time_s,
            note=f"RelaxedIK solution shape {q.shape} does not match robot dof {ctx.dof}",
        )
    if not np.all(np.isfinite(q)):
        return RelaxedIKResult(
            status="failed",
            joint_positions=None,
            calculation_time_s=calculation_time_s,
            note="RelaxedIK solution contains non-finite values",
        )
    if not _within_bounds(q, ctx.lower_bounds, ctx.upper_bounds):
        return RelaxedIKResult(
            status="out_of_bounds",
            joint_positions=q.tolist(),
            calculation_time_s=calculation_time_s,
            note="RelaxedIK solution is outside Panda hard joint limits",
        )
    return RelaxedIKResult(
        status="ok",
        joint_positions=q.tolist(),
        calculation_time_s=calculation_time_s,
    )


def _within_bounds(q: Sequence[float], lower: Sequence[float], upper: Sequence[float]) -> bool:
    q_arr = np.asarray(q, dtype=float)
    lo = np.asarray(lower, dtype=float)
    hi = np.asarray(upper, dtype=float)
    eps = 1e-9
    return bool(np.all(q_arr >= lo - eps) and np.all(q_arr <= hi + eps))


def _run_one_sample(
    *,
    ctx: RobotContext,
    solver: RelaxedIKRust,
    planner: JointTargetPlanner,
    points: Sequence[TaskPoint],
    sample_id: int,
    sample_index: int,
    start_q: Sequence[float],
    interpolation_steps: int,
    fail_on_ik_error: bool,
    fail_on_planning_error: bool,
    logger: Any,
) -> tuple[SampleSummaryRow, list[SegmentRow]]:
    sample_t0 = perf_counter()
    solver.reset([float(v) for v in start_q])
    current_q = np.asarray(start_q, dtype=float)
    detail_rows: list[SegmentRow] = []

    for local_idx, point in enumerate(points):
        ik = _solve_relaxed_ik(solver=solver, ctx=ctx, point=point)
        if ik.status != "ok" or ik.joint_positions is None:
            message = (
                f"RelaxedIK failed at sample_id={sample_id}, "
                f"task_point_index={local_idx + 1}: {ik.note}"
            )
            if bool(fail_on_ik_error):
                raise RuntimeError(message)
            _warn(logger, message)
            detail_rows.append(
                SegmentRow(
                    sample_id=int(sample_id),
                    sample_index=int(sample_index),
                    task_point_index=int(local_idx + 1),
                    ik_status=str(ik.status),
                    ik_time_s=float(ik.calculation_time_s),
                    calculation_time_s=float(ik.calculation_time_s),
                    execution_status="skipped",
                    execution_time_s=math.nan,
                    planning_elapsed_s=math.nan,
                    start_col=None,
                    goal_col=None,
                    path_col=None,
                    segment_collision=0,
                    note=str(ik.note),
                )
            )
            try:
                solver.reset([float(v) for v in current_q])
            except Exception:
                pass
            continue

        goal_q = np.asarray(ik.joint_positions, dtype=float)
        plan = planner.plan(current_q, goal_q)
        execution_status = str(plan.status)
        if plan.status != "ok":
            message = (
                f"Pilz PTP planning failed at sample_id={sample_id}, "
                f"task_point_index={local_idx + 1}: {plan.note}"
            )
            if bool(fail_on_planning_error):
                raise RuntimeError(message)
            _warn(logger, message)

        collisions = _evaluate_segment_self_collision(
            ctx=ctx,
            start_q=current_q,
            goal_q=goal_q,
            plan=plan,
            interpolation_steps=int(interpolation_steps),
        )
        detail_rows.append(
            SegmentRow(
                sample_id=int(sample_id),
                sample_index=int(sample_index),
                task_point_index=int(local_idx + 1),
                ik_status=str(ik.status),
                ik_time_s=float(ik.calculation_time_s),
                calculation_time_s=float(ik.calculation_time_s),
                execution_status=execution_status,
                execution_time_s=float(plan.trajectory_time_s),
                planning_elapsed_s=float(plan.planning_elapsed_s),
                start_col=collisions.start_col,
                goal_col=collisions.goal_col,
                path_col=collisions.path_col,
                segment_collision=1 if collisions.segment_collision else 0,
                note=str(plan.note),
            )
        )
        current_q = np.asarray(
            plan.final_joint_positions if plan.status == "ok" else goal_q,
            dtype=float,
        )

    finite_execution_times = [
        float(row.execution_time_s)
        for row in detail_rows
        if row.execution_status == "ok" and math.isfinite(float(row.execution_time_s))
    ]
    ik_time_sum_s = math.fsum(float(row.ik_time_s) for row in detail_rows)
    calculation_time_sum_s = math.fsum(float(row.calculation_time_s) for row in detail_rows)
    planning_elapsed_sum_s = math.fsum(
        float(row.planning_elapsed_s)
        for row in detail_rows
        if math.isfinite(float(row.planning_elapsed_s))
    )
    successful_segment_count = int(sum(1 for row in detail_rows if row.execution_status == "ok"))
    failed_segment_count = int(sum(1 for row in detail_rows if row.execution_status != "ok"))
    total_execution_time_s = float(math.fsum(finite_execution_times))
    summary = SampleSummaryRow(
        sample_id=int(sample_id),
        sample_index=int(sample_index),
        num_points=int(len(points)),
        avg_ik_time_s=float(ik_time_sum_s / max(1, len(detail_rows))),
        ik_time_sum_s=float(ik_time_sum_s),
        avg_calculation_time_s=float(calculation_time_sum_s / max(1, len(detail_rows))),
        calculation_time_sum_s=float(calculation_time_sum_s),
        planning_elapsed_sum_s=float(planning_elapsed_sum_s),
        total_execution_time_s=total_execution_time_s,
        sample_wall_time_s=float(perf_counter() - sample_t0),
        total_collision_count=int(sum(int(row.segment_collision) for row in detail_rows)),
        ik_failure_count=int(sum(1 for row in detail_rows if row.ik_status != "ok")),
        planning_failure_count=int(sum(1 for row in detail_rows if row.execution_status == "failed")),
        failed_segment_count=failed_segment_count,
        successful_segment_count=successful_segment_count,
    )
    return summary, detail_rows


def _evaluate_segment_self_collision(
    *,
    ctx: RobotContext,
    start_q: Sequence[float],
    goal_q: Sequence[float],
    plan: JointPlanResult,
    interpolation_steps: int,
) -> CollisionResult:
    start_col = _state_self_colliding(ctx, start_q)
    goal_col = _state_self_colliding(ctx, goal_q)
    path_col: bool | None = False
    if start_col is False and goal_col is False and plan.status == "ok":
        path_col = _path_has_self_collision(
            ctx=ctx,
            plan=plan,
            start_q=start_q,
            goal_q=goal_q,
            interpolation_steps=interpolation_steps,
        )
    elif start_col is None or goal_col is None:
        path_col = None
    return CollisionResult(start_col=start_col, goal_col=goal_col, path_col=path_col)


def _state_self_colliding(ctx: RobotContext, q: Sequence[float]) -> bool | None:
    if ctx.collision_checker is None:
        return None
    try:
        value = ctx.collision_checker(make_robot_state(ctx, q))
    except Exception:
        return None
    if value is None:
        return None
    return bool(value)


def _path_has_self_collision(
    *,
    ctx: RobotContext,
    plan: JointPlanResult,
    start_q: Sequence[float],
    goal_q: Sequence[float],
    interpolation_steps: int,
) -> bool | None:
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


def _path_is_valid_with_planning_scene(ctx: RobotContext, plan: JointPlanResult) -> bool | None:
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
    for q in waypoints[1:-1]:
        if _state_self_colliding(ctx, q) is True:
            return True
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


def load_robot_context(
    *,
    node_name: str = "relaxed_ik_batch_performance",
    group: str = "panda_arm",
    tip_link: str = "",
    require_collision_checker: bool = False,
) -> RobotContext:
    _ensure_moveit_core_bindings_loaded()
    from moveit.planning import MoveItPy

    moveit_py = MoveItPy(node_name=node_name)
    robot_model = moveit_py.get_robot_model()
    if not robot_model.has_joint_model_group(group):
        raise RuntimeError(
            f"MoveIt group '{group}' not found. Available groups: {robot_model.joint_model_group_names}"
        )

    jmg = robot_model.get_joint_model_group(group)
    joint_names = list(getattr(jmg, "active_joint_model_names", getattr(jmg, "joint_model_names", [])))
    if not tip_link:
        link_names = list(getattr(jmg, "link_model_names", []))
        if not link_names:
            raise RuntimeError("Cannot infer tip_link because JointModelGroup has no link_model_names.")
        tip_link = str(link_names[-1])

    joint_limits = _extract_joint_limits(jmg, joint_names)
    ctx_without_collision = RobotContext(
        moveit_py=moveit_py,
        robot_model=robot_model,
        group=str(group),
        tip_link=str(tip_link),
        joint_names=joint_names,
        joint_limits=joint_limits,
    )
    collision_checker, collision_reason = build_state_collision_checker(ctx_without_collision)
    path_validity_checker, path_reason = build_path_validity_checker(ctx_without_collision)
    if collision_checker is None and require_collision_checker:
        raise RuntimeError(
            "Self-collision checker is required but unavailable: " + str(collision_reason)
        )

    return RobotContext(
        moveit_py=moveit_py,
        robot_model=robot_model,
        group=str(group),
        tip_link=str(tip_link),
        joint_names=joint_names,
        joint_limits=joint_limits,
        collision_checker=collision_checker,
        path_validity_checker=path_validity_checker,
        collision_checker_reason=str(collision_reason),
        path_validity_checker_reason=str(path_reason),
    )


def _ensure_moveit_core_bindings_loaded() -> None:
    for module_name in (
        "moveit.core.robot_model",
        "moveit.core.robot_state",
    ):
        try:
            importlib.import_module(module_name)
        except Exception:
            continue


def make_robot_state(ctx: RobotContext, q: Sequence[float]):
    from moveit.core.robot_state import RobotState

    q_arr = np.asarray(q, dtype=float)
    if q_arr.shape[0] != ctx.dof:
        raise ValueError(f"joint vector length {q_arr.shape[0]} != dof {ctx.dof}")
    q_arr = np.minimum(np.maximum(q_arr, ctx.lower_bounds), ctx.upper_bounds)

    state = RobotState(ctx.robot_model)
    state.set_to_default_values()
    state.set_joint_group_positions(ctx.group, q_arr.tolist())
    state.update()
    return state


def build_state_collision_checker(ctx: RobotContext) -> Tuple[Optional[Callable[[Any], Optional[bool]]], str]:
    psm = _get_planning_scene_monitor(ctx)
    if psm is None:
        return None, "planning_scene_monitor is not available from MoveItPy"

    def _check(state: Any) -> Optional[bool]:
        state.update()
        return _query_state_collision_with_monitor(psm, state=state, group=ctx.group)

    return _check, ""


def build_path_validity_checker(
    ctx: RobotContext,
) -> Tuple[Optional[Callable[[Any, str], Optional[bool]]], str]:
    psm = _get_planning_scene_monitor(ctx)
    if psm is None:
        return None, "planning_scene_monitor is not available from MoveItPy"

    def _check(trajectory: Any, group: str) -> Optional[bool]:
        if trajectory is None:
            return None
        return _query_path_validity_with_monitor(psm, trajectory=trajectory, group=str(group))

    return _check, ""


def _get_planning_scene_monitor(ctx: RobotContext) -> Any | None:
    for attr_name in ("get_planning_scene_monitor", "getPlanningSceneMonitor", "planning_scene_monitor"):
        try:
            attr = getattr(ctx.moveit_py, attr_name)
            psm = attr() if callable(attr) else attr
            if psm is not None:
                return psm
        except Exception:
            continue
    return None


def _query_state_collision_with_monitor(psm: Any, *, state: Any, group: str) -> Optional[bool]:
    flag = _query_state_collision_on_target(psm, state=state, group=group)
    if flag is not None:
        return bool(flag)

    for lock_name in ("read_only", "readOnly", "locked_planning_scene_ro", "lockedPlanningSceneRO"):
        lock_fn = getattr(psm, lock_name, None)
        if lock_fn is None:
            continue
        try:
            lock = lock_fn()
        except Exception:
            continue
        try:
            with lock as scene:
                flag = _query_state_collision_on_target(scene, state=state, group=group)
                if flag is not None:
                    return bool(flag)
        except Exception:
            continue

    for getter_name in ("get_planning_scene", "getPlanningScene", "planning_scene"):
        try:
            getter = getattr(psm, getter_name)
            scene = getter() if callable(getter) else getter
        except Exception:
            continue
        if scene is None:
            continue
        flag = _query_state_collision_on_target(scene, state=state, group=group)
        if flag is not None:
            return bool(flag)
    return None


def _query_path_validity_with_monitor(psm: Any, *, trajectory: Any, group: str) -> Optional[bool]:
    valid = _query_path_validity_on_target(psm, trajectory=trajectory, group=group)
    if valid is not None:
        return bool(valid)

    for lock_name in ("read_only", "readOnly", "locked_planning_scene_ro", "lockedPlanningSceneRO"):
        lock_fn = getattr(psm, lock_name, None)
        if lock_fn is None:
            continue
        try:
            lock = lock_fn()
        except Exception:
            continue
        try:
            with lock as scene:
                valid = _query_path_validity_on_target(scene, trajectory=trajectory, group=group)
                if valid is not None:
                    return bool(valid)
        except Exception:
            continue

    for getter_name in ("get_planning_scene", "getPlanningScene", "planning_scene"):
        try:
            getter = getattr(psm, getter_name)
            scene = getter() if callable(getter) else getter
        except Exception:
            continue
        if scene is None:
            continue
        valid = _query_path_validity_on_target(scene, trajectory=trajectory, group=group)
        if valid is not None:
            return bool(valid)
    return None


def _query_state_collision_on_target(target: Any, *, state: Any, group: str) -> Optional[bool]:
    for method_name in ("is_state_colliding", "isStateColliding"):
        fn = getattr(target, method_name, None)
        if fn is None:
            continue
        candidates = [
            ((), {"robot_state": state}),
            ((state,), {}),
            ((), {"robot_state": state, "joint_model_group_name": str(group)}),
            ((), {"robot_state": state, "group_name": str(group)}),
            ((), {"robot_state": state, "group": str(group)}),
            ((state, str(group)), {}),
        ]
        for args, kwargs in candidates:
            try:
                flag = _normalize_collision_result(fn(*args, **kwargs))
            except TypeError:
                continue
            except Exception:
                continue
            if flag is not None:
                return bool(flag)
    return None


def _query_path_validity_on_target(target: Any, *, trajectory: Any, group: str) -> Optional[bool]:
    for method_name in ("is_path_valid", "isPathValid"):
        fn = getattr(target, method_name, None)
        if fn is None:
            continue
        candidates = [
            ((trajectory, str(group)), {}),
            ((trajectory,), {}),
            ((), {"robot_trajectory": trajectory, "group_name": str(group)}),
            ((), {"robot_trajectory": trajectory, "joint_model_group_name": str(group)}),
            ((), {"trajectory": trajectory, "group_name": str(group)}),
            ((), {"trajectory": trajectory, "group": str(group)}),
            ((), {"path": trajectory, "group_name": str(group)}),
            ((), {"robot_trajectory": trajectory}),
            ((), {"trajectory": trajectory}),
        ]
        for args, kwargs in candidates:
            try:
                flag = _normalize_validity_result(fn(*args, **kwargs))
            except TypeError:
                continue
            except Exception:
                continue
            if flag is not None:
                return bool(flag)
    return None


def _normalize_validity_result(value: Any) -> Optional[bool]:
    if isinstance(value, bool):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return bool(int(value))
    if isinstance(value, tuple) and value:
        return _normalize_validity_result(value[0])
    for attr_name in ("valid", "is_valid", "success", "ok"):
        try:
            if hasattr(value, attr_name):
                return _normalize_validity_result(getattr(value, attr_name))
        except Exception:
            continue
    return None


def _normalize_collision_result(value: Any) -> Optional[bool]:
    if isinstance(value, bool):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return bool(int(value))
    if isinstance(value, tuple) and value:
        return _normalize_collision_result(value[0])
    for attr_name in ("collision", "is_collision", "colliding", "is_colliding"):
        try:
            if hasattr(value, attr_name):
                return _normalize_collision_result(getattr(value, attr_name))
        except Exception:
            continue
    return None


def _resolve_panda_urdf_path() -> Path:
    candidates: list[Path] = []
    try:
        from ament_index_python.packages import get_package_share_directory as get_share

        candidates.append(Path(get_share(_PANDA_DESCRIPTION_PACKAGE)) / _PANDA_URDF_RELATIVE_PATH)
    except Exception:
        pass
    candidates.append(Path(CORE_PATH) / "configs" / "urdfs" / "panda_jazzy.urdf")
    candidates.append(
        Path(__file__).resolve().parents[1]
        / "moveit_resources"
        / "panda_description"
        / _PANDA_URDF_RELATIVE_PATH
    )
    for path in candidates:
        if path.exists():
            return path
    searched = ", ".join(str(path) for path in candidates)
    raise FileNotFoundError(f"Could not find Panda URDF. Searched: {searched}")


def _load_panda_hard_position_bounds() -> dict[str, tuple[float, float]]:
    urdf_path = _resolve_panda_urdf_path()
    try:
        root = ET.parse(str(urdf_path)).getroot()
    except ET.ParseError as exc:
        raise RuntimeError(f"Failed to parse Panda URDF: {urdf_path}") from exc

    bounds: dict[str, tuple[float, float]] = {}
    for joint in root.findall("joint"):
        name = str(joint.attrib.get("name", "")).strip()
        if not name:
            continue
        limit = joint.find("limit")
        if limit is None:
            continue
        try:
            lower = float(limit.attrib["lower"])
            upper = float(limit.attrib["upper"])
        except (KeyError, ValueError) as exc:
            raise RuntimeError(f"Invalid hard limits for joint {name!r} in {urdf_path}") from exc
        if not (math.isfinite(lower) and math.isfinite(upper) and lower < upper):
            raise RuntimeError(
                f"Invalid hard limits for joint {name!r} in {urdf_path}: [{lower}, {upper}]"
            )
        bounds[name] = (lower, upper)
    return bounds


def _extract_joint_limits(jmg: Any, joint_names: Sequence[str]) -> list[JointLimit]:
    urdf_bounds = _load_panda_hard_position_bounds()
    missing = [str(name) for name in joint_names if str(name) not in urdf_bounds]
    if missing:
        raise RuntimeError(
            "Missing Panda URDF hard limits for active joint(s): " + ", ".join(missing)
        )

    try:
        bounds = list(jmg.active_joint_model_bounds)
    except Exception:
        bounds = []

    limits: list[JointLimit] = []
    for index, joint_name_raw in enumerate(joint_names):
        joint_name = str(joint_name_raw)
        fallback_dyn = _PANDA_DYNAMICS.get(joint_name, (2.0, 3.0))
        lo, hi = urdf_bounds[joint_name]
        vmax, amax = fallback_dyn
        if index < len(bounds):
            bound = bounds[index]
            vmax = _read_positive_attr(
                bound,
                ("max_velocity", "max_velocity_", "velocity", "max_velocity_limit"),
                fallback=float(vmax),
            )
            amax = _read_positive_attr(
                bound,
                ("max_acceleration", "max_acceleration_", "acceleration", "max_acceleration_limit"),
                fallback=float(amax),
            )
        limits.append(
            JointLimit(
                min_position=float(lo),
                max_position=float(hi),
                max_velocity=float(vmax),
                max_acceleration=float(amax),
            )
        )
    return limits


def _read_positive_attr(obj: Any, names: Sequence[str], *, fallback: float) -> float:
    for name in names:
        if not hasattr(obj, name):
            continue
        try:
            value = float(getattr(obj, name))
            if value > 1e-9 and math.isfinite(value):
                return value
        except Exception:
            continue
    return float(fallback)


def _set_start_state(planning_component: Any, start_state: Any) -> None:
    fn = getattr(planning_component, "set_start_state", None)
    if fn is None:
        raise RuntimeError("PlanningComponent.set_start_state is not available")
    for kwargs in ({"robot_state": start_state}, {"start_state": start_state}, {}):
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
    for kwargs in ({"robot_state": goal_state}, {"goal_state": goal_state}, {}):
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


def _warn(logger: Any, message: str) -> None:
    for method_name in ("warning", "warn"):
        fn = getattr(logger, method_name, None)
        if fn is not None:
            fn(message)
            return
    print(message)


def _format_float(value: float | None) -> str:
    if value is None:
        return ""
    try:
        number = float(value)
    except Exception:
        return ""
    if not math.isfinite(number):
        return ""
    return f"{number:.12g}"


def _format_collision(value: bool | None) -> str:
    if value is None:
        return ""
    return "1" if bool(value) else "0"


def _write_summary_csv(path: Path, rows: Sequence[SampleSummaryRow]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "sample_id": int(row.sample_id),
                    "sample_index": int(row.sample_index),
                    "num_points": int(row.num_points),
                    "avg_ik_time_s": _format_float(row.avg_ik_time_s),
                    "ik_time_sum_s": _format_float(row.ik_time_sum_s),
                    "avg_calculation_time_s": _format_float(row.avg_calculation_time_s),
                    "calculation_time_sum_s": _format_float(row.calculation_time_sum_s),
                    "planning_elapsed_sum_s": _format_float(row.planning_elapsed_sum_s),
                    "total_execution_time_s": _format_float(row.total_execution_time_s),
                    "sample_wall_time_s": _format_float(row.sample_wall_time_s),
                    "total_collision_count": int(row.total_collision_count),
                    "ik_failure_count": int(row.ik_failure_count),
                    "planning_failure_count": int(row.planning_failure_count),
                    "failed_segment_count": int(row.failed_segment_count),
                    "successful_segment_count": int(row.successful_segment_count),
                }
            )


def _write_detail_csv(path: Path, rows: Sequence[SegmentRow]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=DETAIL_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "sample_id": int(row.sample_id),
                    "sample_index": int(row.sample_index),
                    "task_point_index": int(row.task_point_index),
                    "ik_status": str(row.ik_status),
                    "ik_time_s": _format_float(row.ik_time_s),
                    "calculation_time_s": _format_float(row.calculation_time_s),
                    "execution_status": str(row.execution_status),
                    "execution_time_s": _format_float(row.execution_time_s),
                    "planning_elapsed_s": _format_float(row.planning_elapsed_s),
                    "start_col": _format_collision(row.start_col),
                    "goal_col": _format_collision(row.goal_col),
                    "path_col": _format_collision(row.path_col),
                    "segment_collision": int(row.segment_collision),
                    "note": str(row.note),
                }
            )


def main() -> None:
    import rclpy

    rclpy.init()
    node = rclpy.create_node("relaxed_ik_batch_performance")

    dataset_path_arg = str(node.declare_parameter("dataset_path", "../task_point_dataset_200.h5").value)
    output_csv_arg = str(node.declare_parameter("output_csv", "").value)
    detail_csv_arg = str(node.declare_parameter("detail_csv", "auto").value)
    num_sample = int(node.declare_parameter("num_sample", 200).value)
    num_points = int(node.declare_parameter("num_points", 20).value)
    sample_start_index = int(node.declare_parameter("sample_start_index", 0).value)
    sample_id_base = int(node.declare_parameter("sample_id_base", 1).value)
    group = str(node.declare_parameter("group", "panda_arm").value)
    tip_link = str(node.declare_parameter("tip_link", "panda_link8").value)
    setting_file_path = _resolve_setting_path(node.declare_parameter("setting_file_path", "").value)
    interpolation_steps = int(node.declare_parameter("interpolation_steps", 6).value)
    fail_on_ik_error = _as_bool(node.declare_parameter("fail_on_ik_error", False).value)
    fail_on_planning_error = _as_bool(node.declare_parameter("fail_on_planning_error", False).value)
    require_collision_checker = _as_bool(
        node.declare_parameter("require_collision_checker", True).value
    )

    default_name = _format_default_output_name(num_sample=num_sample, num_points=num_points)
    dataset_path = _resolve_input_path(dataset_path_arg)
    output_csv = _resolve_output_path(output_csv_arg, default_name=default_name)
    detail_csv = _resolve_detail_output_path(detail_csv_arg, summary_csv=output_csv)

    ctx: RobotContext | None = None
    solver: RelaxedIKRust | None = None
    try:
        _load_settings(setting_file_path)
        ctx = load_robot_context(
            node_name="relaxed_ik_batch_performance_moveit",
            group=group,
            tip_link=tip_link,
            require_collision_checker=bool(require_collision_checker),
        )
        planner = JointTargetPlanner(ctx)
        os.chdir(CORE_PATH)
        solver = RelaxedIKRust(setting_file_path)

        summary_rows: list[SampleSummaryRow] = []
        detail_rows: list[SegmentRow] = []
        with TaskPointDataset(dataset_path) as dataset:
            _validate_run_counts(
                dataset=dataset,
                sample_start_index=sample_start_index,
                num_sample=num_sample,
                num_points=num_points,
            )
            sample_end = int(sample_start_index) + int(num_sample)
            node.get_logger().info(
                "RelaxedIK batch performance benchmark: "
                f"dataset={dataset_path.resolve()} "
                f"samples={sample_start_index + 1}..{sample_end} "
                f"num_points={num_points} "
                f"setting_file={setting_file_path} "
                "execution_time_source=pilz/PTP "
                f"output_csv={output_csv} detail_csv={detail_csv or 'disabled'}"
            )

            for sample_index in range(int(sample_start_index), sample_end):
                sample_id = int(sample_index) + int(sample_id_base)
                points = _sample_points(dataset, sample_index, num_points)
                start_q = _validate_start_q(ctx, dataset.initial_joint_positions(sample_index))
                summary, sample_details = _run_one_sample(
                    ctx=ctx,
                    solver=solver,
                    planner=planner,
                    points=points,
                    sample_id=sample_id,
                    sample_index=sample_index,
                    start_q=start_q,
                    interpolation_steps=interpolation_steps,
                    fail_on_ik_error=fail_on_ik_error,
                    fail_on_planning_error=fail_on_planning_error,
                    logger=node.get_logger(),
                )
                summary_rows.append(summary)
                detail_rows.extend(sample_details)
                node.get_logger().info(
                    f"sample {sample_index + 1:03d}/{sample_end:03d} finished: "
                    f"avg_ik={summary.avg_ik_time_s:.6g}s "
                    f"failed_segments={summary.failed_segment_count} "
                    f"successful_segments={summary.successful_segment_count} "
                    f"total_execution={summary.total_execution_time_s:.6g}s "
                    f"collisions={summary.total_collision_count}"
                )

        _write_summary_csv(output_csv, summary_rows)
        node.get_logger().info(f"wrote summary CSV: {output_csv} rows={len(summary_rows)}")
        if detail_csv is not None:
            _write_detail_csv(detail_csv, detail_rows)
            node.get_logger().info(f"wrote detail CSV: {detail_csv} rows={len(detail_rows)}")
    finally:
        if solver is not None:
            try:
                solver.close()
            except Exception:
                pass
        if ctx is not None:
            try:
                ctx.moveit_py.shutdown()
            except Exception:
                pass
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
