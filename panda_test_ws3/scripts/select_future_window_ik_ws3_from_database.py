#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Select IK ids from a precomputed IK database with a sliding window.

The script reads:

  - a task-point HDF5 dataset with initial joint configurations
  - an IK solution HDF5 database at /ik_solutions

For each sample it runs the FutureWindowIK sliding-window selector over the
precomputed candidate layers. Each output row records the selected ids for the
current start configuration and the configured number of future task points:

    sample_id,start_task_point_id,future1_id,...,futureN_id

The first start_task_point_id in each sample is 0 by default. After every
window, the selected future1 configuration becomes the current configuration.
"""

from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np


def _ensure_local_package_importable() -> None:
    package_src = Path(__file__).resolve().parents[1] / "src" / "future_window_ik"
    if package_src.exists():
        sys.path.insert(0, str(package_src))


_ensure_local_package_importable()

from future_window_ik.dataset import TaskPointDataset  # noqa: E402
from future_window_ik.collision_result_recorder import (  # noqa: E402
    ResultCollisionH5Recorder,
    _state_self_colliding,
    evaluate_execution_self_collision,
)
from future_window_ik.future_window_ik import FutureWindowIK  # noqa: E402
from future_window_ik.planning import JointTargetPlanner  # noqa: E402
from future_window_ik.robot_context import JointLimit, RobotContext, load_robot_context  # noqa: E402
from future_window_ik.time_model import trapezoid_segment_time_matrix_s  # noqa: E402
from future_window_ik.types import (  # noqa: E402
    CandidateLayer,
    FutureWindowIKConfig,
    IKSolution,
    TaskPoint,
)


DEFAULT_WINDOW_SIZE = 3

_PANDA_JOINT_NAMES = [
    "panda_joint1",
    "panda_joint2",
    "panda_joint3",
    "panda_joint4",
    "panda_joint5",
    "panda_joint6",
    "panda_joint7",
]

_PANDA_POSITION_LIMITS = {
    "panda_joint1": (-2.8973, 2.8973),
    "panda_joint2": (-1.7628, 1.7628),
    "panda_joint3": (-2.8973, 2.8973),
    "panda_joint4": (-3.0718, 0.0175),
    "panda_joint5": (-2.8973, 2.8973),
    "panda_joint6": (-0.0175, 3.7525),
    "panda_joint7": (-2.8973, 2.8973),
}

_PANDA_DYNAMICS = {
    "panda_joint1": (2.1750, 3.75),
    "panda_joint2": (2.1750, 1.875),
    "panda_joint3": (2.1750, 2.5),
    "panda_joint4": (2.1750, 3.125),
    "panda_joint5": (2.6100, 3.75),
    "panda_joint6": (2.6100, 5.0),
    "panda_joint7": (2.6100, 5.0),
}


@dataclass(frozen=True)
class SelectionRow:
    sample_id: int
    start_task_point_id: int
    future_ids: tuple[int, ...]


@dataclass(frozen=True)
class PilzValidationRow:
    sample_id: int
    task_point_index: int
    chosen_ik_id: int
    planning_status: str
    execution_time_s: float
    planning_elapsed_s: float
    ik_col: int
    path_col: int
    total_execution_time_s: float | None = None
    note: str = ""


class IKSolutionDatabase:
    dataset_name = "ik_solutions"

    def __init__(self, path: str | Path, *, num_solutions: int = 0) -> None:
        try:
            import h5py  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "This script requires h5py. Run it from the ROS/colcon Python "
                "environment for future_window_ik or install h5py."
            ) from exc

        self.path = Path(path).expanduser().resolve()
        if not self.path.exists():
            raise FileNotFoundError(str(self.path))

        self._h5 = h5py.File(str(self.path), "r")
        if self.dataset_name not in self._h5:
            raise KeyError(f"{self.path} has no /{self.dataset_name} dataset")
        self._dataset = self._h5[self.dataset_name]
        if len(self._dataset.shape) != 4:
            raise ValueError(
                f"/{self.dataset_name} must have shape "
                "(num_samples, num_task_points, num_solutions, dof), "
                f"got {self._dataset.shape}"
            )
        if int(self._dataset.shape[3]) != 7:
            raise ValueError(f"/{self.dataset_name} last dimension must be 7")

        available = int(self._dataset.shape[2])
        requested = int(num_solutions)
        if requested <= 0:
            requested = available
        if requested > available:
            raise ValueError(
                f"num_solutions={requested} exceeds database solutions={available}"
            )
        self.num_solutions = requested
        self.index_base = int(self._dataset.attrs.get("index_base", 0))

    def close(self) -> None:
        self._h5.close()

    def __enter__(self) -> "IKSolutionDatabase":
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    @property
    def sample_count(self) -> int:
        return int(self._dataset.shape[0])

    @property
    def task_point_count(self) -> int:
        return int(self._dataset.shape[1])

    def candidate_by_id(
        self,
        *,
        sample_index: int,
        task_point_index: int,
        candidate_id: int,
        candidate_id_base: int,
    ) -> np.ndarray:
        candidate_index = int(candidate_id) - int(candidate_id_base)
        if candidate_index < 0 or candidate_index >= self.num_solutions:
            raise IndexError(
                f"candidate_id={candidate_id} maps to index={candidate_index}, "
                f"outside [0, {self.num_solutions})"
            )
        self._check_index(sample_index, task_point_index)
        q = np.asarray(
            self._dataset[int(sample_index), int(task_point_index), candidate_index, :],
            dtype=float,
        )
        if not np.all(np.isfinite(q)):
            raise ValueError(
                "selected candidate is not finite: "
                f"sample_index={sample_index} task_point_index={task_point_index} "
                f"candidate_id={candidate_id}"
            )
        return q

    def layer_for_point(
        self,
        point: TaskPoint,
        *,
        joint_names: Sequence[str],
        fail_on_incomplete: bool,
    ) -> CandidateLayer:
        if point.sample_index is None or point.task_point_index is None:
            raise RuntimeError("TaskPoint sample_index/task_point_index are required")

        sample_index = int(point.sample_index)
        task_point_index = int(point.task_point_index)
        raw = np.asarray(
            self._dataset[
                sample_index,
                task_point_index,
                : self.num_solutions,
                :,
            ],
            dtype=float,
        )
        finite_mask = np.all(np.isfinite(raw), axis=1)
        if bool(fail_on_incomplete) and int(np.count_nonzero(finite_mask)) != self.num_solutions:
            found = int(np.count_nonzero(finite_mask))
            raise RuntimeError(
                "IK database point is incomplete: "
                f"sample_index={sample_index} task_point_index={task_point_index} "
                f"found={found}/{self.num_solutions}"
            )

        candidates: list[IKSolution] = []
        for raw_index, q in enumerate(raw):
            if not bool(finite_mask[raw_index]):
                continue
            candidates.append(
                IKSolution(
                    index=int(raw_index),
                    point_id=int(point.point_id),
                    joint_names=list(joint_names),
                    joint_positions=np.asarray(q, dtype=float).tolist(),
                    sampled_seed=int(raw_index),
                    condition_ratio=1.0,
                    metadata={
                        "sample_index": sample_index,
                        "task_point_index": task_point_index,
                    },
                )
            )

        if not candidates:
            raise RuntimeError(
                "IK database point has no finite candidates: "
                f"sample_index={sample_index} task_point_index={task_point_index}"
            )
        return CandidateLayer(point=point, candidates=candidates)

    def _check_index(self, sample_index: int, task_point_index: int) -> None:
        if int(sample_index) < 0 or int(sample_index) >= self.sample_count:
            raise IndexError(f"sample_index={sample_index} outside [0, {self.sample_count})")
        if int(task_point_index) < 0 or int(task_point_index) >= self.task_point_count:
            raise IndexError(
                f"task_point_index={task_point_index} outside [0, {self.task_point_count})"
            )


class DatabaseFutureWindowIK(FutureWindowIK):
    """FutureWindowIK that reads candidate layers from IKSolutionDatabase."""

    def __init__(
        self,
        ctx: RobotContext,
        config: FutureWindowIKConfig,
        *,
        database: IKSolutionDatabase,
        fail_on_incomplete: bool,
    ) -> None:
        super().__init__(ctx, config)
        self.database = database
        self.fail_on_incomplete = bool(fail_on_incomplete)

    def _sample_layer(self, point: TaskPoint) -> CandidateLayer:
        layer = self.database.layer_for_point(
            point,
            joint_names=self.ctx.joint_names,
            fail_on_incomplete=self.fail_on_incomplete,
        )
        candidates = [
            solution
            for solution in layer.candidates
            if self._within_bounds(solution.joint_positions)
        ]
        if bool(self.fail_on_incomplete) and len(candidates) != int(self.database.num_solutions):
            raise RuntimeError(
                "IK database point has candidates outside soft joint limits: "
                f"sample_index={point.sample_index} "
                f"task_point_index={point.task_point_index} "
                f"in_bounds={len(candidates)}/{int(self.database.num_solutions)}"
            )
        if not candidates:
            raise RuntimeError(
                "IK database point has no candidates inside soft joint limits: "
                f"sample_index={point.sample_index} task_point_index={point.task_point_index}"
            )
        return CandidateLayer(point=layer.point, candidates=candidates)

    def _edge_cost_matrix(self, prev_layer: CandidateLayer, next_layer: CandidateLayer) -> np.ndarray:
        if not (
            bool(self.config.enable_self_collision_penalty)
            or bool(self.config.enable_singularity_penalty)
            or bool(self.config.enable_near_joint_limit_penalty)
        ):
            prev = np.asarray(
                [solution.joint_positions for solution in prev_layer.candidates],
                dtype=float,
            )
            curr = np.asarray(
                [solution.joint_positions for solution in next_layer.candidates],
                dtype=float,
            )
            return trapezoid_segment_time_matrix_s(
                prev,
                curr,
                self.ctx.velocity_limits,
                self.ctx.acceleration_limits,
            )
        return super()._edge_cost_matrix(prev_layer, next_layer)


class PilzDatabaseFutureWindowIK(DatabaseFutureWindowIK):
    """Database selector that treats Pilz failure/collision edges as infeasible."""

    def __init__(
        self,
        ctx: RobotContext,
        config: FutureWindowIKConfig,
        *,
        database: IKSolutionDatabase,
        fail_on_incomplete: bool,
        planner: JointTargetPlanner,
        collision_checker_required: bool,
    ) -> None:
        super().__init__(
            ctx,
            config,
            database=database,
            fail_on_incomplete=fail_on_incomplete,
        )
        self.planner = planner
        self.collision_checker_required = bool(collision_checker_required)
        self.pilz_edge_calls = 0
        self.pilz_failed_edges = 0
        self.pilz_collision_edges = 0

    def _edge_cost_matrix(self, prev_layer: CandidateLayer, next_layer: CandidateLayer) -> np.ndarray:
        prev = list(prev_layer.candidates)
        curr = list(next_layer.candidates)
        out = np.full((len(prev), len(curr)), np.inf, dtype=float)
        for i, prev_sol in enumerate(prev):
            q_from = np.asarray(prev_sol.joint_positions, dtype=float)
            for j, curr_sol in enumerate(curr):
                q_to = np.asarray(curr_sol.joint_positions, dtype=float)
                out[i, j] = self._edge_cost(q_from, q_to)
        return out

    def _edge_cost(self, q_from: np.ndarray, q_to: np.ndarray) -> float:
        self.pilz_edge_calls += 1

        if self.collision_checker_required:
            start_col = _state_self_colliding(self.ctx, q_from)
            goal_col = _state_self_colliding(self.ctx, q_to)
            if start_col is None or goal_col is None:
                self.pilz_failed_edges += 1
                return float(np.inf)
            if bool(start_col) or bool(goal_col):
                self.pilz_collision_edges += 1
                return float(np.inf)

        plan = self.planner.plan(q_from, q_to)
        if plan.status != "ok" or not np.isfinite(float(plan.trajectory_time_s)):
            self.pilz_failed_edges += 1
            return float(np.inf)

        ik_col, path_col = evaluate_execution_self_collision(
            ctx=self.ctx,
            start_q=q_from,
            goal_q=q_to,
            plan=plan,
            interpolation_steps=int(self.config.interpolation_steps),
        )
        if bool(ik_col) or bool(path_col):
            self.pilz_collision_edges += 1
            return float(np.inf)

        return float(plan.trajectory_time_s)


def _make_offline_panda_context(joint_names: Sequence[str]) -> RobotContext:
    names = [str(name) for name in joint_names if str(name).strip()]
    if not names:
        names = list(_PANDA_JOINT_NAMES)
    if len(names) != 7:
        raise ValueError(f"expected 7 joint names for Panda, got {len(names)}")

    limits: list[JointLimit] = []
    for index, name in enumerate(names):
        default_name = _PANDA_JOINT_NAMES[index]
        position_name = name if name in _PANDA_POSITION_LIMITS else default_name
        dynamics_name = name if name in _PANDA_DYNAMICS else default_name
        lower, upper = _PANDA_POSITION_LIMITS[position_name]
        velocity, acceleration = _PANDA_DYNAMICS[dynamics_name]
        limits.append(
            JointLimit(
                min_position=float(lower),
                max_position=float(upper),
                max_velocity=float(velocity),
                max_acceleration=float(acceleration),
            )
        )

    return RobotContext(
        moveit_py=None,
        robot_model=None,
        group="panda_arm",
        tip_link="panda_link8",
        joint_names=names,
        joint_limits=limits,
        collision_checker=None,
        collision_checker_reason="offline IK database selection",
    )


def _sample_points(
    dataset: TaskPointDataset,
    *,
    sample_index: int,
    task_num: int,
) -> list[TaskPoint]:
    poses = dataset.poses(sample_index)[: int(task_num), :]
    names = dataset.names(sample_index)
    stride = max(int(dataset.points_per_sample), int(task_num), 50)
    point_id_base = int(sample_index) * stride
    out: list[TaskPoint] = []
    for local_idx, pose in enumerate(poses):
        name = names[local_idx] if local_idx < len(names) else f"p{local_idx + 1:02d}"
        out.append(
            TaskPoint(
                point_id=point_id_base + int(local_idx),
                pose_xyzw=np.asarray(pose, dtype=float).tolist(),
                name=f"s{sample_index + 1:03d}_{name}",
                sample_index=int(sample_index),
                task_point_index=int(local_idx),
            )
        )
    return out


def _parse_start_q(raw: str) -> np.ndarray | None:
    text = str(raw or "").strip()
    if not text:
        return None
    values = [float(part) for part in text.replace(";", ",").split(",") if part.strip()]
    arr = np.asarray(values, dtype=float)
    if arr.shape != (7,):
        raise ValueError(f"--start-q must contain 7 comma-separated values, got {arr.shape}")
    return arr


def _resolve_task_num(
    dataset: TaskPointDataset,
    database: IKSolutionDatabase,
    raw_task_num: int,
    *,
    window_size: int,
) -> int:
    task_num = int(raw_task_num)
    window_size = int(window_size)
    if window_size <= 0:
        raise ValueError(f"window_size must be positive, got {window_size}")
    max_task_num = min(int(dataset.points_per_sample), int(database.task_point_count))
    if task_num <= 0:
        task_num = max_task_num
    if task_num > max_task_num:
        raise ValueError(
            f"task_num={task_num} exceeds available task points: "
            f"dataset={dataset.points_per_sample}, ik_database={database.task_point_count}"
        )
    if task_num < window_size:
        raise ValueError(f"task_num must be at least window_size={window_size}, got {task_num}")
    return task_num


def _candidate_id(raw_index: int, *, candidate_id_base: int) -> int:
    return int(raw_index) + int(candidate_id_base)


def _select_rows_for_sample(
    *,
    selector: FutureWindowIK,
    points: Sequence[TaskPoint],
    sample_id: int,
    start_q: Sequence[float],
    start_id: int,
    candidate_id_base: int,
    window_size: int,
) -> list[SelectionRow]:
    current_q = np.asarray(start_q, dtype=float)
    current_id = int(start_id)
    rows: list[SelectionRow] = []
    window_size = int(window_size)
    if window_size <= 0:
        raise ValueError(f"window_size must be positive, got {window_size}")
    last_full_start = int(len(points)) - window_size

    for local_idx in range(last_full_start + 1):
        window = list(points[local_idx : local_idx + window_size])
        result = selector.select(current_q, window)
        selected_path = list(result.selected_path)
        if len(selected_path) != window_size:
            raise RuntimeError(
                f"FutureWindowIK returned {len(selected_path)} selected solutions, "
                f"expected {window_size}"
            )

        future_ids = [
            _candidate_id(int(solution.index), candidate_id_base=candidate_id_base)
            for solution in selected_path
        ]
        rows.append(
            SelectionRow(
                sample_id=int(sample_id),
                start_task_point_id=int(current_id),
                future_ids=tuple(int(value) for value in future_ids),
            )
        )

        current_q = np.asarray(selected_path[0].joint_positions, dtype=float)
        current_id = int(future_ids[0])

    return rows


def _future_id_fieldnames(window_size: int) -> list[str]:
    return [f"future{index}_id" for index in range(1, int(window_size) + 1)]


def _write_rows(path: Path, rows: Sequence[SelectionRow], *, window_size: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    future_fields = _future_id_fieldnames(window_size)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["sample_id", "start_task_point_id", *future_fields],
        )
        writer.writeheader()
        for row in rows:
            if len(row.future_ids) != int(window_size):
                raise ValueError(
                    f"row future id count {len(row.future_ids)} does not match "
                    f"window_size={int(window_size)}"
                )
            output = {
                "sample_id": int(row.sample_id),
                "start_task_point_id": int(row.start_task_point_id),
            }
            output.update(
                {
                    field: int(value)
                    for field, value in zip(future_fields, row.future_ids)
                }
            )
            writer.writerow(output)


def _selected_id_for_task(
    *,
    sample_rows: Sequence[SelectionRow],
    task_point_index: int,
    task_num: int,
    window_size: int,
) -> int:
    window_size = int(window_size)
    if window_size <= 0:
        raise ValueError(f"window_size must be positive, got {window_size}")
    last_full_start = int(task_num) - window_size
    if int(task_point_index) <= last_full_start:
        return int(sample_rows[int(task_point_index)].future_ids[0])
    if not sample_rows:
        raise RuntimeError("sample_rows is empty")
    tail_offset = int(task_point_index) - last_full_start
    last_row = sample_rows[-1]
    if 0 <= tail_offset < len(last_row.future_ids):
        return int(last_row.future_ids[tail_offset])
    raise IndexError(
        f"task_point_index={task_point_index} cannot be resolved from a "
        f"window_size={window_size} path with task_num={task_num}"
    )


def _validate_sample_with_pilz(
    *,
    ctx: RobotContext,
    planner: JointTargetPlanner,
    database: IKSolutionDatabase,
    points: Sequence[TaskPoint],
    sample_rows: Sequence[SelectionRow],
    sample_index: int,
    sample_id: int,
    start_q: Sequence[float],
    candidate_id_base: int,
    interpolation_steps: int,
    window_size: int,
    result_recorder: ResultCollisionH5Recorder | None,
    fail_on_planning_error: bool,
) -> list[PilzValidationRow]:
    task_num = int(len(points))
    window_size = int(window_size)
    if window_size <= 0:
        raise ValueError(f"window_size must be positive, got {window_size}")
    if task_num < window_size:
        raise ValueError(f"task_num must be at least window_size={window_size}, got {task_num}")
    if len(sample_rows) != task_num - window_size + 1:
        raise ValueError(
            f"sample_rows length {len(sample_rows)} does not match task_num={task_num}"
        )

    current_q = np.asarray(start_q, dtype=float)
    out: list[PilzValidationRow] = []
    execution_sum = 0.0

    for local_idx, point in enumerate(points):
        chosen_id = _selected_id_for_task(
            sample_rows=sample_rows,
            task_point_index=local_idx,
            task_num=task_num,
            window_size=window_size,
        )
        selected_q = database.candidate_by_id(
            sample_index=sample_index,
            task_point_index=local_idx,
            candidate_id=chosen_id,
            candidate_id_base=candidate_id_base,
        )
        chosen_raw_index = int(chosen_id) - int(candidate_id_base)

        plan = planner.plan(current_q, selected_q)
        if plan.status != "ok" and fail_on_planning_error:
            raise RuntimeError(
                "Pilz validation failed: "
                f"sample_id={sample_id} task_point_index={local_idx + 1} "
                f"chosen_ik_id={chosen_id}: {plan.note}"
            )

        ik_col, path_col = evaluate_execution_self_collision(
            ctx=ctx,
            start_q=current_q,
            goal_q=selected_q,
            plan=plan,
            interpolation_steps=int(interpolation_steps),
        )
        if result_recorder is not None:
            result_recorder.record(
                point,
                chosen_ik_id=int(chosen_raw_index),
                ik_col=int(ik_col),
                path_col=int(path_col),
            )

        execution_time_s = float(plan.trajectory_time_s)
        if plan.status == "ok" and np.isfinite(execution_time_s):
            execution_sum += execution_time_s
        out.append(
            PilzValidationRow(
                sample_id=int(sample_id),
                task_point_index=int(local_idx + 1),
                chosen_ik_id=int(chosen_id),
                planning_status=str(plan.status),
                execution_time_s=float(execution_time_s),
                planning_elapsed_s=float(plan.planning_elapsed_s),
                ik_col=int(ik_col),
                path_col=int(path_col),
                note=str(plan.note),
            )
        )

        current_q = np.asarray(
            plan.final_joint_positions if plan.status == "ok" else selected_q,
            dtype=float,
        )

    if out:
        out[-1] = PilzValidationRow(
            sample_id=out[-1].sample_id,
            task_point_index=out[-1].task_point_index,
            chosen_ik_id=out[-1].chosen_ik_id,
            planning_status=out[-1].planning_status,
            execution_time_s=out[-1].execution_time_s,
            planning_elapsed_s=out[-1].planning_elapsed_s,
            ik_col=out[-1].ik_col,
            path_col=out[-1].path_col,
            total_execution_time_s=float(execution_sum),
            note=out[-1].note,
        )
    return out


def _format_float(value: float | None) -> str:
    if value is None:
        return ""
    try:
        number = float(value)
    except Exception:
        return ""
    if not np.isfinite(number):
        return ""
    return f"{number:.12g}"


def _write_validation_csv(path: Path, rows: Sequence[PilzValidationRow]) -> None:
    if not str(path).strip():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "sample_id",
                "task_point_index",
                "chosen_ik_id",
                "planning_status",
                "execution_time_s",
                "planning_elapsed_s",
                "ik_col",
                "path_col",
                "total_execution_time_s",
                "note",
            ],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "sample_id": int(row.sample_id),
                    "task_point_index": int(row.task_point_index),
                    "chosen_ik_id": int(row.chosen_ik_id),
                    "planning_status": str(row.planning_status),
                    "execution_time_s": _format_float(row.execution_time_s),
                    "planning_elapsed_s": _format_float(row.planning_elapsed_s),
                    "ik_col": int(row.ik_col),
                    "path_col": int(row.path_col),
                    "total_execution_time_s": _format_float(row.total_execution_time_s),
                    "note": str(row.note),
                }
            )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Use FutureWindowIK with a configurable window size to select candidate ids from "
            "a precomputed /ik_solutions HDF5 database."
        )
    )
    parser.add_argument("--dataset-path", default="task_point_dataset_200.h5")
    parser.add_argument("--ik-solutions-h5", default="ik_solutions_200.h5")
    parser.add_argument(
        "--window-size",
        type=int,
        default=DEFAULT_WINDOW_SIZE,
        help=f"Sliding FutureWindowIK window size. Default {DEFAULT_WINDOW_SIZE}.",
    )
    parser.add_argument(
        "--output-csv",
        default="",
        help=(
            "CSV output path. Empty means "
            "future_window_ik_ws{window_size}_selected_ids.csv."
        ),
    )
    parser.add_argument(
        "--planner",
        choices=("trapezoid", "pilz"),
        default="trapezoid",
        help=(
            "Edge planner/cost model. trapezoid uses joint-space trapezoid time. "
            "pilz uses Pilz planning time and sets failed/colliding edges to inf."
        ),
    )
    parser.add_argument("--group", default="panda_arm", help="MoveIt group for --planner pilz.")
    parser.add_argument("--tip-link", default="panda_link8", help="MoveIt tip link for --planner pilz.")
    parser.add_argument(
        "--allow-missing-collision-checker",
        action="store_true",
        help=(
            "Allow --planner pilz to run without an explicit self-collision checker. "
            "Planning failures still become infeasible edges."
        ),
    )
    parser.add_argument(
        "--interpolation-steps",
        type=int,
        default=6,
        help="Interpolation samples per Pilz trajectory segment for collision checks.",
    )
    parser.add_argument(
        "--validate-with-pilz",
        action="store_true",
        help=(
            "After selecting ids, execute the resulting sliding-window sequence "
            "through Pilz and record actual execution time/collision results."
        ),
    )
    parser.add_argument(
        "--validation-csv",
        default="",
        help="CSV output for Pilz validation rows. Used only with --validate-with-pilz.",
    )
    parser.add_argument(
        "--result-and-collision-h5",
        default="result_and_collision.h5",
        help=(
            "HDF5 output for /result_and_collision. Pass an empty string to disable. "
            "Used only with --validate-with-pilz."
        ),
    )
    parser.add_argument(
        "--fail-on-validation-planning-error",
        action="store_true",
        help="Abort if a Pilz validation segment fails to plan.",
    )
    parser.add_argument(
        "--task-num",
        type=int,
        default=0,
        help="Task points per sample. 0 means min(dataset task count, IK database task count).",
    )
    parser.add_argument("--sample-start-index", type=int, default=0)
    parser.add_argument(
        "--sample-limit",
        type=int,
        default=0,
        help="Number of samples to process. 0 means all remaining samples.",
    )
    parser.add_argument(
        "--num-solutions",
        type=int,
        default=200,
        help="Candidate slots per task point to use. 0 means all slots in /ik_solutions.",
    )
    parser.add_argument(
        "--candidate-id-base",
        choices=("auto", "0", "1"),
        default="auto",
        help="Output id base for future*_id. auto reads /ik_solutions.attrs['index_base'].",
    )
    parser.add_argument(
        "--sample-id-base",
        type=int,
        default=1,
        help="Output sample_id base. Default 1 matches existing data_id convention.",
    )
    parser.add_argument(
        "--start-id",
        type=int,
        default=0,
        help="start_task_point_id for the first row of each sample.",
    )
    parser.add_argument(
        "--start-q",
        default="",
        help=(
            "Optional comma-separated 7 joint values used for all samples when "
            "the dataset has no initial_joint_positions."
        ),
    )
    parser.add_argument(
        "--fail-on-incomplete",
        action="store_true",
        help="Fail if any task point has fewer finite candidates than --num-solutions.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_arg_parser()
    args, unknown = parser.parse_known_args(argv)
    if unknown and "--ros-args" not in unknown:
        parser.error("unrecognized arguments: " + " ".join(str(value) for value in unknown))

    window_size = int(args.window_size)
    if window_size <= 0:
        parser.error(f"--window-size must be positive, got {window_size}")

    dataset_path = Path(args.dataset_path).expanduser()
    ik_path = Path(args.ik_solutions_h5).expanduser()
    output_csv_raw = str(args.output_csv).strip()
    if not output_csv_raw:
        output_csv_raw = f"future_window_ik_ws{window_size}_selected_ids.csv"
    output_csv = Path(output_csv_raw).expanduser()
    explicit_start_q = _parse_start_q(args.start_q)
    rclpy = None
    ctx: RobotContext | None = None
    selector: FutureWindowIK | None = None
    result_recorder: ResultCollisionH5Recorder | None = None

    try:
        with TaskPointDataset(dataset_path) as dataset, IKSolutionDatabase(
            ik_path,
            num_solutions=int(args.num_solutions),
        ) as database:
            if dataset.sample_count != database.sample_count:
                raise ValueError(
                    f"sample count mismatch: dataset={dataset.sample_count}, "
                    f"ik_database={database.sample_count}"
                )

            task_num = _resolve_task_num(
                dataset,
                database,
                int(args.task_num),
                window_size=window_size,
            )
            sample_start = int(args.sample_start_index)
            if sample_start < 0 or sample_start >= dataset.sample_count:
                raise ValueError(
                    f"sample_start_index={sample_start} outside [0, {dataset.sample_count})"
                )
            sample_end = dataset.sample_count
            if int(args.sample_limit) > 0:
                sample_end = min(sample_end, sample_start + int(args.sample_limit))

            candidate_id_base = (
                int(database.index_base)
                if str(args.candidate_id_base) == "auto"
                else int(args.candidate_id_base)
            )
            config = FutureWindowIKConfig(
                window_size=window_size,
                candidate_count=int(database.num_solutions),
                interpolation_steps=int(args.interpolation_steps),
                require_singularity_check=False,
            )

            needs_pilz_runtime = str(args.planner) == "pilz" or bool(args.validate_with_pilz)
            joint_planner: JointTargetPlanner | None = None

            if needs_pilz_runtime:
                import rclpy as _rclpy  # type: ignore[import-not-found]

                rclpy = _rclpy
                rclpy.init()
                ctx = load_robot_context(
                    node_name="future_window_ik_select_from_database_moveit",
                    group=str(args.group),
                    tip_link=str(args.tip_link),
                    require_collision_checker=not bool(args.allow_missing_collision_checker),
                    enable_collision_checker=True,
                )
                joint_planner = JointTargetPlanner(ctx)

            if str(args.planner) == "pilz":
                if ctx is None or joint_planner is None:
                    raise RuntimeError("Pilz planner requested but MoveIt context was not initialized")
                selector = PilzDatabaseFutureWindowIK(
                    ctx,
                    config,
                    database=database,
                    fail_on_incomplete=bool(args.fail_on_incomplete),
                    planner=joint_planner,
                    collision_checker_required=not bool(args.allow_missing_collision_checker),
                )
            else:
                if ctx is None:
                    ctx = _make_offline_panda_context(dataset.joint_names)
                selector = DatabaseFutureWindowIK(
                    ctx,
                    config,
                    database=database,
                    fail_on_incomplete=bool(args.fail_on_incomplete),
                )

            if bool(args.validate_with_pilz):
                if ctx is None or joint_planner is None:
                    raise RuntimeError("Pilz validation requested but MoveIt context was not initialized")
                result_path = str(args.result_and_collision_h5).strip()
                if result_path:
                    result_recorder = ResultCollisionH5Recorder(
                        result_path,
                        num_samples=dataset.sample_count,
                        num_task_points=task_num,
                    )

            rows: list[SelectionRow] = []
            validation_rows: list[PilzValidationRow] = []
            print(
                "[select] "
                f"planner={args.planner} "
                f"validate_with_pilz={bool(args.validate_with_pilz)} "
                f"dataset={dataset_path} ik_database={ik_path} "
                f"samples={sample_start + 1}..{sample_end} "
                f"task_num={task_num} window_size={window_size} "
                f"num_solutions={database.num_solutions} "
                f"candidate_id_base={candidate_id_base}"
            )
            for sample_index in range(sample_start, sample_end):
                points = _sample_points(dataset, sample_index=sample_index, task_num=task_num)
                if dataset.has_initial_joint_positions:
                    start_q = dataset.initial_joint_positions(sample_index)
                elif explicit_start_q is not None:
                    start_q = explicit_start_q
                else:
                    raise RuntimeError(
                        "Dataset has no initial joint positions. Pass --start-q q1,...,q7."
                    )

                sample_id = int(sample_index) + int(args.sample_id_base)
                sample_rows = _select_rows_for_sample(
                    selector=selector,
                    points=points,
                    sample_id=sample_id,
                    start_q=start_q,
                    start_id=int(args.start_id),
                    candidate_id_base=candidate_id_base,
                    window_size=window_size,
                )
                rows.extend(sample_rows)
                if bool(args.validate_with_pilz):
                    if ctx is None or joint_planner is None:
                        raise RuntimeError("Pilz validation requested but planner is unavailable")
                    validation_rows.extend(
                        _validate_sample_with_pilz(
                            ctx=ctx,
                            planner=joint_planner,
                            database=database,
                            points=points,
                            sample_rows=sample_rows,
                            sample_index=sample_index,
                            sample_id=sample_id,
                            start_q=start_q,
                            candidate_id_base=candidate_id_base,
                            interpolation_steps=int(args.interpolation_steps),
                            window_size=window_size,
                            result_recorder=result_recorder,
                            fail_on_planning_error=bool(args.fail_on_validation_planning_error),
                        )
                    )
                if (
                    sample_index == sample_start
                    or sample_index + 1 == sample_end
                    or (sample_index + 1 - sample_start) % 10 == 0
                ):
                    print(
                        "[select] "
                        f"sample {sample_index + 1}/{sample_end} done "
                        f"rows={len(rows)}"
                    )

            if isinstance(selector, PilzDatabaseFutureWindowIK):
                print(
                    "[select] pilz edge stats: "
                    f"calls={selector.pilz_edge_calls} "
                    f"failed={selector.pilz_failed_edges} "
                    f"collision={selector.pilz_collision_edges}"
                )

        _write_rows(output_csv, rows, window_size=window_size)
        print(f"[select] wrote {output_csv} rows={len(rows)}")
        if bool(args.validate_with_pilz):
            validation_csv_raw = str(args.validation_csv).strip()
            if not validation_csv_raw:
                validation_csv_raw = f"future_window_ik_ws{window_size}_pilz_validation.csv"
            validation_csv = Path(validation_csv_raw).expanduser()
            _write_validation_csv(validation_csv, validation_rows)
            print(f"[select] wrote {validation_csv} rows={len(validation_rows)}")
            if result_recorder is not None:
                print(f"[select] wrote {result_recorder.path}")
        return 0
    finally:
        if result_recorder is not None:
            try:
                result_recorder.close()
            except Exception:
                pass
        if ctx is not None and ctx.moveit_py is not None:
            try:
                ctx.moveit_py.shutdown()
            except Exception:
                pass
        if rclpy is not None:
            try:
                rclpy.shutdown()
            except Exception:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
