#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate a FutureWindowIK self-collision risk dataset from IK candidates.

The output follows the design in ``self_collision_risk_dataset_design.md``:

  - /edge_collision_dataset
  - /candidate_collision_probability

For every adjacent task-point pair, the script plans every IK-to-IK edge with
Pilz PTP and records whether the endpoint states or interpolated execution path
self-collide. Candidate probabilities can optionally be computed from the edge
table by counting collision-free paths with a small dynamic program; no
path-level table is materialized.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Sequence

import numpy as np


def _ensure_local_imports() -> None:
    root = Path(__file__).resolve().parents[1]
    package_src = root / "src" / "future_window_ik"
    script_dir = Path(__file__).resolve().parent
    for path in (package_src, script_dir):
        if path.exists():
            sys.path.insert(0, str(path))


_ensure_local_imports()

from future_window_ik.collision_result_recorder import (  # noqa: E402
    _path_has_self_collision,
    _state_self_colliding,
)
from future_window_ik.dataset import TaskPointDataset  # noqa: E402
from future_window_ik.planning import JointTargetPlanner, JointPlanResult  # noqa: E402
from future_window_ik.robot_context import RobotContext, load_robot_context  # noqa: E402


DEFAULT_WINDOW_SIZE = 3
DEFAULT_NUM_SOLUTIONS = 200
EDGE_DATASET = "edge_collision_dataset"
PROBABILITY_DATASET = "candidate_collision_probability"
UNWRITTEN_EDGE_STATUS = np.uint8(255)


def _progress_bar(done: int, total: int, *, width: int = 30) -> str:
    total_int = max(0, int(total))
    done_int = min(max(0, int(done)), total_int)
    if total_int <= 0:
        return "[{}]   0.00% (0/0)".format("-" * max(1, int(width)))
    ratio = float(done_int) / float(total_int)
    filled = int(round(max(1, int(width)) * ratio))
    filled = min(max(0, filled), max(1, int(width)))
    bar = "#" * filled + "-" * (max(1, int(width)) - filled)
    return f"[{bar}] {ratio * 100.0:6.2f}% ({done_int}/{total_int})"


def _progress(message: str) -> None:
    text = "[self_collision] " + str(message)
    print(text, file=sys.stderr, flush=True)


def _workspace_parent() -> Path:
    return Path(__file__).resolve().parents[2]


def _default_data_file(name: str) -> str:
    return str(_workspace_parent() / name)


def _edge_dtype() -> np.dtype:
    return np.dtype(
        [
            ("sample_id", np.int32),
            ("from_task_point_id", np.int32),
            ("to_task_point_id", np.int32),
            ("from_ik_id", np.int32),
            ("to_ik_id", np.int32),
            ("edge_collision_status", np.uint8),
        ]
    )


def _probability_dtype() -> np.dtype:
    return np.dtype(
        [
            ("sample_id", np.int32),
            ("task_point_id", np.int32),
            ("current_ik_id", np.int32),
            ("num_total_paths", np.int64),
            ("num_collision_paths", np.int64),
            ("collision_probability", np.float64),
        ]
    )


@dataclass(frozen=True)
class GenerationShape:
    sample_start_index: int
    sample_end_index: int
    task_num: int
    window_size: int
    num_solutions: int
    sample_id_base: int
    candidate_id_base: int
    interpolation_steps: int
    planning_failure_policy: str
    invalid_candidate_policy: str
    unknown_state_policy: str

    @property
    def sample_count(self) -> int:
        return int(self.sample_end_index) - int(self.sample_start_index)

    @property
    def edge_pair_count_per_sample(self) -> int:
        return int(self.task_num) - 1

    @property
    def candidate_task_count_per_sample(self) -> int:
        return int(self.task_num) - int(self.window_size)

    @property
    def edge_rows_per_pair(self) -> int:
        return int(self.num_solutions) * int(self.num_solutions)

    @property
    def edge_row_count(self) -> int:
        return (
            int(self.sample_count)
            * int(self.edge_pair_count_per_sample)
            * int(self.edge_rows_per_pair)
        )

    @property
    def probability_row_count(self) -> int:
        return (
            int(self.sample_count)
            * int(self.candidate_task_count_per_sample)
            * int(self.num_solutions)
        )

    def attrs(self) -> dict[str, int | str]:
        return {
            "sample_start_index": int(self.sample_start_index),
            "sample_end_index": int(self.sample_end_index),
            "task_num": int(self.task_num),
            "window_size": int(self.window_size),
            "num_solutions": int(self.num_solutions),
            "sample_id_base": int(self.sample_id_base),
            "candidate_id_base": int(self.candidate_id_base),
            "interpolation_steps": int(self.interpolation_steps),
            "planning_failure_policy": str(self.planning_failure_policy),
            "invalid_candidate_policy": str(self.invalid_candidate_policy),
            "unknown_state_policy": str(self.unknown_state_policy),
        }


@dataclass
class EdgePairStats:
    invalid_edges: int = 0
    endpoint_collision_edges: int = 0
    plan_calls: int = 0
    planning_failures: int = 0
    path_collision_edges: int = 0
    free_edges: int = 0

    @property
    def collision_edges(self) -> int:
        return int(
            self.invalid_edges
            + self.endpoint_collision_edges
            + self.planning_failures
            + self.path_collision_edges
        )


class IKSolutionH5:
    dataset_name = "ik_solutions"

    def __init__(self, path: str | Path, *, num_solutions: int) -> None:
        try:
            import h5py  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "This script requires h5py. Run it from the ROS/colcon Python "
                "environment or install python3-h5py."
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
        self.num_solutions = int(requested)
        self.index_base = int(self._dataset.attrs.get("index_base", 0))

    def close(self) -> None:
        self._h5.close()

    def __enter__(self) -> "IKSolutionH5":
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    @property
    def sample_count(self) -> int:
        return int(self._dataset.shape[0])

    @property
    def task_point_count(self) -> int:
        return int(self._dataset.shape[1])

    def joint_matrix(self, *, sample_index: int, task_point_index: int) -> np.ndarray:
        self._check_index(sample_index, task_point_index)
        return np.asarray(
            self._dataset[
                int(sample_index),
                int(task_point_index),
                : self.num_solutions,
                :,
            ],
            dtype=float,
        )

    def _check_index(self, sample_index: int, task_point_index: int) -> None:
        if int(sample_index) < 0 or int(sample_index) >= self.sample_count:
            raise IndexError(f"sample_index={sample_index} outside [0, {self.sample_count})")
        if int(task_point_index) < 0 or int(task_point_index) >= self.task_point_count:
            raise IndexError(
                f"task_point_index={task_point_index} outside [0, {self.task_point_count})"
            )


class EdgeCollisionEvaluator:
    def __init__(
        self,
        *,
        ctx: RobotContext,
        planner: JointTargetPlanner,
        interpolation_steps: int,
        planning_failure_policy: str,
        invalid_candidate_policy: str,
        unknown_state_policy: str,
        progress_interval_s: float,
    ) -> None:
        self.ctx = ctx
        self.planner = planner
        self.interpolation_steps = int(interpolation_steps)
        self.planning_failure_policy = str(planning_failure_policy)
        self.invalid_candidate_policy = str(invalid_candidate_policy)
        self.unknown_state_policy = str(unknown_state_policy)
        self.progress_interval_s = max(0.0, float(progress_interval_s))
        self._state_collision_cache: dict[tuple[int, int, int], bool] = {}
        self._last_progress_s = perf_counter()

    def valid_candidate_mask(self, q: np.ndarray) -> np.ndarray:
        arr = np.asarray(q, dtype=float)
        finite = np.all(np.isfinite(arr), axis=1)
        lower = np.asarray(self.ctx.lower_bounds, dtype=float).reshape((1, -1))
        upper = np.asarray(self.ctx.upper_bounds, dtype=float).reshape((1, -1))
        within_limits = np.all((arr >= lower - 1e-9) & (arr <= upper + 1e-9), axis=1)
        return np.asarray(finite & within_limits, dtype=bool)

    def state_self_colliding(
        self,
        *,
        sample_index: int,
        task_point_index: int,
        ik_index: int,
        q: Sequence[float],
    ) -> bool:
        key = (int(sample_index), int(task_point_index), int(ik_index))
        if key in self._state_collision_cache:
            return bool(self._state_collision_cache[key])

        flag = _state_self_colliding(self.ctx, q)
        if flag is None:
            if self.unknown_state_policy == "collision":
                value = True
            else:
                raise RuntimeError(
                    "Self-collision checker returned unknown for "
                    f"sample_index={sample_index} task_point_index={task_point_index} "
                    f"ik_index={ik_index}. Use --unknown-state-policy collision "
                    "to mark these states as colliding."
                )
        else:
            value = bool(flag)
        self._state_collision_cache[key] = bool(value)
        return bool(value)

    def plan_edge_status(
        self,
        *,
        q_from: Sequence[float],
        q_to: Sequence[float],
        sample_index: int,
        from_task_point_index: int,
        to_task_point_index: int,
        from_ik_index: int,
        to_ik_index: int,
        stats: EdgePairStats,
    ) -> np.uint8:
        stats.plan_calls += 1
        plan = self.planner.plan(q_from, q_to)
        if plan.status != "ok" or not np.isfinite(float(plan.trajectory_time_s)):
            stats.planning_failures += 1
            if self.planning_failure_policy == "error":
                raise RuntimeError(
                    "Pilz PTP planning failed for "
                    f"sample_index={sample_index} "
                    f"{from_task_point_index}:{from_ik_index} -> "
                    f"{to_task_point_index}:{to_ik_index}: {plan.note}"
                )
            return np.uint8(1 if self.planning_failure_policy == "collision" else 0)

        if self._plan_path_has_collision(
            plan=plan,
            q_from=q_from,
            q_to=q_to,
        ):
            stats.path_collision_edges += 1
            return np.uint8(1)

        stats.free_edges += 1
        return np.uint8(0)

    def _plan_path_has_collision(
        self,
        *,
        plan: JointPlanResult,
        q_from: Sequence[float],
        q_to: Sequence[float],
    ) -> bool:
        return bool(
            _path_has_self_collision(
                ctx=self.ctx,
                plan=plan,
                start_q=q_from,
                goal_q=q_to,
                interpolation_steps=self.interpolation_steps,
            )
        )

    def should_report_progress(self) -> bool:
        if self.progress_interval_s <= 0.0:
            return False
        now = perf_counter()
        if now - self._last_progress_s < self.progress_interval_s:
            return False
        self._last_progress_s = now
        return True


def _h5_kwargs(compression: str, chunk_rows: int) -> dict[str, object]:
    kwargs: dict[str, object] = {"chunks": (max(1, int(chunk_rows)),)}
    if compression != "none":
        kwargs["compression"] = str(compression)
    return kwargs


def _write_common_attrs(dataset: object, shape: GenerationShape) -> None:
    attrs = getattr(dataset, "attrs")
    for key, value in shape.attrs().items():
        attrs[key] = value


def _create_output_h5(
    *,
    path: Path,
    shape: GenerationShape,
    compression: str,
) -> object:
    try:
        import h5py  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError("Output generation requires h5py.") from exc

    path.parent.mkdir(parents=True, exist_ok=True)
    h5 = h5py.File(str(path), "w")
    edge_fill = np.zeros((), dtype=_edge_dtype())
    edge_fill["edge_collision_status"] = UNWRITTEN_EDGE_STATUS
    edge_ds = h5.create_dataset(
        EDGE_DATASET,
        shape=(shape.edge_row_count,),
        dtype=_edge_dtype(),
        fillvalue=edge_fill,
        **_h5_kwargs(compression, shape.edge_rows_per_pair),
    )
    edge_ds.attrs["fields"] = (
        "sample_id,from_task_point_id,to_task_point_id,"
        "from_ik_id,to_ik_id,edge_collision_status"
    )
    edge_ds.attrs["row_order"] = (
        "sample_index,from_task_point_id,from_ik_id,to_ik_id "
        "within the configured sample/task span"
    )
    edge_ds.attrs["edge_collision_status_values"] = "0=free,1=collision,255=unwritten"
    _write_common_attrs(edge_ds, shape)

    prob_fill = np.zeros((), dtype=_probability_dtype())
    prob_fill["collision_probability"] = np.nan
    prob_ds = h5.create_dataset(
        PROBABILITY_DATASET,
        shape=(shape.probability_row_count,),
        dtype=_probability_dtype(),
        fillvalue=prob_fill,
        **_h5_kwargs(compression, max(1, shape.num_solutions)),
    )
    prob_ds.attrs["fields"] = (
        "sample_id,task_point_id,current_ik_id,"
        "num_total_paths,num_collision_paths,collision_probability"
    )
    prob_ds.attrs["row_order"] = (
        "sample_index,task_point_id,current_ik_id within the configured sample/task span"
    )
    _write_common_attrs(prob_ds, shape)

    for key, value in shape.attrs().items():
        h5.attrs[key] = value
    h5.attrs["edge_dataset"] = EDGE_DATASET
    h5.attrs["candidate_probability_dataset"] = PROBABILITY_DATASET
    h5.flush()
    return h5


def _validate_existing_h5(h5: object, shape: GenerationShape) -> None:
    if EDGE_DATASET not in h5 or PROBABILITY_DATASET not in h5:
        raise RuntimeError(
            f"Existing output must contain /{EDGE_DATASET} and /{PROBABILITY_DATASET}"
        )
    edge_ds = h5[EDGE_DATASET]
    prob_ds = h5[PROBABILITY_DATASET]
    if tuple(edge_ds.shape) != (shape.edge_row_count,):
        raise RuntimeError(
            f"/{EDGE_DATASET} shape mismatch: got {edge_ds.shape}, "
            f"expected {(shape.edge_row_count,)}"
        )
    if tuple(prob_ds.shape) != (shape.probability_row_count,):
        raise RuntimeError(
            f"/{PROBABILITY_DATASET} shape mismatch: got {prob_ds.shape}, "
            f"expected {(shape.probability_row_count,)}"
        )
    if np.dtype(edge_ds.dtype) != _edge_dtype():
        raise RuntimeError(f"/{EDGE_DATASET} dtype mismatch: got {edge_ds.dtype}")
    if np.dtype(prob_ds.dtype) != _probability_dtype():
        raise RuntimeError(f"/{PROBABILITY_DATASET} dtype mismatch: got {prob_ds.dtype}")

    for key, expected in shape.attrs().items():
        actual = h5.attrs.get(key, None)
        if str(actual) != str(expected):
            raise RuntimeError(
                f"Existing output attribute {key!r}={actual!r} does not match "
                f"requested value {expected!r}. Use --overwrite to start over."
            )


def _open_output_h5(
    *,
    path: Path,
    shape: GenerationShape,
    compression: str,
    overwrite: bool,
    allow_existing: bool,
) -> object:
    try:
        import h5py  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError("Output generation requires h5py.") from exc

    if path.exists():
        if overwrite:
            return _create_output_h5(path=path, shape=shape, compression=compression)
        if not allow_existing:
            raise FileExistsError(
                f"{path} already exists. Use --resume to continue it or --overwrite to replace it."
            )
        h5 = h5py.File(str(path), "r+")
        _validate_existing_h5(h5, shape)
        return h5
    if allow_existing and not overwrite:
        raise FileNotFoundError(str(path))
    return _create_output_h5(path=path, shape=shape, compression=compression)


def _edge_offset(shape: GenerationShape, *, sample_rel: int, from_task_point_index: int) -> int:
    pair_index = int(from_task_point_index)
    return (
        (int(sample_rel) * int(shape.edge_pair_count_per_sample) + pair_index)
        * int(shape.edge_rows_per_pair)
    )


def _probability_offset(
    shape: GenerationShape,
    *,
    sample_rel: int,
    task_point_index: int,
) -> int:
    return (
        (int(sample_rel) * int(shape.candidate_task_count_per_sample) + int(task_point_index))
        * int(shape.num_solutions)
    )


def _edge_pair_is_complete(edge_ds: object, *, offset: int, row_count: int) -> bool:
    rows = np.asarray(edge_ds[int(offset) : int(offset) + int(row_count)])
    if rows.shape[0] != int(row_count):
        return False
    statuses = np.asarray(rows["edge_collision_status"], dtype=np.uint8)
    return bool(np.all(statuses <= np.uint8(1)))


def _probability_rows_complete(prob_ds: object, *, offset: int, row_count: int) -> bool:
    rows = np.asarray(prob_ds[int(offset) : int(offset) + int(row_count)])
    if rows.shape[0] != int(row_count):
        return False
    probabilities = np.asarray(rows["collision_probability"], dtype=float)
    totals = np.asarray(rows["num_total_paths"], dtype=np.int64)
    return bool(np.all(np.isfinite(probabilities)) and np.all(totals > 0))


def _validate_candidates_or_policy(
    *,
    valid_from: np.ndarray,
    valid_to: np.ndarray,
    sample_index: int,
    from_task: int,
    invalid_candidate_policy: str,
) -> None:
    if invalid_candidate_policy != "error":
        return
    bad_from = int(valid_from.size - np.count_nonzero(valid_from))
    bad_to = int(valid_to.size - np.count_nonzero(valid_to))
    if bad_from or bad_to:
        raise RuntimeError(
            "IK database contains non-finite or out-of-limit candidates at "
            f"sample_index={sample_index}, task_pair={from_task}->{from_task + 1}: "
            f"bad_from={bad_from}, bad_to={bad_to}. Use "
            "--invalid-candidate-policy collision to mark those edges as colliding."
        )


def _build_edge_rows(
    *,
    shape: GenerationShape,
    sample_id: int,
    from_task: int,
    statuses: np.ndarray,
) -> np.ndarray:
    num = int(shape.num_solutions)
    rows = np.empty(num * num, dtype=_edge_dtype())
    ik_ids = np.arange(num, dtype=np.int32) + np.int32(shape.candidate_id_base)
    rows["sample_id"] = np.int32(sample_id)
    rows["from_task_point_id"] = np.int32(from_task)
    rows["to_task_point_id"] = np.int32(from_task + 1)
    rows["from_ik_id"] = np.repeat(ik_ids, num)
    rows["to_ik_id"] = np.tile(ik_ids, num)
    rows["edge_collision_status"] = np.asarray(statuses, dtype=np.uint8).reshape(-1)
    return rows


def _evaluate_edge_pair(
    *,
    evaluator: EdgeCollisionEvaluator,
    shape: GenerationShape,
    q_from: np.ndarray,
    q_to: np.ndarray,
    sample_index: int,
    sample_id: int,
    from_task: int,
) -> tuple[np.ndarray, EdgePairStats]:
    num = int(shape.num_solutions)
    valid_from = evaluator.valid_candidate_mask(q_from)
    valid_to = evaluator.valid_candidate_mask(q_to)
    _validate_candidates_or_policy(
        valid_from=valid_from,
        valid_to=valid_to,
        sample_index=sample_index,
        from_task=from_task,
        invalid_candidate_policy=shape.invalid_candidate_policy,
    )

    stats = EdgePairStats()
    statuses = np.zeros((num, num), dtype=np.uint8)

    invalid_mask = np.logical_or(~valid_from[:, None], ~valid_to[None, :])
    if np.any(invalid_mask):
        if shape.invalid_candidate_policy == "collision":
            statuses[invalid_mask] = np.uint8(1)
            stats.invalid_edges = int(np.count_nonzero(invalid_mask))
        elif shape.invalid_candidate_policy == "free":
            stats.invalid_edges = int(np.count_nonzero(invalid_mask))

    from_state_colliding = np.zeros(num, dtype=bool)
    to_state_colliding = np.zeros(num, dtype=bool)
    for ik_index in np.flatnonzero(valid_from):
        from_state_colliding[int(ik_index)] = evaluator.state_self_colliding(
            sample_index=sample_index,
            task_point_index=from_task,
            ik_index=int(ik_index),
            q=q_from[int(ik_index), :],
        )
    for ik_index in np.flatnonzero(valid_to):
        to_state_colliding[int(ik_index)] = evaluator.state_self_colliding(
            sample_index=sample_index,
            task_point_index=from_task + 1,
            ik_index=int(ik_index),
            q=q_to[int(ik_index), :],
        )

    endpoint_mask = np.logical_and(
        ~invalid_mask,
        np.logical_or(from_state_colliding[:, None], to_state_colliding[None, :]),
    )
    if np.any(endpoint_mask):
        statuses[endpoint_mask] = np.uint8(1)
        stats.endpoint_collision_edges = int(np.count_nonzero(endpoint_mask))

    plan_from_indices = np.flatnonzero(valid_from & ~from_state_colliding)
    plan_to_indices = np.flatnonzero(valid_to & ~to_state_colliding)
    pair_started = perf_counter()
    for from_ik in plan_from_indices:
        from_idx = int(from_ik)
        for to_ik in plan_to_indices:
            to_idx = int(to_ik)
            if statuses[from_idx, to_idx] != np.uint8(0):
                continue
            statuses[from_idx, to_idx] = evaluator.plan_edge_status(
                q_from=q_from[from_idx, :],
                q_to=q_to[to_idx, :],
                sample_index=sample_index,
                from_task_point_index=from_task,
                to_task_point_index=from_task + 1,
                from_ik_index=from_idx,
                to_ik_index=to_idx,
                stats=stats,
            )
        if evaluator.should_report_progress():
            elapsed = perf_counter() - pair_started
            _progress(
                f"sample={sample_index} task_pair={from_task}->{from_task + 1} "
                f"pair_progress={_progress_bar(from_idx + 1, num, width=18)} "
                f"plan_calls={stats.plan_calls} "
                f"elapsed={elapsed:.1f}s"
            )

    return (
        _build_edge_rows(
            shape=shape,
            sample_id=sample_id,
            from_task=from_task,
            statuses=statuses,
        ),
        stats,
    )


def _edge_status_matrix(
    edge_ds: object,
    *,
    shape: GenerationShape,
    sample_rel: int,
    from_task: int,
) -> np.ndarray:
    offset = _edge_offset(shape, sample_rel=sample_rel, from_task_point_index=from_task)
    rows = np.asarray(edge_ds[offset : offset + shape.edge_rows_per_pair])
    statuses = np.asarray(rows["edge_collision_status"], dtype=np.uint8)
    if statuses.shape[0] != int(shape.edge_rows_per_pair):
        raise RuntimeError(f"Could not read complete edge rows for task_pair={from_task}")
    if np.any(statuses > np.uint8(1)):
        raise RuntimeError(
            f"Edge rows for sample_rel={sample_rel}, task_pair={from_task}->{from_task + 1} "
            "are incomplete; generate edges before probabilities."
        )
    return statuses.reshape((shape.num_solutions, shape.num_solutions))


def _collision_counts_for_window(
    *,
    edge_matrices: Sequence[np.ndarray],
    num_solutions: int,
    window_size: int,
) -> tuple[int, np.ndarray]:
    total_paths = int(num_solutions) ** int(window_size)
    if total_paths > np.iinfo(np.int64).max:
        raise OverflowError(f"num_total_paths={total_paths} exceeds int64")

    free_counts = np.ones(int(num_solutions), dtype=np.int64)
    for edge_status in reversed(list(edge_matrices)):
        free = np.asarray(edge_status == np.uint8(0), dtype=np.int64)
        free_counts = free @ free_counts
    collision_counts = np.int64(total_paths) - free_counts
    return int(total_paths), np.asarray(collision_counts, dtype=np.int64)


def _build_probability_rows(
    *,
    shape: GenerationShape,
    sample_id: int,
    task_point_index: int,
    total_paths: int,
    collision_counts: np.ndarray,
) -> np.ndarray:
    num = int(shape.num_solutions)
    rows = np.empty(num, dtype=_probability_dtype())
    rows["sample_id"] = np.int32(sample_id)
    rows["task_point_id"] = np.int32(task_point_index)
    rows["current_ik_id"] = np.arange(num, dtype=np.int32) + np.int32(shape.candidate_id_base)
    rows["num_total_paths"] = np.int64(total_paths)
    rows["num_collision_paths"] = np.asarray(collision_counts, dtype=np.int64)
    rows["collision_probability"] = np.asarray(collision_counts, dtype=float) / float(total_paths)
    return rows


def _compute_probability_rows_for_task(
    *,
    edge_ds: object,
    shape: GenerationShape,
    sample_rel: int,
    sample_id: int,
    task_point_index: int,
) -> np.ndarray:
    edge_matrices = [
        _edge_status_matrix(
            edge_ds,
            shape=shape,
            sample_rel=sample_rel,
            from_task=task_point_index + edge_offset,
        )
        for edge_offset in range(int(shape.window_size))
    ]
    total_paths, collision_counts = _collision_counts_for_window(
        edge_matrices=edge_matrices,
        num_solutions=int(shape.num_solutions),
        window_size=int(shape.window_size),
    )
    return _build_probability_rows(
        shape=shape,
        sample_id=sample_id,
        task_point_index=task_point_index,
        total_paths=total_paths,
        collision_counts=collision_counts,
    )


def _resolve_task_num(
    *,
    dataset: TaskPointDataset,
    database: IKSolutionH5,
    raw_task_num: int,
    window_size: int,
) -> int:
    max_task_num = min(int(dataset.points_per_sample), int(database.task_point_count))
    task_num = int(raw_task_num)
    if task_num <= 0:
        task_num = max_task_num
    if task_num > max_task_num:
        raise ValueError(
            f"task_num={task_num} exceeds available task points: "
            f"dataset={dataset.points_per_sample}, ik_database={database.task_point_count}"
        )
    if task_num < int(window_size) + 1:
        raise ValueError(
            f"task_num must be at least window_size + 1 = {int(window_size) + 1}, "
            f"got {task_num}"
        )
    return int(task_num)


def _resolve_sample_end(*, sample_count: int, sample_start: int, sample_limit: int) -> int:
    if int(sample_start) < 0 or int(sample_start) >= int(sample_count):
        raise ValueError(f"sample_start_index={sample_start} outside [0, {sample_count})")
    sample_end = int(sample_count)
    if int(sample_limit) > 0:
        sample_end = min(sample_end, int(sample_start) + int(sample_limit))
    if sample_end <= int(sample_start):
        raise ValueError("empty sample range")
    return int(sample_end)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Generate self_collision_ws3_200.h5 from task_point_dataset_200.h5 and "
            "ik_solutions_200.h5 using MoveIt + Pilz PTP edge checks."
        )
    )
    parser.add_argument(
        "--dataset-path",
        default=_default_data_file("task_point_dataset_200.h5"),
        help="Task-point HDF5 path used to validate sample/task dimensions.",
    )
    parser.add_argument(
        "--ik-solutions-h5",
        default=_default_data_file("ik_solutions_200.h5"),
        help="IK solution HDF5 path containing /ik_solutions.",
    )
    parser.add_argument(
        "--output-h5",
        default="",
        help=(
            "Output HDF5 path. Empty means "
            "../self_collision_ws{window_size}_{num_solutions}.h5 relative to this workspace."
        ),
    )
    parser.add_argument("--window-size", type=int, default=DEFAULT_WINDOW_SIZE)
    parser.add_argument("--task-num", type=int, default=0)
    parser.add_argument(
        "--sample-num",
        type=int,
        default=0,
        help=(
            "Read N samples from --sample-start/--sample-start-index. "
            "0 means disabled and --sample-limit is used."
        ),
    )
    parser.add_argument(
        "--sample-start",
        type=int,
        default=None,
        help=(
            "Zero-based start sample index. Alias for --sample-start-index; "
            "takes precedence when set."
        ),
    )
    parser.add_argument("--sample-start-index", type=int, default=0)
    parser.add_argument("--sample-limit", type=int, default=0)
    parser.add_argument("--num-solutions", type=int, default=DEFAULT_NUM_SOLUTIONS)
    parser.add_argument(
        "--candidate-id-base",
        choices=("auto", "0", "1"),
        default="auto",
        help="Stored from_ik_id/to_ik_id/current_ik_id base. auto reads /ik_solutions attr.",
    )
    parser.add_argument(
        "--sample-id-base",
        type=int,
        default=0,
        help="Stored sample_id base. Default 0 matches the design document.",
    )
    parser.add_argument("--group", default="panda_arm")
    parser.add_argument("--tip-link", default="panda_link8")
    parser.add_argument("--interpolation-steps", type=int, default=6)
    parser.add_argument(
        "--stage",
        choices=("all", "edges", "probabilities"),
        default="edges",
        help=(
            "Run edge generation, probability aggregation, or both. Default: edges. "
            "Use --stage all or --with-probabilities to also write probabilities."
        ),
    )
    parser.add_argument(
        "--with-probabilities",
        action="store_true",
        help=(
            "Also aggregate /candidate_collision_probability after edge generation. "
            "Default is off."
        ),
    )
    parser.add_argument(
        "--planning-failure-policy",
        choices=("collision", "free", "error"),
        default="collision",
        help="How to encode Pilz planning failure in edge_collision_status.",
    )
    parser.add_argument(
        "--invalid-candidate-policy",
        choices=("collision", "free", "error"),
        default="collision",
        help="How to encode NaN/out-of-limit IK candidates.",
    )
    parser.add_argument(
        "--unknown-state-policy",
        choices=("collision", "error"),
        default="error",
        help="How to handle an unavailable self-collision answer for a RobotState.",
    )
    parser.add_argument(
        "--compression",
        choices=("none", "lzf", "gzip"),
        default="lzf",
        help="HDF5 compression for output datasets.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--recompute-probabilities",
        action="store_true",
        help="Rewrite probability rows even when they already look complete.",
    )
    parser.add_argument(
        "--progress-interval-s",
        type=float,
        default=30.0,
        help="Seconds between in-pair progress messages. 0 disables them.",
    )
    return parser


def _shape_from_args(
    *,
    args: argparse.Namespace,
    dataset: TaskPointDataset,
    database: IKSolutionH5,
) -> GenerationShape:
    window_size = int(args.window_size)
    if window_size <= 0:
        raise ValueError(f"window_size must be positive, got {window_size}")
    if int(args.num_solutions) <= 0:
        raise ValueError(f"num_solutions must be positive, got {args.num_solutions}")
    if dataset.sample_count != database.sample_count:
        raise ValueError(
            f"sample count mismatch: dataset={dataset.sample_count}, "
            f"ik_database={database.sample_count}"
        )

    task_num = _resolve_task_num(
        dataset=dataset,
        database=database,
        raw_task_num=int(args.task_num),
        window_size=window_size,
    )
    sample_num = int(args.sample_num)
    if sample_num < 0:
        raise ValueError(f"sample_num must be non-negative, got {sample_num}")
    sample_start = (
        int(args.sample_start)
        if args.sample_start is not None
        else int(args.sample_start_index)
    )
    if sample_num > 0:
        sample_limit = sample_num
    else:
        sample_limit = int(args.sample_limit)
    sample_end = _resolve_sample_end(
        sample_count=dataset.sample_count,
        sample_start=sample_start,
        sample_limit=sample_limit,
    )
    candidate_id_base = (
        int(database.index_base)
        if str(args.candidate_id_base) == "auto"
        else int(args.candidate_id_base)
    )
    return GenerationShape(
        sample_start_index=sample_start,
        sample_end_index=sample_end,
        task_num=task_num,
        window_size=window_size,
        num_solutions=int(database.num_solutions),
        sample_id_base=int(args.sample_id_base),
        candidate_id_base=int(candidate_id_base),
        interpolation_steps=int(args.interpolation_steps),
        planning_failure_policy=str(args.planning_failure_policy),
        invalid_candidate_policy=str(args.invalid_candidate_policy),
        unknown_state_policy=str(args.unknown_state_policy),
    )


def _output_path_from_args(args: argparse.Namespace) -> Path:
    raw = str(args.output_h5).strip()
    if raw:
        return Path(raw).expanduser()
    return _workspace_parent() / (
        f"self_collision_ws{int(args.window_size)}_{int(args.num_solutions)}.h5"
    )


def _generate_edges(
    *,
    h5: object,
    shape: GenerationShape,
    database: IKSolutionH5,
    evaluator: EdgeCollisionEvaluator,
    resume: bool,
) -> None:
    edge_ds = h5[EDGE_DATASET]
    total_pairs = int(shape.sample_count) * int(shape.edge_pair_count_per_sample)
    completed_pairs = 0
    _progress(f"edge_progress={_progress_bar(completed_pairs, total_pairs)}")
    for sample_index in range(int(shape.sample_start_index), int(shape.sample_end_index)):
        sample_rel = int(sample_index) - int(shape.sample_start_index)
        sample_id = int(sample_index) + int(shape.sample_id_base)
        for from_task in range(int(shape.edge_pair_count_per_sample)):
            pair_number = sample_rel * int(shape.edge_pair_count_per_sample) + int(from_task) + 1
            offset = _edge_offset(
                shape,
                sample_rel=sample_rel,
                from_task_point_index=from_task,
            )
            if resume and _edge_pair_is_complete(
                edge_ds,
                offset=offset,
                row_count=shape.edge_rows_per_pair,
            ):
                completed_pairs += 1
                _progress(
                    f"edge_progress={_progress_bar(completed_pairs, total_pairs)} "
                    f"skip complete edge pair {pair_number}/{total_pairs}: "
                    f"sample={sample_index} task_pair={from_task}->{from_task + 1}"
                )
                continue

            started = perf_counter()
            q_from = database.joint_matrix(
                sample_index=sample_index,
                task_point_index=from_task,
            )
            q_to = database.joint_matrix(
                sample_index=sample_index,
                task_point_index=from_task + 1,
            )
            rows, stats = _evaluate_edge_pair(
                evaluator=evaluator,
                shape=shape,
                q_from=q_from,
                q_to=q_to,
                sample_index=sample_index,
                sample_id=sample_id,
                from_task=from_task,
            )
            edge_ds[offset : offset + shape.edge_rows_per_pair] = rows
            h5.flush()
            completed_pairs += 1
            elapsed = perf_counter() - started
            collision_edges = int(np.count_nonzero(rows["edge_collision_status"]))
            free_edges = int(rows.shape[0] - collision_edges)
            _progress(
                f"edge_progress={_progress_bar(completed_pairs, total_pairs)} "
                f"wrote edge pair {pair_number}/{total_pairs}: "
                f"sample={sample_index} task_pair={from_task}->{from_task + 1} "
                f"free={free_edges} collision={collision_edges} "
                f"invalid={stats.invalid_edges} endpoint_col={stats.endpoint_collision_edges} "
                f"path_col={stats.path_collision_edges} planning_fail={stats.planning_failures} "
                f"plan_calls={stats.plan_calls} elapsed={elapsed:.1f}s"
            )


def _generate_probabilities(
    *,
    h5: object,
    shape: GenerationShape,
    recompute: bool,
) -> None:
    edge_ds = h5[EDGE_DATASET]
    prob_ds = h5[PROBABILITY_DATASET]
    total_windows = int(shape.sample_count) * int(shape.candidate_task_count_per_sample)
    completed = 0
    _progress(f"probability_progress={_progress_bar(completed, total_windows)}")
    for sample_index in range(int(shape.sample_start_index), int(shape.sample_end_index)):
        sample_rel = int(sample_index) - int(shape.sample_start_index)
        sample_id = int(sample_index) + int(shape.sample_id_base)
        for task_point_index in range(int(shape.candidate_task_count_per_sample)):
            offset = _probability_offset(
                shape,
                sample_rel=sample_rel,
                task_point_index=task_point_index,
            )
            if not recompute and _probability_rows_complete(
                prob_ds,
                offset=offset,
                row_count=shape.num_solutions,
            ):
                completed += 1
                continue
            rows = _compute_probability_rows_for_task(
                edge_ds=edge_ds,
                shape=shape,
                sample_rel=sample_rel,
                sample_id=sample_id,
                task_point_index=task_point_index,
            )
            prob_ds[offset : offset + shape.num_solutions] = rows
            completed += 1
        h5.flush()
        _progress(
            f"probability_progress={_progress_bar(completed, total_windows)} "
            f"probabilities sample={sample_index} done "
            f"windows={completed}/{total_windows}"
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_arg_parser()
    args, unknown = parser.parse_known_args(argv)
    if unknown and "--ros-args" not in unknown:
        parser.error("unrecognized arguments: " + " ".join(str(value) for value in unknown))
    if bool(args.overwrite) and bool(args.resume):
        parser.error("--overwrite and --resume are mutually exclusive")
    if bool(args.with_probabilities):
        if str(args.stage) == "probabilities":
            parser.error("--with-probabilities cannot be combined with --stage probabilities")
        args.stage = "all"
    if str(args.stage) == "probabilities" and bool(args.overwrite):
        parser.error("--stage probabilities requires an existing edge dataset; do not use --overwrite")

    dataset_path = Path(args.dataset_path).expanduser()
    ik_path = Path(args.ik_solutions_h5).expanduser()
    output_path = _output_path_from_args(args)

    rclpy = None
    ctx: RobotContext | None = None
    try:
        with TaskPointDataset(dataset_path) as dataset, IKSolutionH5(
            ik_path,
            num_solutions=int(args.num_solutions),
        ) as database:
            shape = _shape_from_args(args=args, dataset=dataset, database=database)
            allow_existing = bool(args.resume or str(args.stage) == "probabilities")
            h5 = _open_output_h5(
                path=output_path,
                shape=shape,
                compression=str(args.compression),
                overwrite=bool(args.overwrite),
                allow_existing=allow_existing,
            )
            try:
                _progress(
                    f"stage={args.stage} dataset={dataset_path} ik_database={ik_path} "
                    f"output={output_path} samples={shape.sample_start_index}.."
                    f"{shape.sample_end_index - 1} task_num={shape.task_num} "
                    f"window_size={shape.window_size} num_solutions={shape.num_solutions} "
                    f"sample_id_base={shape.sample_id_base} "
                    f"candidate_id_base={shape.candidate_id_base}"
                )

                if str(args.stage) in {"all", "edges"}:
                    import rclpy as _rclpy  # type: ignore[import-not-found]

                    rclpy = _rclpy
                    rclpy.init()
                    ctx = load_robot_context(
                        node_name="future_window_ik_self_collision_dataset_moveit",
                        group=str(args.group),
                        tip_link=str(args.tip_link),
                        require_collision_checker=True,
                        enable_collision_checker=True,
                    )
                    evaluator = EdgeCollisionEvaluator(
                        ctx=ctx,
                        planner=JointTargetPlanner(ctx),
                        interpolation_steps=int(shape.interpolation_steps),
                        planning_failure_policy=str(shape.planning_failure_policy),
                        invalid_candidate_policy=str(shape.invalid_candidate_policy),
                        unknown_state_policy=str(shape.unknown_state_policy),
                        progress_interval_s=float(args.progress_interval_s),
                    )
                    _generate_edges(
                        h5=h5,
                        shape=shape,
                        database=database,
                        evaluator=evaluator,
                        resume=bool(args.resume),
                    )

                if str(args.stage) in {"all", "probabilities"}:
                    _generate_probabilities(
                        h5=h5,
                        shape=shape,
                        recompute=bool(args.recompute_probabilities),
                    )

                _progress(f"wrote {output_path}")
                return 0
            finally:
                h5.close()
    finally:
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
