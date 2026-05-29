from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Any, Sequence

import numpy as np

from future_window_ik.dataset import TaskPointDataset
from future_window_ik.future_window_ik import FutureWindowIK
from future_window_ik.planning import JointTargetPlanner
from future_window_ik.types import CandidateLayer, FutureWindowIKConfig, IKSolution, TaskPoint

from .edge_collision_predictor import EdgeCollisionPredictor, PathCollisionPrediction


@dataclass(frozen=True)
class TaskSample:
    sample_id: int
    sample_index: int
    initial_q: np.ndarray
    task_points: tuple[TaskPoint, ...]


@dataclass(frozen=True)
class RankedCandidatePath:
    total_cost_sec: float
    layer_indices: tuple[int, ...]
    q_path: tuple[np.ndarray, ...]
    solutions: tuple[IKSolution, ...]


@dataclass(frozen=True)
class _SuffixPath:
    cost_sec: float
    layer_indices: tuple[int, ...]


@dataclass
class _EdgeCollisionScreeningState:
    current: np.ndarray
    ranked_paths: Sequence[RankedCandidatePath]
    edge_limit: int
    edge_cache: OrderedDict[tuple[float, ...], PathCollisionPrediction] = field(
        default_factory=OrderedDict
    )
    blocked_first_indices: set[int] = field(default_factory=set)
    next_path_offset: int = 0
    num_collision_rejected: int = 0
    first_path_has_collision: bool = False
    accepted_count: int = 0


@dataclass(frozen=True)
class DecisionResult:
    chosen_q: np.ndarray | None
    chosen_path_rank: int
    decision_time_sec: float
    edge_collision_status: int
    num_collision_rejected: int
    step_status: str
    planning_result: Any | None = None
    trajectory_duration_sec: float = -1.0
    failure_reason: str = ""


@dataclass(frozen=True)
class ExecutionResult:
    trajectory_duration_sec: float
    execution_status: str
    planning_elapsed_sec: float
    final_joint_positions: np.ndarray
    note: str = ""
    trajectory_msg: Any | None = None


@dataclass(frozen=True)
class StepRecord:
    sample_id: int
    task_point_id: int
    chosen_path_rank: int
    decision_time_sec: float
    execution_time_sec: float
    step_overlap_time_sec: float
    edge_collision_status: int
    num_collision_rejected: int
    step_status: str


@dataclass(frozen=True)
class SampleSummary:
    sample_id: int
    method: str
    mcc_mode: str
    num_task_points: int
    num_success_steps: int
    num_failed_steps: int
    sample_status: str
    total_decision_time_sec: float
    total_execution_time_sec: float
    total_pipeline_time_sec: float
    avg_decision_time_sec: float
    avg_execution_time_sec: float
    max_decision_time_sec: float
    max_execution_time_sec: float
    failed_task_point_id: int
    failure_reason: str


class IKGenerationError(RuntimeError):
    pass


class TaskStream:
    """Long-lived sample/task-point stream.

    A sample is materialized once before its step loop starts.  The returned
    TaskPoint IDs are globally unique across samples so a resident FWIK object
    cannot accidentally reuse a previous sample's cached point identity.
    """

    def __init__(
        self,
        dataset_path: str | Path,
        config: FutureWindowIKConfig,
        *,
        sample_start_index: int = 0,
        sample_limit: int = 0,
        num_task_points: int = 0,
        sample_id_base: int = 1,
    ) -> None:
        self.dataset_path = Path(dataset_path).expanduser()
        self.config = config
        self.dataset = TaskPointDataset(self.dataset_path)
        self.sample_start_index = int(sample_start_index)
        self.sample_limit = int(sample_limit)
        self.num_task_points = int(num_task_points)
        self.sample_id_base = int(sample_id_base)
        self._validate()

    def close(self) -> None:
        self.dataset.close()

    def __enter__(self) -> "TaskStream":
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    def iter_samples(self):
        sample_end = self._sample_end()
        for sample_index in range(self.sample_start_index, sample_end):
            yield self._load_sample(sample_index)

    @property
    def sample_end_index(self) -> int:
        return self._sample_end()

    @property
    def resolved_num_task_points(self) -> int:
        return self._resolved_num_task_points()

    def get_window(
        self,
        sample: TaskSample,
        step_id: int,
        window_size: int,
    ) -> tuple[TaskPoint, ...]:
        start = int(step_id)
        if start < 0 or start >= len(sample.task_points):
            raise IndexError(
                f"step_id={step_id} outside sample task point range "
                f"[0, {len(sample.task_points)})"
            )
        stop = min(len(sample.task_points), start + max(1, int(window_size)))
        return tuple(sample.task_points[start:stop])

    def get_task_point(self, sample: TaskSample, step_id: int) -> TaskPoint:
        index = int(step_id)
        if index < 0 or index >= len(sample.task_points):
            raise IndexError(
                f"step_id={step_id} outside sample task point range "
                f"[0, {len(sample.task_points)})"
            )
        return sample.task_points[index]

    def _validate(self) -> None:
        if self.sample_start_index < 0 or self.sample_start_index >= self.dataset.sample_count:
            raise ValueError(
                f"sample_start_index={self.sample_start_index} outside "
                f"[0, {self.dataset.sample_count})"
            )
        if not self.dataset.has_initial_joint_positions:
            raise RuntimeError(
                "TaskStream requires initial_joint_positions in the dataset; "
                "the streaming pipeline starts from each sample initial_q."
            )
        requested_points = self._resolved_num_task_points()
        if requested_points <= 0 or requested_points > self.dataset.points_per_sample:
            raise ValueError(
                f"num_task_points must be in [1, {self.dataset.points_per_sample}], "
                f"got {requested_points}"
            )

    def _sample_end(self) -> int:
        if self.sample_limit > 0:
            return min(
                self.dataset.sample_count,
                self.sample_start_index + self.sample_limit,
            )
        return self.dataset.sample_count

    def _resolved_num_task_points(self) -> int:
        if self.num_task_points > 0:
            return self.num_task_points
        return int(self.dataset.points_per_sample)

    def _load_sample(self, sample_index: int) -> TaskSample:
        num_points = self._resolved_num_task_points()
        poses = np.asarray(self.dataset.poses(sample_index)[:num_points, :], dtype=float)
        names = list(self.dataset.names(sample_index))
        initial_q = np.asarray(self.dataset.initial_joint_positions(sample_index), dtype=float)

        stride = max(int(self.dataset.points_per_sample), int(num_points), 50)
        point_id_base = int(sample_index) * stride
        task_points: list[TaskPoint] = []
        for local_index, pose in enumerate(poses):
            name = names[local_index] if local_index < len(names) else f"p{local_index + 1:02d}"
            task_points.append(
                TaskPoint(
                    point_id=point_id_base + int(local_index),
                    pose_xyzw=np.asarray(pose, dtype=float).tolist(),
                    name=f"s{sample_index + 1:03d}_{name}",
                    sample_index=int(sample_index),
                    task_point_index=int(local_index),
                )
            )
        return TaskSample(
            sample_id=int(sample_index) + int(self.sample_id_base),
            sample_index=int(sample_index),
            initial_q=initial_q,
            task_points=tuple(task_points),
        )


class FWIKDecisionStream:
    """Resident FutureWindowIK decision stream.

    This stream calls the runtime IK solver for uncached task points in the
    current lookahead window.  It never reads a precomputed IK dataset.  The
    wall-clock timing around decide() therefore includes IK generation, path
    ranking, and edge-collision screening.
    """

    def __init__(
        self,
        config: FutureWindowIKConfig,
        ik_solver: FutureWindowIK,
        edge_collision_predictor: EdgeCollisionPredictor | None = None,
        pilz_planner: JointTargetPlanner | None = None,
        robot_model: Any | None = None,
        planning_scene: Any | None = None,
        logger: Any | None = None,
        edge_collision_prefill_paths: int = 1,
        edge_collision_chunk_paths: int = 8,
        edge_collision_cache_max_edges: int = 50000,
        col_win_size: int = 2,
    ) -> None:
        self.config = config
        self.ik_solver = ik_solver
        self.edge_collision_predictor = edge_collision_predictor
        self.pilz_planner = pilz_planner
        self.robot_model = robot_model
        self.planning_scene = planning_scene
        self.logger = logger
        self.edge_collision_prefill_paths = max(1, int(edge_collision_prefill_paths))
        self.edge_collision_chunk_paths = max(1, int(edge_collision_chunk_paths))
        self.edge_collision_cache_max_edges = int(edge_collision_cache_max_edges)
        self.col_win_size = self._validate_col_win_size(col_win_size)
        self._edge_collision_cache_sample_id: int | None = None
        self._edge_collision_cache: OrderedDict[
            tuple[float, ...],
            PathCollisionPrediction,
        ] = OrderedDict()

    def decide(
        self,
        current_q: Sequence[float],
        window_points: Sequence[TaskPoint],
        sample_id: int,
        task_point_id: int,
    ) -> DecisionResult:
        start_time = perf_counter()
        num_collision_rejected = 0
        try:
            ranked_paths = self._rank_runtime_paths(current_q, window_points)
            if not ranked_paths:
                raise IKGenerationError("no ranked paths were produced")

            if self.edge_collision_predictor is not None and self.pilz_planner is not None:
                return self._choose_edge_screened_executable_path(
                    current_q=current_q,
                    ranked_paths=ranked_paths,
                    sample_id=sample_id,
                    task_point_id=task_point_id,
                    start_time=start_time,
                )

            candidate_paths, edge_collision_status, num_collision_rejected = (
                self._edge_collision_screened_paths(
                    current_q=current_q,
                    ranked_paths=ranked_paths,
                    sample_id=sample_id,
                    task_point_id=task_point_id,
                )
            )
            if not candidate_paths:
                return self._edge_collision_failure_result(
                    start_time=start_time,
                    edge_collision_status=edge_collision_status,
                    num_collision_rejected=num_collision_rejected,
                )
            return self._choose_executable_path(
                current_q=current_q,
                candidate_paths=candidate_paths,
                start_time=start_time,
                edge_collision_status=edge_collision_status,
                num_collision_rejected=num_collision_rejected,
            )
        except IKGenerationError as exc:
            return DecisionResult(
                chosen_q=None,
                chosen_path_rank=-1,
                decision_time_sec=float(perf_counter() - start_time),
                edge_collision_status=-1,
                num_collision_rejected=int(num_collision_rejected),
                step_status="failed_ik_generation",
                failure_reason=str(exc),
            )
        except Exception as exc:
            return DecisionResult(
                chosen_q=None,
                chosen_path_rank=-1,
                decision_time_sec=float(perf_counter() - start_time),
                edge_collision_status=-1,
                num_collision_rejected=int(num_collision_rejected),
                step_status="failed_unknown",
                failure_reason=str(exc),
            )

    def _make_edge_collision_screening_state(
        self,
        *,
        current_q: Sequence[float],
        ranked_paths: Sequence[RankedCandidatePath],
        sample_id: int,
        edge_limit: int | None = None,
        edge_cache: OrderedDict[tuple[float, ...], PathCollisionPrediction] | None = None,
    ) -> _EdgeCollisionScreeningState:
        return _EdgeCollisionScreeningState(
            current=np.asarray(current_q, dtype=float),
            ranked_paths=ranked_paths,
            edge_limit=int(self.col_win_size if edge_limit is None else edge_limit),
            edge_cache=(
                edge_cache
                if edge_cache is not None
                else self._edge_collision_cache_for_sample(sample_id)
            ),
        )

    def _edge_collision_cache_for_sample(
        self,
        sample_id: int,
    ) -> OrderedDict[tuple[float, ...], PathCollisionPrediction]:
        if self.edge_collision_cache_max_edges <= 0:
            return OrderedDict()

        normalized_sample_id = int(sample_id)
        if self._edge_collision_cache_sample_id != normalized_sample_id:
            self._edge_collision_cache.clear()
            self._edge_collision_cache_sample_id = normalized_sample_id
        return self._edge_collision_cache

    def _store_edge_collision_cache_prediction(
        self,
        edge_cache: OrderedDict[tuple[float, ...], PathCollisionPrediction],
        key: tuple[float, ...],
        prediction: PathCollisionPrediction,
        *,
        minimum_capacity: int = 0,
    ) -> None:
        edge_cache[key] = prediction
        edge_cache.move_to_end(key)
        self._trim_edge_collision_cache(edge_cache, minimum_capacity=minimum_capacity)

    def _trim_edge_collision_cache(
        self,
        edge_cache: OrderedDict[tuple[float, ...], PathCollisionPrediction],
        *,
        minimum_capacity: int = 0,
    ) -> None:
        if self.edge_collision_cache_max_edges <= 0:
            return

        target_capacity = max(int(self.edge_collision_cache_max_edges), int(minimum_capacity))
        while len(edge_cache) > target_capacity:
            edge_cache.popitem(last=False)

    def _edge_collision_screened_paths(
        self,
        *,
        current_q: Sequence[float],
        ranked_paths: Sequence[RankedCandidatePath],
        sample_id: int,
        task_point_id: int,
    ) -> tuple[list[tuple[int, RankedCandidatePath]], int, int]:
        if self.edge_collision_predictor is None:
            return (
                [(int(path_rank), path) for path_rank, path in enumerate(ranked_paths, start=1)],
                0,
                0,
            )

        state = self._make_edge_collision_screening_state(
            current_q=current_q,
            ranked_paths=ranked_paths,
            sample_id=sample_id,
        )
        for path_rank, path in self._iter_edge_collision_screened_paths(state):
            return [(int(path_rank), path)], 0, int(state.num_collision_rejected)

        self._warn(
            "all ranked window paths were predicted colliding; "
            f"trying first-edge fallback at sample_id={sample_id} task_point_id={task_point_id}"
        )
        fallback_path = self._first_edge_fallback_path(
            current_q=current_q,
            ranked_paths=ranked_paths,
            sample_id=sample_id,
            edge_cache=state.edge_cache,
        )
        if fallback_path is not None:
            return [fallback_path], 1, int(state.num_collision_rejected)

        self._warn(
            "first-edge fallback found no collision-free path; "
            f"failing edge screening at sample_id={sample_id} task_point_id={task_point_id}"
        )
        return [], 1, int(state.num_collision_rejected)

    def _first_edge_fallback_path(
        self,
        *,
        current_q: Sequence[float],
        ranked_paths: Sequence[RankedCandidatePath],
        sample_id: int,
        edge_cache: OrderedDict[tuple[float, ...], PathCollisionPrediction],
    ) -> tuple[int, RankedCandidatePath] | None:
        if self.col_win_size <= 1:
            return None

        state = self._make_edge_collision_screening_state(
            current_q=current_q,
            ranked_paths=ranked_paths,
            sample_id=sample_id,
            edge_limit=1,
            edge_cache=edge_cache,
        )
        for path_rank, path in self._iter_edge_collision_screened_paths(state):
            if path.q_path:
                return int(path_rank), path
        return None

    def _edge_collision_failure_result(
        self,
        *,
        start_time: float,
        edge_collision_status: int,
        num_collision_rejected: int,
        failure_reason: str = "all ranked window paths were predicted colliding",
    ) -> DecisionResult:
        return DecisionResult(
            chosen_q=None,
            chosen_path_rank=-1,
            decision_time_sec=float(perf_counter() - start_time),
            edge_collision_status=int(edge_collision_status),
            num_collision_rejected=int(num_collision_rejected),
            step_status="failed_edge_collision",
            failure_reason=str(failure_reason),
        )

    def _iter_edge_collision_screened_paths(
        self,
        state: _EdgeCollisionScreeningState,
    ):
        while state.next_path_offset < len(state.ranked_paths):
            batch_size = (
                self.edge_collision_prefill_paths
                if state.next_path_offset == 0
                else self.edge_collision_chunk_paths
            )
            accepted_paths = self._screen_next_edge_collision_batch(
                state=state,
                batch_size=batch_size,
            )
            for path_rank, path in accepted_paths:
                yield int(path_rank), path

    def _screen_next_edge_collision_batch(
        self,
        *,
        state: _EdgeCollisionScreeningState,
        batch_size: int,
    ) -> list[tuple[int, RankedCandidatePath]]:
        start = int(state.next_path_offset)
        end = min(len(state.ranked_paths), start + max(1, int(batch_size)))
        indexed_paths: list[tuple[int, RankedCandidatePath]] = []
        while state.next_path_offset < end:
            path_offset = int(state.next_path_offset)
            state.next_path_offset += 1
            path_rank = path_offset + 1
            path = state.ranked_paths[path_offset]
            first_index = int(path.layer_indices[0]) if path.layer_indices else -1
            if first_index in state.blocked_first_indices:
                state.num_collision_rejected += 1
                if path_rank == 1:
                    state.first_path_has_collision = True
                continue
            indexed_paths.append((int(path_rank), path))

        if indexed_paths:
            self._prefill_edge_collision_cache(
                current=state.current,
                ranked_paths=[path for _path_rank, path in indexed_paths],
                edge_cache=state.edge_cache,
                edge_limit=state.edge_limit,
            )

        accepted_paths: list[tuple[int, RankedCandidatePath]] = []
        for path_rank, path in indexed_paths:
            first_index = int(path.layer_indices[0]) if path.layer_indices else -1
            if first_index in state.blocked_first_indices:
                state.num_collision_rejected += 1
                if path_rank == 1:
                    state.first_path_has_collision = True
                continue

            has_collision, first_edge_collision = self._path_has_edge_collision(
                current=state.current,
                path=path,
                edge_cache=state.edge_cache,
                edge_limit=state.edge_limit,
            )
            if path_rank == 1:
                state.first_path_has_collision = bool(has_collision)
            if has_collision:
                if first_edge_collision and first_index >= 0:
                    state.blocked_first_indices.add(first_index)
                state.num_collision_rejected += 1
                continue

            state.accepted_count += 1
            accepted_paths.append((int(path_rank), path))
        self._trim_edge_collision_cache(state.edge_cache)
        return accepted_paths

    def _path_has_edge_collision(
        self,
        *,
        current: np.ndarray,
        path: RankedCandidatePath,
        edge_cache: OrderedDict[tuple[float, ...], PathCollisionPrediction],
        edge_limit: int | None = None,
    ) -> tuple[bool, bool]:
        for edge_index, q_from, q_to in self._iter_edge_collision_window_edges(
            current=current,
            path=path,
            edge_limit=edge_limit,
        ):
            prediction = self._predict_edge_collision(
                edge_cache=edge_cache,
                q_from=q_from,
                q_to=q_to,
            )
            if prediction.has_collision:
                return True, edge_index == 0
        return False, False

    def _predict_edge_collision(
        self,
        *,
        edge_cache: OrderedDict[tuple[float, ...], PathCollisionPrediction],
        q_from: Sequence[float],
        q_to: Sequence[float],
    ) -> PathCollisionPrediction:
        key = self._edge_collision_cache_key(q_from, q_to)
        cached = edge_cache.get(key)
        if cached is not None:
            edge_cache.move_to_end(key)
            return cached

        predictor = self.edge_collision_predictor
        if predictor is None:
            prediction = PathCollisionPrediction(False, 0.0, 0, "free")
        else:
            predict_edge = getattr(predictor, "predict_edge", None)
            if predict_edge is not None:
                raw_prediction = predict_edge(q_from, q_to)
                if isinstance(raw_prediction, PathCollisionPrediction):
                    prediction = raw_prediction
                else:
                    probability, label = raw_prediction
                    pred_label = int(label)
                    prediction = PathCollisionPrediction(
                        has_collision=bool(pred_label),
                        max_probability=float(probability),
                        pred_label=pred_label,
                        pred_meaning="collision" if pred_label else "free",
                    )
            else:
                prediction = predictor.predict_path([q_from, q_to])

        self._store_edge_collision_cache_prediction(edge_cache, key, prediction)
        return prediction

    def _prefill_edge_collision_cache(
        self,
        *,
        current: np.ndarray,
        ranked_paths: Sequence[RankedCandidatePath],
        edge_cache: OrderedDict[tuple[float, ...], PathCollisionPrediction],
        edge_limit: int | None = None,
    ) -> None:
        predictor = self.edge_collision_predictor
        predict_edges = getattr(predictor, "predict_edges", None)
        if not callable(predict_edges):
            return

        keys: list[tuple[float, ...]] = []
        edge_arrays: list[np.ndarray] = []
        seen = set(edge_cache)
        for path in ranked_paths:
            for _edge_index, q_from, q_to in self._iter_edge_collision_window_edges(
                current=current,
                path=path,
                edge_limit=edge_limit,
            ):
                key = self._edge_collision_cache_key(q_from, q_to)
                if key in seen:
                    continue
                seen.add(key)
                keys.append(key)
                edge_arrays.append(
                    np.stack(
                        (
                            np.asarray(q_from, dtype=np.float32),
                            np.asarray(q_to, dtype=np.float32),
                        ),
                        axis=0,
                    )
                )

        if not edge_arrays:
            return

        probabilities, labels = predict_edges(np.stack(edge_arrays, axis=0))
        if len(probabilities) != len(keys) or len(labels) != len(keys):
            raise ValueError(
                "edge collision batch predictor returned mismatched output lengths: "
                f"edges={len(keys)} probabilities={len(probabilities)} labels={len(labels)}"
            )
        for key, probability, label in zip(keys, probabilities, labels):
            pred_label = int(label)
            self._store_edge_collision_cache_prediction(
                edge_cache,
                key,
                PathCollisionPrediction(
                    has_collision=bool(pred_label),
                    max_probability=float(probability),
                    pred_label=pred_label,
                    pred_meaning="collision" if pred_label else "free",
                ),
                minimum_capacity=len(keys),
            )

    def _iter_edge_collision_window_edges(
        self,
        *,
        current: np.ndarray,
        path: RankedCandidatePath,
        edge_limit: int | None = None,
    ):
        path_nodes = [np.asarray(current, dtype=float), *path.q_path]
        limit = int(self.col_win_size if edge_limit is None else edge_limit)
        edge_count = min(len(path_nodes) - 1, limit)
        for edge_index in range(max(0, edge_count)):
            yield int(edge_index), path_nodes[edge_index], path_nodes[edge_index + 1]

    def _validate_col_win_size(self, col_win_size: int) -> int:
        value = int(col_win_size)
        window_size = int(self.config.window_size)
        if value < 1:
            raise ValueError(f"col_win_size must be >= 1, got {value}")
        if value > window_size:
            raise ValueError(
                f"col_win_size must be <= window_size ({window_size}), got {value}"
            )
        return value

    @staticmethod
    def _edge_collision_cache_key(
        q_from: Sequence[float],
        q_to: Sequence[float],
    ) -> tuple[float, ...]:
        edge = np.stack(
            (
                np.asarray(q_from, dtype=float),
                np.asarray(q_to, dtype=float),
            ),
            axis=0,
        )
        return tuple(float(value) for value in np.round(edge.reshape(-1), decimals=12))

    def _choose_edge_screened_executable_path(
        self,
        *,
        current_q: Sequence[float],
        ranked_paths: Sequence[RankedCandidatePath],
        sample_id: int,
        task_point_id: int,
        start_time: float,
    ) -> DecisionResult:
        state = self._make_edge_collision_screening_state(
            current_q=current_q,
            ranked_paths=ranked_paths,
            sample_id=sample_id,
        )
        current = np.asarray(current_q, dtype=float)
        planning_rejected = 0
        last_plan = None
        last_note = ""
        attempted = 0
        seen_goals: list[np.ndarray] = []
        tolerance = max(1e-9, abs(float(self.config.current_state_reuse_tolerance_rad)))

        for path_rank, path in self._iter_edge_collision_screened_paths(state):
            if not path.q_path:
                continue
            goal_q = np.asarray(path.q_path[0], dtype=float)
            if any(
                np.allclose(goal_q, previous, atol=tolerance, rtol=0.0)
                for previous in seen_goals
            ):
                continue
            seen_goals.append(goal_q)

            plan = self.pilz_planner.plan(current, goal_q)
            last_plan = plan
            attempted += 1
            trajectory_duration_sec = self._valid_plan_duration_sec(plan)
            if trajectory_duration_sec is not None:
                return DecisionResult(
                    chosen_q=goal_q,
                    chosen_path_rank=int(path_rank),
                    decision_time_sec=float(perf_counter() - start_time),
                    edge_collision_status=0,
                    num_collision_rejected=int(
                        state.num_collision_rejected + planning_rejected
                    ),
                    step_status="success",
                    planning_result=plan,
                    trajectory_duration_sec=float(trajectory_duration_sec),
                )

            planning_rejected += 1
            last_note = self._plan_failure_note(plan)

        if state.accepted_count <= 0:
            self._warn(
                "all ranked window paths were predicted colliding; "
                f"trying first-edge fallback at sample_id={sample_id} task_point_id={task_point_id}"
            )
            fallback_path = self._first_edge_fallback_path(
                current_q=current_q,
                ranked_paths=ranked_paths,
                sample_id=sample_id,
                edge_cache=state.edge_cache,
            )
            if fallback_path is not None:
                path_rank, path = fallback_path
                return DecisionResult(
                    chosen_q=np.asarray(path.q_path[0], dtype=float),
                    chosen_path_rank=int(path_rank),
                    decision_time_sec=float(perf_counter() - start_time),
                    edge_collision_status=1,
                    num_collision_rejected=int(state.num_collision_rejected),
                    step_status="success",
                    planning_result=None,
                    trajectory_duration_sec=-1.0,
                )

            self._warn(
                "first-edge fallback found no collision-free path; "
                f"failing edge screening at sample_id={sample_id} task_point_id={task_point_id}"
            )
            return self._edge_collision_failure_result(
                start_time=start_time,
                edge_collision_status=1,
                num_collision_rejected=int(state.num_collision_rejected),
            )

        if attempted <= 0:
            raise IKGenerationError("no distinct first IK candidates remained after screening")

        reason = "Pilz PTP planning failed for all FWIK candidate IKs"
        if last_note:
            reason = f"{reason}: {last_note}"
        return DecisionResult(
            chosen_q=None,
            chosen_path_rank=-1,
            decision_time_sec=float(perf_counter() - start_time),
            edge_collision_status=1,
            num_collision_rejected=int(state.num_collision_rejected + planning_rejected),
            step_status="failed_planning",
            planning_result=last_plan,
            trajectory_duration_sec=-1.0,
            failure_reason=reason,
        )

    def _choose_executable_path(
        self,
        *,
        current_q: Sequence[float],
        candidate_paths: Sequence[tuple[int, RankedCandidatePath]],
        start_time: float,
        edge_collision_status: int,
        num_collision_rejected: int,
    ) -> DecisionResult:
        if not candidate_paths:
            raise IKGenerationError("no candidate paths remained after screening")

        if self.pilz_planner is None:
            path_rank, path = candidate_paths[0]
            return DecisionResult(
                chosen_q=np.asarray(path.q_path[0], dtype=float),
                chosen_path_rank=int(path_rank),
                decision_time_sec=float(perf_counter() - start_time),
                edge_collision_status=int(edge_collision_status),
                num_collision_rejected=int(num_collision_rejected),
                step_status="success",
            )

        current = np.asarray(current_q, dtype=float)
        planning_rejected = 0
        last_plan = None
        last_note = ""
        attempted = 0
        for path_rank, path in self._iter_distinct_first_ik_paths(candidate_paths):
            goal_q = np.asarray(path.q_path[0], dtype=float)
            plan = self.pilz_planner.plan(current, goal_q)
            last_plan = plan
            attempted += 1
            trajectory_duration_sec = self._valid_plan_duration_sec(plan)
            if trajectory_duration_sec is not None:
                return DecisionResult(
                    chosen_q=goal_q,
                    chosen_path_rank=int(path_rank),
                    decision_time_sec=float(perf_counter() - start_time),
                    edge_collision_status=int(edge_collision_status),
                    num_collision_rejected=int(num_collision_rejected + planning_rejected),
                    step_status="success",
                    planning_result=plan,
                    trajectory_duration_sec=float(trajectory_duration_sec),
                )

            planning_rejected += 1
            last_note = self._plan_failure_note(plan)

        if attempted <= 0:
            raise IKGenerationError("no distinct first IK candidates remained after screening")

        reason = "Pilz PTP planning failed for all FWIK candidate IKs"
        if last_note:
            reason = f"{reason}: {last_note}"
        return DecisionResult(
            chosen_q=None,
            chosen_path_rank=-1,
            decision_time_sec=float(perf_counter() - start_time),
            edge_collision_status=1,
            num_collision_rejected=int(num_collision_rejected + planning_rejected),
            step_status="failed_planning",
            planning_result=last_plan,
            trajectory_duration_sec=-1.0,
            failure_reason=reason,
        )

    def _iter_distinct_first_ik_paths(
        self,
        candidate_paths: Sequence[tuple[int, RankedCandidatePath]],
    ):
        seen_goals: list[np.ndarray] = []
        tolerance = max(1e-9, abs(float(self.config.current_state_reuse_tolerance_rad)))
        for path_rank, path in candidate_paths:
            if not path.q_path:
                continue
            goal_q = np.asarray(path.q_path[0], dtype=float)
            if any(
                np.allclose(goal_q, previous, atol=tolerance, rtol=0.0)
                for previous in seen_goals
            ):
                continue
            seen_goals.append(goal_q)
            yield int(path_rank), path

    @staticmethod
    def _valid_plan_duration_sec(plan: Any) -> float | None:
        if getattr(plan, "status", None) != "ok":
            return None
        try:
            duration = float(getattr(plan, "trajectory_time_s"))
        except Exception:
            return None
        if not math.isfinite(duration) or duration < 0.0:
            return None
        return float(duration)

    @staticmethod
    def _plan_failure_note(plan: Any) -> str:
        note = str(getattr(plan, "note", ""))
        if note:
            return note
        if getattr(plan, "status", None) == "ok":
            return "trajectory duration is invalid"
        return "Pilz PTP planning failed"

    def _rank_runtime_paths(
        self,
        current_q: Sequence[float],
        window_points: Sequence[TaskPoint],
    ) -> list[RankedCandidatePath]:
        current = self.ik_solver._validate_current_q(current_q)  # noqa: SLF001
        points = list(window_points)[: max(1, int(self.config.window_size))]
        if not points:
            raise IKGenerationError("lookahead window is empty")

        layers, edge_matrices = self._runtime_window_layers_and_edges(points)
        empty_point_ids = [int(layer.point.point_id) for layer in layers if not layer.candidates]
        if empty_point_ids:
            raise IKGenerationError(f"IK solver produced no candidates for point ids {empty_point_ids}")

        initial_costs = np.asarray(
            [
                self.ik_solver._edge_cost(  # noqa: SLF001
                    current,
                    np.asarray(solution.joint_positions, dtype=float),
                )
                for solution in layers[0].candidates
            ],
            dtype=float,
        )

        top_k = max(1, int(self.config.future_paths_per_candidate))
        suffix_paths = self._top_suffix_paths(
            layers=layers,
            edge_matrices=edge_matrices,
            top_k=top_k,
        )
        ranked: list[RankedCandidatePath] = []
        for first_index, candidate_suffixes in enumerate(suffix_paths):
            initial_cost = float(initial_costs[first_index])
            if not math.isfinite(initial_cost):
                continue

            for suffix in candidate_suffixes:
                total_cost = initial_cost + float(suffix.cost_sec)
                if not math.isfinite(total_cost):
                    continue

                solutions = tuple(
                    layer.candidates[int(candidate_index)]
                    for layer, candidate_index in zip(layers, suffix.layer_indices)
                )
                ranked.append(
                    RankedCandidatePath(
                        total_cost_sec=float(total_cost),
                        layer_indices=tuple(int(value) for value in suffix.layer_indices),
                        q_path=tuple(
                            np.asarray(solution.joint_positions, dtype=float)
                            for solution in solutions
                        ),
                        solutions=solutions,
                    )
                )

        if not ranked:
            raise IKGenerationError("no finite IK path through the lookahead window")
        ranked.sort(key=lambda path: path.total_cost_sec)
        return ranked

    def _runtime_window_layers_and_edges(
        self,
        points: Sequence[TaskPoint],
    ) -> tuple[list[CandidateLayer], list[np.ndarray]]:
        pool = getattr(self.ik_solver, "pool", None)
        if pool is None:
            layers = [self._generate_layer(point) for point in points]
            edge_matrices = [
                self._generate_edge_matrix(prev_layer, next_layer)
                for prev_layer, next_layer in zip(layers[:-1], layers[1:])
            ]
            return layers, edge_matrices

        point_ids = [int(point.point_id) for point in points]
        reset_stats = getattr(pool, "reset_stats", None)
        if callable(reset_stats):
            reset_stats()
        pool.begin_window(point_ids)

        layers = [
            pool.get_or_build_layer(
                point.point_id,
                lambda point=point: self._generate_layer(point),
            )
            for point in points
        ]
        edge_matrices: list[np.ndarray] = []
        for prev_layer, next_layer in zip(layers[:-1], layers[1:]):
            edge = pool.get_or_build_edge(
                prev_layer.point.point_id,
                next_layer.point.point_id,
                lambda prev_layer=prev_layer, next_layer=next_layer: self._generate_edge_matrix(
                    prev_layer,
                    next_layer,
                ),
            )
            edge_matrices.append(edge)
        return layers, edge_matrices

    def _top_suffix_paths(
        self,
        *,
        layers: Sequence[CandidateLayer],
        edge_matrices: Sequence[np.ndarray],
        top_k: int,
    ) -> list[list[_SuffixPath]]:
        top_k = max(1, int(top_k))
        suffix_paths: list[list[_SuffixPath]] = [
            [_SuffixPath(cost_sec=0.0, layer_indices=(int(index),))]
            for index in range(len(layers[-1].candidates))
        ]

        for edge_index in range(len(edge_matrices) - 1, -1, -1):
            edge = np.asarray(edge_matrices[edge_index], dtype=float)
            expected_shape = (
                len(layers[edge_index].candidates),
                len(layers[edge_index + 1].candidates),
            )
            if tuple(edge.shape) != expected_shape:
                raise IKGenerationError(
                    f"edge matrix shape mismatch at edge {edge_index}: "
                    f"edge={edge.shape} expected={expected_shape}"
                )

            layer_suffixes: list[list[_SuffixPath]] = []
            for row_index in range(edge.shape[0]):
                options: list[_SuffixPath] = []
                for col_index in range(edge.shape[1]):
                    edge_cost = float(edge[row_index, col_index])
                    if not math.isfinite(edge_cost):
                        continue
                    for suffix in suffix_paths[col_index]:
                        total_cost = edge_cost + float(suffix.cost_sec)
                        if not math.isfinite(total_cost):
                            continue
                        options.append(
                            _SuffixPath(
                                cost_sec=float(total_cost),
                                layer_indices=(int(row_index), *suffix.layer_indices),
                            )
                        )
                options.sort(key=lambda suffix: suffix.cost_sec)
                layer_suffixes.append(options[:top_k])
            suffix_paths = layer_suffixes

        return suffix_paths

    def _generate_edge_matrix(
        self,
        prev_layer: CandidateLayer,
        next_layer: CandidateLayer,
    ) -> np.ndarray:
        return self.ik_solver._edge_cost_matrix(prev_layer, next_layer)  # noqa: SLF001

    def _generate_layer(self, point: TaskPoint) -> CandidateLayer:
        layer = self.ik_solver.sample_ik_solutions(point)
        requested = max(1, int(self.config.candidate_count))
        actual = len(layer.candidates)
        if actual < requested:
            self._warn(
                "runtime IK generated fewer candidates than requested: "
                f"sample_index={point.sample_index} task_point_index={point.task_point_index} "
                f"actual={actual} requested={requested}"
            )
        return layer

    def _warn(self, message: str) -> None:
        logger = self.logger
        if logger is None:
            return
        for method_name in ("warning", "warn"):
            fn = getattr(logger, method_name, None)
            if fn is not None:
                fn(message)
                return


class ExecutionStream:
    """Resident execution stream backed by a persistent Pilz/PTP planner."""

    def __init__(
        self,
        config: FutureWindowIKConfig,
        pilz_planner: JointTargetPlanner,
        simulator: Any | None = None,
    ) -> None:
        self.config = config
        self.pilz_planner = pilz_planner
        self.simulator = simulator

    def execute(
        self,
        start_q: Sequence[float],
        goal_q: Sequence[float],
        planning_result: Any | None = None,
    ) -> ExecutionResult:
        plan = planning_result if planning_result is not None else self.pilz_planner.plan(start_q, goal_q)
        if plan.status != "ok":
            return ExecutionResult(
                trajectory_duration_sec=-1.0,
                execution_status="failed_planning",
                planning_elapsed_sec=float(plan.planning_elapsed_s),
                final_joint_positions=np.asarray(start_q, dtype=float),
                note=str(plan.note),
            )

        duration = float(plan.trajectory_time_s)
        if not math.isfinite(duration) or duration < 0.0:
            return ExecutionResult(
                trajectory_duration_sec=-1.0,
                execution_status="failed_planning",
                planning_elapsed_sec=float(plan.planning_elapsed_s),
                final_joint_positions=np.asarray(start_q, dtype=float),
                note="trajectory duration is invalid",
            )

        return ExecutionResult(
            trajectory_duration_sec=duration,
            execution_status="success",
            planning_elapsed_sec=float(plan.planning_elapsed_s),
            final_joint_positions=np.asarray(goal_q, dtype=float),
            note=str(plan.note),
            trajectory_msg=getattr(plan, "trajectory_msg", None),
        )


class PipelineTimer:
    """Deterministic event-driven overlap timing model."""

    @staticmethod
    def step_overlap_time_sec(decision_time_sec: float, execution_time_sec: float) -> float:
        decision = max(0.0, float(decision_time_sec))
        execution = float(execution_time_sec)
        if not math.isfinite(execution) or execution < 0.0:
            return decision
        return float(max(decision, execution))

    @staticmethod
    def summarize(
        *,
        sample_id: int,
        method: str,
        mcc_mode: str,
        num_task_points: int,
        step_records: Sequence[StepRecord],
        sample_status: str,
        failed_task_point_id: int,
        failure_reason: str,
    ) -> SampleSummary:
        timed_step_records = list(step_records)
        decision_times = [
            float(row.decision_time_sec)
            for row in timed_step_records
            if math.isfinite(float(row.decision_time_sec)) and float(row.decision_time_sec) >= 0.0
        ]
        execution_times = [
            float(row.execution_time_sec)
            for row in timed_step_records
            if math.isfinite(float(row.execution_time_sec)) and float(row.execution_time_sec) >= 0.0
        ]
        overlap_times = [
            float(row.step_overlap_time_sec)
            for row in timed_step_records
            if math.isfinite(float(row.step_overlap_time_sec)) and float(row.step_overlap_time_sec) >= 0.0
        ]
        success_steps = sum(1 for row in step_records if row.step_status == "success")
        failed_steps = sum(1 for row in step_records if row.step_status != "success")
        return SampleSummary(
            sample_id=int(sample_id),
            method=str(method),
            mcc_mode=str(mcc_mode),
            num_task_points=int(num_task_points),
            num_success_steps=int(success_steps),
            num_failed_steps=int(failed_steps),
            sample_status=str(sample_status),
            total_decision_time_sec=float(math.fsum(decision_times)),
            total_execution_time_sec=float(math.fsum(execution_times)),
            total_pipeline_time_sec=float(math.fsum(overlap_times)),
            avg_decision_time_sec=float(math.fsum(decision_times) / max(1, len(decision_times))),
            avg_execution_time_sec=float(math.fsum(execution_times) / max(1, len(execution_times))),
            max_decision_time_sec=float(max(decision_times) if decision_times else 0.0),
            max_execution_time_sec=float(max(execution_times) if execution_times else 0.0),
            failed_task_point_id=int(failed_task_point_id),
            failure_reason=str(failure_reason),
        )
