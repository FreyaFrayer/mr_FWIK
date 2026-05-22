from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Any, Sequence

import numpy as np

from .dataset import TaskPointDataset
from .mcc_controller import _call_set_from_ik, _pose_msg_from_xyzw
from .planning import JointPlanResult, JointTargetPlanner
from .robot_context import RobotContext, load_robot_context, make_robot_state
from .types import IKSolution, TaskPoint


SUMMARY_COLUMNS = [
    "sample_id",
    "sample_index",
    "num_points",
    "mode",
    "avg_ik_time_s",
    "ik_time_sum_s",
    "avg_calculation_time_s",
    "calculation_time_sum_s",
    "total_execution_time_s",
    "total_collision_count",
    "ik_failure_count",
    "planning_failure_count",
    "failed_segment_count",
    "successful_segment_count",
    "total_replan_count",
    "replan_segment_count",
    "planning_attempt_count",
    "successful_execution_time_sum_s",
    "successful_execution_time_avg_s",
]

DETAIL_COLUMNS = [
    "sample_id",
    "sample_index",
    "task_point_index",
    "mode",
    "ik_status",
    "ik_time_s",
    "calculation_time_s",
    "ik_attempts",
    "ik_solution_count",
    "execution_status",
    "execution_time_s",
    "planning_elapsed_s",
    "planning_attempts",
    "replan_count",
    "candidate_rank",
    "nearest_time_s",
    "no_solution_count",
    "bound_rejections",
    "ik_col",
    "path_col",
    "segment_collision",
    "note",
]

VALID_MODES = {"simple", "retry", "nearest"}


@dataclass(frozen=True)
class IKResult:
    status: str
    solution: IKSolution | None
    calculation_time_s: float
    ik_attempts: int = 0
    no_solution_count: int = 0
    bound_rejections: int = 0
    note: str = ""


@dataclass(frozen=True)
class IKCandidate:
    solution: IKSolution
    attempt_index: int


@dataclass(frozen=True)
class IKCandidateSearchResult:
    status: str
    candidates: Sequence[IKCandidate]
    calculation_time_s: float
    ik_attempts: int
    no_solution_count: int = 0
    bound_rejections: int = 0
    note: str = ""


@dataclass(frozen=True)
class SegmentPlanResult:
    ik_status: str
    selected_q: Sequence[float] | None
    plan: JointPlanResult | None
    calculation_time_s: float
    ik_time_s: float
    ik_attempts: int
    ik_solution_count: int
    planning_elapsed_s: float
    planning_attempts: int
    replan_count: int
    no_solution_count: int = 0
    bound_rejections: int = 0
    candidate_rank: int | None = None
    nearest_time_s: float | None = None
    note: str = ""


@dataclass(frozen=True)
class SegmentRow:
    sample_id: int
    sample_index: int
    task_point_index: int
    mode: str
    ik_status: str
    ik_time_s: float
    calculation_time_s: float
    ik_attempts: int
    ik_solution_count: int
    execution_status: str
    execution_time_s: float
    planning_elapsed_s: float
    planning_attempts: int
    replan_count: int
    candidate_rank: int | None
    nearest_time_s: float | None
    no_solution_count: int
    bound_rejections: int
    ik_col: int
    path_col: int
    segment_collision: int
    note: str = ""


@dataclass(frozen=True)
class SampleSummaryRow:
    sample_id: int
    sample_index: int
    num_points: int
    mode: str
    avg_ik_time_s: float
    ik_time_sum_s: float
    avg_calculation_time_s: float
    calculation_time_sum_s: float
    total_execution_time_s: float
    total_collision_count: int
    ik_failure_count: int
    planning_failure_count: int
    failed_segment_count: int
    successful_segment_count: int
    total_replan_count: int
    replan_segment_count: int
    planning_attempt_count: int
    successful_execution_time_sum_s: float
    successful_execution_time_avg_s: float


def _as_bool(value: object) -> bool:
    if isinstance(value, bool):
        return bool(value)
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def _normalize_mode(value: object) -> str:
    mode = str(value or "simple").strip().lower()
    if mode not in VALID_MODES:
        raise ValueError(f"mode must be one of {sorted(VALID_MODES)}, got {value!r}")
    return mode


def _format_default_output_name(
    *,
    num_sample: int,
    num_points: int,
    timestamp: str | None = None,
) -> str:
    stamp = timestamp or datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"MCC_pilz_summary_sample{int(num_sample):03d}_points{int(num_points):03d}_{stamp}.csv"


def _resolve_output_path(raw_path: str, *, default_name: str) -> Path:
    raw = str(raw_path or "").strip()
    path = Path(raw).expanduser() if raw else Path("csv_dir") / default_name
    if raw and (raw.endswith(("/", "\\")) or path.is_dir()):
        path = path / default_name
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
        raise ValueError(
            f"num_points must be in [1, {dataset.points_per_sample}], got {num_points}"
        )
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


def _solve_trac_ik(
    *,
    ctx: RobotContext,
    current_q: Sequence[float],
    point: TaskPoint,
    ik_timeout_s: float,
    max_ik_attempts: int,
    rng: np.random.Generator,
) -> IKResult:
    search = _find_trac_ik_candidates(
        ctx=ctx,
        current_q=current_q,
        point=point,
        ik_timeout_s=ik_timeout_s,
        max_ik_attempts=max_ik_attempts,
        target_solution_count=1,
        rng=rng,
    )
    solution = search.candidates[0].solution if search.candidates else None
    return IKResult(
        status="ok" if solution is not None else str(search.status),
        solution=solution,
        calculation_time_s=float(search.calculation_time_s),
        ik_attempts=int(search.ik_attempts),
        no_solution_count=int(search.no_solution_count),
        bound_rejections=int(search.bound_rejections),
        note=str(search.note),
    )


def _find_trac_ik_candidates(
    *,
    ctx: RobotContext,
    current_q: Sequence[float],
    point: TaskPoint,
    ik_timeout_s: float,
    max_ik_attempts: int,
    target_solution_count: int,
    rng: np.random.Generator,
) -> IKCandidateSearchResult:
    q_seed = np.asarray(current_q, dtype=float)
    if q_seed.ndim != 1 or q_seed.shape[0] != int(ctx.dof):
        raise ValueError(f"current_q shape {q_seed.shape} does not match robot dof {ctx.dof}")
    if not np.all(np.isfinite(q_seed)):
        raise ValueError("current_q contains non-finite values")

    pose_msg = _pose_msg_from_xyzw(point.pose_xyzw)
    t0 = perf_counter()
    no_solution_count = 0
    bound_rejections = 0
    candidates: list[IKCandidate] = []
    max_attempts = max(1, int(max_ik_attempts))
    target_count = max(1, int(target_solution_count))

    for attempt in range(max_attempts):
        seed = q_seed if attempt == 0 else rng.uniform(ctx.lower_bounds, ctx.upper_bounds).astype(float)
        status, q, note = _solve_trac_ik_once(
            ctx=ctx,
            seed=seed,
            expected_shape=q_seed.shape,
            pose_msg=pose_msg,
            ik_timeout_s=float(ik_timeout_s),
            attempt_index=int(attempt + 1),
        )
        if status == "failed":
            return IKCandidateSearchResult(
                status="failed",
                candidates=tuple(candidates),
                calculation_time_s=float(perf_counter() - t0),
                ik_attempts=int(attempt + 1),
                no_solution_count=int(no_solution_count),
                bound_rejections=int(bound_rejections),
                note=str(note),
            )

        if status == "no_solution":
            no_solution_count += 1
            continue
        if status == "out_of_bounds" or q is None:
            bound_rejections += 1
            continue

        calculation_time_s = float(perf_counter() - t0)
        candidates.append(
            IKCandidate(
                solution=_make_ik_solution(
                    ctx=ctx,
                    point=point,
                    q=q,
                    calculation_time_s=calculation_time_s,
                    attempt_index=int(attempt + 1),
                    no_solution_count=int(no_solution_count),
                    bound_rejections=int(bound_rejections),
                ),
                attempt_index=int(attempt + 1),
            )
        )
        if len(candidates) >= target_count:
            return IKCandidateSearchResult(
                status="ok",
                candidates=tuple(candidates),
                calculation_time_s=calculation_time_s,
                ik_attempts=int(attempt + 1),
                no_solution_count=int(no_solution_count),
                bound_rejections=int(bound_rejections),
            )

    calculation_time_s = float(perf_counter() - t0)
    if candidates:
        return IKCandidateSearchResult(
            status="ok",
            candidates=tuple(candidates),
            calculation_time_s=calculation_time_s,
            ik_attempts=int(max_attempts),
            no_solution_count=int(no_solution_count),
            bound_rejections=int(bound_rejections),
            note=(
                f"Trac-IK produced {len(candidates)} finite in-bounds solution(s) "
                f"after {max_attempts} attempts"
            ),
        )

    return IKCandidateSearchResult(
        status="failed",
        candidates=(),
        calculation_time_s=calculation_time_s,
        ik_attempts=int(max_attempts),
        no_solution_count=int(no_solution_count),
        bound_rejections=int(bound_rejections),
        note=(
            "Trac-IK did not produce a finite in-bounds solution after "
            f"{int(max_attempts)} attempts "
            f"(no_solution={no_solution_count}, bound_rejections={bound_rejections})"
        ),
    )


def _solve_trac_ik_once(
    *,
    ctx: RobotContext,
    seed: Sequence[float],
    expected_shape: tuple[int, ...],
    pose_msg: Any,
    ik_timeout_s: float,
    attempt_index: int,
) -> tuple[str, np.ndarray | None, str]:
    state = make_robot_state(ctx, seed)
    try:
        ok = _call_set_from_ik(
            state,
            ctx.group,
            pose_msg,
            ctx.tip_link,
            float(ik_timeout_s),
        )
    except Exception as exc:
        return "failed", None, f"Trac-IK call failed on attempt {attempt_index}: {exc}"

    if not ok:
        return "no_solution", None, ""

    state.update()
    q = np.asarray(state.get_joint_group_positions(ctx.group), dtype=float)
    if q.shape != expected_shape:
        return (
            "failed",
            None,
            f"Trac-IK solution shape {q.shape} does not match seed shape {expected_shape}",
        )
    if not _within_bounds(q, ctx.lower_bounds, ctx.upper_bounds):
        return "out_of_bounds", q, ""
    return "ok", q, ""


def _make_ik_solution(
    *,
    ctx: RobotContext,
    point: TaskPoint,
    q: Sequence[float],
    calculation_time_s: float,
    attempt_index: int,
    no_solution_count: int,
    bound_rejections: int,
) -> IKSolution:
    return IKSolution(
        point_id=int(point.point_id),
        joint_names=list(ctx.joint_names),
        joint_positions=np.asarray(q, dtype=float).tolist(),
        calculation_time_s=float(calculation_time_s),
        metadata={
            "point_name": str(point.name),
            "ik_attempts": int(attempt_index),
            "bound_rejections": int(bound_rejections),
            "no_solution_count": int(no_solution_count),
        },
    )


def _within_bounds(q: Sequence[float], lower: Sequence[float], upper: Sequence[float]) -> bool:
    q_arr = np.asarray(q, dtype=float)
    lo = np.asarray(lower, dtype=float)
    hi = np.asarray(upper, dtype=float)
    eps = 1e-9
    return bool(np.all(q_arr >= lo - eps) and np.all(q_arr <= hi + eps))


def _evaluate_execution_self_collision(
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


def _plan_segment(
    *,
    mode: str,
    ctx: RobotContext,
    planner: JointTargetPlanner,
    current_q: Sequence[float],
    point: TaskPoint,
    ik_timeout_s: float,
    max_ik_attempts: int,
    rng: np.random.Generator,
) -> SegmentPlanResult:
    mode_normalized = _normalize_mode(mode)
    if mode_normalized == "simple":
        return _plan_segment_simple(
            ctx=ctx,
            planner=planner,
            current_q=current_q,
            point=point,
            ik_timeout_s=ik_timeout_s,
            max_ik_attempts=max_ik_attempts,
            rng=rng,
        )
    if mode_normalized == "retry":
        return _plan_segment_retry(
            ctx=ctx,
            planner=planner,
            current_q=current_q,
            point=point,
            ik_timeout_s=ik_timeout_s,
            max_ik_attempts=max_ik_attempts,
            rng=rng,
        )
    return _plan_segment_nearest(
        ctx=ctx,
        planner=planner,
        current_q=current_q,
        point=point,
        ik_timeout_s=ik_timeout_s,
        max_ik_attempts=max_ik_attempts,
        rng=rng,
    )


def _plan_segment_simple(
    *,
    ctx: RobotContext,
    planner: JointTargetPlanner,
    current_q: Sequence[float],
    point: TaskPoint,
    ik_timeout_s: float,
    max_ik_attempts: int,
    rng: np.random.Generator,
) -> SegmentPlanResult:
    segment_t0 = perf_counter()
    search = _find_trac_ik_candidates(
        ctx=ctx,
        current_q=current_q,
        point=point,
        ik_timeout_s=float(ik_timeout_s),
        max_ik_attempts=int(max_ik_attempts),
        target_solution_count=1,
        rng=rng,
    )
    if not search.candidates:
        return SegmentPlanResult(
            ik_status=str(search.status),
            selected_q=None,
            plan=None,
            calculation_time_s=float(perf_counter() - segment_t0),
            ik_time_s=float(search.calculation_time_s),
            ik_attempts=int(search.ik_attempts),
            ik_solution_count=0,
            planning_elapsed_s=math.nan,
            planning_attempts=0,
            replan_count=0,
            no_solution_count=int(search.no_solution_count),
            bound_rejections=int(search.bound_rejections),
            note=str(search.note),
        )

    candidate = search.candidates[0]
    selected_q = np.asarray(candidate.solution.joint_positions, dtype=float)
    plan = planner.plan(current_q, selected_q)
    return SegmentPlanResult(
        ik_status="ok",
        selected_q=selected_q.tolist(),
        plan=plan,
        calculation_time_s=float(perf_counter() - segment_t0),
        ik_time_s=float(search.calculation_time_s),
        ik_attempts=int(search.ik_attempts),
        ik_solution_count=len(search.candidates),
        planning_elapsed_s=float(plan.planning_elapsed_s),
        planning_attempts=1,
        replan_count=0,
        no_solution_count=int(search.no_solution_count),
        bound_rejections=int(search.bound_rejections),
        candidate_rank=1,
        nearest_time_s=_trapezoidal_joint_time_s(
            current_q,
            selected_q,
            ctx.velocity_limits,
            ctx.acceleration_limits,
        ),
        note=str(plan.note),
    )


def _plan_segment_retry(
    *,
    ctx: RobotContext,
    planner: JointTargetPlanner,
    current_q: Sequence[float],
    point: TaskPoint,
    ik_timeout_s: float,
    max_ik_attempts: int,
    rng: np.random.Generator,
) -> SegmentPlanResult:
    q_seed = np.asarray(current_q, dtype=float)
    if q_seed.ndim != 1 or q_seed.shape[0] != int(ctx.dof):
        raise ValueError(f"current_q shape {q_seed.shape} does not match robot dof {ctx.dof}")
    if not np.all(np.isfinite(q_seed)):
        raise ValueError("current_q contains non-finite values")

    pose_msg = _pose_msg_from_xyzw(point.pose_xyzw)
    segment_t0 = perf_counter()
    no_solution_count = 0
    bound_rejections = 0
    ik_solution_count = 0
    planning_attempts = 0
    planning_elapsed_values: list[float] = []
    last_plan: JointPlanResult | None = None
    selected_q: np.ndarray | None = None
    max_attempts = max(1, int(max_ik_attempts))

    for attempt in range(max_attempts):
        seed = q_seed if attempt == 0 else rng.uniform(ctx.lower_bounds, ctx.upper_bounds).astype(float)
        status, q, note = _solve_trac_ik_once(
            ctx=ctx,
            seed=seed,
            expected_shape=q_seed.shape,
            pose_msg=pose_msg,
            ik_timeout_s=float(ik_timeout_s),
            attempt_index=int(attempt + 1),
        )
        if status == "failed":
            return SegmentPlanResult(
                ik_status="failed",
                selected_q=selected_q.tolist() if selected_q is not None else None,
                plan=last_plan,
                calculation_time_s=float(perf_counter() - segment_t0),
                ik_time_s=_ik_time_from_segment(segment_t0, planning_elapsed_values),
                ik_attempts=int(attempt + 1),
                ik_solution_count=int(ik_solution_count),
                planning_elapsed_s=_sum_finite(planning_elapsed_values),
                planning_attempts=int(planning_attempts),
                replan_count=max(0, int(planning_attempts) - 1),
                no_solution_count=int(no_solution_count),
                bound_rejections=int(bound_rejections),
                note=str(note),
            )
        if status == "no_solution":
            no_solution_count += 1
            continue
        if status == "out_of_bounds" or q is None:
            bound_rejections += 1
            continue

        selected_q = np.asarray(q, dtype=float)
        ik_solution_count += 1
        plan = planner.plan(q_seed, selected_q)
        last_plan = plan
        planning_attempts += 1
        planning_elapsed_values.append(float(plan.planning_elapsed_s))
        if plan.status == "ok":
            return SegmentPlanResult(
                ik_status="ok",
                selected_q=selected_q.tolist(),
                plan=plan,
                calculation_time_s=float(perf_counter() - segment_t0),
                ik_time_s=_ik_time_from_segment(segment_t0, planning_elapsed_values),
                ik_attempts=int(attempt + 1),
                ik_solution_count=int(ik_solution_count),
                planning_elapsed_s=_sum_finite(planning_elapsed_values),
                planning_attempts=int(planning_attempts),
                replan_count=max(0, int(planning_attempts) - 1),
                no_solution_count=int(no_solution_count),
                bound_rejections=int(bound_rejections),
                candidate_rank=int(ik_solution_count),
                nearest_time_s=_trapezoidal_joint_time_s(
                    q_seed,
                    selected_q,
                    ctx.velocity_limits,
                    ctx.acceleration_limits,
                ),
                note=str(plan.note),
            )

    if planning_attempts > 0:
        return SegmentPlanResult(
            ik_status="ok",
            selected_q=selected_q.tolist() if selected_q is not None else None,
            plan=last_plan,
            calculation_time_s=float(perf_counter() - segment_t0),
            ik_time_s=_ik_time_from_segment(segment_t0, planning_elapsed_values),
            ik_attempts=int(max_attempts),
            ik_solution_count=int(ik_solution_count),
            planning_elapsed_s=_sum_finite(planning_elapsed_values),
            planning_attempts=int(planning_attempts),
            replan_count=max(0, int(planning_attempts) - 1),
            no_solution_count=int(no_solution_count),
            bound_rejections=int(bound_rejections),
            candidate_rank=int(ik_solution_count),
            nearest_time_s=(
                _trapezoidal_joint_time_s(
                    q_seed,
                    selected_q,
                    ctx.velocity_limits,
                    ctx.acceleration_limits,
                )
                if selected_q is not None
                else None
            ),
            note=(
                f"Pilz PTP planning failed for {planning_attempts} IK solution(s) "
                f"after {max_attempts} Trac-IK attempt(s): "
                f"{last_plan.note if last_plan is not None else ''}"
            ),
        )

    return SegmentPlanResult(
        ik_status="failed",
        selected_q=None,
        plan=None,
        calculation_time_s=float(perf_counter() - segment_t0),
        ik_time_s=float(perf_counter() - segment_t0),
        ik_attempts=int(max_attempts),
        ik_solution_count=0,
        planning_elapsed_s=math.nan,
        planning_attempts=0,
        replan_count=0,
        no_solution_count=int(no_solution_count),
        bound_rejections=int(bound_rejections),
        note=(
            "Trac-IK did not produce a finite in-bounds solution after "
            f"{max_attempts} attempts "
            f"(no_solution={no_solution_count}, bound_rejections={bound_rejections})"
        ),
    )


def _plan_segment_nearest(
    *,
    ctx: RobotContext,
    planner: JointTargetPlanner,
    current_q: Sequence[float],
    point: TaskPoint,
    ik_timeout_s: float,
    max_ik_attempts: int,
    rng: np.random.Generator,
) -> SegmentPlanResult:
    segment_t0 = perf_counter()
    search = _find_trac_ik_candidates(
        ctx=ctx,
        current_q=current_q,
        point=point,
        ik_timeout_s=float(ik_timeout_s),
        max_ik_attempts=int(max_ik_attempts),
        target_solution_count=int(max_ik_attempts),
        rng=rng,
    )
    if not search.candidates:
        return SegmentPlanResult(
            ik_status=str(search.status),
            selected_q=None,
            plan=None,
            calculation_time_s=float(perf_counter() - segment_t0),
            ik_time_s=float(search.calculation_time_s),
            ik_attempts=int(search.ik_attempts),
            ik_solution_count=0,
            planning_elapsed_s=math.nan,
            planning_attempts=0,
            replan_count=0,
            no_solution_count=int(search.no_solution_count),
            bound_rejections=int(search.bound_rejections),
            note=str(search.note),
        )

    scored_candidates = _sort_candidates_by_nearest(
        candidates=search.candidates,
        current_q=current_q,
        velocity_limits=ctx.velocity_limits,
        acceleration_limits=ctx.acceleration_limits,
    )
    planning_elapsed_values: list[float] = []
    last_plan: JointPlanResult | None = None
    selected_q: np.ndarray | None = None
    selected_rank: int | None = None
    selected_nearest_time_s: float | None = None

    for rank, nearest_time_s, candidate in scored_candidates:
        q = np.asarray(candidate.solution.joint_positions, dtype=float)
        plan = planner.plan(current_q, q)
        last_plan = plan
        selected_q = q
        selected_rank = int(rank)
        selected_nearest_time_s = float(nearest_time_s)
        planning_elapsed_values.append(float(plan.planning_elapsed_s))
        if plan.status == "ok":
            planning_attempts = len(planning_elapsed_values)
            return SegmentPlanResult(
                ik_status="ok",
                selected_q=q.tolist(),
                plan=plan,
                calculation_time_s=float(perf_counter() - segment_t0),
                ik_time_s=float(search.calculation_time_s),
                ik_attempts=int(search.ik_attempts),
                ik_solution_count=len(search.candidates),
                planning_elapsed_s=_sum_finite(planning_elapsed_values),
                planning_attempts=int(planning_attempts),
                replan_count=max(0, int(planning_attempts) - 1),
                no_solution_count=int(search.no_solution_count),
                bound_rejections=int(search.bound_rejections),
                candidate_rank=int(rank),
                nearest_time_s=float(nearest_time_s),
                note=str(plan.note),
            )

    planning_attempts = len(planning_elapsed_values)
    return SegmentPlanResult(
        ik_status="ok",
        selected_q=selected_q.tolist() if selected_q is not None else None,
        plan=last_plan,
        calculation_time_s=float(perf_counter() - segment_t0),
        ik_time_s=float(search.calculation_time_s),
        ik_attempts=int(search.ik_attempts),
        ik_solution_count=len(search.candidates),
        planning_elapsed_s=_sum_finite(planning_elapsed_values),
        planning_attempts=int(planning_attempts),
        replan_count=max(0, int(planning_attempts) - 1),
        no_solution_count=int(search.no_solution_count),
        bound_rejections=int(search.bound_rejections),
        candidate_rank=selected_rank,
        nearest_time_s=selected_nearest_time_s,
        note=(
            f"Pilz PTP planning failed for all {planning_attempts} nearest-sorted "
            f"IK solution(s): {last_plan.note if last_plan is not None else ''}"
        ),
    )


def _sort_candidates_by_nearest(
    *,
    candidates: Sequence[IKCandidate],
    current_q: Sequence[float],
    velocity_limits: Sequence[float],
    acceleration_limits: Sequence[float],
) -> list[tuple[int, float, IKCandidate]]:
    scored: list[tuple[float, int, IKCandidate]] = []
    for candidate in candidates:
        score = _trapezoidal_joint_time_s(
            current_q,
            candidate.solution.joint_positions,
            velocity_limits,
            acceleration_limits,
        )
        scored.append((float(score), int(candidate.attempt_index), candidate))
    scored.sort(key=lambda item: (item[0], item[1]))
    return [
        (rank, float(score), candidate)
        for rank, (score, _attempt_index, candidate) in enumerate(scored, start=1)
    ]


def _trapezoidal_joint_time_s(
    start_q: Sequence[float],
    goal_q: Sequence[float],
    velocity_limits: Sequence[float],
    acceleration_limits: Sequence[float],
) -> float:
    start = np.asarray(start_q, dtype=float)
    goal = np.asarray(goal_q, dtype=float)
    velocity = np.asarray(velocity_limits, dtype=float)
    acceleration = np.asarray(acceleration_limits, dtype=float)
    if start.shape != goal.shape:
        raise ValueError(f"start_q shape {start.shape} != goal_q shape {goal.shape}")
    if velocity.shape != start.shape or acceleration.shape != start.shape:
        raise ValueError("velocity/acceleration limit shapes must match joint vector shape")

    max_time = 0.0
    for distance, vmax, amax in zip(np.abs(goal - start), velocity, acceleration):
        d = float(distance)
        v = float(vmax)
        a = float(amax)
        if d <= 1e-12:
            joint_time = 0.0
        elif v <= 1e-12 or a <= 1e-12 or not (math.isfinite(v) and math.isfinite(a)):
            joint_time = math.inf
        else:
            triangular_distance = (v * v) / a
            if d <= triangular_distance:
                joint_time = 2.0 * math.sqrt(d / a)
            else:
                joint_time = (d / v) + (v / a)
        max_time = max(max_time, float(joint_time))
    return float(max_time)


def _sum_finite(values: Sequence[float]) -> float:
    return float(math.fsum(float(value) for value in values if math.isfinite(float(value))))


def _ik_time_from_segment(segment_t0: float, planning_elapsed_values: Sequence[float]) -> float:
    return float(max(0.0, perf_counter() - float(segment_t0) - _sum_finite(planning_elapsed_values)))


def _run_one_sample(
    *,
    ctx: RobotContext,
    planner: JointTargetPlanner,
    points: Sequence[TaskPoint],
    sample_id: int,
    sample_index: int,
    start_q: Sequence[float],
    mode: str,
    ik_timeout_s: float,
    max_ik_attempts: int,
    rng: np.random.Generator,
    interpolation_steps: int,
    fail_on_ik_error: bool,
    fail_on_planning_error: bool,
    logger: Any,
) -> tuple[SampleSummaryRow, list[SegmentRow]]:
    mode_normalized = _normalize_mode(mode)
    current_q = np.asarray(start_q, dtype=float)
    detail_rows: list[SegmentRow] = []

    for local_idx, point in enumerate(points):
        segment = _plan_segment(
            mode=mode_normalized,
            ctx=ctx,
            planner=planner,
            current_q=current_q,
            point=point,
            ik_timeout_s=float(ik_timeout_s),
            max_ik_attempts=int(max_ik_attempts),
            rng=rng,
        )
        if segment.ik_status != "ok" or segment.selected_q is None:
            message = (
                f"Trac-IK failed at sample_id={sample_id}, "
                f"task_point_index={local_idx + 1}: {segment.note}"
            )
            if bool(fail_on_ik_error):
                raise RuntimeError(message)
            _warn(logger, message)
            detail_rows.append(
                SegmentRow(
                    sample_id=int(sample_id),
                    sample_index=int(sample_index),
                    task_point_index=int(local_idx + 1),
                    mode=mode_normalized,
                    ik_status=str(segment.ik_status),
                    ik_time_s=float(segment.ik_time_s),
                    calculation_time_s=float(segment.calculation_time_s),
                    ik_attempts=int(segment.ik_attempts),
                    ik_solution_count=int(segment.ik_solution_count),
                    execution_status="skipped",
                    execution_time_s=math.nan,
                    planning_elapsed_s=float(segment.planning_elapsed_s),
                    planning_attempts=int(segment.planning_attempts),
                    replan_count=int(segment.replan_count),
                    candidate_rank=segment.candidate_rank,
                    nearest_time_s=segment.nearest_time_s,
                    no_solution_count=int(segment.no_solution_count),
                    bound_rejections=int(segment.bound_rejections),
                    ik_col=0,
                    path_col=0,
                    segment_collision=0,
                    note=str(segment.note),
                )
            )
            continue

        selected_q = np.asarray(segment.selected_q, dtype=float)
        plan = segment.plan
        if plan is None:
            message = (
                f"Pilz PTP planning did not run at sample_id={sample_id}, "
                f"task_point_index={local_idx + 1}: {segment.note}"
            )
            if bool(fail_on_planning_error):
                raise RuntimeError(message)
            _warn(logger, message)
            detail_rows.append(
                SegmentRow(
                    sample_id=int(sample_id),
                    sample_index=int(sample_index),
                    task_point_index=int(local_idx + 1),
                    mode=mode_normalized,
                    ik_status=str(segment.ik_status),
                    ik_time_s=float(segment.ik_time_s),
                    calculation_time_s=float(segment.calculation_time_s),
                    ik_attempts=int(segment.ik_attempts),
                    ik_solution_count=int(segment.ik_solution_count),
                    execution_status="skipped",
                    execution_time_s=math.nan,
                    planning_elapsed_s=float(segment.planning_elapsed_s),
                    planning_attempts=int(segment.planning_attempts),
                    replan_count=int(segment.replan_count),
                    candidate_rank=segment.candidate_rank,
                    nearest_time_s=segment.nearest_time_s,
                    no_solution_count=int(segment.no_solution_count),
                    bound_rejections=int(segment.bound_rejections),
                    ik_col=0,
                    path_col=0,
                    segment_collision=0,
                    note=str(segment.note),
                )
            )
            current_q = selected_q
            continue
        execution_status = str(plan.status) if plan is not None else "skipped"
        if plan.status != "ok":
            message = (
                f"Pilz PTP planning failed at sample_id={sample_id}, "
                f"task_point_index={local_idx + 1}: {segment.note}"
            )
            if bool(fail_on_planning_error):
                raise RuntimeError(message)
            _warn(logger, message)

        ik_col, path_col = _evaluate_execution_self_collision(
            ctx=ctx,
            start_q=current_q,
            goal_q=selected_q,
            plan=plan,
            interpolation_steps=int(interpolation_steps),
        )
        segment_collision = 1 if bool(ik_col) or bool(path_col) else 0

        detail_rows.append(
            SegmentRow(
                sample_id=int(sample_id),
                sample_index=int(sample_index),
                task_point_index=int(local_idx + 1),
                mode=mode_normalized,
                ik_status=str(segment.ik_status),
                ik_time_s=float(segment.ik_time_s),
                calculation_time_s=float(segment.calculation_time_s),
                ik_attempts=int(segment.ik_attempts),
                ik_solution_count=int(segment.ik_solution_count),
                execution_status=execution_status,
                execution_time_s=float(plan.trajectory_time_s),
                planning_elapsed_s=float(segment.planning_elapsed_s),
                planning_attempts=int(segment.planning_attempts),
                replan_count=int(segment.replan_count),
                candidate_rank=segment.candidate_rank,
                nearest_time_s=segment.nearest_time_s,
                no_solution_count=int(segment.no_solution_count),
                bound_rejections=int(segment.bound_rejections),
                ik_col=int(ik_col),
                path_col=int(path_col),
                segment_collision=int(segment_collision),
                note=str(segment.note),
            )
        )
        current_q = np.asarray(
            plan.final_joint_positions if plan.status == "ok" else selected_q,
            dtype=float,
        )

    finite_execution_times = [
        float(row.execution_time_s)
        for row in detail_rows
        if row.execution_status == "ok" and math.isfinite(float(row.execution_time_s))
    ]
    ik_time_sum_s = math.fsum(float(row.ik_time_s) for row in detail_rows)
    calculation_time_sum_s = math.fsum(float(row.calculation_time_s) for row in detail_rows)
    successful_segment_count = int(sum(1 for row in detail_rows if row.execution_status == "ok"))
    failed_segment_count = int(sum(1 for row in detail_rows if row.execution_status != "ok"))
    successful_execution_time_sum_s = float(math.fsum(finite_execution_times))
    summary = SampleSummaryRow(
        sample_id=int(sample_id),
        sample_index=int(sample_index),
        num_points=int(len(points)),
        mode=mode_normalized,
        avg_ik_time_s=float(ik_time_sum_s / max(1, len(detail_rows))),
        ik_time_sum_s=float(ik_time_sum_s),
        avg_calculation_time_s=float(calculation_time_sum_s / max(1, len(detail_rows))),
        calculation_time_sum_s=float(calculation_time_sum_s),
        total_execution_time_s=successful_execution_time_sum_s,
        total_collision_count=int(sum(int(row.segment_collision) for row in detail_rows)),
        ik_failure_count=int(sum(1 for row in detail_rows if row.ik_status != "ok")),
        planning_failure_count=int(sum(1 for row in detail_rows if row.execution_status == "failed")),
        failed_segment_count=failed_segment_count,
        successful_segment_count=successful_segment_count,
        total_replan_count=int(sum(int(row.replan_count) for row in detail_rows)),
        replan_segment_count=int(sum(1 for row in detail_rows if int(row.replan_count) > 0)),
        planning_attempt_count=int(sum(int(row.planning_attempts) for row in detail_rows)),
        successful_execution_time_sum_s=successful_execution_time_sum_s,
        successful_execution_time_avg_s=float(
            successful_execution_time_sum_s / successful_segment_count
            if successful_segment_count > 0
            else math.nan
        ),
    )
    return summary, detail_rows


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
                    "mode": str(row.mode),
                    "avg_ik_time_s": _format_float(row.avg_ik_time_s),
                    "ik_time_sum_s": _format_float(row.ik_time_sum_s),
                    "avg_calculation_time_s": _format_float(row.avg_calculation_time_s),
                    "calculation_time_sum_s": _format_float(row.calculation_time_sum_s),
                    "total_execution_time_s": _format_float(row.total_execution_time_s),
                    "total_collision_count": int(row.total_collision_count),
                    "ik_failure_count": int(row.ik_failure_count),
                    "planning_failure_count": int(row.planning_failure_count),
                    "failed_segment_count": int(row.failed_segment_count),
                    "successful_segment_count": int(row.successful_segment_count),
                    "total_replan_count": int(row.total_replan_count),
                    "replan_segment_count": int(row.replan_segment_count),
                    "planning_attempt_count": int(row.planning_attempt_count),
                    "successful_execution_time_sum_s": _format_float(
                        row.successful_execution_time_sum_s
                    ),
                    "successful_execution_time_avg_s": _format_float(
                        row.successful_execution_time_avg_s
                    ),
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
                    "mode": str(row.mode),
                    "ik_status": str(row.ik_status),
                    "ik_time_s": _format_float(row.ik_time_s),
                    "calculation_time_s": _format_float(row.calculation_time_s),
                    "ik_attempts": int(row.ik_attempts),
                    "ik_solution_count": int(row.ik_solution_count),
                    "execution_status": str(row.execution_status),
                    "execution_time_s": _format_float(row.execution_time_s),
                    "planning_elapsed_s": _format_float(row.planning_elapsed_s),
                    "planning_attempts": int(row.planning_attempts),
                    "replan_count": int(row.replan_count),
                    "candidate_rank": "" if row.candidate_rank is None else int(row.candidate_rank),
                    "nearest_time_s": _format_float(row.nearest_time_s),
                    "no_solution_count": int(row.no_solution_count),
                    "bound_rejections": int(row.bound_rejections),
                    "ik_col": int(row.ik_col),
                    "path_col": int(row.path_col),
                    "segment_collision": int(row.segment_collision),
                    "note": str(row.note),
                }
            )


def main() -> None:
    import rclpy

    rclpy.init()
    node = rclpy.create_node("mcc_pilz_summary_performance")

    dataset_path = str(node.declare_parameter("dataset_path", "task_point_dataset_200.h5").value)
    output_csv_arg = str(node.declare_parameter("output_csv", "").value)
    detail_csv_arg = str(node.declare_parameter("detail_csv", "auto").value)
    num_sample = int(node.declare_parameter("num_sample", 50).value)
    num_points = int(node.declare_parameter("num_points", 20).value)
    sample_start_index = int(node.declare_parameter("sample_start_index", 0).value)
    group = str(node.declare_parameter("group", "panda_arm").value)
    tip_link = str(node.declare_parameter("tip_link", "panda_link8").value)
    mode = _normalize_mode(node.declare_parameter("mode", "simple").value)
    ik_timeout_s = float(node.declare_parameter("ik_timeout_s", 0.05).value)
    max_ik_attempts = int(node.declare_parameter("max_ik_attempts", 100).value)
    ik_random_seed = int(node.declare_parameter("ik_random_seed", 7).value)
    interpolation_steps = int(node.declare_parameter("interpolation_steps", 6).value)
    fail_on_ik_error = _as_bool(node.declare_parameter("fail_on_ik_error", False).value)
    fail_on_planning_error = _as_bool(node.declare_parameter("fail_on_planning_error", False).value)
    require_collision_checker = _as_bool(
        node.declare_parameter("require_collision_checker", True).value
    )
    sample_id_base = int(node.declare_parameter("sample_id_base", 1).value)

    default_name = _format_default_output_name(num_sample=num_sample, num_points=num_points)
    output_csv = _resolve_output_path(output_csv_arg, default_name=default_name)
    detail_csv = _resolve_detail_output_path(detail_csv_arg, summary_csv=output_csv)

    ctx: RobotContext | None = None
    try:
        ctx = load_robot_context(
            node_name="mcc_pilz_summary_performance_moveit",
            group=group,
            tip_link=tip_link,
            require_collision_checker=bool(require_collision_checker),
        )
        planner = JointTargetPlanner(ctx)
        rng = np.random.default_rng(int(ik_random_seed))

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
                "MCC Pilz summary performance benchmark: "
                f"dataset={dataset_path} "
                f"samples={sample_start_index + 1}..{sample_end} "
                f"num_points={num_points} "
                f"mode={mode} "
                f"ik_timeout_s={ik_timeout_s:.6g} "
                f"max_ik_attempts={max_ik_attempts} "
                f"planner=pilz/PTP "
                f"output_csv={output_csv} detail_csv={detail_csv or 'disabled'}"
            )

            for sample_index in range(int(sample_start_index), sample_end):
                sample_id = int(sample_index) + int(sample_id_base)
                points = _sample_points(dataset, sample_index, num_points)
                start_q = _validate_start_q(ctx, dataset.initial_joint_positions(sample_index))
                summary, sample_details = _run_one_sample(
                    ctx=ctx,
                    planner=planner,
                    points=points,
                    sample_id=sample_id,
                    sample_index=sample_index,
                    start_q=start_q,
                    mode=mode,
                    ik_timeout_s=ik_timeout_s,
                    max_ik_attempts=max_ik_attempts,
                    rng=rng,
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
                    f"avg_calc={summary.avg_calculation_time_s:.6g}s "
                    f"replans={summary.total_replan_count} "
                    f"replan_segments={summary.replan_segment_count} "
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
        if ctx is not None:
            try:
                ctx.moveit_py.shutdown()
            except Exception:
                pass
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
