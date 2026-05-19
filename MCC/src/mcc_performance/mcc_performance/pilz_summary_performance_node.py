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
    "avg_ik_time_s",
    "ik_time_sum_s",
    "total_execution_time_s",
    "total_collision_count",
    "ik_failure_count",
    "planning_failure_count",
]

DETAIL_COLUMNS = [
    "sample_id",
    "sample_index",
    "task_point_index",
    "ik_status",
    "ik_time_s",
    "execution_status",
    "execution_time_s",
    "planning_elapsed_s",
    "ik_col",
    "path_col",
    "segment_collision",
    "note",
]


@dataclass(frozen=True)
class IKResult:
    status: str
    solution: IKSolution | None
    calculation_time_s: float
    note: str = ""


@dataclass(frozen=True)
class SegmentRow:
    sample_id: int
    sample_index: int
    task_point_index: int
    ik_status: str
    ik_time_s: float
    execution_status: str
    execution_time_s: float
    planning_elapsed_s: float
    ik_col: int
    path_col: int
    segment_collision: int
    note: str = ""


@dataclass(frozen=True)
class SampleSummaryRow:
    sample_id: int
    sample_index: int
    num_points: int
    avg_ik_time_s: float
    ik_time_sum_s: float
    total_execution_time_s: float
    total_collision_count: int
    ik_failure_count: int
    planning_failure_count: int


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
    q_seed = np.asarray(current_q, dtype=float)
    if q_seed.ndim != 1 or q_seed.shape[0] != int(ctx.dof):
        raise ValueError(f"current_q shape {q_seed.shape} does not match robot dof {ctx.dof}")
    if not np.all(np.isfinite(q_seed)):
        raise ValueError("current_q contains non-finite values")

    pose_msg = _pose_msg_from_xyzw(point.pose_xyzw)
    t0 = perf_counter()
    no_solution_count = 0
    bound_rejections = 0

    for attempt in range(max(1, int(max_ik_attempts))):
        seed = q_seed if attempt == 0 else rng.uniform(ctx.lower_bounds, ctx.upper_bounds).astype(float)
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
        q = np.asarray(state.get_joint_group_positions(ctx.group), dtype=float)
        if q.shape != q_seed.shape:
            return IKResult(
                status="failed",
                solution=None,
                calculation_time_s=float(perf_counter() - t0),
                note=f"Trac-IK solution shape {q.shape} does not match seed shape {q_seed.shape}",
            )
        if not _within_bounds(q, ctx.lower_bounds, ctx.upper_bounds):
            bound_rejections += 1
            continue

        calculation_time_s = float(perf_counter() - t0)
        return IKResult(
            status="ok",
            solution=IKSolution(
                point_id=int(point.point_id),
                joint_names=list(ctx.joint_names),
                joint_positions=q.tolist(),
                calculation_time_s=calculation_time_s,
                metadata={
                    "point_name": str(point.name),
                    "ik_attempts": int(attempt + 1),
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
            "Trac-IK did not produce a finite in-bounds solution after "
            f"{int(max_ik_attempts)} attempts "
            f"(no_solution={no_solution_count}, bound_rejections={bound_rejections})"
        ),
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


def _run_one_sample(
    *,
    ctx: RobotContext,
    planner: JointTargetPlanner,
    points: Sequence[TaskPoint],
    sample_id: int,
    sample_index: int,
    start_q: Sequence[float],
    ik_timeout_s: float,
    max_ik_attempts: int,
    rng: np.random.Generator,
    interpolation_steps: int,
    fail_on_ik_error: bool,
    fail_on_planning_error: bool,
    logger: Any,
) -> tuple[SampleSummaryRow, list[SegmentRow]]:
    current_q = np.asarray(start_q, dtype=float)
    detail_rows: list[SegmentRow] = []

    for local_idx, point in enumerate(points):
        ik = _solve_trac_ik(
            ctx=ctx,
            current_q=current_q,
            point=point,
            ik_timeout_s=float(ik_timeout_s),
            max_ik_attempts=int(max_ik_attempts),
            rng=rng,
        )
        if ik.status != "ok" or ik.solution is None:
            message = (
                f"Trac-IK failed at sample_id={sample_id}, "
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
                    execution_status="skipped",
                    execution_time_s=math.nan,
                    planning_elapsed_s=math.nan,
                    ik_col=0,
                    path_col=0,
                    segment_collision=0,
                    note=str(ik.note),
                )
            )
            continue

        selected_q = np.asarray(ik.solution.joint_positions, dtype=float)
        plan = planner.plan(current_q, selected_q)
        if plan.status != "ok":
            message = (
                f"Pilz PTP planning failed at sample_id={sample_id}, "
                f"task_point_index={local_idx + 1}: {plan.note}"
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
                ik_status=str(ik.status),
                ik_time_s=float(ik.calculation_time_s),
                execution_status=str(plan.status),
                execution_time_s=float(plan.trajectory_time_s),
                planning_elapsed_s=float(plan.planning_elapsed_s),
                ik_col=int(ik_col),
                path_col=int(path_col),
                segment_collision=int(segment_collision),
                note=str(plan.note),
            )
        )
        current_q = np.asarray(
            plan.final_joint_positions if plan.status == "ok" else selected_q,
            dtype=float,
        )

    finite_execution_times = [
        float(row.execution_time_s)
        for row in detail_rows
        if math.isfinite(float(row.execution_time_s))
    ]
    ik_time_sum_s = math.fsum(float(row.ik_time_s) for row in detail_rows)
    summary = SampleSummaryRow(
        sample_id=int(sample_id),
        sample_index=int(sample_index),
        num_points=int(len(points)),
        avg_ik_time_s=float(ik_time_sum_s / max(1, len(detail_rows))),
        ik_time_sum_s=float(ik_time_sum_s),
        total_execution_time_s=float(math.fsum(finite_execution_times)),
        total_collision_count=int(sum(int(row.segment_collision) for row in detail_rows)),
        ik_failure_count=int(sum(1 for row in detail_rows if row.ik_status != "ok")),
        planning_failure_count=int(sum(1 for row in detail_rows if row.execution_status == "failed")),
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
                    "avg_ik_time_s": _format_float(row.avg_ik_time_s),
                    "ik_time_sum_s": _format_float(row.ik_time_sum_s),
                    "total_execution_time_s": _format_float(row.total_execution_time_s),
                    "total_collision_count": int(row.total_collision_count),
                    "ik_failure_count": int(row.ik_failure_count),
                    "planning_failure_count": int(row.planning_failure_count),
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
                    "execution_status": str(row.execution_status),
                    "execution_time_s": _format_float(row.execution_time_s),
                    "planning_elapsed_s": _format_float(row.planning_elapsed_s),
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
