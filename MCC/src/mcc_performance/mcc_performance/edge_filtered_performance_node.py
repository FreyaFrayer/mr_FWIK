from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Any, Sequence

import numpy as np

from .edge_collision_predictor import EdgeCollisionPredictor
from .mcc_controller import _call_set_from_ik, _pose_msg_from_xyzw
from .planning import JointTargetPlanner
from .pilz_summary_performance_node import (
    _as_bool,
    _evaluate_execution_self_collision,
    _format_float,
    _resolve_detail_output_path,
    _sample_points,
    _validate_run_counts,
    _validate_start_q,
    _warn,
    _within_bounds,
)
from .dataset import TaskPointDataset
from .robot_context import RobotContext, load_robot_context, make_robot_state
from .types import IKSolution, TaskPoint


SUMMARY_COLUMNS = [
    "sample_id",
    "sample_index",
    "num_points",
    "avg_find_time_s",
    "find_time_sum_s",
    "total_execution_time_s",
    "total_collision_count",
    "ik_failure_count",
    "planning_failure_count",
    "edge_rejection_count",
    "ik_attempt_count",
]

DETAIL_COLUMNS = [
    "sample_id",
    "sample_index",
    "task_point_index",
    "ik_status",
    "find_time_s",
    "ik_attempts",
    "no_solution_count",
    "bound_rejections",
    "edge_rejections",
    "selected_edge_collision_probability",
    "selected_edge_pred_label",
    "execution_status",
    "execution_time_s",
    "planning_elapsed_s",
    "ik_col",
    "path_col",
    "segment_collision",
    "note",
]


@dataclass(frozen=True)
class FilteredIKResult:
    status: str
    solution: IKSolution | None
    calculation_time_s: float
    ik_attempts: int = 0
    no_solution_count: int = 0
    bound_rejections: int = 0
    edge_rejections: int = 0
    selected_edge_probability: float | None = None
    selected_edge_pred_label: int | None = None
    note: str = ""


@dataclass(frozen=True)
class SegmentRow:
    sample_id: int
    sample_index: int
    task_point_index: int
    ik_status: str
    find_time_s: float
    ik_attempts: int
    no_solution_count: int
    bound_rejections: int
    edge_rejections: int
    selected_edge_collision_probability: float | None
    selected_edge_pred_label: int | None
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
    avg_find_time_s: float
    find_time_sum_s: float
    total_execution_time_s: float
    total_collision_count: int
    ik_failure_count: int
    planning_failure_count: int
    edge_rejection_count: int
    ik_attempt_count: int


def _optional_threshold(raw: float) -> float | None:
    value = float(raw)
    if not math.isfinite(value) or value < 0.0:
        return None
    return value


def _format_default_output_name(
    *,
    num_sample: int,
    num_points: int,
    timestamp: str | None = None,
) -> str:
    stamp = timestamp or datetime.now().strftime("%Y%m%d_%H%M%S")
    return (
        f"MCC_edge_filtered_sample{int(num_sample):03d}_"
        f"points{int(num_points):03d}_{stamp}.csv"
    )


def _resolve_output_path(raw_path: str, *, default_name: str) -> Path:
    raw = str(raw_path or "").strip()
    path = Path(raw).expanduser() if raw else Path("csv_dir") / default_name
    if raw and (raw.endswith(("/", "\\")) or path.is_dir()):
        path = path / default_name
    return path if path.is_absolute() else Path.cwd() / path


def _solve_trac_ik_with_edge_filter(
    *,
    ctx: RobotContext,
    predictor: EdgeCollisionPredictor,
    current_q: Sequence[float],
    point: TaskPoint,
    ik_timeout_s: float,
    max_ik_attempts: int,
    rng: np.random.Generator,
) -> FilteredIKResult:
    q_seed = np.asarray(current_q, dtype=float)
    if q_seed.ndim != 1 or q_seed.shape[0] != int(ctx.dof):
        raise ValueError(f"current_q shape {q_seed.shape} does not match robot dof {ctx.dof}")
    if not np.all(np.isfinite(q_seed)):
        raise ValueError("current_q contains non-finite values")

    pose_msg = _pose_msg_from_xyzw(point.pose_xyzw)
    t0 = perf_counter()
    no_solution_count = 0
    bound_rejections = 0
    edge_rejections = 0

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
            return FilteredIKResult(
                status="failed",
                solution=None,
                calculation_time_s=float(perf_counter() - t0),
                ik_attempts=int(attempt + 1),
                no_solution_count=int(no_solution_count),
                bound_rejections=int(bound_rejections),
                edge_rejections=int(edge_rejections),
                note=f"Trac-IK call failed on attempt {attempt + 1}: {exc}",
            )

        if not ok:
            no_solution_count += 1
            continue

        state.update()
        q = np.asarray(state.get_joint_group_positions(ctx.group), dtype=float)
        if q.shape != q_seed.shape:
            return FilteredIKResult(
                status="failed",
                solution=None,
                calculation_time_s=float(perf_counter() - t0),
                ik_attempts=int(attempt + 1),
                no_solution_count=int(no_solution_count),
                bound_rejections=int(bound_rejections),
                edge_rejections=int(edge_rejections),
                note=f"Trac-IK solution shape {q.shape} does not match seed shape {q_seed.shape}",
            )
        if not _within_bounds(q, ctx.lower_bounds, ctx.upper_bounds):
            bound_rejections += 1
            continue

        probability, pred_label = predictor.predict_edge(q_seed, q)
        if int(pred_label) == 1:
            edge_rejections += 1
            continue

        calculation_time_s = float(perf_counter() - t0)
        return FilteredIKResult(
            status="ok",
            solution=IKSolution(
                point_id=int(point.point_id),
                joint_names=list(ctx.joint_names),
                joint_positions=q.tolist(),
                calculation_time_s=calculation_time_s,
                metadata={
                    "point_name": str(point.name),
                    "ik_attempts": int(attempt + 1),
                    "no_solution_count": int(no_solution_count),
                    "bound_rejections": int(bound_rejections),
                    "edge_rejections": int(edge_rejections),
                    "edge_collision_probability": float(probability),
                    "edge_pred_label": int(pred_label),
                },
            ),
            calculation_time_s=calculation_time_s,
            ik_attempts=int(attempt + 1),
            no_solution_count=int(no_solution_count),
            bound_rejections=int(bound_rejections),
            edge_rejections=int(edge_rejections),
            selected_edge_probability=float(probability),
            selected_edge_pred_label=int(pred_label),
        )

    return FilteredIKResult(
        status="failed",
        solution=None,
        calculation_time_s=float(perf_counter() - t0),
        ik_attempts=int(max_ik_attempts),
        no_solution_count=int(no_solution_count),
        bound_rejections=int(bound_rejections),
        edge_rejections=int(edge_rejections),
        note=(
            "Trac-IK did not produce an edge-model-free in-bounds solution after "
            f"{int(max_ik_attempts)} attempts "
            f"(no_solution={no_solution_count}, bound_rejections={bound_rejections}, "
            f"edge_rejections={edge_rejections})"
        ),
    )


def _run_one_sample(
    *,
    ctx: RobotContext,
    planner: JointTargetPlanner,
    predictor: EdgeCollisionPredictor,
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
        ik = _solve_trac_ik_with_edge_filter(
            ctx=ctx,
            predictor=predictor,
            current_q=current_q,
            point=point,
            ik_timeout_s=float(ik_timeout_s),
            max_ik_attempts=int(max_ik_attempts),
            rng=rng,
        )
        if ik.status != "ok" or ik.solution is None:
            message = (
                f"Trac-IK edge-filtered search failed at sample_id={sample_id}, "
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
                    find_time_s=float(ik.calculation_time_s),
                    ik_attempts=int(ik.ik_attempts),
                    no_solution_count=int(ik.no_solution_count),
                    bound_rejections=int(ik.bound_rejections),
                    edge_rejections=int(ik.edge_rejections),
                    selected_edge_collision_probability=ik.selected_edge_probability,
                    selected_edge_pred_label=ik.selected_edge_pred_label,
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
                find_time_s=float(ik.calculation_time_s),
                ik_attempts=int(ik.ik_attempts),
                no_solution_count=int(ik.no_solution_count),
                bound_rejections=int(ik.bound_rejections),
                edge_rejections=int(ik.edge_rejections),
                selected_edge_collision_probability=ik.selected_edge_probability,
                selected_edge_pred_label=ik.selected_edge_pred_label,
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
    find_time_sum_s = math.fsum(float(row.find_time_s) for row in detail_rows)
    summary = SampleSummaryRow(
        sample_id=int(sample_id),
        sample_index=int(sample_index),
        num_points=int(len(points)),
        avg_find_time_s=float(find_time_sum_s / max(1, len(detail_rows))),
        find_time_sum_s=float(find_time_sum_s),
        total_execution_time_s=float(math.fsum(finite_execution_times)),
        total_collision_count=int(sum(int(row.segment_collision) for row in detail_rows)),
        ik_failure_count=int(sum(1 for row in detail_rows if row.ik_status != "ok")),
        planning_failure_count=int(sum(1 for row in detail_rows if row.execution_status == "failed")),
        edge_rejection_count=int(sum(int(row.edge_rejections) for row in detail_rows)),
        ik_attempt_count=int(sum(int(row.ik_attempts) for row in detail_rows)),
    )
    return summary, detail_rows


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
                    "avg_find_time_s": _format_float(row.avg_find_time_s),
                    "find_time_sum_s": _format_float(row.find_time_sum_s),
                    "total_execution_time_s": _format_float(row.total_execution_time_s),
                    "total_collision_count": int(row.total_collision_count),
                    "ik_failure_count": int(row.ik_failure_count),
                    "planning_failure_count": int(row.planning_failure_count),
                    "edge_rejection_count": int(row.edge_rejection_count),
                    "ik_attempt_count": int(row.ik_attempt_count),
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
                    "find_time_s": _format_float(row.find_time_s),
                    "ik_attempts": int(row.ik_attempts),
                    "no_solution_count": int(row.no_solution_count),
                    "bound_rejections": int(row.bound_rejections),
                    "edge_rejections": int(row.edge_rejections),
                    "selected_edge_collision_probability": _format_float(
                        row.selected_edge_collision_probability
                    ),
                    "selected_edge_pred_label": (
                        "" if row.selected_edge_pred_label is None else int(row.selected_edge_pred_label)
                    ),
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
    node = rclpy.create_node("mcc_edge_filtered_performance")

    dataset_path = str(node.declare_parameter("dataset_path", "task_point_dataset_200.h5").value)
    edge_collision_model_path = str(
        node.declare_parameter("edge_collision_model_path", "model_92.pt").value
    )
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
    edge_collision_threshold = _optional_threshold(
        float(node.declare_parameter("edge_collision_threshold", -1.0).value)
    )
    edge_collision_device = str(node.declare_parameter("edge_collision_device", "cpu").value)
    torch_venv_path = str(node.declare_parameter("torch_venv_path", "").value)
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
            node_name="mcc_edge_filtered_performance_moveit",
            group=group,
            tip_link=tip_link,
            require_collision_checker=bool(require_collision_checker),
        )
        planner = JointTargetPlanner(ctx)
        predictor = EdgeCollisionPredictor(
            edge_collision_model_path,
            device=edge_collision_device,
            threshold=edge_collision_threshold,
            torch_venv_path=torch_venv_path,
        )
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
                "MCC edge-filtered performance benchmark: "
                f"dataset={dataset_path} "
                f"model={edge_collision_model_path} "
                f"samples={sample_start_index + 1}..{sample_end} "
                f"num_points={num_points} "
                f"ik_timeout_s={ik_timeout_s:.6g} "
                f"max_ik_attempts={max_ik_attempts} "
                f"edge_threshold={predictor.threshold:.6g} "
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
                    predictor=predictor,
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
                    f"avg_find={summary.avg_find_time_s:.6g}s "
                    f"edge_rejections={summary.edge_rejection_count} "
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
