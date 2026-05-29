from __future__ import annotations

import csv
import math
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from future_window_ik.future_window_ik import FutureWindowIK
from future_window_ik.planning import JointTargetPlanner
from future_window_ik.robot_context import RobotContext, load_robot_context
from future_window_ik.types import FutureWindowIKConfig

from .edge_collision_predictor import EdgeCollisionPredictor
from .mcc_decision_stream import MCCDecisionStream, VALID_MCC_MODES, normalize_mcc_mode
from .relaxedik_decision_stream import RelaxedIKDecisionStream
from .streams import (
    ExecutionStream,
    FWIKDecisionStream,
    PipelineTimer,
    SampleSummary,
    StepRecord,
    TaskStream,
)
from .visual_trace import VisualTraceRecorder


STEP_COLUMNS = [
    "sample_id",
    "task_point_id",
    "chosen_path_rank",
    "decision_time_sec",
    "execution_time_sec",
    "step_overlap_time_sec",
    "edge_collision_status",
    "num_collision_rejected",
    "step_status",
]

SUMMARY_COLUMNS = [
    "sample_id",
    "method",
    "mcc_mode",
    "num_task_points",
    "num_success_steps",
    "num_failed_steps",
    "sample_status",
    "total_decision_time_sec",
    "total_execution_time_sec",
    "total_pipeline_time_sec",
    "avg_decision_time_sec",
    "avg_execution_time_sec",
    "max_decision_time_sec",
    "max_execution_time_sec",
    "failed_task_point_id",
    "failure_reason",
]


def _as_bool(value: object) -> bool:
    if isinstance(value, bool):
        return bool(value)
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def _format_debug_vector(values: object) -> str:
    try:
        arr = np.asarray(values, dtype=float).reshape(-1)
        return np.array2string(arr, precision=6, separator=", ")
    except Exception:
        return repr(values)


def _warn_relaxedik_planning_failure(
    *,
    logger: Any,
    sample_id: int,
    task_point_id: int,
    task_point: Any,
    current_q: Sequence[float],
    chosen_q: Sequence[float],
    execution_note: str,
) -> None:
    warning = getattr(logger, "warning", None)
    if not callable(warning):
        warning = getattr(logger, "warn", None)
    if not callable(warning):
        warning = getattr(logger, "info", None)
    if not callable(warning):
        return

    warning(
        "RelaxedIK planning failure debug: "
        f"sample_id={int(sample_id)} "
        f"task_point_id={int(task_point_id)} "
        f"task_point.point_id={getattr(task_point, 'point_id', '')} "
        f"task_point.name={getattr(task_point, 'name', '')!r} "
        f"task_point.pose_xyzw={_format_debug_vector(getattr(task_point, 'pose_xyzw', []))} "
        f"current_q={_format_debug_vector(current_q)} "
        f"relaxedik_chosen_q={_format_debug_vector(chosen_q)} "
        f"execution_note={str(execution_note)}"
    )


def _normalize_method(value: object) -> str:
    method = str(value or "fwik").strip().lower()
    if method not in {"fwik", "mcc", "relaxedik"}:
        raise ValueError(f"method must be one of ['fwik', 'mcc', 'relaxedik'], got {value!r}")
    return method


def _resolve_method_and_mcc_mode(
    method_value: object,
    mcc_mode_value: object,
    mode_alias_value: object = "",
) -> tuple[str, str]:
    raw_method = str(method_value or "fwik").strip().lower()
    raw_mcc_mode = str(mcc_mode_value or "").strip()
    raw_mode_alias = str(mode_alias_value or "").strip()

    if raw_mode_alias:
        alias_mode = normalize_mcc_mode(raw_mode_alias)
        if raw_mcc_mode and raw_mcc_mode.lower() != "simple":
            primary_mode = normalize_mcc_mode(raw_mcc_mode)
            if primary_mode != alias_mode:
                raise ValueError(
                    "mcc_mode and mode alias disagree: "
                    f"mcc_mode={raw_mcc_mode!r} mode={raw_mode_alias!r}"
                )
        requested_mcc_mode = alias_mode
    else:
        requested_mcc_mode = normalize_mcc_mode(raw_mcc_mode or "simple")

    if raw_method in VALID_MCC_MODES:
        method_mode = normalize_mcc_mode(raw_method)
        if raw_mcc_mode and raw_mcc_mode.lower() != "simple":
            primary_mode = normalize_mcc_mode(raw_mcc_mode)
            if primary_mode != method_mode:
                raise ValueError(
                    "method MCC-mode shorthand and mcc_mode disagree: "
                    f"method={raw_method!r} mcc_mode={raw_mcc_mode!r}"
                )
        if raw_mode_alias:
            alias_mode = normalize_mcc_mode(raw_mode_alias)
            if alias_mode != method_mode:
                raise ValueError(
                    "method MCC-mode shorthand and mode alias disagree: "
                    f"method={raw_method!r} mode={raw_mode_alias!r}"
                )
        return "mcc", method_mode

    method = _normalize_method(raw_method)
    return method, requested_mcc_mode if method == "mcc" else "none"


def _format_float(value: float) -> str:
    try:
        number = float(value)
    except Exception:
        return ""
    if not math.isfinite(number):
        return ""
    return f"{number:.12g}"


def _optional_threshold(raw: float) -> float | None:
    value = float(raw)
    if not math.isfinite(value) or value < 0.0:
        return None
    return value


def _default_data_path(filename: str) -> str:
    candidates = [Path.cwd() / filename]
    try:
        from ament_index_python.packages import get_package_share_directory

        candidates.append(Path(get_package_share_directory("future_window_pipeline")) / filename)
    except Exception:
        pass
    for parent in Path(__file__).resolve().parents:
        candidates.append(parent / filename)
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    return filename


def _mark_first_failure(
    *,
    failed_task_point_id: int,
    failure_reason: str,
    task_point_id: int,
    reason: str,
) -> tuple[int, str]:
    if int(failed_task_point_id) >= 0:
        return int(failed_task_point_id), str(failure_reason)
    return int(task_point_id), str(reason)


def _resolve_output_paths(
    *,
    output_dir_arg: str,
    step_csv_arg: str,
    summary_csv_arg: str,
    num_sample: int,
    num_points: int,
    num_ik_solutions: int,
    window_size: int,
    method: str,
    mcc_mode: str,
) -> tuple[Path, Path]:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    method_name = str(method).upper()
    mode_suffix = f"mode{str(mcc_mode)}_" if str(method).lower() == "mcc" else ""
    default_dir_name = (
        f"{method_name}_pipeline_"
        f"sample{int(num_sample):03d}_"
        f"points{int(num_points):03d}_"
        f"ik{int(num_ik_solutions):03d}_"
        f"ws{int(window_size):03d}_"
        f"{mode_suffix}"
        f"{timestamp}"
    )
    raw_output_dir = str(output_dir_arg or "").strip()
    output_dir = Path(raw_output_dir).expanduser() if raw_output_dir else Path("csv_dir") / default_dir_name
    if not output_dir.is_absolute():
        output_dir = Path.cwd() / output_dir

    step_csv = _resolve_csv_path(step_csv_arg, default_path=output_dir / "steps.csv")
    summary_csv = _resolve_csv_path(summary_csv_arg, default_path=output_dir / "summary.csv")
    return step_csv, summary_csv


def _resolve_csv_path(raw_path: str, *, default_path: Path) -> Path:
    raw = str(raw_path or "").strip()
    if not raw:
        return default_path
    path = Path(raw).expanduser()
    if raw.endswith(("/", "\\")) or path.is_dir():
        path = path / default_path.name
    if not path.is_absolute():
        path = Path.cwd() / path
    return path


def _resolve_visual_trace_path(raw_path: str, *, default_dir: Path) -> Path:
    raw = str(raw_path or "").strip()
    default_path = default_dir / "visual_trace_sample.json"
    if not raw:
        return default_path
    path = Path(raw).expanduser()
    if raw.endswith(("/", "\\")) or path.is_dir():
        path = path / default_path.name
    if not path.is_absolute():
        path = Path.cwd() / path
    return path


def _write_step_csv(path: Path, rows: Sequence[StepRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=STEP_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "sample_id": int(row.sample_id),
                    "task_point_id": int(row.task_point_id),
                    "chosen_path_rank": int(row.chosen_path_rank),
                    "decision_time_sec": _format_float(row.decision_time_sec),
                    "execution_time_sec": _format_float(row.execution_time_sec),
                    "step_overlap_time_sec": _format_float(row.step_overlap_time_sec),
                    "edge_collision_status": int(row.edge_collision_status),
                    "num_collision_rejected": int(row.num_collision_rejected),
                    "step_status": str(row.step_status),
                }
            )


def _write_summary_csv(path: Path, rows: Sequence[SampleSummary]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "sample_id": int(row.sample_id),
                    "method": str(row.method),
                    "mcc_mode": str(row.mcc_mode),
                    "num_task_points": int(row.num_task_points),
                    "num_success_steps": int(row.num_success_steps),
                    "num_failed_steps": int(row.num_failed_steps),
                    "sample_status": str(row.sample_status),
                    "total_decision_time_sec": _format_float(row.total_decision_time_sec),
                    "total_execution_time_sec": _format_float(row.total_execution_time_sec),
                    "total_pipeline_time_sec": _format_float(row.total_pipeline_time_sec),
                    "avg_decision_time_sec": _format_float(row.avg_decision_time_sec),
                    "avg_execution_time_sec": _format_float(row.avg_execution_time_sec),
                    "max_decision_time_sec": _format_float(row.max_decision_time_sec),
                    "max_execution_time_sec": _format_float(row.max_execution_time_sec),
                    "failed_task_point_id": int(row.failed_task_point_id),
                    "failure_reason": str(row.failure_reason),
                }
            )


def _make_fwik_config(node) -> tuple[FutureWindowIKConfig, int]:
    candidate_count = int(node.declare_parameter("candidate_count", 0).value)
    num_ik_solutions = int(node.declare_parameter("num_ik_solutions", 40).value)
    if candidate_count > 0:
        num_ik_solutions = int(candidate_count)

    config = FutureWindowIKConfig(
        window_size=int(node.declare_parameter("window_size", 3).value),
        candidate_count=int(num_ik_solutions),
        future_paths_per_candidate=int(
            node.declare_parameter("future_paths_per_candidate", 8).value
        ),
        max_attempts_per_point=int(node.declare_parameter("max_attempts_per_point", 800).value),
        ik_timeout_s=float(node.declare_parameter("ik_timeout_s", 0.001).value),
        enable_uniqueness_filter=_as_bool(
            node.declare_parameter("enable_uniqueness_filter", False).value
        ),
        uniqueness_resolution_rad=float(node.declare_parameter("uniqueness_resolution_rad", 0.01).value),
        random_seed=int(node.declare_parameter("random_seed", 7).value),
        condition_ratio_min=float(node.declare_parameter("condition_ratio_min", 1e-4).value),
        enable_self_collision_filter=_as_bool(
            node.declare_parameter("enable_self_collision_filter", False).value
        ),
        current_state_reuse_tolerance_rad=float(
            node.declare_parameter("current_state_reuse_tolerance_rad", 1e-6).value
        ),
        require_collision_checker=_as_bool(
            node.declare_parameter("require_collision_checker", True).value
        ),
        require_singularity_check=_as_bool(
            node.declare_parameter("require_singularity_check", True).value
        ),
    )
    return config, int(num_ik_solutions)


def _run_pipeline(
    *,
    task_stream: TaskStream,
    decision_stream: Any,
    execution_stream: ExecutionStream,
    method: str,
    mcc_mode: str,
    window_size: int,
    logger,
    visual_trace_recorder: VisualTraceRecorder | None = None,
) -> tuple[list[StepRecord], list[SampleSummary]]:
    step_rows: list[StepRecord] = []
    summary_rows: list[SampleSummary] = []

    for sample in task_stream.iter_samples():
        current_q = sample.initial_q
        sample_step_rows: list[StepRecord] = []
        sample_status = "success"
        failed_task_point_id = -1
        failure_reason = ""
        sample_trace = (
            visual_trace_recorder.start_sample(sample)
            if visual_trace_recorder is not None
            else None
        )

        for task_point_id in range(len(sample.task_points)):
            task_point = sample.task_points[int(task_point_id)]
            current_step_q = np.asarray(current_q, dtype=float).copy()
            if method == "fwik":
                window_points = task_stream.get_window(
                    sample=sample,
                    step_id=task_point_id,
                    window_size=window_size,
                )
                decision = decision_stream.decide(
                    current_q=current_q,
                    window_points=window_points,
                    sample_id=sample.sample_id,
                    task_point_id=task_point_id,
                )
            elif method == "mcc":
                decision = decision_stream.decide(
                    current_q=current_q,
                    task_point=task_point,
                    sample_id=sample.sample_id,
                    task_point_id=task_point_id,
                )
            elif method == "relaxedik":
                decision = decision_stream.decide(
                    current_q=current_q,
                    task_point=task_point,
                    sample_id=sample.sample_id,
                    task_point_id=task_point_id,
                )
            else:
                raise ValueError(f"unsupported method={method!r}")

            if decision.chosen_q is None:
                execution_time_sec = -1.0
                step_overlap_time_sec = PipelineTimer.step_overlap_time_sec(
                    decision.decision_time_sec,
                    execution_time_sec,
                )
                row = StepRecord(
                    sample_id=int(sample.sample_id),
                    task_point_id=int(task_point_id),
                    chosen_path_rank=int(decision.chosen_path_rank),
                    decision_time_sec=float(decision.decision_time_sec),
                    execution_time_sec=float(execution_time_sec),
                    step_overlap_time_sec=float(step_overlap_time_sec),
                    edge_collision_status=int(decision.edge_collision_status),
                    num_collision_rejected=int(decision.num_collision_rejected),
                    step_status=str(decision.step_status),
                )
                sample_step_rows.append(row)
                step_rows.append(row)
                if visual_trace_recorder is not None:
                    visual_trace_recorder.record_step(
                        sample_trace,
                        task_point_id=int(task_point_id),
                        task_point=task_point,
                        current_q=current_step_q,
                        decision=decision,
                        execution=None,
                        step_status=str(decision.step_status),
                        failure_reason=decision.failure_reason or decision.step_status,
                    )
                sample_status = "failed"
                failed_task_point_id, failure_reason = _mark_first_failure(
                    failed_task_point_id=failed_task_point_id,
                    failure_reason=failure_reason,
                    task_point_id=task_point_id,
                    reason=decision.failure_reason or decision.step_status,
                )
                if method == "mcc":
                    continue
                break

            execution = execution_stream.execute(
                start_q=current_q,
                goal_q=decision.chosen_q,
                planning_result=decision.planning_result,
            )

            if execution.execution_status != "success":
                step_status = "failed_planning"
                sample_status = "failed"
                if method == "relaxedik":
                    _warn_relaxedik_planning_failure(
                        logger=logger,
                        sample_id=int(sample.sample_id),
                        task_point_id=int(task_point_id),
                        task_point=task_point,
                        current_q=current_q,
                        chosen_q=decision.chosen_q,
                        execution_note=execution.note or step_status,
                    )
                failed_task_point_id, failure_reason = _mark_first_failure(
                    failed_task_point_id=failed_task_point_id,
                    failure_reason=failure_reason,
                    task_point_id=task_point_id,
                    reason=execution.note or step_status,
                )
                execution_time_sec = -1.0
                step_overlap_time_sec = PipelineTimer.step_overlap_time_sec(
                    decision.decision_time_sec,
                    execution_time_sec,
                )
                row = StepRecord(
                    sample_id=int(sample.sample_id),
                    task_point_id=int(task_point_id),
                    chosen_path_rank=int(decision.chosen_path_rank),
                    decision_time_sec=float(decision.decision_time_sec),
                    execution_time_sec=float(execution_time_sec),
                    step_overlap_time_sec=float(step_overlap_time_sec),
                    edge_collision_status=1,
                    num_collision_rejected=int(decision.num_collision_rejected),
                    step_status=str(step_status),
                )
                sample_step_rows.append(row)
                step_rows.append(row)
                if visual_trace_recorder is not None:
                    visual_trace_recorder.record_step(
                        sample_trace,
                        task_point_id=int(task_point_id),
                        task_point=task_point,
                        current_q=current_step_q,
                        decision=decision,
                        execution=execution,
                        step_status=str(step_status),
                        failure_reason=execution.note or step_status,
                    )
                current_q = np.asarray(decision.chosen_q, dtype=float)
                continue
            else:
                execution_time_sec = float(execution.trajectory_duration_sec)
                step_status = "success"

            step_overlap_time_sec = PipelineTimer.step_overlap_time_sec(
                decision.decision_time_sec,
                execution_time_sec,
            )
            row = StepRecord(
                sample_id=int(sample.sample_id),
                task_point_id=int(task_point_id),
                chosen_path_rank=int(decision.chosen_path_rank),
                decision_time_sec=float(decision.decision_time_sec),
                execution_time_sec=float(execution_time_sec),
                step_overlap_time_sec=float(step_overlap_time_sec),
                edge_collision_status=int(decision.edge_collision_status),
                num_collision_rejected=int(decision.num_collision_rejected),
                step_status=str(step_status),
            )
            sample_step_rows.append(row)
            step_rows.append(row)
            if visual_trace_recorder is not None:
                visual_trace_recorder.record_step(
                    sample_trace,
                    task_point_id=int(task_point_id),
                    task_point=task_point,
                    current_q=current_step_q,
                    decision=decision,
                    execution=execution,
                    step_status=str(step_status),
                    failure_reason="",
                )

            current_q = decision.chosen_q

        summary = PipelineTimer.summarize(
            sample_id=sample.sample_id,
            method=method,
            mcc_mode=mcc_mode,
            num_task_points=len(sample.task_points),
            step_records=sample_step_rows,
            sample_status=sample_status,
            failed_task_point_id=failed_task_point_id,
            failure_reason=failure_reason,
        )
        summary_rows.append(summary)
        if visual_trace_recorder is not None:
            visual_trace_recorder.maybe_write(sample_trace, summary)
        logger.info(
            f"sample {sample.sample_id} finished: "
            f"status={summary.sample_status} "
            f"success_steps={summary.num_success_steps}/{summary.num_task_points} "
            f"failed_steps={summary.num_failed_steps} "
            f"pipeline_time={summary.total_pipeline_time_sec:.6g}s"
        )

    return step_rows, summary_rows


def main() -> None:
    import rclpy

    rclpy.init()
    node = None
    ctx: RobotContext | None = None
    task_stream: TaskStream | None = None
    try:
        node = rclpy.create_node("future_window_pipeline")
        dataset_path = str(node.declare_parameter("dataset_path", "task_point_dataset.npz").value)
        output_dir_arg = str(node.declare_parameter("output_dir", "").value)
        step_csv_arg = str(node.declare_parameter("step_csv", "").value)
        summary_csv_arg = str(node.declare_parameter("summary_csv", "").value)
        visual_trace = _as_bool(node.declare_parameter("visual_trace", True).value)
        visual_trace_path_arg = str(node.declare_parameter("visual_trace_path", "").value)
        visual_trace_interpolation_steps = int(
            node.declare_parameter("visual_trace_interpolation_steps", 50).value
        )
        method, mcc_mode = _resolve_method_and_mcc_mode(
            node.declare_parameter("method", "fwik").value,
            node.declare_parameter("mcc_mode", "simple").value,
            node.declare_parameter("mode", "").value,
        )
        relaxedik_core_path = str(node.declare_parameter("relaxedik_core_path", "").value)
        relaxedik_setting_file = str(
            node.declare_parameter("relaxedik_setting_file", "example_settings/panda_jazzy.yaml").value
        )
        num_sample = int(node.declare_parameter("num_sample", 50).value)
        num_points = int(node.declare_parameter("num_points", 0).value)
        sample_start_index = int(node.declare_parameter("sample_start_index", 0).value)
        sample_id_base = int(node.declare_parameter("sample_id_base", 1).value)
        group = str(node.declare_parameter("group", "panda_arm").value)
        tip_link = str(node.declare_parameter("tip_link", "panda_link8").value)
        soft_limit = _as_bool(node.declare_parameter("soft_limit", True).value)

        config, num_ik_solutions = _make_fwik_config(node)
        require_collision_checker = bool(config.require_collision_checker)
        if method == "relaxedik":
            require_collision_checker = False

        ctx = load_robot_context(
            node_name="future_window_pipeline_moveit",
            group=group,
            tip_link=tip_link,
            require_collision_checker=require_collision_checker,
            enable_collision_checker=True,
            soft_limit=soft_limit,
        )
        task_stream = TaskStream(
            dataset_path=dataset_path,
            config=config,
            sample_start_index=sample_start_index,
            sample_limit=num_sample,
            num_task_points=num_points,
            sample_id_base=sample_id_base,
        )
        effective_sample_count = int(task_stream.sample_end_index) - int(sample_start_index)
        resolved_num_points = int(task_stream.resolved_num_task_points)
        step_csv, summary_csv = _resolve_output_paths(
            output_dir_arg=output_dir_arg,
            step_csv_arg=step_csv_arg,
            summary_csv_arg=summary_csv_arg,
            num_sample=effective_sample_count,
            num_points=resolved_num_points,
            num_ik_solutions=num_ik_solutions,
            window_size=int(config.window_size),
            method=method,
            mcc_mode=mcc_mode,
        )
        visual_trace_path = _resolve_visual_trace_path(
            visual_trace_path_arg,
            default_dir=summary_csv.parent,
        )
        pilz_planner = JointTargetPlanner(ctx)
        if method == "fwik":
            ik_solver = FutureWindowIK(ctx, config)
            edge_collision = _as_bool(node.declare_parameter("edge_collision", True).value)
            edge_collision_model_path = str(
                node.declare_parameter(
                    "edge_collision_model_path",
                    _default_data_path("model_92.pt"),
                ).value
            )
            edge_collision_threshold = _optional_threshold(
                float(node.declare_parameter("edge_collision_threshold", -1.0).value)
            )
            edge_collision_device = str(node.declare_parameter("edge_collision_device", "cpu").value)
            torch_venv_path = str(node.declare_parameter("torch_venv_path", "").value)
            edge_collision_prefill_paths = int(
                node.declare_parameter("edge_collision_prefill_paths", 1).value
            )
            edge_collision_chunk_paths = int(
                node.declare_parameter("edge_collision_chunk_paths", 8).value
            )
            edge_collision_cache_max_edges = int(
                node.declare_parameter("edge_collision_cache_max_edges", 50000).value
            )
            col_win_size = int(node.declare_parameter("col_win_size", 2).value)
            edge_collision_predictor = (
                EdgeCollisionPredictor(
                    edge_collision_model_path,
                    device=edge_collision_device,
                    threshold=edge_collision_threshold,
                    torch_venv_path=torch_venv_path,
                )
                if bool(edge_collision)
                else None
            )
            if edge_collision_predictor is not None:
                node.get_logger().info(
                    "FWIK edge collision model enabled: "
                    f"model={edge_collision_predictor.model_path} "
                    f"threshold={edge_collision_predictor.threshold:.6g} "
                    f"device={edge_collision_predictor.device} "
                    f"prefill_paths={max(1, int(edge_collision_prefill_paths))} "
                    f"chunk_paths={max(1, int(edge_collision_chunk_paths))} "
                    f"cache_max_edges={int(edge_collision_cache_max_edges)} "
                    f"col_win_size={int(col_win_size)}"
                )
            decision_stream = FWIKDecisionStream(
                config=config,
                ik_solver=ik_solver,
                edge_collision_predictor=edge_collision_predictor,
                pilz_planner=pilz_planner,
                robot_model=ctx.robot_model,
                planning_scene=getattr(ctx.moveit_py, "planning_scene_monitor", None),
                logger=node.get_logger(),
                edge_collision_prefill_paths=edge_collision_prefill_paths,
                edge_collision_chunk_paths=edge_collision_chunk_paths,
                edge_collision_cache_max_edges=edge_collision_cache_max_edges,
                col_win_size=col_win_size,
            )
        elif method == "mcc":
            ik_solver = FutureWindowIK(ctx, config)
            decision_stream = MCCDecisionStream(
                config=config,
                ik_solver=ik_solver,
                pilz_planner=pilz_planner,
                robot_model=ctx.robot_model,
                planning_scene=getattr(ctx.moveit_py, "planning_scene_monitor", None),
                mode=mcc_mode,
                logger=node.get_logger(),
            )
        elif method == "relaxedik":
            decision_stream = RelaxedIKDecisionStream(
                config=config,
                relaxedik_solver_or_node=None,
                robot_model=ctx,
                planning_scene=getattr(ctx.moveit_py, "planning_scene_monitor", None),
                core_path=relaxedik_core_path,
                setting_file_path=relaxedik_setting_file,
                logger=node.get_logger(),
            )
        else:
            raise ValueError(f"unsupported method={method!r}")
        execution_stream = ExecutionStream(
            config=config,
            pilz_planner=pilz_planner,
            simulator=None,
        )

        node.get_logger().info(
            "resident IK pipeline: "
            f"method={method} mcc_mode={mcc_mode} "
            f"dataset={Path(dataset_path).expanduser()} "
            f"samples={sample_start_index + sample_id_base}.."
            f"{sample_start_index + sample_id_base + max(0, effective_sample_count) - 1} "
            f"num_points={resolved_num_points} window_size={int(config.window_size)} "
            f"num_ik_solutions={num_ik_solutions} "
            "ik_database=disabled "
            f"steps_csv={step_csv} summary_csv={summary_csv} "
            f"visual_trace={bool(visual_trace)} visual_trace_path={visual_trace_path}"
        )
        visual_trace_recorder = VisualTraceRecorder(
            enabled=bool(visual_trace),
            output_path=visual_trace_path,
            experiment={
                "method": method,
                "mcc_mode": mcc_mode,
                "dataset_path": str(Path(dataset_path).expanduser()),
                "soft_limit": bool(soft_limit),
                "group": group,
                "tip_link": tip_link,
                "num_sample": int(effective_sample_count),
                "num_points": int(resolved_num_points),
                "num_ik_solutions": int(num_ik_solutions),
                "window_size": int(config.window_size),
            },
            robot_context=ctx,
            interpolation_steps=int(visual_trace_interpolation_steps),
            logger=node.get_logger(),
        )

        step_rows, summary_rows = _run_pipeline(
            task_stream=task_stream,
            decision_stream=decision_stream,
            execution_stream=execution_stream,
            method=method,
            mcc_mode=mcc_mode,
            window_size=int(config.window_size),
            logger=node.get_logger(),
            visual_trace_recorder=visual_trace_recorder,
        )

        _write_step_csv(step_csv, step_rows)
        _write_summary_csv(summary_csv, summary_rows)
        node.get_logger().info(f"wrote steps CSV: {step_csv} rows={len(step_rows)}")
        node.get_logger().info(f"wrote summary CSV: {summary_csv} rows={len(summary_rows)}")
        if bool(visual_trace) and not visual_trace_recorder.captured:
            node.get_logger().info("visual trace sample not captured: no failed sample with >2 successes")
    finally:
        if task_stream is not None:
            try:
                task_stream.close()
            except Exception:
                pass
        if ctx is not None:
            try:
                ctx.moveit_py.shutdown()
            except Exception:
                pass
        if node is not None:
            node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
