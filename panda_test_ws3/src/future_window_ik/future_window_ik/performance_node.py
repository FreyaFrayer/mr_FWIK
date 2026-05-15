from __future__ import annotations

import csv
import math
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Any, Sequence

import numpy as np

from .dataset import TaskPointDataset
from .collision_result_recorder import (
    ResultCollisionH5Recorder,
    evaluate_execution_self_collision,
)
from .future_window_ik import FutureWindowIK
from .ik_solution_recorder import IKSolutionH5Recorder
from .planning import JointTargetPlanner
from .robot_context import RobotContext, compute_condition_ratio, load_robot_context, make_robot_state
from .types import FutureWindowIKConfig, IKSolution, TaskPoint


CSV_COLUMNS = [
    "data_id",
    "task_point_index",
    "position_error_m",
    "orientation_error_rad",
    "selection_time_s",
    "execution_time_s",
    "total_execution_time_s",
]


@dataclass(frozen=True)
class BenchmarkRow:
    data_id: int
    task_point_index: int
    position_error_m: float
    orientation_error_rad: float
    selection_time_s: float
    execution_time_s: float
    total_execution_time_s: float | None = None


def _as_bool(value: object) -> bool:
    if isinstance(value, bool):
        return bool(value)
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def _format_default_output_name(
    *,
    task_index: int,
    num_solutions: int,
    window_size: int,
    timestamp: str | None = None,
) -> str:
    stamp = timestamp or datetime.now().strftime("%Y%m%d_%H%M%S")
    return (
        f"FWIK_t{int(task_index):03d}_"
        f"ns{int(num_solutions):03d}_"
        f"ws{int(window_size):03d}_"
        f"{stamp}.csv"
    )


def _resolve_output_path(
    raw_path: str,
    *,
    task_index: int,
    num_solutions: int,
    window_size: int,
) -> Path:
    default_name = _format_default_output_name(
        task_index=task_index,
        num_solutions=num_solutions,
        window_size=window_size,
    )
    raw = str(raw_path).strip()
    path = Path(raw).expanduser() if raw else Path("csv_dir") / default_name
    if raw and (raw.endswith(("/", "\\")) or path.is_dir()):
        path = path / default_name
    return path if path.is_absolute() else Path.cwd() / path


def _effective_num_solutions(candidate_count: int, num_solutions: int) -> int:
    num_solutions = int(num_solutions)
    return num_solutions if num_solutions > 0 else int(candidate_count)


def _validate_task_count(task_num: int, points_per_sample: int) -> None:
    if int(task_num) <= 0:
        raise ValueError(f"task_num must be positive, got {int(task_num)}")
    if int(task_num) > 50:
        raise ValueError(f"task_num must be <= 50, got {int(task_num)}")
    if int(task_num) > int(points_per_sample):
        raise ValueError(
            f"task_num={int(task_num)} exceeds dataset points_per_sample={int(points_per_sample)}"
        )


def _sample_points(dataset: TaskPointDataset, sample_index: int, task_num: int) -> list[TaskPoint]:
    poses = dataset.poses(sample_index)[: int(task_num), :]
    names = dataset.names(sample_index)
    stride = max(int(dataset.points_per_sample), 50, int(task_num))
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


def _sample_valid_start_q(
    *,
    ctx: RobotContext,
    rng: np.random.Generator,
    max_attempts: int,
    condition_ratio_min: float,
    check_self_collision: bool,
    require_collision_checker: bool,
    require_singularity_check: bool,
) -> tuple[np.ndarray, int, float]:
    lower = ctx.lower_bounds
    upper = ctx.upper_bounds
    last_condition_ratio = math.nan
    last_collision_unavailable = False

    for attempt in range(1, max(1, int(max_attempts)) + 1):
        q = rng.uniform(lower, upper).astype(float)
        if not np.all(q >= lower) or not np.all(q <= upper):
            continue

        state = make_robot_state(ctx, q)
        if bool(check_self_collision) and ctx.collision_checker is not None:
            colliding = ctx.collision_checker(state)
            if colliding is None and bool(require_collision_checker):
                last_collision_unavailable = True
                continue
            if bool(colliding):
                continue
        elif bool(check_self_collision) and bool(require_collision_checker):
            last_collision_unavailable = True
            continue

        try:
            condition_ratio = float(compute_condition_ratio(state, ctx))
        except Exception:
            if bool(require_singularity_check):
                continue
            condition_ratio = math.inf

        last_condition_ratio = float(condition_ratio)
        if bool(require_singularity_check) and condition_ratio <= float(condition_ratio_min):
            continue

        return q, attempt, float(condition_ratio)

    note = "collision checker unavailable" if last_collision_unavailable else ""
    raise RuntimeError(
        "failed to sample a valid random start joint configuration "
        f"after {int(max_attempts)} attempts"
        f"{'; ' + note if note else ''}; last_condition_ratio={last_condition_ratio}"
    )


def _validate_start_q(
    *,
    ctx: RobotContext,
    start_q: Sequence[float],
    condition_ratio_min: float,
    check_self_collision: bool,
    require_collision_checker: bool,
    require_singularity_check: bool,
) -> tuple[np.ndarray, float]:
    q = np.asarray(start_q, dtype=float).reshape(-1)
    if q.shape != (ctx.dof,):
        raise ValueError(f"start joint vector shape {q.shape} does not match robot dof {ctx.dof}")
    if not np.all(np.isfinite(q)):
        raise ValueError("start joint vector contains non-finite values")

    tolerance = 1e-9
    if not np.all(q >= ctx.lower_bounds - tolerance) or not np.all(q <= ctx.upper_bounds + tolerance):
        raise ValueError("start joint vector is outside robot joint limits")

    state = make_robot_state(ctx, q)
    if bool(check_self_collision) and ctx.collision_checker is not None:
        colliding = ctx.collision_checker(state)
        if colliding is None and bool(require_collision_checker):
            raise RuntimeError("collision checker unavailable for dataset start joint configuration")
        if bool(colliding):
            raise RuntimeError("dataset start joint configuration is in self-collision")
    elif bool(check_self_collision) and bool(require_collision_checker):
        raise RuntimeError("collision checker unavailable for dataset start joint configuration")

    try:
        condition_ratio = float(compute_condition_ratio(state, ctx))
    except Exception as exc:
        if bool(require_singularity_check):
            raise RuntimeError(
                "failed to evaluate singularity for dataset start joint configuration"
            ) from exc
        condition_ratio = math.inf

    if bool(require_singularity_check) and condition_ratio <= float(condition_ratio_min):
        raise RuntimeError(
            "dataset start joint configuration is too close to singularity: "
            f"condition_ratio={condition_ratio:.6g} <= {float(condition_ratio_min):.6g}"
        )
    return q, float(condition_ratio)


def _pose_error_for_solution(
    ctx: RobotContext,
    q: Sequence[float],
    target_pose_xyzw: Sequence[float],
) -> tuple[float, float]:
    state = make_robot_state(ctx, q)
    actual_pose = state.get_pose(ctx.tip_link)
    actual_xyz = np.asarray(
        [
            float(actual_pose.position.x),
            float(actual_pose.position.y),
            float(actual_pose.position.z),
        ],
        dtype=float,
    )
    actual_quat = _normalize_quat_xyzw(
        [
            float(actual_pose.orientation.x),
            float(actual_pose.orientation.y),
            float(actual_pose.orientation.z),
            float(actual_pose.orientation.w),
        ]
    )

    target = [float(v) for v in target_pose_xyzw]
    if len(target) != 7:
        raise ValueError(f"target pose must contain 7 values, got {len(target)}")
    target_xyz = np.asarray(target[:3], dtype=float)
    target_quat = _normalize_quat_xyzw(target[3:7])

    pos_error = float(np.linalg.norm(actual_xyz - target_xyz))
    quat_dot = abs(float(np.dot(np.asarray(actual_quat), np.asarray(target_quat))))
    quat_dot = min(1.0, max(-1.0, quat_dot))
    ori_error = float(2.0 * math.acos(quat_dot))
    return pos_error, ori_error


def _normalize_quat_xyzw(raw: Sequence[float]) -> tuple[float, float, float, float]:
    x, y, z, w = [float(v) for v in raw]
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n <= 1e-12 or not math.isfinite(n):
        return (0.0, 0.0, 0.0, 1.0)
    return (x / n, y / n, z / n, w / n)


def _warn(logger: Any, message: str) -> None:
    for method_name in ("warning", "warn"):
        fn = getattr(logger, method_name, None)
        if fn is not None:
            fn(message)
            return
    print(message)


def _run_one_sample(
    *,
    ctx: RobotContext,
    selector: FutureWindowIK,
    planner: JointTargetPlanner,
    points: Sequence[TaskPoint],
    data_id: int,
    start_q: Sequence[float],
    window_size: int,
    fail_on_planning_error: bool,
    collision_recorder: ResultCollisionH5Recorder | None,
    logger: Any,
) -> list[BenchmarkRow]:
    task_num = int(len(points))
    window_size = int(window_size)
    if window_size <= 0:
        raise ValueError(f"window_size must be positive, got {window_size}")
    if task_num < window_size:
        raise ValueError(
            f"task_num={task_num} is smaller than window_size={window_size}; "
            "cannot form the required final full window"
        )

    last_full_start = task_num - window_size
    last_full_path: Sequence[IKSolution] | None = None
    current_q = np.asarray(start_q, dtype=float)
    rows: list[BenchmarkRow] = []

    for local_idx, point in enumerate(points):
        if local_idx <= last_full_start:
            window = list(points[local_idx : local_idx + window_size])
            t0 = perf_counter()
            result = selector.select(current_q, window)
            selection_time_s = float(perf_counter() - t0)
            solution = result.solution
            if local_idx == last_full_start:
                last_full_path = list(result.selected_path)
        else:
            if last_full_path is None:
                raise RuntimeError("missing final full-window selected path")
            solution = last_full_path[local_idx - last_full_start]
            selection_time_s = 0.0

        selected_q = np.asarray(solution.joint_positions, dtype=float)
        position_error_m, orientation_error_rad = _pose_error_for_solution(
            ctx,
            selected_q,
            point.pose_xyzw,
        )

        plan = planner.plan(current_q, selected_q)
        if plan.status != "ok":
            message = (
                f"Pilz execution planning failed at data_id={data_id}, "
                f"task_point_index={local_idx + 1}: {plan.note}"
            )
            if fail_on_planning_error:
                raise RuntimeError(message)
            _warn(logger, message)

        if collision_recorder is not None:
            ik_col, path_col = evaluate_execution_self_collision(
                ctx=ctx,
                start_q=current_q,
                goal_q=selected_q,
                plan=plan,
                interpolation_steps=int(selector.config.interpolation_steps),
            )
            collision_recorder.record(
                point,
                chosen_ik_id=int(solution.index),
                ik_col=int(ik_col),
                path_col=int(path_col),
            )

        execution_time_s = float(plan.trajectory_time_s)
        current_q = np.asarray(
            plan.final_joint_positions if plan.status == "ok" else selected_q,
            dtype=float,
        )

        rows.append(
            BenchmarkRow(
                data_id=int(data_id),
                task_point_index=int(local_idx + 1),
                position_error_m=float(position_error_m),
                orientation_error_rad=float(orientation_error_rad),
                selection_time_s=float(selection_time_s),
                execution_time_s=float(execution_time_s),
            )
        )

    return _with_total_execution_time(rows)


def _with_total_execution_time(rows: Sequence[BenchmarkRow]) -> list[BenchmarkRow]:
    out = list(rows)
    if not out:
        return out

    total_execution_time_s = math.fsum(float(row.execution_time_s) for row in out)
    out[-1] = replace(out[-1], total_execution_time_s=float(total_execution_time_s))
    return out


def _write_csv(path: Path, rows: Sequence[BenchmarkRow]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "data_id": int(row.data_id),
                    "task_point_index": int(row.task_point_index),
                    "position_error_m": f"{float(row.position_error_m):.12g}",
                    "orientation_error_rad": f"{float(row.orientation_error_rad):.12g}",
                    "selection_time_s": f"{float(row.selection_time_s):.12g}",
                    "execution_time_s": f"{float(row.execution_time_s):.12g}",
                    "total_execution_time_s": (
                        ""
                        if row.total_execution_time_s is None
                        else f"{float(row.total_execution_time_s):.12g}"
                    ),
                }
            )


def main() -> None:
    import rclpy

    rclpy.init()
    node = rclpy.create_node("future_window_ik_performance")

    dataset_path = str(node.declare_parameter("dataset_path", "task_point_dataset.h5").value)
    ik_solutions_h5_path = str(
        node.declare_parameter("ik_solutions_h5_path", "data/ik_solutions.h5").value
    )
    result_and_collision_h5_path = str(
        node.declare_parameter(
            "result_and_collision_h5_path",
            "data/result_and_collision.h5",
        ).value
    )
    output_csv_arg = str(node.declare_parameter("output_csv", "").value)
    task_num = int(node.declare_parameter("task_num", 20).value)
    sample_start_index = int(node.declare_parameter("sample_start_index", 0).value)
    sample_limit = int(node.declare_parameter("sample_limit", 0).value)
    group = str(node.declare_parameter("group", "panda_arm").value)
    tip_link = str(node.declare_parameter("tip_link", "panda_link8").value)
    start_random_seed = int(node.declare_parameter("start_random_seed", 2026).value)
    max_start_attempts = int(node.declare_parameter("max_start_attempts", 5000).value)
    fail_on_planning_error = _as_bool(node.declare_parameter("fail_on_planning_error", True).value)
    num_solutions = _effective_num_solutions(
        candidate_count=int(node.declare_parameter("candidate_count", 100).value),
        num_solutions=int(node.declare_parameter("num_solutions", 0).value),
    )

    config = FutureWindowIKConfig(
        window_size=int(node.declare_parameter("window_size", 3).value),
        candidate_count=int(num_solutions),
        max_attempts_per_point=int(node.declare_parameter("max_attempts_per_point", 800).value),
        ik_timeout_s=float(node.declare_parameter("ik_timeout_s", 0.001).value),
        enable_uniqueness_filter=_as_bool(
            node.declare_parameter("enable_uniqueness_filter", False).value
        ),
        uniqueness_resolution_rad=float(node.declare_parameter("uniqueness_resolution_rad", 0.01).value),
        random_seed=int(node.declare_parameter("random_seed", 7).value),
        interpolation_steps=int(node.declare_parameter("interpolation_steps", 6).value),
        condition_ratio_min=float(node.declare_parameter("condition_ratio_min", 1e-4).value),
        near_joint_limit_margin=float(node.declare_parameter("near_joint_limit_margin", 0.05).value),
        w_col=float(node.declare_parameter("w_col", 0.2).value),
        w_sin=float(node.declare_parameter("w_sin", 0.05).value),
        w_lim=float(node.declare_parameter("w_lim", 0.05).value),
        enable_self_collision_filter=_as_bool(
            node.declare_parameter("enable_self_collision_filter", False).value
        ),
        enable_self_collision_penalty=_as_bool(
            node.declare_parameter("enable_self_collision_penalty", False).value
        ),
        enable_singularity_penalty=_as_bool(
            node.declare_parameter("enable_singularity_penalty", False).value
        ),
        enable_near_joint_limit_penalty=_as_bool(
            node.declare_parameter("enable_near_joint_limit_penalty", False).value
        ),
        current_state_reuse_tolerance_rad=float(
            node.declare_parameter("current_state_reuse_tolerance_rad", 1e-6).value
        ),
        require_collision_checker=_as_bool(
            node.declare_parameter("require_collision_checker", False).value
        ),
        require_singularity_check=_as_bool(
            node.declare_parameter("require_singularity_check", True).value
        ),
    )
    output_csv = _resolve_output_path(
        output_csv_arg,
        task_index=sample_start_index,
        num_solutions=int(config.candidate_count),
        window_size=int(config.window_size),
    )

    ctx = None
    ik_solution_recorder = None
    collision_recorder = None
    try:
        ctx = load_robot_context(
            node_name="future_window_ik_performance_moveit",
            group=group,
            tip_link=tip_link,
            require_collision_checker=bool(config.require_collision_checker),
            enable_collision_checker=bool(
                config.enable_self_collision_filter or config.enable_self_collision_penalty
                or result_and_collision_h5_path.strip()
            ),
        )
        planner = JointTargetPlanner(ctx)
        rng = np.random.default_rng(start_random_seed)

        rows: list[BenchmarkRow] = []
        with TaskPointDataset(dataset_path) as dataset:
            _validate_task_count(task_num, dataset.points_per_sample)
            if sample_start_index < 0 or sample_start_index >= dataset.sample_count:
                raise ValueError(
                    f"sample_start_index={sample_start_index} outside [0, {dataset.sample_count})"
                )
            sample_end = dataset.sample_count
            if sample_limit > 0:
                sample_end = min(dataset.sample_count, sample_start_index + sample_limit)

            if ik_solutions_h5_path.strip():
                ik_solution_recorder = IKSolutionH5Recorder(
                    ik_solutions_h5_path,
                    num_samples=dataset.sample_count,
                    num_task_points=task_num,
                    num_solutions=int(config.candidate_count),
                    dof=ctx.dof,
                )
            if result_and_collision_h5_path.strip():
                collision_recorder = ResultCollisionH5Recorder(
                    result_and_collision_h5_path,
                    num_samples=dataset.sample_count,
                    num_task_points=task_num,
                )
            selector = FutureWindowIK(
                ctx,
                config,
                ik_solution_recorder=ik_solution_recorder,
            )

            node.get_logger().info(
                "FutureWindowIK performance benchmark: "
                f"dataset={dataset_path} "
                f"samples={sample_start_index + 1}..{sample_end} "
                f"task_num={task_num} "
                f"window={int(config.window_size)} "
                f"candidates={int(config.candidate_count)} "
                f"start_source="
                f"{'dataset_initial_joint_positions' if dataset.has_initial_joint_positions else 'random_valid_sample'} "
                f"output={output_csv} "
                f"ik_solutions={ik_solutions_h5_path if ik_solution_recorder is not None else 'disabled'} "
                f"result_and_collision={result_and_collision_h5_path if collision_recorder is not None else 'disabled'}"
            )

            for sample_index in range(sample_start_index, sample_end):
                points = _sample_points(dataset, sample_index, task_num)
                if dataset.has_initial_joint_positions:
                    start_q, ratio = _validate_start_q(
                        ctx=ctx,
                        start_q=dataset.initial_joint_positions(sample_index),
                        condition_ratio_min=float(config.condition_ratio_min),
                        check_self_collision=bool(config.enable_self_collision_filter),
                        require_collision_checker=bool(config.require_collision_checker),
                        require_singularity_check=bool(config.require_singularity_check),
                    )
                    start_summary = (
                        "start_source=dataset_initial_joint_positions "
                        f"start_condition_ratio={ratio:.6g}"
                    )
                else:
                    start_q, attempts, ratio = _sample_valid_start_q(
                        ctx=ctx,
                        rng=rng,
                        max_attempts=max_start_attempts,
                        condition_ratio_min=float(config.condition_ratio_min),
                        check_self_collision=bool(config.enable_self_collision_filter),
                        require_collision_checker=bool(config.require_collision_checker),
                        require_singularity_check=bool(config.require_singularity_check),
                    )
                    start_summary = (
                        "start_source=random_valid_sample "
                        f"start_attempts={attempts} "
                        f"start_condition_ratio={ratio:.6g}"
                    )
                rows.extend(
                    _run_one_sample(
                        ctx=ctx,
                        selector=selector,
                        planner=planner,
                        points=points,
                        data_id=sample_index + 1,
                        start_q=start_q,
                        window_size=int(config.window_size),
                        fail_on_planning_error=bool(fail_on_planning_error),
                        collision_recorder=collision_recorder,
                        logger=node.get_logger(),
                    )
                )
                node.get_logger().info(
                    f"sample {sample_index + 1:03d}/{sample_end:03d} finished: "
                    f"{start_summary} "
                    f"rows={len(rows)}"
                )

        _write_csv(output_csv, rows)
        node.get_logger().info(f"wrote CSV: {output_csv} rows={len(rows)}")
    finally:
        if collision_recorder is not None:
            try:
                collision_recorder.close()
            except Exception:
                pass
        if ik_solution_recorder is not None:
            try:
                ik_solution_recorder.close()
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
