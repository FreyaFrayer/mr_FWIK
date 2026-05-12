from __future__ import annotations

import csv
import math
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .dataset import TaskPointDataset
from .mcc_controller import MoveItCartesianController
from .planning import JointTargetPlanner
from .robot_context import RobotContext, load_robot_context, make_robot_state
from .types import TaskPoint


CSV_COLUMNS = [
    "data_id",
    "task_point_index",
    "position_error_m",
    "orientation_error_rad",
    "calculation_time_s",
    "execution_time_s",
    "total_execution_time_s",
]


@dataclass(frozen=True)
class BenchmarkRow:
    data_id: int
    task_point_index: int
    position_error_m: float
    orientation_error_rad: float
    calculation_time_s: float
    execution_time_s: float
    total_execution_time_s: float | None = None


def _as_bool(value: object) -> bool:
    if isinstance(value, bool):
        return bool(value)
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def _format_default_output_name(
    *,
    task_index: int,
    task_num: int,
    timestamp: str | None = None,
) -> str:
    stamp = timestamp or datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"MCC_t{int(task_index):03d}_n{int(task_num):03d}_{stamp}.csv"


def _resolve_output_path(
    raw_path: str,
    *,
    task_index: int,
    task_num: int,
) -> Path:
    default_name = _format_default_output_name(task_index=task_index, task_num=task_num)
    raw = str(raw_path).strip()
    path = Path(raw).expanduser() if raw else Path("csv_dir") / default_name
    if raw and (raw.endswith(("/", "\\")) or path.is_dir()):
        path = path / default_name
    return path if path.is_absolute() else Path.cwd() / path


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

    state = make_robot_state(ctx, q)
    if ctx.collision_checker is not None:
        colliding = ctx.collision_checker(state)
        if colliding is None:
            raise RuntimeError("collision checker unavailable for dataset start joint configuration")
        if bool(colliding):
            raise RuntimeError("dataset start joint configuration is in self-collision")
    return q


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
    controller: MoveItCartesianController,
    planner: JointTargetPlanner,
    points: Sequence[TaskPoint],
    data_id: int,
    start_q: Sequence[float],
    fail_on_ik_error: bool,
    fail_on_planning_error: bool,
    logger: Any,
) -> list[BenchmarkRow]:
    current_q = np.asarray(start_q, dtype=float)
    rows: list[BenchmarkRow] = []

    for local_idx, point in enumerate(points):
        ik = controller.solve_ik(current_q, point)
        if ik.status != "ok" or ik.solution is None:
            message = (
                f"Trac-IK failed at data_id={data_id}, "
                f"task_point_index={local_idx + 1}: {ik.note}"
            )
            if fail_on_ik_error:
                raise RuntimeError(message)
            _warn(logger, message)
            rows.append(
                BenchmarkRow(
                    data_id=int(data_id),
                    task_point_index=int(local_idx + 1),
                    position_error_m=math.nan,
                    orientation_error_rad=math.nan,
                    calculation_time_s=float(ik.calculation_time_s),
                    execution_time_s=math.nan,
                )
            )
            continue

        selected_q = np.asarray(ik.solution.joint_positions, dtype=float)
        position_error_m, orientation_error_rad = _pose_error_for_solution(
            ctx,
            selected_q,
            point.pose_xyzw,
        )

        plan = planner.plan(current_q, selected_q)
        if plan.status != "ok":
            message = (
                f"OMPL execution planning failed at data_id={data_id}, "
                f"task_point_index={local_idx + 1}: {plan.note}"
            )
            if fail_on_planning_error:
                raise RuntimeError(message)
            _warn(logger, message)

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
                calculation_time_s=float(ik.calculation_time_s),
                execution_time_s=float(execution_time_s),
            )
        )

    return _with_total_execution_time(rows)


def _with_total_execution_time(rows: Sequence[BenchmarkRow]) -> list[BenchmarkRow]:
    out = list(rows)
    if not out:
        return out

    finite_times = [
        float(row.execution_time_s)
        for row in out
        if math.isfinite(float(row.execution_time_s))
    ]
    total_execution_time_s = math.fsum(finite_times)
    out[-1] = replace(out[-1], total_execution_time_s=float(total_execution_time_s))
    return out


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
                    "position_error_m": _format_float(row.position_error_m),
                    "orientation_error_rad": _format_float(row.orientation_error_rad),
                    "calculation_time_s": _format_float(row.calculation_time_s),
                    "execution_time_s": _format_float(row.execution_time_s),
                    "total_execution_time_s": _format_float(row.total_execution_time_s),
                }
            )


def main() -> None:
    import rclpy

    rclpy.init()
    node = rclpy.create_node("mcc_performance")

    dataset_path = str(node.declare_parameter("dataset_path", "task_point_dataset.h5").value)
    output_csv_arg = str(node.declare_parameter("output_csv", "").value)
    task_num = int(node.declare_parameter("task_num", 20).value)
    sample_start_index = int(node.declare_parameter("sample_start_index", 0).value)
    sample_limit = int(node.declare_parameter("sample_limit", 0).value)
    group = str(node.declare_parameter("group", "panda_arm").value)
    tip_link = str(node.declare_parameter("tip_link", "panda_link8").value)
    ik_timeout_s = float(node.declare_parameter("ik_timeout_s", 0.05).value)
    max_ik_attempts = int(node.declare_parameter("max_ik_attempts", 100).value)
    ik_random_seed = int(node.declare_parameter("ik_random_seed", 7).value)
    fail_on_ik_error = _as_bool(node.declare_parameter("fail_on_ik_error", True).value)
    fail_on_planning_error = _as_bool(node.declare_parameter("fail_on_planning_error", True).value)
    require_collision_checker = _as_bool(
        node.declare_parameter("require_collision_checker", True).value
    )

    output_csv = _resolve_output_path(
        output_csv_arg,
        task_index=sample_start_index,
        task_num=task_num,
    )

    ctx = None
    try:
        ctx = load_robot_context(
            node_name="mcc_performance_moveit",
            group=group,
            tip_link=tip_link,
            require_collision_checker=bool(require_collision_checker),
        )
        controller = MoveItCartesianController(
            ctx,
            ik_timeout_s=ik_timeout_s,
            max_ik_attempts=max_ik_attempts,
            random_seed=ik_random_seed,
        )
        planner = JointTargetPlanner(ctx)

        rows: list[BenchmarkRow] = []
        with TaskPointDataset(dataset_path) as dataset:
            _validate_task_count(task_num, dataset.points_per_sample)
            if not dataset.has_initial_joint_positions:
                raise RuntimeError(
                    "MCC performance benchmark requires dataset initial joint configurations"
                )
            if sample_start_index < 0 or sample_start_index >= dataset.sample_count:
                raise ValueError(
                    f"sample_start_index={sample_start_index} outside [0, {dataset.sample_count})"
                )
            sample_end = dataset.sample_count
            if sample_limit > 0:
                sample_end = min(dataset.sample_count, sample_start_index + sample_limit)

            node.get_logger().info(
                "MCC performance benchmark: "
                f"dataset={dataset_path} "
                f"samples={sample_start_index + 1}..{sample_end} "
                f"task_num={task_num} "
                f"ik_timeout_s={ik_timeout_s:.6g} "
                f"max_ik_attempts={max_ik_attempts} "
                f"planner=ompl/RRTConnect "
                f"output={output_csv}"
            )

            for sample_index in range(sample_start_index, sample_end):
                points = _sample_points(dataset, sample_index, task_num)
                start_q = _validate_start_q(ctx, dataset.initial_joint_positions(sample_index))
                rows.extend(
                    _run_one_sample(
                        ctx=ctx,
                        controller=controller,
                        planner=planner,
                        points=points,
                        data_id=sample_index + 1,
                        start_q=start_q,
                        fail_on_ik_error=bool(fail_on_ik_error),
                        fail_on_planning_error=bool(fail_on_planning_error),
                        logger=node.get_logger(),
                    )
                )
                node.get_logger().info(
                    f"sample {sample_index + 1:03d}/{sample_end:03d} finished: "
                    f"rows={len(rows)}"
                )

        _write_csv(output_csv, rows)
        node.get_logger().info(f"wrote CSV: {output_csv} rows={len(rows)}")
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
