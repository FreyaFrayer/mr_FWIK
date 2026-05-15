from __future__ import annotations

from typing import Sequence

import numpy as np

from .dataset import TaskPointDataset
from .future_window_ik import FutureWindowIK
from .ik_solution_recorder import IKSolutionH5Recorder
from .robot_context import load_robot_context
from .types import FutureWindowIKConfig, TaskPoint


def _as_bool(value: object) -> bool:
    if isinstance(value, bool):
        return bool(value)
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def _effective_task_count(task_num: int, points_per_sample: int) -> int:
    raw = int(task_num)
    if raw <= 0:
        return int(points_per_sample)
    if raw > int(points_per_sample):
        raise ValueError(
            f"task_num={raw} exceeds dataset points_per_sample={int(points_per_sample)}"
        )
    return raw


def _sample_points(dataset: TaskPointDataset, sample_index: int, task_num: int) -> list[TaskPoint]:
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


def _warn(logger: object, message: str) -> None:
    for method_name in ("warning", "warn"):
        fn = getattr(logger, method_name, None)
        if fn is not None:
            fn(message)
            return
    print(message)


def _format_missing(missing: Sequence[tuple[int, int, int]]) -> str:
    preview = ", ".join(
        f"sample={sample_index + 1},point={point_index + 1},found={found}"
        for sample_index, point_index, found in list(missing)[:8]
    )
    suffix = "" if len(missing) <= 8 else f", ... total={len(missing)}"
    return preview + suffix


def main() -> None:
    import rclpy

    rclpy.init()
    node = rclpy.create_node("future_window_ik_build_ik_database")

    dataset_path = str(node.declare_parameter("dataset_path", "task_point_dataset.h5").value)
    ik_solutions_h5_path = str(
        node.declare_parameter("ik_solutions_h5_path", "data/ik_solutions.h5").value
    )
    sample_start_index = int(node.declare_parameter("sample_start_index", 0).value)
    sample_limit = int(node.declare_parameter("sample_limit", 0).value)
    task_num_arg = int(node.declare_parameter("task_num", 0).value)
    group = str(node.declare_parameter("group", "panda_arm").value)
    tip_link = str(node.declare_parameter("tip_link", "panda_link8").value)
    num_solutions = int(node.declare_parameter("num_solutions", 100).value)
    fail_on_incomplete = _as_bool(node.declare_parameter("fail_on_incomplete", False).value)

    if num_solutions <= 0:
        raise ValueError(f"num_solutions must be positive, got {num_solutions}")
    if not ik_solutions_h5_path.strip():
        raise ValueError("ik_solutions_h5_path must not be empty for IK database generation")

    config = FutureWindowIKConfig(
        window_size=1,
        candidate_count=int(num_solutions),
        max_attempts_per_point=int(node.declare_parameter("max_attempts_per_point", 800).value),
        ik_timeout_s=float(node.declare_parameter("ik_timeout_s", 0.05).value),
        enable_uniqueness_filter=_as_bool(
            node.declare_parameter("enable_uniqueness_filter", False).value
        ),
        uniqueness_resolution_rad=float(node.declare_parameter("uniqueness_resolution_rad", 0.001).value),
        random_seed=int(node.declare_parameter("random_seed", 7).value),
        interpolation_steps=int(node.declare_parameter("interpolation_steps", 6).value),
        condition_ratio_min=float(node.declare_parameter("condition_ratio_min", 1e-4).value),
        enable_self_collision_filter=_as_bool(
            node.declare_parameter("enable_self_collision_filter", False).value
        ),
        require_collision_checker=_as_bool(
            node.declare_parameter("require_collision_checker", False).value
        ),
        require_singularity_check=_as_bool(
            node.declare_parameter("require_singularity_check", True).value
        ),
    )

    ctx = None
    recorder = None
    try:
        ctx = load_robot_context(
            node_name="future_window_ik_build_ik_database_moveit",
            group=group,
            tip_link=tip_link,
            require_collision_checker=bool(config.require_collision_checker),
            enable_collision_checker=bool(config.enable_self_collision_filter),
        )

        with TaskPointDataset(dataset_path) as dataset:
            task_num = _effective_task_count(task_num_arg, dataset.points_per_sample)
            if sample_start_index < 0 or sample_start_index >= dataset.sample_count:
                raise ValueError(
                    f"sample_start_index={sample_start_index} outside [0, {dataset.sample_count})"
                )
            sample_end = dataset.sample_count
            if sample_limit > 0:
                sample_end = min(dataset.sample_count, sample_start_index + int(sample_limit))

            recorder = IKSolutionH5Recorder(
                ik_solutions_h5_path,
                num_samples=dataset.sample_count,
                num_task_points=task_num,
                num_solutions=int(num_solutions),
                dof=ctx.dof,
            )
            selector = FutureWindowIK(ctx, config, ik_solution_recorder=recorder)
            missing: list[tuple[int, int, int]] = []
            total_points = (sample_end - sample_start_index) * int(task_num)

            node.get_logger().info(
                "Building IK solution database: "
                f"dataset={dataset_path} "
                f"samples={sample_start_index + 1}..{sample_end} "
                f"task_num={task_num} "
                f"num_solutions={num_solutions} "
                f"output={ik_solutions_h5_path}"
            )

            processed = 0
            for sample_index in range(sample_start_index, sample_end):
                for point in _sample_points(dataset, sample_index, task_num):
                    layer = selector.sample_ik_solutions(point)
                    found = len(layer.candidates)
                    processed += 1
                    if found < int(num_solutions):
                        missing.append((sample_index, int(point.task_point_index or 0), found))
                        _warn(
                            node.get_logger(),
                            "IK database point has fewer solutions than requested: "
                            f"sample={sample_index + 1} "
                            f"task_point={int(point.task_point_index or 0) + 1} "
                            f"found={found}/{num_solutions}",
                        )
                node.get_logger().info(
                    f"sample {sample_index + 1:03d}/{sample_end:03d} done "
                    f"processed={processed}/{total_points}"
                )

            if missing and fail_on_incomplete:
                raise RuntimeError(
                    "IK database generation found incomplete points: "
                    + _format_missing(missing)
                )
            node.get_logger().info(
                "IK solution database complete: "
                f"output={ik_solutions_h5_path} "
                f"points={processed} "
                f"incomplete={len(missing)}"
            )
    finally:
        if recorder is not None:
            try:
                recorder.close()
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
