from __future__ import annotations

from typing import Sequence

import numpy as np

from .dataset import TaskPointDataset
from .future_window_ik import FutureWindowIK
from .ik_solution_recorder import IKSolutionH5Recorder
from .robot_context import load_robot_context
from .types import FutureWindowIKConfig


def _as_float_list(value: object) -> list[float]:
    if value is None:
        return []
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        return [float(part.strip()) for part in text.replace(";", ",").split(",") if part.strip()]
    if isinstance(value, Sequence):
        return [float(v) for v in value]
    return []


def _as_bool(value: object) -> bool:
    if isinstance(value, bool):
        return bool(value)
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def main() -> None:
    import rclpy

    rclpy.init()
    node = rclpy.create_node("future_window_ik_dataset_demo")

    dataset_path = str(node.declare_parameter("dataset_path", "task_point_dataset.h5").value)
    ik_solutions_h5_path = str(
        node.declare_parameter("ik_solutions_h5_path", "data/ik_solutions.h5").value
    )
    sample_index = int(node.declare_parameter("sample_index", 0).value)
    start_point_index = int(node.declare_parameter("start_point_index", 0).value)
    max_steps = int(node.declare_parameter("max_steps", 0).value)
    group = str(node.declare_parameter("group", "panda_arm").value)
    tip_link = str(node.declare_parameter("tip_link", "panda_link8").value)
    current_joint_positions = _as_float_list(node.declare_parameter("current_joint_positions", "").value)

    config = FutureWindowIKConfig(
        window_size=int(node.declare_parameter("window_size", 5).value),
        candidate_count=int(node.declare_parameter("candidate_count", 16).value),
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
        require_collision_checker=_as_bool(
            node.declare_parameter("require_collision_checker", False).value
        ),
        require_singularity_check=_as_bool(
            node.declare_parameter("require_singularity_check", True).value
        ),
    )

    ctx = None
    ik_solution_recorder = None
    try:
        ctx = load_robot_context(
            node_name="future_window_ik_moveit",
            group=group,
            tip_link=tip_link,
            require_collision_checker=bool(config.require_collision_checker),
            enable_collision_checker=bool(
                config.enable_self_collision_filter or config.enable_self_collision_penalty
            ),
        )

        with TaskPointDataset(dataset_path) as dataset:
            if ik_solutions_h5_path.strip():
                ik_solution_recorder = IKSolutionH5Recorder(
                    ik_solutions_h5_path,
                    num_samples=dataset.sample_count,
                    num_task_points=dataset.points_per_sample,
                    num_solutions=int(config.candidate_count),
                    dof=ctx.dof,
                )
            selector = FutureWindowIK(
                ctx,
                config,
                ik_solution_recorder=ik_solution_recorder,
            )
            points = dataset.task_points(sample_index)

            if current_joint_positions:
                current_q = np.asarray(current_joint_positions, dtype=float)
                start_source = "current_joint_positions"
            elif dataset.has_initial_joint_positions:
                current_q = np.asarray(dataset.initial_joint_positions(sample_index), dtype=float)
                start_source = "dataset_initial_joint_positions"
            else:
                raise RuntimeError(
                    "FutureWindowIK requires the current joint configuration. "
                    "Use a dataset with initial_joint_positions/samples[:,0,:], "
                    "or pass current_joint_positions:=q1,q2,q3,q4,q5,q6,q7."
                )

            if current_q.shape[0] != ctx.dof:
                raise ValueError(
                    f"current joint vector length {current_q.shape[0]} does not match robot dof {ctx.dof}"
                )
            target_begin = int(start_point_index)

            available_steps = max(0, len(points) - target_begin)
            run_steps = available_steps if max_steps <= 0 else min(int(max_steps), available_steps)
            node.get_logger().info(
                "FutureWindowIK demo: "
                f"dataset={dataset_path} "
                f"sample={sample_index} "
                f"target_begin={target_begin} "
                f"steps={run_steps} "
                f"window={config.window_size} "
                f"candidates={config.candidate_count} "
                f"start={start_source} "
                f"ik_solutions={ik_solutions_h5_path if ik_solution_recorder is not None else 'disabled'}"
            )

            selected: list[list[float]] = []
            for step in range(run_steps):
                first = target_begin + step
                last = min(len(points), first + int(config.window_size))
                window = points[first:last]
                result = selector.select(current_q, window)
                current_q = np.asarray(result.solution.joint_positions, dtype=float)
                selected.append(current_q.tolist())
                node.get_logger().info(
                    f"step={step:03d} "
                    f"point={result.solution.metadata.get('point_name', '')} "
                    f"id={result.point_id} "
                    f"cost={result.total_cost:.6f} "
                    f"path={list(result.selected_indices)} "
                    f"cache={dict(result.cache_stats)} "
                    f"q={np.array2string(current_q, precision=5, separator=', ')}"
                )

            node.get_logger().info(f"FutureWindowIK demo finished. selected_count={len(selected)}")
    finally:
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
