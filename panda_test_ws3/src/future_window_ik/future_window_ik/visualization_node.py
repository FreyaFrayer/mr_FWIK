from __future__ import annotations

import math
import time
from dataclasses import dataclass
from time import perf_counter
from typing import Any, Sequence

import numpy as np

from .collision_result_recorder import (
    ResultCollisionH5Recorder,
    evaluate_execution_self_collision,
)
from .dataset import TaskPointDataset
from .future_window_ik import FutureWindowIK
from .ik_solution_recorder import IKSolutionH5Recorder
from .planning import JointPlanResult, JointTargetPlanner
from .robot_context import RobotContext, load_robot_context
from .types import FutureWindowIKConfig, IKSolution, TaskPoint


@dataclass(frozen=True)
class PlannedSegment:
    point: TaskPoint
    solution: IKSolution
    plan: JointPlanResult
    start_q: Sequence[float]
    goal_q: Sequence[float]
    selection_time_s: float


@dataclass(frozen=True)
class TimedJointPoint:
    time_s: float
    q: np.ndarray


def _as_bool(value: object) -> bool:
    if isinstance(value, bool):
        return bool(value)
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def _as_float_list(value: object, *, expected: int | None = None) -> list[float]:
    if value is None:
        return []
    if isinstance(value, str):
        text = value.strip()
        if not text:
            out = []
        else:
            out = [float(part.strip()) for part in text.replace(";", ",").split(",") if part.strip()]
    elif isinstance(value, Sequence):
        out = [float(v) for v in value]
    else:
        out = []
    if expected is not None and len(out) != int(expected):
        raise ValueError(f"expected {int(expected)} floats, got {len(out)}")
    return out


def _effective_num_solutions(candidate_count: int, num_solutions: int) -> int:
    num_solutions = int(num_solutions)
    return num_solutions if num_solutions > 0 else int(candidate_count)


def _validate_task_count(task_num: int, points_per_sample: int, window_size: int) -> None:
    if int(task_num) <= 0:
        raise ValueError(f"task_num must be positive, got {int(task_num)}")
    if int(task_num) > int(points_per_sample):
        raise ValueError(
            f"task_num={int(task_num)} exceeds dataset points_per_sample={int(points_per_sample)}"
        )
    if int(window_size) <= 0:
        raise ValueError(f"window_size must be positive, got {int(window_size)}")
    if int(task_num) < int(window_size):
        raise ValueError(
            f"task_num={int(task_num)} is smaller than window_size={int(window_size)}; "
            "FutureWindowIK needs at least one full future window"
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


def _solve_and_plan(
    *,
    ctx: RobotContext,
    selector: FutureWindowIK,
    planner: JointTargetPlanner,
    points: Sequence[TaskPoint],
    start_q: Sequence[float],
    window_size: int,
    fail_on_planning_error: bool,
    collision_recorder: ResultCollisionH5Recorder | None,
    logger: Any,
) -> list[PlannedSegment]:
    task_num = int(len(points))
    last_full_start = task_num - int(window_size)
    last_full_path: Sequence[IKSolution] | None = None
    current_q = np.asarray(start_q, dtype=float)
    segments: list[PlannedSegment] = []

    for local_idx, point in enumerate(points):
        if local_idx <= last_full_start:
            window = list(points[local_idx : local_idx + int(window_size)])
            t0 = perf_counter()
            result = selector.select(current_q, window)
            selection_time_s = float(perf_counter() - t0)
            solution = result.solution
            if local_idx == last_full_start:
                last_full_path = list(result.selected_path)
            logger.info(
                f"IK selected point={local_idx + 1}/{task_num} "
                f"name={solution.metadata.get('point_name', '')} "
                f"cost={result.total_cost:.6f} "
                f"path={list(result.selected_indices)} "
                f"cache={dict(result.cache_stats)}"
            )
        else:
            if last_full_path is None:
                raise RuntimeError("missing final full-window selected path")
            solution = last_full_path[local_idx - last_full_start]
            selection_time_s = 0.0
            logger.info(
                f"IK reused final window point={local_idx + 1}/{task_num} "
                f"name={solution.metadata.get('point_name', '')}"
            )

        selected_q = np.asarray(solution.joint_positions, dtype=float)
        plan = planner.plan(current_q, selected_q)
        if plan.status != "ok":
            message = f"Pilz planning failed at task_point_index={local_idx + 1}: {plan.note}"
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

        final_q = np.asarray(
            plan.final_joint_positions if plan.status == "ok" else selected_q,
            dtype=float,
        )
        segments.append(
            PlannedSegment(
                point=point,
                solution=solution,
                plan=plan,
                start_q=current_q.tolist(),
                goal_q=final_q.tolist(),
                selection_time_s=float(selection_time_s),
            )
        )
        logger.info(
            f"Pilz planned point={local_idx + 1}/{task_num} "
            f"status={plan.status} "
            f"execution_time={float(plan.trajectory_time_s):.6f}s "
            f"planning_elapsed={float(plan.planning_elapsed_s):.6f}s"
        )
        current_q = final_q

    return segments


def _warn(logger: Any, message: str) -> None:
    for method_name in ("warning", "warn"):
        fn = getattr(logger, method_name, None)
        if fn is not None:
            fn(message)
            return
    print(message)


def _total_execution_time_s(segments: Sequence[PlannedSegment]) -> float:
    values = [
        float(segment.plan.trajectory_time_s)
        for segment in segments
        if math.isfinite(float(segment.plan.trajectory_time_s))
    ]
    return float(math.fsum(values))


def _extract_timed_joint_points(
    *,
    plan: JointPlanResult,
    ordered_joint_names: Sequence[str],
    start_q: Sequence[float],
    goal_q: Sequence[float],
    fallback_segment_duration_s: float,
) -> list[TimedJointPoint]:
    start_arr = np.asarray(start_q, dtype=float)
    goal_arr = np.asarray(goal_q, dtype=float)
    msg = plan.trajectory_msg
    joint_trajectory = getattr(msg, "joint_trajectory", None) if msg is not None else None
    raw_points = list(getattr(joint_trajectory, "points", [])) if joint_trajectory is not None else []
    joint_names = [
        str(value) for value in list(getattr(joint_trajectory, "joint_names", []))
    ] if joint_trajectory is not None else []

    out: list[TimedJointPoint] = [TimedJointPoint(time_s=0.0, q=start_arr)]
    for raw_point in raw_points:
        q = _positions_for_ordered_joints(
            raw_point=raw_point,
            trajectory_joint_names=joint_names,
            ordered_joint_names=ordered_joint_names,
        )
        if q is None:
            continue
        out.append(TimedJointPoint(time_s=_time_from_start_s(raw_point), q=q))

    if len(out) == 1:
        duration = _fallback_duration(plan, fallback_segment_duration_s)
        out.append(TimedJointPoint(time_s=duration, q=goal_arr))

    out = _dedupe_and_sort_timed_points(out)
    if len(out) == 1:
        out.append(TimedJointPoint(time_s=max(float(fallback_segment_duration_s), 1e-3), q=goal_arr))

    last_time = float(out[-1].time_s)
    if last_time <= 1e-9:
        duration = _fallback_duration(plan, fallback_segment_duration_s)
        step = duration / max(1, len(out) - 1)
        out = [TimedJointPoint(time_s=float(i) * step, q=point.q) for i, point in enumerate(out)]

    if not np.allclose(out[-1].q, goal_arr, atol=1e-8, rtol=0.0):
        out.append(TimedJointPoint(time_s=max(float(out[-1].time_s), 0.0), q=goal_arr))
    return out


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


def _time_from_start_s(raw_point: Any) -> float:
    try:
        value = getattr(raw_point, "time_from_start", None)
        if value is None:
            return 0.0
        return float(getattr(value, "sec", 0.0)) + float(getattr(value, "nanosec", 0.0)) * 1e-9
    except Exception:
        return 0.0


def _fallback_duration(plan: JointPlanResult, fallback_segment_duration_s: float) -> float:
    raw = float(plan.trajectory_time_s)
    if math.isfinite(raw) and raw > 1e-9:
        return raw
    return max(float(fallback_segment_duration_s), 1e-3)


def _dedupe_and_sort_timed_points(points: Sequence[TimedJointPoint]) -> list[TimedJointPoint]:
    ordered = sorted(points, key=lambda item: float(item.time_s))
    out: list[TimedJointPoint] = []
    for point in ordered:
        if out and abs(float(point.time_s) - float(out[-1].time_s)) <= 1e-9:
            out[-1] = point
        else:
            out.append(point)
    return out


def _interpolate(points: Sequence[TimedJointPoint], time_s: float) -> np.ndarray:
    if not points:
        raise ValueError("timed trajectory is empty")
    t = float(time_s)
    if t <= float(points[0].time_s):
        return np.asarray(points[0].q, dtype=float)
    if t >= float(points[-1].time_s):
        return np.asarray(points[-1].q, dtype=float)

    for prev, nxt in zip(points[:-1], points[1:]):
        t0 = float(prev.time_s)
        t1 = float(nxt.time_s)
        if t <= t1:
            span = max(t1 - t0, 1e-12)
            alpha = min(1.0, max(0.0, (t - t0) / span))
            return (1.0 - alpha) * np.asarray(prev.q, dtype=float) + alpha * np.asarray(nxt.q, dtype=float)
    return np.asarray(points[-1].q, dtype=float)


def _publish_joint_state(
    *,
    node: Any,
    publisher: Any,
    joint_names: Sequence[str],
    q: Sequence[float],
    extra_joint_names: Sequence[str],
    extra_joint_positions: Sequence[float],
) -> None:
    from sensor_msgs.msg import JointState

    msg = JointState()
    msg.header.stamp = node.get_clock().now().to_msg()
    msg.name = [str(name) for name in joint_names] + [str(name) for name in extra_joint_names]
    msg.position = [float(value) for value in q] + [float(value) for value in extra_joint_positions]
    publisher.publish(msg)


def _publish_markers(
    *,
    node: Any,
    publisher: Any,
    points: Sequence[TaskPoint],
    frame_id: str,
    active_index: int,
    total_execution_time_s: float,
    time_marker_position: Sequence[float],
) -> None:
    from visualization_msgs.msg import MarkerArray

    marker_array = MarkerArray()
    marker_array.markers.extend(
        _build_task_markers(
            node=node,
            points=points,
            frame_id=frame_id,
            active_index=active_index,
        )
    )
    marker_array.markers.append(
        _build_time_marker(
            node=node,
            frame_id=frame_id,
            total_execution_time_s=total_execution_time_s,
            position=time_marker_position,
        )
    )
    publisher.publish(marker_array)


def _publish_delete_all_markers(*, node: Any, publisher: Any, frame_id: str) -> None:
    from visualization_msgs.msg import Marker, MarkerArray

    marker = Marker()
    marker.header.stamp = node.get_clock().now().to_msg()
    marker.header.frame_id = str(frame_id)
    marker.action = Marker.DELETEALL
    marker_array = MarkerArray()
    marker_array.markers.append(marker)
    publisher.publish(marker_array)


def _build_task_markers(
    *,
    node: Any,
    points: Sequence[TaskPoint],
    frame_id: str,
    active_index: int,
) -> list[Any]:
    from geometry_msgs.msg import Point
    from visualization_msgs.msg import Marker

    stamp = node.get_clock().now().to_msg()
    markers: list[Any] = []

    line = Marker()
    line.header.stamp = stamp
    line.header.frame_id = str(frame_id)
    line.ns = "future_window_ik_task_path"
    line.id = 0
    line.type = Marker.LINE_STRIP
    line.action = Marker.ADD
    line.pose.orientation.w = 1.0
    line.scale.x = 0.015
    line.color.r = 0.05
    line.color.g = 0.95
    line.color.b = 0.65
    line.color.a = 0.95
    for point in points:
        pose = [float(value) for value in point.pose_xyzw]
        msg_point = Point()
        msg_point.x = pose[0]
        msg_point.y = pose[1]
        msg_point.z = pose[2]
        line.points.append(msg_point)
    markers.append(line)

    for idx, point in enumerate(points):
        pose = [float(value) for value in point.pose_xyzw]
        active = int(idx) == int(active_index)

        sphere = Marker()
        sphere.header.stamp = stamp
        sphere.header.frame_id = str(frame_id)
        sphere.ns = "future_window_ik_task_points"
        sphere.id = int(idx)
        sphere.type = Marker.SPHERE
        sphere.action = Marker.ADD
        sphere.pose.position.x = pose[0]
        sphere.pose.position.y = pose[1]
        sphere.pose.position.z = pose[2]
        sphere.pose.orientation.w = 1.0
        diameter = 0.075 if active else 0.052
        sphere.scale.x = diameter
        sphere.scale.y = diameter
        sphere.scale.z = diameter
        if active:
            sphere.color.r = 1.0
            sphere.color.g = 0.12
            sphere.color.b = 0.04
        else:
            sphere.color.r = 1.0
            sphere.color.g = 0.82
            sphere.color.b = 0.08
        sphere.color.a = 0.95
        markers.append(sphere)

        label = Marker()
        label.header.stamp = stamp
        label.header.frame_id = str(frame_id)
        label.ns = "future_window_ik_task_labels"
        label.id = int(idx)
        label.type = Marker.TEXT_VIEW_FACING
        label.action = Marker.ADD
        label.pose.position.x = pose[0]
        label.pose.position.y = pose[1]
        label.pose.position.z = pose[2] + 0.07
        label.pose.orientation.w = 1.0
        label.scale.z = 0.055
        label.color.r = 0.98
        label.color.g = 0.98
        label.color.b = 0.98
        label.color.a = 1.0
        label.text = str(idx + 1)
        markers.append(label)

    return markers


def _build_time_marker(
    *,
    node: Any,
    frame_id: str,
    total_execution_time_s: float,
    position: Sequence[float],
) -> Any:
    from visualization_msgs.msg import Marker

    xyz = [float(value) for value in position]
    if len(xyz) != 3:
        raise ValueError(f"time_marker_position must contain 3 values, got {len(xyz)}")

    marker = Marker()
    marker.header.stamp = node.get_clock().now().to_msg()
    marker.header.frame_id = str(frame_id)
    marker.ns = "future_window_ik_execution_time"
    marker.id = 0
    marker.type = Marker.TEXT_VIEW_FACING
    marker.action = Marker.ADD
    marker.pose.position.x = xyz[0]
    marker.pose.position.y = xyz[1]
    marker.pose.position.z = xyz[2]
    marker.pose.orientation.w = 1.0
    marker.scale.z = 0.075
    marker.color.r = 0.1
    marker.color.g = 0.9
    marker.color.b = 1.0
    marker.color.a = 1.0
    marker.text = f"Total execution time: {float(total_execution_time_s):.3f} s"
    return marker


def _play_segments(
    *,
    node: Any,
    joint_state_publisher: Any,
    marker_publisher: Any,
    ctx: RobotContext,
    points: Sequence[TaskPoint],
    segments: Sequence[PlannedSegment],
    start_q: Sequence[float],
    marker_frame_id: str,
    total_execution_time_s: float,
    time_marker_position: Sequence[float],
    extra_joint_names: Sequence[str],
    extra_joint_positions: Sequence[float],
    playback_speed: float,
    publish_rate_hz: float,
    startup_delay_s: float,
    loop: bool,
    fallback_segment_duration_s: float,
) -> None:
    import rclpy

    rate_hz = max(float(publish_rate_hz), 1.0)
    speed = max(float(playback_speed), 1e-6)
    startup_until = perf_counter() + max(float(startup_delay_s), 0.0)
    while rclpy.ok() and perf_counter() < startup_until:
        _publish_joint_state(
            node=node,
            publisher=joint_state_publisher,
            joint_names=ctx.joint_names,
            q=start_q,
            extra_joint_names=extra_joint_names,
            extra_joint_positions=extra_joint_positions,
        )
        _publish_markers(
            node=node,
            publisher=marker_publisher,
            points=points,
            frame_id=marker_frame_id,
            active_index=-1,
            total_execution_time_s=total_execution_time_s,
            time_marker_position=time_marker_position,
        )
        rclpy.spin_once(node, timeout_sec=0.0)
        time.sleep(1.0 / rate_hz)

    while rclpy.ok():
        for segment_index, segment in enumerate(segments):
            timed_points = _extract_timed_joint_points(
                plan=segment.plan,
                ordered_joint_names=ctx.joint_names,
                start_q=segment.start_q,
                goal_q=segment.goal_q,
                fallback_segment_duration_s=fallback_segment_duration_s,
            )
            duration_s = max(float(timed_points[-1].time_s), 0.0)
            segment_start = perf_counter()
            while rclpy.ok():
                elapsed_s = (perf_counter() - segment_start) * speed
                q = _interpolate(timed_points, elapsed_s)
                _publish_joint_state(
                    node=node,
                    publisher=joint_state_publisher,
                    joint_names=ctx.joint_names,
                    q=q,
                    extra_joint_names=extra_joint_names,
                    extra_joint_positions=extra_joint_positions,
                )
                _publish_markers(
                    node=node,
                    publisher=marker_publisher,
                    points=points,
                    frame_id=marker_frame_id,
                    active_index=segment_index,
                    total_execution_time_s=total_execution_time_s,
                    time_marker_position=time_marker_position,
                )
                rclpy.spin_once(node, timeout_sec=0.0)
                if elapsed_s >= duration_s:
                    break
                time.sleep(1.0 / rate_hz)

        final_q = segments[-1].goal_q if segments else start_q
        _publish_joint_state(
            node=node,
            publisher=joint_state_publisher,
            joint_names=ctx.joint_names,
            q=final_q,
            extra_joint_names=extra_joint_names,
            extra_joint_positions=extra_joint_positions,
        )
        _publish_markers(
            node=node,
            publisher=marker_publisher,
            points=points,
            frame_id=marker_frame_id,
            active_index=-1,
            total_execution_time_s=total_execution_time_s,
            time_marker_position=time_marker_position,
        )
        rclpy.spin_once(node, timeout_sec=0.0)
        if not bool(loop):
            break


def main() -> None:
    import rclpy
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

    rclpy.init()
    node = rclpy.create_node("future_window_ik_visualization")

    dataset_path = str(node.declare_parameter("dataset_path", "../task_point_dataset.h5").value)
    ik_solutions_h5_path = str(
        node.declare_parameter("ik_solutions_h5_path", "data/ik_solutions.h5").value
    )
    result_and_collision_h5_path = str(
        node.declare_parameter(
            "result_and_collision_h5_path",
            "data/result_and_collision.h5",
        ).value
    )
    sample_index = int(node.declare_parameter("sample_index", 0).value)
    task_num = int(node.declare_parameter("task_num", 20).value)
    group = str(node.declare_parameter("group", "panda_arm").value)
    tip_link = str(node.declare_parameter("tip_link", "panda_link8").value)
    fail_on_planning_error = _as_bool(node.declare_parameter("fail_on_planning_error", True).value)
    num_solutions = _effective_num_solutions(
        candidate_count=int(node.declare_parameter("candidate_count", 100).value),
        num_solutions=int(node.declare_parameter("num_solutions", 0).value),
    )
    marker_topic = str(node.declare_parameter("marker_topic", "/rviz_visual_tools").value)
    marker_frame_id = str(node.declare_parameter("marker_frame_id", "panda_link0").value)
    time_marker_position = _as_float_list(
        node.declare_parameter("time_marker_position", "0.75,-0.55,0.14").value,
        expected=3,
    )
    playback_speed = float(node.declare_parameter("playback_speed", 1.0).value)
    publish_rate_hz = float(node.declare_parameter("publish_rate_hz", 30.0).value)
    startup_delay_s = float(node.declare_parameter("startup_delay_s", 2.0).value)
    loop = _as_bool(node.declare_parameter("loop", False).value)
    fallback_segment_duration_s = float(
        node.declare_parameter("fallback_segment_duration_s", 1.0).value
    )
    extra_joint_names = [
        value.strip()
        for value in str(
            node.declare_parameter(
                "extra_joint_names",
                "panda_finger_joint1,panda_finger_joint2",
            ).value
        ).replace(";", ",").split(",")
        if value.strip()
    ]
    extra_joint_positions = _as_float_list(
        node.declare_parameter("extra_joint_positions", "0.0,0.0").value,
        expected=len(extra_joint_names),
    )

    config = FutureWindowIKConfig(
        window_size=int(node.declare_parameter("window_size", 3).value),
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

    marker_qos = QoSProfile(
        history=HistoryPolicy.KEEP_LAST,
        depth=10,
        reliability=ReliabilityPolicy.RELIABLE,
        durability=DurabilityPolicy.TRANSIENT_LOCAL,
    )
    marker_publisher = node.create_publisher(_marker_array_type(), marker_topic, marker_qos)
    joint_state_publisher = node.create_publisher(_joint_state_type(), "/joint_states", 10)

    ctx = None
    ik_solution_recorder = None
    collision_recorder = None
    try:
        ctx = load_robot_context(
            node_name="future_window_ik_visualization_moveit",
            group=group,
            tip_link=tip_link,
            require_collision_checker=bool(config.require_collision_checker),
            enable_collision_checker=bool(
                config.enable_self_collision_filter or config.enable_self_collision_penalty
                or result_and_collision_h5_path.strip()
            ),
        )
        planner = JointTargetPlanner(ctx)

        with TaskPointDataset(dataset_path) as dataset:
            _validate_task_count(task_num, dataset.points_per_sample, int(config.window_size))
            points = _sample_points(dataset, sample_index, task_num)
            if not dataset.has_initial_joint_positions:
                raise RuntimeError(
                    "dataset has no initial joint configuration; expected "
                    "initial_joint_positions/initial_q/start_q/q0 or samples[:,0,:]"
                )
            start_q = np.asarray(dataset.initial_joint_positions(sample_index), dtype=float)
            if start_q.shape != (ctx.dof,):
                raise ValueError(
                    f"initial joint vector shape {start_q.shape} does not match robot dof {ctx.dof}"
                )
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
            "FutureWindowIK visualization: "
            f"dataset={dataset_path} "
            f"sample={sample_index} "
            f"task_num={task_num} "
            f"window={int(config.window_size)} "
            f"candidates={int(config.candidate_count)} "
            f"ik_solutions={ik_solutions_h5_path if ik_solution_recorder is not None else 'disabled'} "
            f"result_and_collision={result_and_collision_h5_path if collision_recorder is not None else 'disabled'}"
        )
        _publish_delete_all_markers(
            node=node,
            publisher=marker_publisher,
            frame_id=marker_frame_id,
        )
        segments = _solve_and_plan(
            ctx=ctx,
            selector=selector,
            planner=planner,
            points=points,
            start_q=start_q,
            window_size=int(config.window_size),
            fail_on_planning_error=bool(fail_on_planning_error),
            collision_recorder=collision_recorder,
            logger=node.get_logger(),
        )
        total_execution_time_s = _total_execution_time_s(segments)
        node.get_logger().info(
            f"planned {len(segments)} segments; total_execution_time={total_execution_time_s:.6f}s"
        )
        _play_segments(
            node=node,
            joint_state_publisher=joint_state_publisher,
            marker_publisher=marker_publisher,
            ctx=ctx,
            points=points,
            segments=segments,
            start_q=start_q,
            marker_frame_id=marker_frame_id,
            total_execution_time_s=total_execution_time_s,
            time_marker_position=time_marker_position,
            extra_joint_names=extra_joint_names,
            extra_joint_positions=extra_joint_positions,
            playback_speed=playback_speed,
            publish_rate_hz=publish_rate_hz,
            startup_delay_s=startup_delay_s,
            loop=loop,
            fallback_segment_duration_s=fallback_segment_duration_s,
        )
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


def _marker_array_type() -> Any:
    from visualization_msgs.msg import MarkerArray

    return MarkerArray


def _joint_state_type() -> Any:
    from sensor_msgs.msg import JointState

    return JointState


if __name__ == "__main__":
    main()
