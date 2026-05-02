#!/usr/bin/env python3

"""Animate a robot through generated p01..p50 samples in RViz."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy
from sensor_msgs.msg import JointState
from visualization_msgs.msg import Marker, MarkerArray

from .generate_one_point import (
    RobotContext,
    build_state_collision_checker,
    load_robot_context,
    make_robot_state_from_joints,
    parse_float_list,
)
from .visualize_points_rviz import (
    _color,
    _point,
    _pose_record_from_sample,
    _quat_to_rotation_matrix,
    _resolve_points_file,
)


@dataclass(frozen=True)
class SampleRecord:
    name: str
    xyz: Tuple[float, float, float]
    quat_xyzw: Tuple[float, float, float, float]
    joint_names: Tuple[str, ...]
    joint_positions: Tuple[float, ...]


@dataclass(frozen=True)
class CollisionStatus:
    enabled: bool
    colliding: Optional[bool]
    text: str
    reason: str = ""


def _sort_point_name_key(name: str) -> Tuple[int, int, str]:
    if name.startswith("p"):
        try:
            return (0, int(name[1:]), name)
        except Exception:
            pass
    return (1, 0, name)


def _extract_joint_state(
    sample: Dict[str, Any],
    *,
    fallback_joint_names: Sequence[str],
) -> Tuple[Tuple[str, ...], Tuple[float, ...]]:
    joint_names_raw = sample.get("joint_names", fallback_joint_names)
    joint_positions_raw = sample.get("joint_positions", [])

    if not isinstance(joint_names_raw, list) or not isinstance(joint_positions_raw, list):
        raise ValueError(f"Sample {sample.get('name', '<unnamed>')} has invalid joint data.")

    joint_names = tuple(str(v) for v in joint_names_raw)
    joint_positions = tuple(float(v) for v in joint_positions_raw)
    if len(joint_names) != len(joint_positions):
        raise ValueError(
            f"Sample {sample.get('name', '<unnamed>')} has "
            f"{len(joint_names)} joint names but {len(joint_positions)} positions."
        )
    return joint_names, joint_positions


def _load_samples(path: Path) -> Tuple[str, List[SampleRecord]]:
    if not path.is_file():
        raise FileNotFoundError(f"Points file not found: {path}")

    data = json.loads(path.read_text(encoding="utf-8"))
    frame_id = "world"
    fallback_joint_names: Sequence[str] = []

    if isinstance(data, dict):
        meta = data.get("meta", {})
        if isinstance(meta, dict):
            if meta.get("frame_id"):
                frame_id = str(meta["frame_id"])
            if isinstance(meta.get("joint_names"), list):
                fallback_joint_names = [str(v) for v in meta["joint_names"]]
        raw_samples = data.get("samples", [])
        if not isinstance(raw_samples, list):
            raise ValueError(f"{path} has no list field named 'samples'.")
        samples = [sample for sample in raw_samples if isinstance(sample, dict)]
    elif isinstance(data, list):
        samples = [sample for sample in data if isinstance(sample, dict)]
    else:
        raise ValueError(f"{path} is not a supported points JSON format.")

    records: List[SampleRecord] = []
    for i, sample in enumerate(samples):
        name, xyz, quat = _pose_record_from_sample(sample, i)
        joint_names, joint_positions = _extract_joint_state(
            sample,
            fallback_joint_names=fallback_joint_names,
        )
        records.append(
            SampleRecord(
                name=name,
                xyz=xyz,
                quat_xyzw=quat,
                joint_names=joint_names,
                joint_positions=joint_positions,
            )
        )

    records.sort(key=lambda record: _sort_point_name_key(record.name))
    if len(records) < 2:
        raise ValueError("Need at least two generated points to animate the robot.")
    return frame_id, records


def _quintic_time_scaling(s: float) -> float:
    s = max(0.0, min(1.0, float(s)))
    return 10.0 * s**3 - 15.0 * s**4 + 6.0 * s**5


def _interpolate_joints(q0: Sequence[float], q1: Sequence[float], u: float) -> List[float]:
    uu = _quintic_time_scaling(float(u))
    return [float(a) + (float(b) - float(a)) * uu for a, b in zip(q0, q1)]


def _parse_string_list(text: str) -> List[str]:
    if not str(text).strip():
        return []
    cleaned = str(text).strip().replace("[", "").replace("]", "").replace(";", ",")
    return [token.strip() for token in cleaned.replace(",", " ").split() if token.strip()]


def _parse_float_list(text: str) -> List[float]:
    return [float(token) for token in _parse_string_list(text)]


class RobotPointsAnimator(Node):
    def __init__(self) -> None:
        super().__init__("task_points_animator")

        self.declare_parameter("points_file", "data/task_points/points.json")
        self.declare_parameter("fixed_frame", "")
        self.declare_parameter("marker_topic", "/task_point_generator/markers")
        self.declare_parameter("joint_state_topic", "/joint_states")
        self.declare_parameter("publish_rate_hz", 50.0)
        self.declare_parameter("segment_time_s", 1.5)
        self.declare_parameter("hold_time_s", 0.25)
        self.declare_parameter("loop", True)
        self.declare_parameter("point_diameter", 0.035)
        self.declare_parameter("active_point_diameter", 0.07)
        self.declare_parameter("line_width", 0.01)
        self.declare_parameter("label_height", 0.06)
        self.declare_parameter("show_labels", True)
        self.declare_parameter("show_orientations", True)
        self.declare_parameter("orientation_axis_length", 0.08)
        self.declare_parameter("extra_joint_names", "")
        self.declare_parameter("extra_joint_positions", "")
        self.declare_parameter("enable_collision_check", True)
        self.declare_parameter("group", "")
        self.declare_parameter("tip_link", "")
        self.declare_parameter("expected_dof", 0)
        self.declare_parameter("joint_lower", "")
        self.declare_parameter("joint_upper", "")

        points_file = _resolve_points_file(str(self.get_parameter("points_file").value))
        loaded_frame, self.records = _load_samples(points_file)
        fixed_frame = str(self.get_parameter("fixed_frame").value).strip()
        self.frame_id = fixed_frame if fixed_frame else loaded_frame
        self.start_time = self.get_clock().now()
        self.collision_ctx: Optional[RobotContext] = None
        self.collision_checker = None
        self.collision_check_enabled = bool(self.get_parameter("enable_collision_check").value)
        self._last_collision_text = ""

        marker_qos = QoSProfile(
            depth=1,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
            reliability=QoSReliabilityPolicy.RELIABLE,
        )
        self.marker_pub = self.create_publisher(
            MarkerArray,
            str(self.get_parameter("marker_topic").value),
            marker_qos,
        )
        self.joint_pub = self.create_publisher(
            JointState,
            str(self.get_parameter("joint_state_topic").value),
            10,
        )

        publish_rate = max(1.0, float(self.get_parameter("publish_rate_hz").value))
        self.timer = self.create_timer(1.0 / publish_rate, self._publish)
        self.get_logger().info(
            f"Loaded {len(self.records)} robot samples from {points_file}; "
            f"animating in frame '{self.frame_id}'."
        )
        self._setup_collision_checker()

    def _setup_collision_checker(self) -> None:
        if not self.collision_check_enabled:
            self.get_logger().info("Runtime self-collision checking is disabled.")
            return

        group = str(self.get_parameter("group").value).strip()
        if not group:
            raise RuntimeError("Parameter 'group' is required when enable_collision_check=true.")

        self.collision_ctx = load_robot_context(
            node_name=self.get_name(),
            group=group,
            tip_link=str(self.get_parameter("tip_link").value),
            expected_dof=int(self.get_parameter("expected_dof").value),
            fallback_lower=parse_float_list(str(self.get_parameter("joint_lower").value)),
            fallback_upper=parse_float_list(str(self.get_parameter("joint_upper").value)),
        )
        checker, reason = build_state_collision_checker(self.collision_ctx)
        if checker is None:
            raise RuntimeError("MoveIt self-collision checker is unavailable: " + str(reason))
        self.collision_checker = checker
        self.get_logger().info(
            f"Runtime self-collision checking enabled for group '{self.collision_ctx.group}'."
        )

    def _timeline(self) -> Tuple[int, int, float]:
        n = len(self.records)
        segment_time = max(1e-6, float(self.get_parameter("segment_time_s").value))
        hold_time = max(0.0, float(self.get_parameter("hold_time_s").value))
        loop = bool(self.get_parameter("loop").value)

        elapsed = (self.get_clock().now() - self.start_time).nanoseconds * 1e-9
        if n <= 1:
            return 0, 0, 0.0

        cycle_segments = n if loop else n - 1
        step_time = hold_time + segment_time
        cycle_time = step_time * float(cycle_segments)

        if not loop and elapsed >= cycle_time:
            return n - 1, n - 1, 0.0

        t = math.fmod(elapsed, cycle_time) if loop else elapsed
        step = int(min(cycle_segments - 1, math.floor(t / step_time)))
        local_t = t - float(step) * step_time

        src_idx = step
        dst_idx = (step + 1) % n
        if local_t < hold_time:
            return src_idx, src_idx, 0.0

        u = (local_t - hold_time) / segment_time
        return src_idx, dst_idx, max(0.0, min(1.0, float(u)))

    def _current_active_joint_state(self, src_idx: int, dst_idx: int, u: float) -> Tuple[List[str], List[float]]:
        src = self.records[src_idx]
        dst = self.records[dst_idx]
        if src.joint_names != dst.joint_names:
            raise RuntimeError(
                f"Joint name mismatch between {src.name} and {dst.name}; cannot interpolate."
            )

        names = list(src.joint_names)
        if src_idx == dst_idx:
            positions = [float(v) for v in src.joint_positions]
        else:
            positions = _interpolate_joints(src.joint_positions, dst.joint_positions, float(u))

        return names, positions

    def _with_extra_joints(self, names: Sequence[str], positions: Sequence[float]) -> Tuple[List[str], List[float]]:
        out_names = [str(v) for v in names]
        out_positions = [float(v) for v in positions]
        extra_names = _parse_string_list(str(self.get_parameter("extra_joint_names").value))
        extra_positions = _parse_float_list(str(self.get_parameter("extra_joint_positions").value))
        if extra_names or extra_positions:
            if len(extra_names) != len(extra_positions):
                raise RuntimeError(
                    "extra_joint_names and extra_joint_positions must have the same length."
                )
            for name, position in zip(extra_names, extra_positions):
                if name not in out_names:
                    out_names.append(str(name))
                    out_positions.append(float(position))

        return out_names, out_positions

    def _publish_joint_state(self, names: Sequence[str], positions: Sequence[float]) -> None:
        names, positions = self._with_extra_joints(names, positions)
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = list(names)
        msg.position = list(positions)
        self.joint_pub.publish(msg)

    def _check_collision(self, names: Sequence[str], positions: Sequence[float]) -> CollisionStatus:
        if not self.collision_check_enabled:
            return CollisionStatus(False, None, "collision: disabled")
        if self.collision_ctx is None or self.collision_checker is None:
            return CollisionStatus(True, None, "collision: unknown", "checker not initialized")

        try:
            current_by_name = {str(name): float(pos) for name, pos in zip(names, positions)}
            q = [current_by_name[str(name)] for name in self.collision_ctx.joint_names]
        except KeyError as exc:
            return CollisionStatus(
                True,
                None,
                "collision: unknown",
                f"missing joint {exc}",
            )

        try:
            state = make_robot_state_from_joints(self.collision_ctx, q)
            colliding = self.collision_checker(state)
        except Exception as exc:
            return CollisionStatus(True, None, "collision: unknown", str(exc))

        if colliding is None:
            return CollisionStatus(True, None, "collision: unknown", "MoveIt returned no collision flag")

        if bool(colliding):
            return CollisionStatus(True, True, "collision: TRUE")
        return CollisionStatus(True, False, "collision: false")

    def _collision_color(self, status: CollisionStatus):
        if status.colliding is True:
            return _color(1.0, 0.05, 0.02, 1.0)
        if status.colliding is False:
            return _color(0.1, 1.0, 0.25, 0.95)
        return _color(1.0, 0.82, 0.1, 0.95)

    def _base_marker(self, marker_id: int, namespace: str, marker_type: int) -> Marker:
        marker = Marker()
        marker.header.frame_id = self.frame_id
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.ns = namespace
        marker.id = int(marker_id)
        marker.type = int(marker_type)
        marker.action = Marker.ADD
        marker.pose.orientation.w = 1.0
        return marker

    def _build_markers(
        self,
        src_idx: int,
        dst_idx: int,
        u: float,
        collision_status: CollisionStatus,
    ) -> MarkerArray:
        now = self.get_clock().now().to_msg()
        marker_array = MarkerArray()

        point_diameter = float(self.get_parameter("point_diameter").value)
        active_diameter = float(self.get_parameter("active_point_diameter").value)
        line_width = float(self.get_parameter("line_width").value)
        label_height = float(self.get_parameter("label_height").value)
        show_labels = bool(self.get_parameter("show_labels").value)
        show_orientations = bool(self.get_parameter("show_orientations").value)
        axis_length = float(self.get_parameter("orientation_axis_length").value)

        all_points = [record.xyz for record in self.records]

        points_marker = self._base_marker(1, "task_points", Marker.SPHERE_LIST)
        points_marker.header.stamp = now
        points_marker.scale.x = point_diameter
        points_marker.scale.y = point_diameter
        points_marker.scale.z = point_diameter
        points_marker.color = _color(0.1, 0.65, 1.0, 1.0)
        points_marker.points = [_point(xyz) for xyz in all_points]
        marker_array.markers.append(points_marker)

        full_line = self._base_marker(2, "task_point_path", Marker.LINE_STRIP)
        full_line.header.stamp = now
        full_line.scale.x = line_width
        full_line.color = _color(1.0, 0.55, 0.08, 1.0)
        full_line.points = [_point(xyz) for xyz in all_points]
        marker_array.markers.append(full_line)

        if src_idx == dst_idx:
            active_xyz = np.asarray(self.records[src_idx].xyz, dtype=float)
        else:
            a = np.asarray(self.records[src_idx].xyz, dtype=float)
            b = np.asarray(self.records[dst_idx].xyz, dtype=float)
            active_xyz = a + (b - a) * _quintic_time_scaling(float(u))

        active_marker = self._base_marker(3, "task_active_point", Marker.SPHERE)
        active_marker.header.stamp = now
        active_marker.pose.position.x = float(active_xyz[0])
        active_marker.pose.position.y = float(active_xyz[1])
        active_marker.pose.position.z = float(active_xyz[2])
        active_marker.scale.x = active_diameter
        active_marker.scale.y = active_diameter
        active_marker.scale.z = active_diameter
        active_marker.color = self._collision_color(collision_status)
        marker_array.markers.append(active_marker)

        current_line = self._base_marker(4, "task_current_segment", Marker.LINE_STRIP)
        current_line.header.stamp = now
        current_line.scale.x = max(line_width * 1.8, 0.012)
        current_line.color = self._collision_color(collision_status)
        current_line.points = [_point(self.records[src_idx].xyz), _point(active_xyz)]
        marker_array.markers.append(current_line)

        if show_labels:
            for i, record in enumerate(self.records):
                label = self._base_marker(1000 + i, "task_point_labels", Marker.TEXT_VIEW_FACING)
                label.header.stamp = now
                label.pose.position.x = float(record.xyz[0])
                label.pose.position.y = float(record.xyz[1])
                label.pose.position.z = float(record.xyz[2]) + label_height
                label.scale.z = 0.04
                label.color = _color(1.0, 1.0, 1.0, 1.0)
                label.text = record.name
                marker_array.markers.append(label)

        if show_orientations and axis_length > 1e-6:
            for i, record in enumerate(self.records):
                rot = _quat_to_rotation_matrix(record.quat_xyzw)
                start = np.asarray(record.xyz, dtype=float)
                end = start + rot[:, 0] * axis_length

                arrow = self._base_marker(2000 + i, "task_pose_x_axis", Marker.ARROW)
                arrow.header.stamp = now
                arrow.points = [_point(start), _point(end)]
                arrow.scale.x = max(0.002, line_width * 0.8)
                arrow.scale.y = max(0.006, line_width * 2.0)
                arrow.scale.z = max(0.012, axis_length * 0.25)
                arrow.color = _color(1.0, 0.15, 0.12, 0.85)
                marker_array.markers.append(arrow)

        status = self._base_marker(3000, "task_animation_status", Marker.TEXT_VIEW_FACING)
        status.header.stamp = now
        status.pose.position.x = float(active_xyz[0])
        status.pose.position.y = float(active_xyz[1])
        status.pose.position.z = float(active_xyz[2]) + label_height * 1.8
        status.scale.z = 0.05
        status.color = self._collision_color(collision_status)
        path_text = (
            self.records[src_idx].name
            if src_idx == dst_idx
            else f"{self.records[src_idx].name} -> {self.records[dst_idx].name}"
        )
        status.text = f"{path_text}\n{collision_status.text}"
        if collision_status.reason:
            status.text += f"\n{collision_status.reason[:80]}"
        marker_array.markers.append(status)

        return marker_array

    def _publish(self) -> None:
        src_idx, dst_idx, u = self._timeline()
        names, positions = self._current_active_joint_state(src_idx, dst_idx, u)
        self._publish_joint_state(names, positions)
        collision_status = self._check_collision(names, positions)
        if collision_status.text != self._last_collision_text:
            self.get_logger().info(collision_status.text)
            self._last_collision_text = collision_status.text
        self.marker_pub.publish(self._build_markers(src_idx, dst_idx, u, collision_status))


def main() -> None:
    rclpy.init()
    node = RobotPointsAnimator()
    try:
        rclpy.spin(node)
    finally:
        try:
            if node.collision_ctx is not None:
                node.collision_ctx.moveit_py.shutdown()
        except Exception:
            pass
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
