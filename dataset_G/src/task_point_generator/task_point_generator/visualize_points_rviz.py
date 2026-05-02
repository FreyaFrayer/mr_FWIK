#!/usr/bin/env python3

"""Publish generated task points and the connecting path as RViz markers."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import rclpy
from geometry_msgs.msg import Point
from rclpy.node import Node
from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy
from std_msgs.msg import ColorRGBA
from visualization_msgs.msg import Marker, MarkerArray


PoseRecord = Tuple[str, Tuple[float, float, float], Tuple[float, float, float, float]]


def _color(r: float, g: float, b: float, a: float = 1.0) -> ColorRGBA:
    msg = ColorRGBA()
    msg.r = float(r)
    msg.g = float(g)
    msg.b = float(b)
    msg.a = float(a)
    return msg


def _point(xyz: Sequence[float]) -> Point:
    msg = Point()
    msg.x = float(xyz[0])
    msg.y = float(xyz[1])
    msg.z = float(xyz[2])
    return msg


def _normalize_quat_xyzw(quat: Sequence[float]) -> Tuple[float, float, float, float]:
    x, y, z, w = [float(v) for v in quat[:4]]
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if (not math.isfinite(n)) or n <= 1e-12:
        return (0.0, 0.0, 0.0, 1.0)
    return (x / n, y / n, z / n, w / n)


def _quat_to_rotation_matrix(quat_xyzw: Sequence[float]) -> np.ndarray:
    x, y, z, w = _normalize_quat_xyzw(quat_xyzw)
    xx = x * x
    yy = y * y
    zz = z * z
    xy = x * y
    xz = x * z
    yz = y * z
    wx = w * x
    wy = w * y
    wz = w * z
    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=float,
    )


def _resolve_points_file(path_text: str) -> Path:
    path = Path(path_text).expanduser()
    if path.is_dir():
        path = path / "points.json"
    return path


def _pose_record_from_sample(sample: Dict[str, Any], index: int) -> PoseRecord:
    name = str(sample.get("name", f"p{index + 1:02d}"))
    pose = sample.get("pose", {})

    if isinstance(pose, dict) and isinstance(pose.get("pose_vector"), list):
        vec = pose["pose_vector"]
        if len(vec) >= 7:
            xyz = (float(vec[0]), float(vec[1]), float(vec[2]))
            quat = _normalize_quat_xyzw((vec[3], vec[4], vec[5], vec[6]))
            return name, xyz, quat

    if isinstance(pose, dict):
        position = pose.get("position", {})
        orientation = pose.get("orientation", {})
        if isinstance(position, dict) and isinstance(orientation, dict):
            xyz = (
                float(position.get("x", 0.0)),
                float(position.get("y", 0.0)),
                float(position.get("z", 0.0)),
            )
            quat = _normalize_quat_xyzw(
                (
                    orientation.get("x", 0.0),
                    orientation.get("y", 0.0),
                    orientation.get("z", 0.0),
                    orientation.get("w", 1.0),
                )
            )
            return name, xyz, quat

    raise ValueError(f"Sample {name} does not contain a valid pose.")


def _load_points(path: Path) -> Tuple[str, List[PoseRecord]]:
    if not path.is_file():
        raise FileNotFoundError(f"Points file not found: {path}")

    data = json.loads(path.read_text(encoding="utf-8"))
    frame_id = "world"
    samples: List[Dict[str, Any]]

    if isinstance(data, dict):
        meta = data.get("meta", {})
        if isinstance(meta, dict) and meta.get("frame_id"):
            frame_id = str(meta["frame_id"])
        raw_samples = data.get("samples", [])
        if not isinstance(raw_samples, list):
            raise ValueError(f"{path} has no list field named 'samples'.")
        samples = [s for s in raw_samples if isinstance(s, dict)]
    elif isinstance(data, list):
        samples = [s for s in data if isinstance(s, dict)]
    else:
        raise ValueError(f"{path} is not a supported points JSON format.")

    records = [_pose_record_from_sample(sample, i) for i, sample in enumerate(samples)]
    if not records:
        raise ValueError(f"{path} contains no valid points.")
    return frame_id, records


class RobotPointsVisualizer(Node):
    def __init__(self) -> None:
        super().__init__("task_points_visualizer")

        self.declare_parameter("points_file", "data/task_points/points.json")
        self.declare_parameter("fixed_frame", "")
        self.declare_parameter("marker_topic", "/task_point_generator/markers")
        self.declare_parameter("publish_rate_hz", 1.0)
        self.declare_parameter("point_diameter", 0.035)
        self.declare_parameter("line_width", 0.01)
        self.declare_parameter("label_height", 0.06)
        self.declare_parameter("orientation_axis_length", 0.08)
        self.declare_parameter("show_labels", True)
        self.declare_parameter("show_orientations", True)

        points_file = _resolve_points_file(str(self.get_parameter("points_file").value))
        loaded_frame, self.records = _load_points(points_file)
        fixed_frame = str(self.get_parameter("fixed_frame").value).strip()
        self.frame_id = fixed_frame if fixed_frame else loaded_frame

        marker_topic = str(self.get_parameter("marker_topic").value)
        qos = QoSProfile(
            depth=1,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
            reliability=QoSReliabilityPolicy.RELIABLE,
        )
        self.publisher = self.create_publisher(MarkerArray, marker_topic, qos)
        publish_rate = max(0.1, float(self.get_parameter("publish_rate_hz").value))
        self.timer = self.create_timer(1.0 / publish_rate, self._publish)
        self.get_logger().info(
            f"Loaded {len(self.records)} task points from {points_file}; "
            f"publishing {marker_topic} in frame '{self.frame_id}'."
        )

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

    def _build_marker_array(self) -> MarkerArray:
        now = self.get_clock().now().to_msg()
        marker_array = MarkerArray()

        point_diameter = float(self.get_parameter("point_diameter").value)
        line_width = float(self.get_parameter("line_width").value)
        label_height = float(self.get_parameter("label_height").value)
        axis_length = float(self.get_parameter("orientation_axis_length").value)
        show_labels = bool(self.get_parameter("show_labels").value)
        show_orientations = bool(self.get_parameter("show_orientations").value)

        points_marker = self._base_marker(1, "task_points", Marker.SPHERE_LIST)
        points_marker.header.stamp = now
        points_marker.scale.x = point_diameter
        points_marker.scale.y = point_diameter
        points_marker.scale.z = point_diameter
        points_marker.color = _color(0.1, 0.65, 1.0, 1.0)
        points_marker.points = [_point(record[1]) for record in self.records]
        marker_array.markers.append(points_marker)

        line_marker = self._base_marker(2, "task_point_path", Marker.LINE_STRIP)
        line_marker.header.stamp = now
        line_marker.scale.x = line_width
        line_marker.color = _color(1.0, 0.55, 0.08, 1.0)
        line_marker.points = [_point(record[1]) for record in self.records]
        marker_array.markers.append(line_marker)

        if show_labels:
            for i, (name, xyz, _quat) in enumerate(self.records):
                label = self._base_marker(1000 + i, "task_point_labels", Marker.TEXT_VIEW_FACING)
                label.header.stamp = now
                label.pose.position.x = float(xyz[0])
                label.pose.position.y = float(xyz[1])
                label.pose.position.z = float(xyz[2]) + label_height
                label.scale.z = 0.04
                label.color = _color(1.0, 1.0, 1.0, 1.0)
                label.text = str(name)
                marker_array.markers.append(label)

        if show_orientations and axis_length > 1e-6:
            for i, (_name, xyz, quat) in enumerate(self.records):
                rot = _quat_to_rotation_matrix(quat)
                start = np.asarray(xyz, dtype=float)
                end = start + rot[:, 0] * axis_length

                arrow = self._base_marker(2000 + i, "task_pose_x_axis", Marker.ARROW)
                arrow.header.stamp = now
                arrow.points = [_point(start), _point(end)]
                arrow.scale.x = max(0.002, line_width * 0.8)
                arrow.scale.y = max(0.006, line_width * 2.0)
                arrow.scale.z = max(0.012, axis_length * 0.25)
                arrow.color = _color(1.0, 0.15, 0.12, 0.85)
                marker_array.markers.append(arrow)

        return marker_array

    def _publish(self) -> None:
        self.publisher.publish(self._build_marker_array())


def main() -> None:
    rclpy.init()
    node = RobotPointsVisualizer()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
