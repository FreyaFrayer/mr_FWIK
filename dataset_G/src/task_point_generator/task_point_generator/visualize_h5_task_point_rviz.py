#!/usr/bin/env python3

"""Show one HDF5 task point with the Panda robot in ready pose in RViz."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np
import rclpy
from geometry_msgs.msg import Point
from rclpy.node import Node
from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy
from sensor_msgs.msg import JointState
from std_msgs.msg import ColorRGBA
from visualization_msgs.msg import Marker, MarkerArray


DEFAULT_READY_JOINT_NAMES = [
    "panda_joint1",
    "panda_joint2",
    "panda_joint3",
    "panda_joint4",
    "panda_joint5",
    "panda_joint6",
    "panda_joint7",
    "panda_finger_joint1",
    "panda_finger_joint2",
]

DEFAULT_READY_JOINT_POSITIONS = [
    0.0,
    -0.785,
    0.0,
    -2.356,
    0.0,
    1.571,
    0.785,
    0.035,
    0.035,
]


@dataclass(frozen=True)
class SelectedPose:
    xyz: Tuple[float, float, float]
    quat_xyzw: Tuple[float, float, float, float]
    dataset_key: str
    index_text: str
    total_poses: int


def _import_h5py():
    try:
        import h5py  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "visualize_h5_task_point_rviz requires h5py. Install it with "
            "`sudo apt install python3-h5py` or `pip install h5py`."
        ) from exc
    return h5py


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


def _normalize_quat_xyzw(values: Sequence[float]) -> Tuple[float, float, float, float]:
    x, y, z, w = [float(v) for v in values[:4]]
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


def _parse_string_list(value) -> List[str]:
    if isinstance(value, (list, tuple)):
        return [str(v) for v in value]
    text = str(value).strip()
    if not text:
        return []
    cleaned = text.replace("[", "").replace("]", "").replace(";", ",")
    return [token.strip() for token in cleaned.replace(",", " ").split() if token.strip()]


def _parse_float_list(value) -> List[float]:
    if isinstance(value, (list, tuple)):
        return [float(v) for v in value]
    return [float(token) for token in _parse_string_list(value)]


def _resolve_dataset_file(path_text: str) -> Path:
    raw_path = Path(str(path_text).strip()).expanduser()
    candidates = [raw_path]
    if not raw_path.is_absolute():
        cwd = Path.cwd()
        candidates.extend(
            [
                cwd / raw_path,
                cwd / "data" / raw_path.name,
                cwd.parent / raw_path,
                cwd.parent / raw_path.name,
                cwd.parent / "data" / raw_path.name,
            ]
        )

    seen = set()
    unique_candidates = []
    for candidate in candidates:
        key = str(candidate)
        if key not in seen:
            unique_candidates.append(candidate)
            seen.add(key)

    for candidate in unique_candidates:
        if candidate.is_file():
            return candidate

    checked = "\n  ".join(str(candidate) for candidate in unique_candidates)
    raise FileNotFoundError(f"HDF5 dataset file not found. Checked:\n  {checked}")


def _dataset_from_file(h5, dataset_key: str):
    key = str(dataset_key).strip().strip("/")
    if key:
        dataset = None
        if key in h5:
            dataset = h5[key]
        elif f"/{key}" in h5:
            dataset = h5[f"/{key}"]
        else:
            raise KeyError(f"HDF5 dataset '/{key}' was not found.")
        if not hasattr(dataset, "shape"):
            raise KeyError(f"HDF5 object '/{key}' is not a dataset.")
        return key, dataset

    matches = []

    def visit(name, obj) -> None:
        if hasattr(obj, "shape") and obj.shape and int(obj.shape[-1]) >= 7:
            matches.append((name, obj))

    h5.visititems(visit)
    if not matches:
        raise KeyError("No HDF5 dataset with last dimension >= 7 was found.")
    for name, obj in matches:
        if str(name).split("/")[-1] == "task_poses":
            return str(name), obj
    return str(matches[0][0]), matches[0][1]


def _checked_index(name: str, value: int, size: int) -> int:
    idx = int(value)
    if idx < 0:
        idx = int(size) + idx
    if idx < 0 or idx >= int(size):
        raise IndexError(f"{name}={value} is out of range for size {size}.")
    return idx


def _load_context_points(dataset, max_points: int) -> List[Tuple[float, float, float]]:
    max_points = max(0, int(max_points))
    if max_points <= 0:
        return []

    data = np.asarray(dataset[...], dtype=float)
    if data.ndim == 1:
        data = data.reshape(1, -1)
    if data.shape[-1] < 7:
        return []

    flat = data.reshape(-1, data.shape[-1])
    finite_mask = np.all(np.isfinite(flat[:, :3]), axis=1)
    flat = flat[finite_mask]
    if flat.shape[0] > max_points:
        keep = np.linspace(0, flat.shape[0] - 1, num=max_points, dtype=int)
        flat = flat[keep]
    return [(float(row[0]), float(row[1]), float(row[2])) for row in flat]


def _select_pose(
    dataset,
    *,
    dataset_key: str,
    pose_index: int,
    sample_index: int,
    point_index: int,
) -> SelectedPose:
    shape = tuple(int(v) for v in dataset.shape)
    if not shape or shape[-1] < 7:
        raise ValueError(f"/{dataset_key} must have last dimension >= 7; got shape={shape}.")

    prefix_shape = shape[:-1]
    total_poses = int(np.prod(prefix_shape)) if prefix_shape else 1

    if len(prefix_shape) == 0:
        index_tuple: Tuple[int, ...] = ()
        index_text = "scalar"
    elif len(prefix_shape) == 1:
        idx = _checked_index("pose_index", int(pose_index), prefix_shape[0])
        index_tuple = (idx,)
        index_text = f"pose_index={idx}"
    elif len(prefix_shape) == 2:
        sample_idx = _checked_index("sample_index", int(sample_index), prefix_shape[0])
        point_idx = _checked_index("point_index", int(point_index), prefix_shape[1])
        index_tuple = (sample_idx, point_idx)
        index_text = f"sample_index={sample_idx}, point_index={point_idx}"
    else:
        flat_idx = _checked_index("pose_index", int(pose_index), total_poses)
        index_tuple = tuple(int(v) for v in np.unravel_index(flat_idx, prefix_shape))
        index_text = f"pose_index={flat_idx}, index={index_tuple}"

    raw = np.asarray(dataset[index_tuple], dtype=float).reshape(-1)
    if raw.size < 7:
        raise ValueError(f"Selected entry in /{dataset_key} has fewer than 7 values.")
    if not np.all(np.isfinite(raw[:7])):
        raise ValueError(f"Selected entry in /{dataset_key} contains non-finite values: {raw[:7]}")

    xyz = (float(raw[0]), float(raw[1]), float(raw[2]))
    quat = _normalize_quat_xyzw((raw[3], raw[4], raw[5], raw[6]))
    return SelectedPose(
        xyz=xyz,
        quat_xyzw=quat,
        dataset_key=str(dataset_key),
        index_text=index_text,
        total_poses=total_poses,
    )


def _load_h5_selection(
    path: Path,
    *,
    dataset_key: str,
    pose_index: int,
    sample_index: int,
    point_index: int,
    max_context_points: int,
) -> Tuple[SelectedPose, List[Tuple[float, float, float]]]:
    h5py = _import_h5py()
    with h5py.File(path, "r") as h5:
        resolved_key, dataset = _dataset_from_file(h5, dataset_key)
        selected = _select_pose(
            dataset,
            dataset_key=str(resolved_key),
            pose_index=int(pose_index),
            sample_index=int(sample_index),
            point_index=int(point_index),
        )
        context_points = _load_context_points(dataset, int(max_context_points))
    return selected, context_points


class H5TaskPointViewer(Node):
    def __init__(self) -> None:
        super().__init__("h5_task_point_viewer")

        self.declare_parameter("dataset_file", "data/task_point_dataset.h5")
        self.declare_parameter("dataset_key", "task_poses")
        self.declare_parameter("pose_index", 0)
        self.declare_parameter("sample_index", 0)
        self.declare_parameter("point_index", 0)
        self.declare_parameter("fixed_frame", "panda_link0")
        self.declare_parameter("marker_topic", "/task_point_generator/h5_task_point_markers")
        self.declare_parameter("joint_state_topic", "/joint_states")
        self.declare_parameter("publish_rate_hz", 10.0)
        self.declare_parameter("show_context_points", True)
        self.declare_parameter("max_context_points", 2000)
        self.declare_parameter("context_point_diameter", 0.018)
        self.declare_parameter("selected_point_diameter", 0.075)
        self.declare_parameter("show_label", True)
        self.declare_parameter("label_height", 0.09)
        self.declare_parameter("show_orientation_axes", True)
        self.declare_parameter("orientation_axis_length", 0.12)
        self.declare_parameter("show_ground_projection", True)
        self.declare_parameter("ready_joint_names", DEFAULT_READY_JOINT_NAMES)
        self.declare_parameter("ready_joint_positions", DEFAULT_READY_JOINT_POSITIONS)

        dataset_file = _resolve_dataset_file(str(self.get_parameter("dataset_file").value))
        dataset_key = str(self.get_parameter("dataset_key").value)
        max_context_points = int(self.get_parameter("max_context_points").value)
        self.selected, self.context_points = _load_h5_selection(
            dataset_file,
            dataset_key=dataset_key,
            pose_index=int(self.get_parameter("pose_index").value),
            sample_index=int(self.get_parameter("sample_index").value),
            point_index=int(self.get_parameter("point_index").value),
            max_context_points=max_context_points,
        )

        self.frame_id = str(self.get_parameter("fixed_frame").value).strip() or "panda_link0"
        self.ready_joint_names = _parse_string_list(self.get_parameter("ready_joint_names").value)
        self.ready_joint_positions = _parse_float_list(
            self.get_parameter("ready_joint_positions").value
        )
        if len(self.ready_joint_names) != len(self.ready_joint_positions):
            raise ValueError(
                "ready_joint_names and ready_joint_positions must have the same length: "
                f"{len(self.ready_joint_names)} != {len(self.ready_joint_positions)}."
            )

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
            f"Loaded /{self.selected.dataset_key} from {dataset_file}; "
            f"selected {self.selected.index_text} out of {self.selected.total_poses} pose(s)."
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

    def _publish_joint_state(self) -> None:
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = list(self.ready_joint_names)
        msg.position = [float(v) for v in self.ready_joint_positions]
        self.joint_pub.publish(msg)

    def _build_marker_array(self) -> MarkerArray:
        now = self.get_clock().now().to_msg()
        marker_array = MarkerArray()

        clear = Marker()
        clear.action = Marker.DELETEALL
        marker_array.markers.append(clear)

        selected_xyz = self.selected.xyz
        show_context = bool(self.get_parameter("show_context_points").value)
        context_diameter = float(self.get_parameter("context_point_diameter").value)
        selected_diameter = float(self.get_parameter("selected_point_diameter").value)
        axis_length = float(self.get_parameter("orientation_axis_length").value)
        label_height = float(self.get_parameter("label_height").value)

        if show_context and self.context_points:
            context = self._base_marker(1, "h5_dataset_context", Marker.SPHERE_LIST)
            context.header.stamp = now
            context.scale.x = context_diameter
            context.scale.y = context_diameter
            context.scale.z = context_diameter
            context.color = _color(0.18, 0.55, 0.95, 0.28)
            context.points = [_point(xyz) for xyz in self.context_points]
            marker_array.markers.append(context)

        halo = self._base_marker(2, "selected_task_point_halo", Marker.SPHERE)
        halo.header.stamp = now
        halo.pose.position = _point(selected_xyz)
        halo.scale.x = selected_diameter * 1.75
        halo.scale.y = selected_diameter * 1.75
        halo.scale.z = selected_diameter * 1.75
        halo.color = _color(1.0, 0.78, 0.05, 0.22)
        marker_array.markers.append(halo)

        selected = self._base_marker(3, "selected_task_point", Marker.SPHERE)
        selected.header.stamp = now
        selected.pose.position = _point(selected_xyz)
        selected.scale.x = selected_diameter
        selected.scale.y = selected_diameter
        selected.scale.z = selected_diameter
        selected.color = _color(1.0, 0.55, 0.02, 1.0)
        marker_array.markers.append(selected)

        if bool(self.get_parameter("show_label").value):
            label = self._base_marker(4, "selected_task_point_label", Marker.TEXT_VIEW_FACING)
            label.header.stamp = now
            label.pose.position.x = float(selected_xyz[0])
            label.pose.position.y = float(selected_xyz[1])
            label.pose.position.z = float(selected_xyz[2]) + label_height
            label.scale.z = 0.045
            label.color = _color(1.0, 1.0, 1.0, 1.0)
            label.text = (
                f"/{self.selected.dataset_key} {self.selected.index_text}\n"
                f"xyz=({selected_xyz[0]:.3f}, {selected_xyz[1]:.3f}, {selected_xyz[2]:.3f})"
            )
            marker_array.markers.append(label)

        if bool(self.get_parameter("show_ground_projection").value):
            start = np.asarray(selected_xyz, dtype=float)
            end = start.copy()
            end[2] = 0.0
            line = self._base_marker(5, "selected_task_point_projection", Marker.LINE_LIST)
            line.header.stamp = now
            line.scale.x = 0.006
            line.color = _color(0.85, 0.85, 0.85, 0.65)
            line.points = [_point(start), _point(end)]
            marker_array.markers.append(line)

        if bool(self.get_parameter("show_orientation_axes").value) and axis_length > 1e-6:
            rot = _quat_to_rotation_matrix(self.selected.quat_xyzw)
            start = np.asarray(selected_xyz, dtype=float)
            axis_specs = [
                ("x", rot[:, 0], _color(1.0, 0.12, 0.08, 0.95)),
                ("y", rot[:, 1], _color(0.1, 0.85, 0.25, 0.95)),
                ("z", rot[:, 2], _color(0.2, 0.45, 1.0, 0.95)),
            ]
            for i, (_axis_name, direction, color) in enumerate(axis_specs):
                arrow = self._base_marker(20 + i, "selected_task_point_axes", Marker.ARROW)
                arrow.header.stamp = now
                arrow.points = [_point(start), _point(start + direction * axis_length)]
                arrow.scale.x = 0.008
                arrow.scale.y = 0.022
                arrow.scale.z = 0.032
                arrow.color = color
                marker_array.markers.append(arrow)

        return marker_array

    def _publish(self) -> None:
        self._publish_joint_state()
        self.marker_pub.publish(self._build_marker_array())


def main() -> None:
    rclpy.init()
    node = H5TaskPointViewer()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
