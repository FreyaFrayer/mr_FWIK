from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np


DEFAULT_ARM_JOINTS = [f"panda_joint{i}" for i in range(1, 8)]
DEFAULT_GRIPPER_JOINTS = ["panda_finger_joint1", "panda_finger_joint2"]


def _as_bool(value: object) -> bool:
    if isinstance(value, bool):
        return bool(value)
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def _as_str_list(value: object) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [part.strip() for part in value.replace(";", ",").split(",") if part.strip()]
    if isinstance(value, Sequence):
        return [str(part) for part in value]
    return []


def _as_float_list(value: object) -> list[float]:
    if value is None:
        return []
    if isinstance(value, str):
        return [
            float(part.strip())
            for part in value.replace(";", ",").split(",")
            if part.strip()
        ]
    if isinstance(value, Sequence):
        return [float(part) for part in value]
    return []


def _resolve_path(path: str) -> Path:
    raw = Path(str(path).strip()).expanduser()
    return raw if raw.is_absolute() else Path.cwd() / raw


def _duration_from_seconds(time_s: float) -> Any:
    from builtin_interfaces.msg import Duration

    sec = int(math.floor(float(time_s)))
    nanosec = int(round((float(time_s) - sec) * 1e9))
    if nanosec >= 1_000_000_000:
        sec += 1
        nanosec -= 1_000_000_000
    msg = Duration()
    msg.sec = sec
    msg.nanosec = nanosec
    return msg


def _load_h5_solutions(
    *,
    h5_path: str,
    dataset_name: str,
    sample_index: int,
    task_point_index: int,
    solution_start_index: int,
    solution_limit: int,
    arm_joint_count: int,
    input_in_degrees: bool,
) -> tuple[np.ndarray, tuple[int, ...], int, int]:
    try:
        import h5py  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "IK HDF5 visualization requires h5py. Install python3-h5py or pip install h5py."
        ) from exc

    path = _resolve_path(h5_path)
    if not path.exists():
        raise FileNotFoundError(str(path))

    with h5py.File(str(path), "r") as h5:
        if dataset_name not in h5:
            available = ", ".join(str(key) for key in h5.keys())
            raise KeyError(
                f"dataset '{dataset_name}' not found in {path}; top-level datasets: {available}"
            )
        dataset = h5[dataset_name]
        shape = tuple(int(value) for value in dataset.shape)
        if len(shape) == 4:
            if not 0 <= int(sample_index) < shape[0]:
                raise IndexError(f"sample_index={sample_index} outside [0, {shape[0]})")
            if not 0 <= int(task_point_index) < shape[1]:
                raise IndexError(
                    f"task_point_index={task_point_index} outside [0, {shape[1]})"
                )
            raw = np.asarray(dataset[int(sample_index), int(task_point_index), :, :], dtype=float)
        elif len(shape) == 3:
            if not 0 <= int(task_point_index) < shape[0]:
                raise IndexError(
                    f"task_point_index={task_point_index} outside [0, {shape[0]})"
                )
            raw = np.asarray(dataset[int(task_point_index), :, :], dtype=float)
        else:
            raise ValueError(
                f"dataset '{dataset_name}' must have shape "
                "(sample, task_point, solution, dof) or (task_point, solution, dof); "
                f"got {shape}"
            )

    if raw.ndim != 2:
        raise ValueError(f"selected IK slice must be 2D, got shape={raw.shape}")
    if raw.shape[1] < int(arm_joint_count):
        raise ValueError(
            f"IK solution dof={raw.shape[1]} is smaller than arm_joint_count={arm_joint_count}"
        )

    start = max(0, int(solution_start_index))
    stop = raw.shape[0] if int(solution_limit) <= 0 else min(raw.shape[0], start + int(solution_limit))
    raw = raw[start:stop, : int(arm_joint_count)]
    finite_mask = np.isfinite(raw).all(axis=1)
    solutions = raw[finite_mask, :]

    if bool(input_in_degrees):
        solutions = np.deg2rad(solutions)

    return solutions, shape, int(np.count_nonzero(~finite_mask)), int(start)


def _build_display_trajectory(
    *,
    joint_names: Sequence[str],
    solutions: np.ndarray,
    time_step_s: float,
) -> Any:
    from moveit_msgs.msg import DisplayTrajectory, RobotState, RobotTrajectory
    from sensor_msgs.msg import JointState
    from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

    msg = DisplayTrajectory()
    msg.model_id = "moveit_resources_panda"

    start_state = RobotState()
    start_joint_state = JointState()
    start_joint_state.name = [str(name) for name in joint_names]
    start_joint_state.position = [float(value) for value in solutions[0, :]]
    start_state.joint_state = start_joint_state
    msg.trajectory_start = start_state

    joint_trajectory = JointTrajectory()
    joint_trajectory.joint_names = [str(name) for name in joint_names]
    step = max(float(time_step_s), 1e-3)
    for index, solution in enumerate(solutions):
        point = JointTrajectoryPoint()
        point.positions = [float(value) for value in solution]
        point.time_from_start = _duration_from_seconds(float(index) * step)
        joint_trajectory.points.append(point)

    robot_trajectory = RobotTrajectory()
    robot_trajectory.joint_trajectory = joint_trajectory
    msg.trajectory.append(robot_trajectory)
    return msg


def _load_task_pose(
    *,
    dataset_path: str,
    sample_index: int,
    task_point_index: int,
) -> list[float] | None:
    if not str(dataset_path).strip():
        return None
    path = _resolve_path(dataset_path)
    if not path.exists():
        return None

    from .dataset import TaskPointDataset

    with TaskPointDataset(path) as dataset:
        poses = dataset.poses(int(sample_index))
        if not 0 <= int(task_point_index) < poses.shape[0]:
            raise IndexError(
                f"task_point_index={task_point_index} outside task pose range [0, {poses.shape[0]})"
            )
        return [float(value) for value in poses[int(task_point_index), :]]


def _build_task_marker_array(
    *,
    node: Any,
    frame_id: str,
    marker_namespace: str,
    sample_index: int,
    task_point_index: int,
    task_pose_xyzw: Sequence[float] | None,
    solution_count: int,
) -> Any:
    from visualization_msgs.msg import Marker, MarkerArray

    marker_array = MarkerArray()
    if task_pose_xyzw is None:
        return marker_array

    pose = [float(value) for value in task_pose_xyzw]
    stamp = node.get_clock().now().to_msg()

    sphere = Marker()
    sphere.header.stamp = stamp
    sphere.header.frame_id = str(frame_id)
    sphere.ns = str(marker_namespace)
    sphere.id = 0
    sphere.type = Marker.SPHERE
    sphere.action = Marker.ADD
    sphere.pose.position.x = pose[0]
    sphere.pose.position.y = pose[1]
    sphere.pose.position.z = pose[2]
    sphere.pose.orientation.x = pose[3]
    sphere.pose.orientation.y = pose[4]
    sphere.pose.orientation.z = pose[5]
    sphere.pose.orientation.w = pose[6]
    sphere.scale.x = 0.07
    sphere.scale.y = 0.07
    sphere.scale.z = 0.07
    sphere.color.r = 1.0
    sphere.color.g = 0.72
    sphere.color.b = 0.08
    sphere.color.a = 0.95
    marker_array.markers.append(sphere)

    label = Marker()
    label.header.stamp = stamp
    label.header.frame_id = str(frame_id)
    label.ns = str(marker_namespace)
    label.id = 1
    label.type = Marker.TEXT_VIEW_FACING
    label.action = Marker.ADD
    label.pose.position.x = pose[0]
    label.pose.position.y = pose[1]
    label.pose.position.z = pose[2] + 0.09
    label.pose.orientation.w = 1.0
    label.scale.z = 0.055
    label.color.r = 0.95
    label.color.g = 0.98
    label.color.b = 1.0
    label.color.a = 1.0
    label.text = (
        f"s{int(sample_index)} p{int(task_point_index)} "
        f"IK:{int(solution_count)}"
    )
    marker_array.markers.append(label)
    return marker_array


class IKSolutionsH5VisualizationNode:
    def __init__(self) -> None:
        import rclpy
        from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

        self.node = rclpy.create_node("ik_solutions_h5_visualization")

        self.ik_solutions_h5_path = str(
            self.node.declare_parameter("ik_solutions_h5_path", "../ik_solutions_200.h5").value
        )
        self.h5_dataset_name = str(
            self.node.declare_parameter("h5_dataset_name", "ik_solutions").value
        )
        self.input_index_base = int(self.node.declare_parameter("input_index_base", 0).value)
        raw_sample_index = int(self.node.declare_parameter("sample_index", 0).value)
        raw_task_point_index = int(self.node.declare_parameter("task_point_index", 0).value)
        self.sample_index = raw_sample_index - int(self.input_index_base)
        self.task_point_index = raw_task_point_index - int(self.input_index_base)
        self.solution_start_index = int(
            self.node.declare_parameter("solution_start_index", 0).value
        )
        self.solution_limit = int(self.node.declare_parameter("solution_limit", 0).value)
        self.input_in_degrees = _as_bool(
            self.node.declare_parameter("input_in_degrees", False).value
        )
        self.display_topic = str(
            self.node.declare_parameter("display_topic", "/display_planned_path").value
        )
        self.publish_period_s = float(
            self.node.declare_parameter("publish_period_s", 1.0).value
        )
        self.time_step_s = float(self.node.declare_parameter("time_step_s", 0.1).value)
        self.publish_joint_states = _as_bool(
            self.node.declare_parameter("publish_joint_states", True).value
        )
        self.joint_state_period_s = float(
            self.node.declare_parameter("joint_state_period_s", 0.6).value
        )
        self.dataset_path = str(self.node.declare_parameter("dataset_path", "").value)
        self.marker_topic = str(
            self.node.declare_parameter("marker_topic", "/ik_solution_task_point_markers").value
        )
        self.marker_frame_id = str(
            self.node.declare_parameter("marker_frame_id", "panda_link0").value
        )
        self.include_gripper = _as_bool(
            self.node.declare_parameter("include_gripper", True).value
        )
        self.gripper_opening = float(self.node.declare_parameter("gripper_opening", 0.0).value)
        self.arm_joint_names = _as_str_list(
            self.node.declare_parameter("arm_joint_names", DEFAULT_ARM_JOINTS).value
        ) or list(DEFAULT_ARM_JOINTS)
        extra_names = _as_str_list(
            self.node.declare_parameter("extra_joint_names", DEFAULT_GRIPPER_JOINTS).value
        )
        extra_positions = _as_float_list(
            self.node.declare_parameter("extra_joint_positions", "").value
        )
        if not extra_positions:
            extra_positions = [float(self.gripper_opening)] * len(extra_names)
        if len(extra_positions) != len(extra_names):
            raise ValueError(
                f"extra_joint_positions must match extra_joint_names length; "
                f"got {len(extra_positions)} and {len(extra_names)}"
            )
        self.extra_joint_names = extra_names if self.include_gripper else []
        self.extra_joint_positions = extra_positions if self.include_gripper else []
        self.joint_names = list(self.arm_joint_names) + list(self.extra_joint_names)

        solutions, h5_shape, dropped_nan, selected_start = _load_h5_solutions(
            h5_path=self.ik_solutions_h5_path,
            dataset_name=self.h5_dataset_name,
            sample_index=self.sample_index,
            task_point_index=self.task_point_index,
            solution_start_index=self.solution_start_index,
            solution_limit=self.solution_limit,
            arm_joint_count=len(self.arm_joint_names),
            input_in_degrees=self.input_in_degrees,
        )
        if self.extra_joint_names:
            extra = np.asarray(self.extra_joint_positions, dtype=float)
            tiled = np.tile(extra.reshape(1, -1), (solutions.shape[0], 1))
            solutions = np.hstack([solutions, tiled])
        if solutions.size == 0:
            raise RuntimeError(
                "No finite IK solutions found for "
                f"sample_index={self.sample_index}, task_point_index={self.task_point_index}"
            )
        self.solutions = solutions
        self.solution_cursor = 0
        self.display_msg = _build_display_trajectory(
            joint_names=self.joint_names,
            solutions=self.solutions,
            time_step_s=self.time_step_s,
        )

        max_abs = float(np.max(np.abs(self.solutions[:, : len(self.arm_joint_names)])))
        if not self.input_in_degrees and max_abs > (2.0 * math.pi + 0.5):
            self.node.get_logger().warning(
                "Some joint values are larger than 2*pi rad. "
                "If the HDF5 file stores degrees, launch with input_in_degrees:=true."
            )

        task_pose = None
        if self.dataset_path.strip():
            try:
                task_pose = _load_task_pose(
                    dataset_path=self.dataset_path,
                    sample_index=self.sample_index,
                    task_point_index=self.task_point_index,
                )
            except Exception as exc:
                self.node.get_logger().warning(f"Unable to load task point marker pose: {exc}")

        qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        from moveit_msgs.msg import DisplayTrajectory
        from visualization_msgs.msg import MarkerArray

        self.display_pub = self.node.create_publisher(DisplayTrajectory, self.display_topic, qos)
        self.marker_pub = self.node.create_publisher(MarkerArray, self.marker_topic, qos)
        self.joint_state_pub = None
        if self.publish_joint_states:
            from sensor_msgs.msg import JointState

            self.joint_state_pub = self.node.create_publisher(JointState, "/joint_states", 10)

        self.marker_msg = _build_task_marker_array(
            node=self.node,
            frame_id=self.marker_frame_id,
            marker_namespace="ik_solutions_h5_task_point",
            sample_index=self.sample_index,
            task_point_index=self.task_point_index,
            task_pose_xyzw=task_pose,
            solution_count=int(self.solutions.shape[0]),
        )

        self.display_timer = self.node.create_timer(
            max(float(self.publish_period_s), 0.05),
            self._publish_display,
        )
        self.marker_timer = self.node.create_timer(1.0, self._publish_markers)
        if self.publish_joint_states:
            self.joint_state_timer = self.node.create_timer(
                max(float(self.joint_state_period_s), 0.05),
                self._publish_next_joint_state,
            )

        self.node.get_logger().info(
            "Loaded IK HDF5 solutions: "
            f"path={_resolve_path(self.ik_solutions_h5_path)} "
            f"dataset={self.h5_dataset_name} "
            f"shape={h5_shape} "
            f"sample_index={self.sample_index} "
            f"task_point_index={self.task_point_index} "
            f"solution_start_index={selected_start} "
            f"finite_solutions={self.solutions.shape[0]} "
            f"dropped_nan={dropped_nan}"
        )

    def _publish_display(self) -> None:
        stamp = self.node.get_clock().now().to_msg()
        self.display_msg.trajectory_start.joint_state.header.stamp = stamp
        self.display_pub.publish(self.display_msg)

    def _publish_markers(self) -> None:
        for marker in self.marker_msg.markers:
            marker.header.stamp = self.node.get_clock().now().to_msg()
        self.marker_pub.publish(self.marker_msg)

    def _publish_next_joint_state(self) -> None:
        if self.joint_state_pub is None:
            return
        from sensor_msgs.msg import JointState

        index = int(self.solution_cursor) % int(self.solutions.shape[0])
        msg = JointState()
        msg.header.stamp = self.node.get_clock().now().to_msg()
        msg.name = [str(name) for name in self.joint_names]
        msg.position = [float(value) for value in self.solutions[index, :]]
        self.joint_state_pub.publish(msg)
        self.solution_cursor = index + 1


def main() -> None:
    import rclpy

    rclpy.init()
    visualizer = IKSolutionsH5VisualizationNode()
    try:
        rclpy.spin(visualizer.node)
    except KeyboardInterrupt:
        pass
    finally:
        visualizer.node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
