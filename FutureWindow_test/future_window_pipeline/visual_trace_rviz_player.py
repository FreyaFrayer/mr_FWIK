from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay a FutureWindow visual trace in RViz.")
    parser.add_argument("--trace", required=True, help="Path to visual_trace_sample.json")
    parser.add_argument("--rate", type=float, default=20.0, help="JointState publish rate in Hz")
    parser.add_argument("--loop", action="store_true", help="Loop animation")
    parser.add_argument(
        "--frame-id",
        default="panda_link0",
        help="Frame used for task point and diagnostic markers",
    )
    args = parser.parse_args()

    import rclpy

    rclpy.init()
    player = _VisualTraceRvizPlayer(
        trace_path=Path(args.trace),
        rate_hz=max(1.0, float(args.rate)),
        loop=bool(args.loop),
        frame_id=str(args.frame_id).strip() or "panda_link0",
    )
    try:
        rclpy.spin(player.node)
    finally:
        player.node.destroy_node()
        rclpy.shutdown()


class _VisualTraceRvizPlayer:
    def __init__(self, *, trace_path: Path, rate_hz: float, loop: bool, frame_id: str) -> None:
        import rclpy
        from sensor_msgs.msg import JointState
        from visualization_msgs.msg import MarkerArray

        self.node = rclpy.create_node("visual_trace_rviz_player")
        self._joint_state_cls = JointState
        self._marker_array_cls = MarkerArray
        self.trace_path = trace_path.expanduser().resolve()
        self.trace = json.loads(self.trace_path.read_text(encoding="utf-8"))
        self.loop = bool(loop)
        self.frame_id = str(frame_id).strip() or "panda_link0"
        self.frames = _build_animation_frames(self.trace)
        self.frame_index = 0

        self.marker_pub = self.node.create_publisher(MarkerArray, "visual_trace/task_points", 10)
        self.joint_pub = self.node.create_publisher(JointState, "joint_states", 10)
        self.timer = self.node.create_timer(1.0 / float(rate_hz), self._tick)
        self.marker_timer = self.node.create_timer(1.0, self._publish_markers)
        self._publish_markers()
        self.node.get_logger().info(
            f"loaded visual trace: {self.trace_path} frames={len(self.frames)} "
            f"loop={self.loop} frame_id={self.frame_id}"
        )
        sample = self.trace.get("sample", {}) or {}
        summary = sample.get("summary", {}) or {}
        initial_ee = sample.get("initial_end_effector", {}) or {}
        self.node.get_logger().info(
            "visual trace contents: "
            f"task_points={len(list(sample.get('task_points', []) or []))} "
            f"steps={len(list(sample.get('steps', []) or []))} "
            f"failed_task_point_id={summary.get('failed_task_point_id', -1)} "
            f"initial_end_effector_available={bool(initial_ee.get('available', False))}"
        )
        if not self.frames:
            self.node.get_logger().warning("visual trace contains no animation frames")
        if not bool(initial_ee.get("available", False)):
            self.node.get_logger().warning(
                "visual trace has no initial end-effector pose; "
                "rerun the pipeline with the updated visual trace recorder to show start EE"
            )
        self.node.get_logger().info(
            "visual_trace_rviz_player only publishes replay topics; "
            "use `ros2 launch future_window_pipeline visual_trace_rviz.launch.py "
            "trace:=...` to open RViz automatically"
        )

    def _tick(self) -> None:
        if not self.frames:
            return
        if self.frame_index >= len(self.frames):
            if self.loop:
                self.frame_index = 0
            else:
                return
        frame = self.frames[self.frame_index]
        self.frame_index += 1
        msg = self._joint_state_cls()
        msg.header.stamp = self.node.get_clock().now().to_msg()
        msg.name = [str(name) for name in frame["joint_names"]]
        msg.position = [float(value) for value in frame["positions"]]
        self.joint_pub.publish(msg)

    def _publish_markers(self) -> None:
        self.marker_pub.publish(_make_task_point_markers(self.trace, frame_id=self.frame_id))


def _build_animation_frames(trace: dict[str, Any]) -> list[dict[str, Any]]:
    robot_joint_names = [str(v) for v in trace.get("robot", {}).get("joint_names", [])]
    diagnostic = trace.get("failed_diagnostic_path") or {}
    diagnostic_task_point_id = diagnostic.get("task_point_id")
    diagnostic_waypoints = list(diagnostic.get("waypoints", []) or [])
    frames: list[dict[str, Any]] = []
    for step in trace.get("sample", {}).get("steps", []):
        trajectory = ((step.get("execution") or {}).get("trajectory") or {})
        points = list(trajectory.get("points", []) or [])
        trajectory_joint_names = [str(v) for v in trajectory.get("joint_names", [])]
        if points and trajectory_joint_names:
            for point in points:
                positions = point.get("positions", [])
                if positions:
                    frames.append(
                        {
                            "joint_names": trajectory_joint_names,
                            "positions": positions,
                            "source": "pilz_ptp_trajectory",
                        }
                    )
            continue

        if (
            step.get("task_point_id") == diagnostic_task_point_id
            and diagnostic_waypoints
            and robot_joint_names
        ):
            for waypoint in diagnostic_waypoints:
                frames.append(
                    {
                        "joint_names": robot_joint_names,
                        "positions": waypoint,
                        "source": "diagnostic_interpolation",
                    }
                )
            continue

        q_current = step.get("q_current")
        q_chosen = step.get("q_chosen")
        if robot_joint_names and q_current:
            frames.append(
                {
                    "joint_names": robot_joint_names,
                    "positions": q_current,
                    "source": "q_current",
                }
            )
        if robot_joint_names and q_chosen:
            frames.append(
                {
                    "joint_names": robot_joint_names,
                    "positions": q_chosen,
                    "source": "q_chosen",
                }
            )
    return frames


def _make_task_point_markers(trace: dict[str, Any], *, frame_id: str = "panda_link0"):
    from geometry_msgs.msg import Point
    from visualization_msgs.msg import Marker, MarkerArray

    marker_array = MarkerArray()
    sample = trace.get("sample", {}) or {}
    task_points = list(sample.get("task_points", []) or [])
    step_status_by_task_point = _step_status_by_task_point(sample)
    failed_task_point_id = _failed_task_point_id(trace)
    line = Marker()
    line.header.frame_id = frame_id
    line.ns = "visual_trace_task_points"
    line.id = 0
    line.type = Marker.LINE_STRIP
    line.action = Marker.ADD
    line.scale.x = 0.01
    _set_color(line.color, (0.42, 0.52, 0.62, 0.45))
    for point_data in task_points:
        pose = list(point_data.get("pose_xyzw", []) or [])
        if len(pose) < 3:
            continue
        point = Point()
        point.x = float(pose[0])
        point.y = float(pose[1])
        point.z = float(pose[2])
        line.points.append(point)
    marker_array.markers.append(line)

    _append_start_end_effector_markers(
        marker_array=marker_array,
        marker_cls=Marker,
        frame_id=frame_id,
        initial_end_effector=sample.get("initial_end_effector", {}) or {},
    )

    for index0, point_data in enumerate(task_points):
        pose = list(point_data.get("pose_xyzw", []) or [])
        if len(pose) < 3:
            continue
        status = _task_point_status(
            point_data,
            index0,
            step_status_by_task_point=step_status_by_task_point,
            failed_task_point_id=failed_task_point_id,
        )
        style = _task_point_marker_style(status)
        sphere = Marker()
        sphere.header.frame_id = frame_id
        sphere.ns = "visual_trace_task_points"
        sphere.id = index0 + 1
        sphere.type = Marker.SPHERE
        sphere.action = Marker.ADD
        sphere.pose.position.x = float(pose[0])
        sphere.pose.position.y = float(pose[1])
        sphere.pose.position.z = float(pose[2])
        sphere.pose.orientation.w = 1.0
        sphere.scale.x = style["sphere_scale"]
        sphere.scale.y = style["sphere_scale"]
        sphere.scale.z = style["sphere_scale"]
        _set_color(sphere.color, style["sphere_color"])
        marker_array.markers.append(sphere)

        label = Marker()
        label.header.frame_id = frame_id
        label.ns = "visual_trace_task_labels"
        label.id = index0 + 1
        label.type = Marker.TEXT_VIEW_FACING
        label.action = Marker.ADD
        label.pose.position.x = float(pose[0])
        label.pose.position.y = float(pose[1])
        label.pose.position.z = float(pose[2]) + 0.05
        label.pose.orientation.w = 1.0
        label.scale.z = style["label_scale"]
        _set_color(label.color, style["label_color"])
        label_text = str(point_data.get("name") or point_data.get("task_point_index") or index0 + 1)
        if status == "failed":
            label_text = f"FAILED {label_text}"
        label.text = label_text
        marker_array.markers.append(label)

    diagnostic = trace.get("failed_diagnostic_path") or {}
    collision = diagnostic.get("collision") or {}
    colliding_indices = collision.get("colliding_waypoint_indices") or []
    if colliding_indices:
        failed_step_id = int(diagnostic.get("task_point_id", -1))
        failed_point = None
        for point_data in task_points:
            if int(point_data.get("task_point_index", -999)) == failed_step_id:
                failed_point = point_data
                break
        if failed_point is not None:
            pose = list(failed_point.get("pose_xyzw", []) or [])
            if len(pose) >= 3:
                collision_label = Marker()
                collision_label.header.frame_id = frame_id
                collision_label.ns = "visual_trace_collision"
                collision_label.id = 1
                collision_label.type = Marker.TEXT_VIEW_FACING
                collision_label.action = Marker.ADD
                collision_label.pose.position.x = float(pose[0])
                collision_label.pose.position.y = float(pose[1])
                collision_label.pose.position.z = float(pose[2]) + 0.12
                collision_label.pose.orientation.w = 1.0
                collision_label.scale.z = 0.05
                collision_label.color.r = 1.0
                collision_label.color.g = 0.1
                collision_label.color.b = 0.1
                collision_label.color.a = 1.0
                collision_label.text = f"collision waypoints: {colliding_indices}"
                marker_array.markers.append(collision_label)
    return marker_array


def _append_start_end_effector_markers(
    *,
    marker_array: Any,
    marker_cls: Any,
    frame_id: str,
    initial_end_effector: dict[str, Any],
) -> None:
    if not bool(initial_end_effector.get("available", False)):
        return
    pose = list(initial_end_effector.get("pose_xyzw", []) or [])
    if len(pose) < 3:
        return

    sphere = marker_cls()
    sphere.header.frame_id = frame_id
    sphere.ns = "visual_trace_start_ee"
    sphere.id = 1
    sphere.type = marker_cls.SPHERE
    sphere.action = marker_cls.ADD
    sphere.pose.position.x = float(pose[0])
    sphere.pose.position.y = float(pose[1])
    sphere.pose.position.z = float(pose[2])
    sphere.pose.orientation.w = 1.0
    sphere.scale.x = 0.055
    sphere.scale.y = 0.055
    sphere.scale.z = 0.055
    _set_color(sphere.color, (1.0, 0.82, 0.05, 1.0))
    marker_array.markers.append(sphere)

    label = marker_cls()
    label.header.frame_id = frame_id
    label.ns = "visual_trace_start_ee"
    label.id = 2
    label.type = marker_cls.TEXT_VIEW_FACING
    label.action = marker_cls.ADD
    label.pose.position.x = float(pose[0])
    label.pose.position.y = float(pose[1])
    label.pose.position.z = float(pose[2]) + 0.07
    label.pose.orientation.w = 1.0
    label.scale.z = 0.045
    _set_color(label.color, (1.0, 0.92, 0.25, 1.0))
    tip_link = str(initial_end_effector.get("tip_link") or "")
    label.text = "start EE" if not tip_link else f"start EE ({tip_link})"
    marker_array.markers.append(label)


def _failed_task_point_id(trace: dict[str, Any]) -> int:
    try:
        return int(((trace.get("sample") or {}).get("summary") or {}).get("failed_task_point_id", -1))
    except Exception:
        return -1


def _step_status_by_task_point(sample: dict[str, Any]) -> dict[int, str]:
    statuses: dict[int, str] = {}
    for step in list(sample.get("steps", []) or []):
        try:
            task_point_id = int(step.get("task_point_id"))
        except Exception:
            continue
        statuses[task_point_id] = str(step.get("step_status") or "")
    return statuses


def _task_point_status(
    point_data: dict[str, Any],
    index0: int,
    failed_task_point_id: int = -1,
    *,
    step_status_by_task_point: dict[int, str] | None = None,
) -> str:
    point_index = _task_point_index(point_data, index0)
    if step_status_by_task_point is not None:
        step_status = step_status_by_task_point.get(point_index)
        if step_status is None:
            return "pending"
        if str(step_status) == "success":
            return "success"
        return "failed"

    if int(failed_task_point_id) < 0:
        return "success"
    if point_index < int(failed_task_point_id):
        return "success"
    if point_index == int(failed_task_point_id):
        return "failed"
    return "pending"


def _task_point_index(point_data: dict[str, Any], index0: int) -> int:
    try:
        value = point_data.get("task_point_index", None)
        if value is not None:
            return int(value)
    except Exception:
        pass
    return int(index0)


def _task_point_marker_style(status: str) -> dict[str, Any]:
    if status == "failed":
        return {
            "sphere_color": (1.0, 0.08, 0.06, 1.0),
            "label_color": (1.0, 0.25, 0.22, 1.0),
            "sphere_scale": 0.052,
            "label_scale": 0.046,
        }
    if status == "pending":
        return {
            "sphere_color": (0.72, 0.72, 0.72, 0.32),
            "label_color": (0.78, 0.78, 0.78, 0.35),
            "sphere_scale": 0.026,
            "label_scale": 0.028,
        }
    return {
        "sphere_color": (0.1, 0.85, 0.22, 1.0),
        "label_color": (0.88, 1.0, 0.88, 1.0),
        "sphere_scale": 0.035,
        "label_scale": 0.04,
    }


def _set_color(color: Any, rgba: tuple[float, float, float, float]) -> None:
    color.r = float(rgba[0])
    color.g = float(rgba[1])
    color.b = float(rgba[2])
    color.a = float(rgba[3])
