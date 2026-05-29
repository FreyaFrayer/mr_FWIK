from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np


SCHEMA_VERSION = "future_window_visual_trace.v1"


class VisualTraceRecorder:
    """Capture one failed sample for later RViz replay and inspection."""

    def __init__(
        self,
        *,
        enabled: bool,
        output_path: str | Path,
        experiment: dict[str, Any],
        robot_context: Any | None = None,
        interpolation_steps: int = 50,
        logger: Any | None = None,
    ) -> None:
        self.enabled = bool(enabled)
        self.output_path = Path(output_path).expanduser()
        self.experiment = dict(experiment)
        self.robot_context = robot_context
        self.interpolation_steps = max(2, int(interpolation_steps))
        self.logger = logger
        self.captured = False
        self._initial_ee_warning_emitted = False

    def start_sample(self, sample: Any) -> dict[str, Any] | None:
        if not self.enabled or self.captured:
            return None
        initial_q = _float_list(getattr(sample, "initial_q"))
        initial_end_effector = self._initial_end_effector(initial_q)
        return {
            "sample_id": int(getattr(sample, "sample_id")),
            "sample_index": int(getattr(sample, "sample_index")),
            "initial_q": initial_q,
            "initial_end_effector": initial_end_effector,
            "task_points": [
                _task_point_to_dict(point)
                for point in list(getattr(sample, "task_points", []))
            ],
            "steps": [],
        }

    def record_step(
        self,
        sample_trace: dict[str, Any] | None,
        *,
        task_point_id: int,
        task_point: Any,
        current_q: Sequence[float],
        decision: Any,
        execution: Any | None,
        step_status: str,
        failure_reason: str,
    ) -> None:
        if sample_trace is None:
            return
        step: dict[str, Any] = {
            "task_point_id": int(task_point_id),
            "task_point": _task_point_to_dict(task_point),
            "q_current": _float_list(current_q),
            "q_chosen": _optional_float_list(getattr(decision, "chosen_q", None)),
            "decision": {
                "chosen_path_rank": int(getattr(decision, "chosen_path_rank", -1)),
                "decision_time_sec": _finite_float(getattr(decision, "decision_time_sec", -1.0)),
                "edge_collision_status": int(getattr(decision, "edge_collision_status", -1)),
                "num_collision_rejected": int(getattr(decision, "num_collision_rejected", 0)),
                "step_status": str(getattr(decision, "step_status", "")),
                "failure_reason": str(getattr(decision, "failure_reason", "")),
            },
            "execution": None,
            "step_status": str(step_status),
            "failure_reason": str(failure_reason),
        }
        if execution is not None:
            step["execution"] = {
                "execution_status": str(getattr(execution, "execution_status", "")),
                "trajectory_duration_sec": _finite_float(
                    getattr(execution, "trajectory_duration_sec", -1.0)
                ),
                "planning_elapsed_sec": _finite_float(
                    getattr(execution, "planning_elapsed_sec", -1.0)
                ),
                "final_joint_positions": _optional_float_list(
                    getattr(execution, "final_joint_positions", None)
                ),
                "note": str(getattr(execution, "note", "")),
                "trajectory": trajectory_msg_to_dict(getattr(execution, "trajectory_msg", None)),
            }
        sample_trace["steps"].append(step)

    def maybe_write(self, sample_trace: dict[str, Any] | None, summary: Any) -> bool:
        if sample_trace is None or self.captured:
            return False
        if str(getattr(summary, "sample_status", "")) != "failed":
            return False
        if int(getattr(summary, "num_success_steps", 0)) <= 2:
            return False

        document = {
            "schema_version": SCHEMA_VERSION,
            "experiment": dict(self.experiment),
            "robot": _robot_to_dict(self.robot_context),
            "sample": {
                **sample_trace,
                "summary": _summary_to_dict(summary),
            },
            "failed_diagnostic_path": self._failed_diagnostic_path(sample_trace),
        }
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.output_path.write_text(
            json.dumps(document, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        self.captured = True
        self._log_info(f"wrote visual trace JSON: {self.output_path}")
        return True

    def _initial_end_effector(self, initial_q: Sequence[float]) -> dict[str, Any]:
        result = initial_end_effector_to_dict(self.robot_context, initial_q)
        if not bool(result.get("available", False)) and not self._initial_ee_warning_emitted:
            self._initial_ee_warning_emitted = True
            self._log_warning(
                "visual trace initial end-effector FK unavailable: "
                + str(result.get("reason", "unknown"))
            )
        return result

    def _failed_diagnostic_path(self, sample_trace: dict[str, Any]) -> dict[str, Any] | None:
        failed_step = None
        for step in reversed(list(sample_trace.get("steps", []))):
            execution = step.get("execution") or {}
            if execution.get("execution_status") == "failed_planning" and step.get("q_chosen") is not None:
                failed_step = step
                break
        if failed_step is None:
            return None

        start = np.asarray(failed_step.get("q_current"), dtype=float).reshape(-1)
        goal = np.asarray(failed_step.get("q_chosen"), dtype=float).reshape(-1)
        waypoints = np.linspace(start, goal, self.interpolation_steps)
        collision_diagnostics = self._collision_diagnostics(waypoints)
        return {
            "type": "diagnostic_interpolation",
            "source": "joint_space_linear_interpolation",
            "task_point_id": int(failed_step.get("task_point_id", -1)),
            "waypoints": [_float_list(q) for q in waypoints],
            "collision": collision_diagnostics,
        }

    def _collision_diagnostics(self, waypoints: np.ndarray) -> dict[str, Any]:
        checker = getattr(self.robot_context, "collision_checker", None)
        if not callable(checker):
            return {
                "available": False,
                "source": "unavailable",
                "colliding_waypoint_indices": [],
                "contacts": [],
            }

        try:
            from future_window_ik.robot_context import make_robot_state
        except Exception as exc:
            return {
                "available": False,
                "source": f"make_robot_state_unavailable: {exc}",
                "colliding_waypoint_indices": [],
                "contacts": [],
            }

        colliding_indices: list[int] = []
        unknown_indices: list[int] = []
        for index, q in enumerate(waypoints):
            try:
                state = make_robot_state(self.robot_context, q)
                colliding = checker(state)
            except Exception:
                unknown_indices.append(int(index))
                continue
            if colliding is None:
                unknown_indices.append(int(index))
            elif bool(colliding):
                colliding_indices.append(int(index))

        return {
            "available": True,
            "source": "state_collision_checker",
            "colliding_waypoint_indices": colliding_indices,
            "unknown_waypoint_indices": unknown_indices,
            "contacts": [],
        }

    def _log_info(self, message: str) -> None:
        info = getattr(self.logger, "info", None)
        if callable(info):
            info(str(message))

    def _log_warning(self, message: str) -> None:
        warning = getattr(self.logger, "warning", None)
        if callable(warning):
            warning(str(message))


def trajectory_msg_to_dict(traj_msg: Any | None) -> dict[str, Any] | None:
    if traj_msg is None:
        return None
    try:
        joint_trajectory = getattr(traj_msg, "joint_trajectory")
        joint_names = [str(name) for name in list(getattr(joint_trajectory, "joint_names", []))]
        points = []
        for point in list(getattr(joint_trajectory, "points", [])):
            points.append(
                {
                    "positions": _float_list(getattr(point, "positions", [])),
                    "velocities": _float_list(getattr(point, "velocities", [])),
                    "accelerations": _float_list(getattr(point, "accelerations", [])),
                    "time_from_start_sec": _duration_to_sec(
                        getattr(point, "time_from_start", None)
                    ),
                }
            )
        return {
            "type": "robot_trajectory_msg",
            "joint_names": joint_names,
            "points": points,
        }
    except Exception as exc:
        return {
            "type": "unserializable_trajectory",
            "error": str(exc),
        }


def initial_end_effector_to_dict(robot_context: Any | None, initial_q: Sequence[float]) -> dict[str, Any]:
    tip_link = str(getattr(robot_context, "tip_link", "") or "")
    base = {
        "available": False,
        "tip_link": tip_link,
        "pose_xyzw": None,
        "source": "moveit_robot_state_fk",
    }
    if robot_context is None:
        return {**base, "reason": "robot_context_unavailable"}
    if not tip_link:
        return {**base, "reason": "tip_link_unavailable"}

    try:
        from future_window_ik.robot_context import make_robot_state
    except Exception as exc:
        return {**base, "reason": f"make_robot_state_unavailable: {exc}"}

    try:
        state = make_robot_state(robot_context, initial_q)
        pose_xyzw = _state_link_pose_xyzw(state, tip_link)
    except Exception as exc:
        return {**base, "reason": f"fk_failed: {exc}"}

    return {
        **base,
        "available": True,
        "pose_xyzw": pose_xyzw,
        "reason": "",
    }


def _state_link_pose_xyzw(state: Any, tip_link: str) -> list[float]:
    method_names = (
        "get_pose",
        "getPose",
        "get_global_link_transform",
        "getGlobalLinkTransform",
        "get_frame_transform",
        "getFrameTransform",
    )
    errors: list[str] = []
    for name in method_names:
        method = getattr(state, name, None)
        if not callable(method):
            continue
        try:
            pose = method(tip_link)
            return _pose_or_transform_to_xyzw(pose)
        except Exception as exc:
            errors.append(f"{name}: {exc}")
    raise RuntimeError("; ".join(errors) if errors else "no FK pose method found on RobotState")


def _pose_or_transform_to_xyzw(value: Any) -> list[float]:
    pose = getattr(value, "pose", value)
    if hasattr(pose, "position") and hasattr(pose, "orientation"):
        position = getattr(pose, "position")
        orientation = getattr(pose, "orientation")
        return [
            float(getattr(position, "x")),
            float(getattr(position, "y")),
            float(getattr(position, "z")),
            float(getattr(orientation, "x")),
            float(getattr(orientation, "y")),
            float(getattr(orientation, "z")),
            float(getattr(orientation, "w")),
        ]

    try:
        arr = np.asarray(value, dtype=float)
    except Exception:
        arr = None
    if arr is not None:
        if arr.shape == (7,):
            return [float(v) for v in arr.tolist()]
        if arr.shape == (4, 4):
            qx, qy, qz, qw = _rotation_matrix_to_quaternion_xyzw(arr[:3, :3])
            return [
                float(arr[0, 3]),
                float(arr[1, 3]),
                float(arr[2, 3]),
                qx,
                qy,
                qz,
                qw,
            ]

    translation = _call_or_attr(value, "translation")
    rotation = _call_or_attr(value, "rotation")
    if translation is not None and rotation is not None:
        xyz = np.asarray(translation, dtype=float).reshape(-1)
        qx, qy, qz, qw = _orientation_to_quaternion_xyzw(rotation)
        if xyz.shape[0] >= 3:
            return [float(xyz[0]), float(xyz[1]), float(xyz[2]), qx, qy, qz, qw]

    raise RuntimeError(f"unsupported FK pose/transform type: {type(value).__name__}")


def _call_or_attr(value: Any, name: str) -> Any | None:
    attr = getattr(value, name, None)
    if callable(attr):
        return attr()
    return attr


def _orientation_to_quaternion_xyzw(value: Any) -> tuple[float, float, float, float]:
    if all(hasattr(value, attr) for attr in ("x", "y", "z", "w")):
        return (
            float(getattr(value, "x")),
            float(getattr(value, "y")),
            float(getattr(value, "z")),
            float(getattr(value, "w")),
        )
    arr = np.asarray(value, dtype=float)
    if arr.shape == (4,):
        return (float(arr[0]), float(arr[1]), float(arr[2]), float(arr[3]))
    if arr.shape == (3, 3):
        return _rotation_matrix_to_quaternion_xyzw(arr)
    raise RuntimeError(f"unsupported orientation type: {type(value).__name__}")


def _rotation_matrix_to_quaternion_xyzw(rotation: np.ndarray) -> tuple[float, float, float, float]:
    r = np.asarray(rotation, dtype=float).reshape(3, 3)
    trace = float(np.trace(r))
    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        qw = 0.25 * scale
        qx = (r[2, 1] - r[1, 2]) / scale
        qy = (r[0, 2] - r[2, 0]) / scale
        qz = (r[1, 0] - r[0, 1]) / scale
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        scale = math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2.0
        qw = (r[2, 1] - r[1, 2]) / scale
        qx = 0.25 * scale
        qy = (r[0, 1] + r[1, 0]) / scale
        qz = (r[0, 2] + r[2, 0]) / scale
    elif r[1, 1] > r[2, 2]:
        scale = math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2.0
        qw = (r[0, 2] - r[2, 0]) / scale
        qx = (r[0, 1] + r[1, 0]) / scale
        qy = 0.25 * scale
        qz = (r[1, 2] + r[2, 1]) / scale
    else:
        scale = math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2.0
        qw = (r[1, 0] - r[0, 1]) / scale
        qx = (r[0, 2] + r[2, 0]) / scale
        qy = (r[1, 2] + r[2, 1]) / scale
        qz = 0.25 * scale
    quat = np.asarray([qx, qy, qz, qw], dtype=float)
    norm = float(np.linalg.norm(quat))
    if norm > 0.0:
        quat = quat / norm
    return tuple(float(v) for v in quat.tolist())


def _robot_to_dict(robot_context: Any | None) -> dict[str, Any]:
    if robot_context is None:
        return {}
    return {
        "joint_names": [str(name) for name in list(getattr(robot_context, "joint_names", []))],
        "limit_mode": str(getattr(robot_context, "limit_mode", "")),
        "lower_bounds": _optional_float_list(getattr(robot_context, "lower_bounds", None)),
        "upper_bounds": _optional_float_list(getattr(robot_context, "upper_bounds", None)),
        "group": str(getattr(robot_context, "group", "")),
        "tip_link": str(getattr(robot_context, "tip_link", "")),
    }


def _task_point_to_dict(point: Any) -> dict[str, Any]:
    return {
        "point_id": int(getattr(point, "point_id", -1)),
        "name": str(getattr(point, "name", "")),
        "sample_index": _optional_int(getattr(point, "sample_index", None)),
        "task_point_index": _optional_int(getattr(point, "task_point_index", None)),
        "pose_xyzw": _float_list(getattr(point, "pose_xyzw", [])),
    }


def _summary_to_dict(summary: Any) -> dict[str, Any]:
    return {
        "sample_id": int(getattr(summary, "sample_id")),
        "method": str(getattr(summary, "method", "")),
        "mcc_mode": str(getattr(summary, "mcc_mode", "")),
        "num_task_points": int(getattr(summary, "num_task_points", 0)),
        "num_success_steps": int(getattr(summary, "num_success_steps", 0)),
        "num_failed_steps": int(getattr(summary, "num_failed_steps", 0)),
        "sample_status": str(getattr(summary, "sample_status", "")),
        "failed_task_point_id": int(getattr(summary, "failed_task_point_id", -1)),
        "failure_reason": str(getattr(summary, "failure_reason", "")),
        "total_decision_time_sec": _finite_float(
            getattr(summary, "total_decision_time_sec", 0.0)
        ),
        "total_execution_time_sec": _finite_float(
            getattr(summary, "total_execution_time_sec", 0.0)
        ),
        "total_pipeline_time_sec": _finite_float(
            getattr(summary, "total_pipeline_time_sec", 0.0)
        ),
    }


def _float_list(values: Any) -> list[float]:
    arr = np.asarray(values, dtype=float).reshape(-1)
    return [float(value) for value in arr.tolist()]


def _optional_float_list(values: Any) -> list[float] | None:
    if values is None:
        return None
    try:
        return _float_list(values)
    except Exception:
        return None


def _finite_float(value: Any) -> float:
    try:
        out = float(value)
    except Exception:
        return -1.0
    if not math.isfinite(out):
        return -1.0
    return float(out)


def _optional_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except Exception:
        return None


def _duration_to_sec(duration: Any) -> float:
    if duration is None:
        return 0.0
    try:
        sec = float(getattr(duration, "sec", 0.0))
        nanosec = float(getattr(duration, "nanosec", 0.0))
        out = sec + nanosec * 1e-9
        if math.isfinite(out) and out >= 0.0:
            return float(out)
    except Exception:
        pass
    return 0.0
