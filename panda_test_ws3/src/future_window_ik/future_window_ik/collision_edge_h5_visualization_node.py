from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, Sequence

import numpy as np

from .planning import JointPlanResult, JointTargetPlanner
from .robot_context import RobotContext, load_robot_context, make_robot_state
from .visualization_node import (
    _extract_timed_joint_points,
    _interpolate,
    _publish_joint_state,
)


DEFAULT_EDGE_H5_PATH = "../ik_edge_collision_dataset_ws3_20_f01.h5"
DEFAULT_GRIPPER_JOINTS = "panda_finger_joint1,panda_finger_joint2"


@dataclass(frozen=True)
class CollisionEdge:
    collision_ordinal: int
    row_index: int
    status: int
    from_ik: np.ndarray
    to_ik: np.ndarray


@dataclass(frozen=True)
class CollisionHighlightInfo:
    colliding: bool
    links: tuple[str, ...] = ()
    joints: tuple[str, ...] = ()
    note: str = ""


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


def _as_float_list(value: object, *, expected: int | None = None) -> list[float]:
    if value is None:
        out: list[float] = []
    elif isinstance(value, str):
        out = [
            float(part.strip())
            for part in value.replace(";", ",").split(",")
            if part.strip()
        ]
    elif isinstance(value, Sequence):
        out = [float(part) for part in value]
    else:
        out = []
    if expected is not None and len(out) != int(expected):
        raise ValueError(f"expected {int(expected)} floats, got {len(out)}")
    return out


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


def _find_status_row(
    *,
    status_dataset: Any,
    collision_ordinal: int,
    collision_status_value: int,
    chunk_rows: int,
) -> int:
    if int(collision_ordinal) < 0:
        raise ValueError(f"collision_index must be non-negative, got {int(collision_ordinal)}")

    target = int(collision_ordinal)
    found_total = 0
    n_rows = int(status_dataset.shape[0])
    step = max(int(chunk_rows), 1)
    for start in range(0, n_rows, step):
        stop = min(start + step, n_rows)
        statuses = np.asarray(status_dataset[start:stop])
        matches = np.flatnonzero(statuses == int(collision_status_value))
        match_count = int(matches.shape[0])
        if target < match_count:
            return int(start + int(matches[target]))
        target -= match_count
        found_total += match_count

    raise IndexError(
        f"collision_index={int(collision_ordinal)} is outside the matching "
        f"edge range; found {found_total} rows with edge_collision_status="
        f"{int(collision_status_value)}"
    )


def _load_collision_edge(
    *,
    h5_path: str,
    collision_ordinal: int,
    input_index_base: int,
    collision_status_value: int,
    expected_dof: int,
    input_in_degrees: bool,
    chunk_rows: int,
) -> CollisionEdge:
    try:
        import h5py  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "Collision-edge HDF5 visualization requires h5py. "
            "Install python3-h5py or pip install h5py."
        ) from exc

    path = _resolve_path(h5_path)
    if not path.exists():
        raise FileNotFoundError(str(path))

    ordinal = int(collision_ordinal) - int(input_index_base)
    with h5py.File(str(path), "r") as h5:
        missing = [
            name
            for name in ("from_ik", "to_ik", "edge_collision_status")
            if name not in h5
        ]
        if missing:
            available = ", ".join(str(key) for key in h5.keys())
            raise KeyError(
                f"missing required dataset(s) {missing} in {path}; "
                f"top-level datasets: {available}"
            )

        from_ds = h5["from_ik"]
        to_ds = h5["to_ik"]
        status_ds = h5["edge_collision_status"]
        if from_ds.ndim != 2 or to_ds.ndim != 2 or status_ds.ndim != 1:
            raise ValueError(
                "expected from_ik/to_ik shape=(N,dof) and "
                "edge_collision_status shape=(N,)"
            )
        if not (from_ds.shape[0] == to_ds.shape[0] == status_ds.shape[0]):
            raise ValueError(
                f"dataset row count mismatch: from_ik={from_ds.shape}, "
                f"to_ik={to_ds.shape}, edge_collision_status={status_ds.shape}"
            )
        if from_ds.shape[1] < int(expected_dof) or to_ds.shape[1] < int(expected_dof):
            raise ValueError(
                f"expected at least {int(expected_dof)} joints, got "
                f"from_ik={from_ds.shape}, to_ik={to_ds.shape}"
            )

        row_index = _find_status_row(
            status_dataset=status_ds,
            collision_ordinal=ordinal,
            collision_status_value=int(collision_status_value),
            chunk_rows=int(chunk_rows),
        )
        from_ik = np.asarray(from_ds[row_index, : int(expected_dof)], dtype=float)
        to_ik = np.asarray(to_ds[row_index, : int(expected_dof)], dtype=float)
        status = int(status_ds[row_index])

    if bool(input_in_degrees):
        from_ik = np.deg2rad(from_ik)
        to_ik = np.deg2rad(to_ik)

    if not np.isfinite(from_ik).all() or not np.isfinite(to_ik).all():
        raise ValueError(f"selected edge row {row_index} contains NaN/Inf IK values")

    return CollisionEdge(
        collision_ordinal=int(ordinal),
        row_index=int(row_index),
        status=int(status),
        from_ik=from_ik,
        to_ik=to_ik,
    )


def _robot_state_msg(
    *,
    joint_names: Sequence[str],
    q: Sequence[float],
    extra_joint_names: Sequence[str],
    extra_joint_positions: Sequence[float],
) -> Any:
    from moveit_msgs.msg import RobotState
    from sensor_msgs.msg import JointState

    joint_state = JointState()
    joint_state.name = [str(name) for name in joint_names] + [
        str(name) for name in extra_joint_names
    ]
    joint_state.position = [float(value) for value in q] + [
        float(value) for value in extra_joint_positions
    ]
    state = RobotState()
    state.joint_state = joint_state
    return state


def _fallback_robot_trajectory(
    *,
    joint_names: Sequence[str],
    start_q: Sequence[float],
    goal_q: Sequence[float],
    duration_s: float,
) -> Any:
    from moveit_msgs.msg import RobotTrajectory
    from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

    trajectory = JointTrajectory()
    trajectory.joint_names = [str(name) for name in joint_names]

    start_point = JointTrajectoryPoint()
    start_point.positions = [float(value) for value in start_q]
    start_point.time_from_start = _duration_from_seconds(0.0)
    trajectory.points.append(start_point)

    goal_point = JointTrajectoryPoint()
    goal_point.positions = [float(value) for value in goal_q]
    goal_point.time_from_start = _duration_from_seconds(max(float(duration_s), 1e-3))
    trajectory.points.append(goal_point)

    msg = RobotTrajectory()
    msg.joint_trajectory = trajectory
    return msg


def _build_display_trajectory(
    *,
    model_id: str,
    ctx: RobotContext,
    edge: CollisionEdge,
    plan: JointPlanResult,
    extra_joint_names: Sequence[str],
    extra_joint_positions: Sequence[float],
    fallback_segment_duration_s: float,
) -> Any:
    from moveit_msgs.msg import DisplayTrajectory

    msg = DisplayTrajectory()
    msg.model_id = str(model_id)
    msg.trajectory_start = _robot_state_msg(
        joint_names=ctx.joint_names,
        q=edge.from_ik,
        extra_joint_names=extra_joint_names,
        extra_joint_positions=extra_joint_positions,
    )

    trajectory_msg = plan.trajectory_msg
    joint_trajectory = getattr(trajectory_msg, "joint_trajectory", None)
    if trajectory_msg is None or not list(getattr(joint_trajectory, "points", [])):
        trajectory_msg = _fallback_robot_trajectory(
            joint_names=ctx.joint_names,
            start_q=edge.from_ik,
            goal_q=edge.to_ik,
            duration_s=fallback_segment_duration_s,
        )
    msg.trajectory.append(trajectory_msg)
    return msg


def _publish_display_trajectory(*, node: Any, publisher: Any, msg: Any) -> None:
    stamp = node.get_clock().now().to_msg()
    try:
        msg.trajectory_start.joint_state.header.stamp = stamp
    except Exception:
        pass
    for trajectory in list(getattr(msg, "trajectory", [])):
        joint_trajectory = getattr(trajectory, "joint_trajectory", None)
        if joint_trajectory is not None:
            joint_trajectory.header.stamp = stamp
    publisher.publish(msg)


def _detect_collision_highlight(
    *,
    ctx: RobotContext,
    q: Sequence[float],
    edge: CollisionEdge,
    max_contacts: int,
    fallback_joint_count: int,
) -> CollisionHighlightInfo:
    links, contact_note = _query_self_collision_contact_links(
        ctx=ctx,
        q=q,
        max_contacts=max_contacts,
    )
    if links:
        joints = tuple(_links_to_joint_names(links))
        return CollisionHighlightInfo(
            colliding=True,
            links=tuple(links),
            joints=joints,
            note=contact_note or "contact links",
        )

    colliding = _state_self_colliding(ctx, q)
    if colliding is True:
        joints = tuple(_fallback_highlight_joints(ctx, edge, fallback_joint_count))
        return CollisionHighlightInfo(
            colliding=True,
            joints=joints,
            note=contact_note or "collision detected; contact links unavailable",
        )
    if colliding is False:
        return CollisionHighlightInfo(colliding=False, note=contact_note)

    if int(edge.status) == 1:
        joints = tuple(_fallback_highlight_joints(ctx, edge, fallback_joint_count))
        return CollisionHighlightInfo(
            colliding=True,
            joints=joints,
            note=contact_note or "collision checker unavailable; showing edge delta fallback",
        )
    return CollisionHighlightInfo(colliding=False, note=contact_note or "not checked")


def _query_self_collision_contact_links(
    *,
    ctx: RobotContext,
    q: Sequence[float],
    max_contacts: int,
) -> tuple[list[str], str]:
    state = make_robot_state(ctx, q)
    targets = _planning_scene_targets(ctx)
    if not targets:
        return [], "planning scene unavailable"

    notes: list[str] = []
    for target in targets:
        links, note = _query_self_collision_contact_links_on_target(
            target=target,
            state=state,
            group=ctx.group,
            max_contacts=max_contacts,
        )
        if links:
            return links, note
        if note:
            notes.append(note)
    return [], "; ".join(notes[:2])


def _planning_scene_targets(ctx: RobotContext) -> list[Any]:
    targets: list[Any] = []
    psm = None
    for attr_name in ("get_planning_scene_monitor", "getPlanningSceneMonitor", "planning_scene_monitor"):
        try:
            attr = getattr(ctx.moveit_py, attr_name)
            psm = attr() if callable(attr) else attr
            if psm is not None:
                targets.append(psm)
                break
        except Exception:
            continue

    if psm is None:
        return targets

    for lock_name in ("read_only", "readOnly", "locked_planning_scene_ro", "lockedPlanningSceneRO"):
        lock_fn = getattr(psm, lock_name, None)
        if lock_fn is None:
            continue
        try:
            lock = lock_fn()
        except Exception:
            continue
        try:
            with lock as scene:
                if scene is not None:
                    targets.append(scene)
        except Exception:
            continue

    for getter_name in ("get_planning_scene", "getPlanningScene", "planning_scene"):
        try:
            getter = getattr(psm, getter_name)
            scene = getter() if callable(getter) else getter
        except Exception:
            continue
        if scene is not None:
            targets.append(scene)
    return targets


def _query_self_collision_contact_links_on_target(
    *,
    target: Any,
    state: Any,
    group: str,
    max_contacts: int,
) -> tuple[list[str], str]:
    request_result = _make_contact_request_result(group, max_contacts=max_contacts)
    if request_result is None:
        return [], "CollisionRequest/CollisionResult unavailable"
    request, result = request_result

    method_names = (
        "check_self_collision",
        "checkSelfCollision",
        "check_collision",
        "checkCollision",
    )
    candidates = [
        ((request, result, state), {}),
        ((request, result, state, str(group)), {}),
        ((), {"req": request, "res": result, "state": state}),
        ((), {"request": request, "result": result, "state": state}),
        ((), {"collision_request": request, "collision_result": result, "robot_state": state}),
    ]
    notes: list[str] = []
    for method_name in method_names:
        fn = getattr(target, method_name, None)
        if fn is None:
            continue
        for args, kwargs in candidates:
            try:
                returned = fn(*args, **kwargs)
            except TypeError:
                continue
            except Exception as exc:
                notes.append(f"{method_name}: {exc}")
                continue
            links = _extract_contact_links(result)
            if links:
                return links, "contact links"
            links = _extract_contact_links(returned)
            if links:
                return links, "contact links"
            if _collision_result_bool(result) is True or _collision_result_bool(returned) is True:
                return [], "self-collision contact detail unavailable"
    return [], "; ".join(notes[:2])


def _make_contact_request_result(group: str, *, max_contacts: int) -> tuple[Any, Any] | None:
    try:
        import importlib

        module = importlib.import_module("moveit.core.collision_detection")
        request_cls = getattr(module, "CollisionRequest")
        result_cls = getattr(module, "CollisionResult")
        request = request_cls()
        result = result_cls()
        for attr_name, value in (
            ("group_name", str(group)),
            ("group", str(group)),
            ("joint_model_group_name", str(group)),
            ("contacts", True),
            ("max_contacts", int(max_contacts)),
            ("max_contacts_per_pair", int(max_contacts)),
            ("verbose", False),
        ):
            try:
                setattr(request, attr_name, value)
            except Exception:
                continue
        return request, result
    except Exception:
        return None


def _extract_contact_links(value: Any) -> list[str]:
    names: list[str] = []
    if value is None:
        return names

    for attr_name in (
        "contacts",
        "contact_map",
        "contactMap",
        "contact_map_",
        "get_contacts",
        "getContacts",
    ):
        try:
            attr = getattr(value, attr_name)
            contacts = attr() if callable(attr) else attr
        except Exception:
            continue
        _collect_contact_names(contacts, names)
    return _ordered_unique_link_names(names)


def _collect_contact_names(value: Any, out: list[str]) -> None:
    if value is None:
        return
    if isinstance(value, str):
        _append_link_name(out, value)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            _collect_contact_names(key, out)
            _collect_contact_names(item, out)
        return
    if isinstance(value, (list, tuple, set)):
        for item in value:
            _collect_contact_names(item, out)
        return

    for attr_name in (
        "body_name_1",
        "body_name_2",
        "body1",
        "body2",
        "link_name_1",
        "link_name_2",
        "link1",
        "link2",
        "first",
        "second",
    ):
        try:
            attr = getattr(value, attr_name)
            item = attr() if callable(attr) else attr
        except Exception:
            continue
        _collect_contact_names(item, out)


def _append_link_name(out: list[str], value: str) -> None:
    text = str(value).strip()
    if not text:
        return
    for sep in ("::", "/"):
        if sep in text:
            text = text.split(sep)[-1].strip()
    if text.startswith("panda_"):
        out.append(text)


def _ordered_unique_link_names(values: Sequence[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = str(value).strip()
        if text and text not in seen:
            out.append(text)
            seen.add(text)
    return out


def _collision_result_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return bool(int(value))
    if isinstance(value, tuple) and value:
        return _collision_result_bool(value[0])
    for attr_name in ("collision", "is_collision", "colliding", "is_colliding"):
        try:
            if hasattr(value, attr_name):
                return _collision_result_bool(getattr(value, attr_name))
        except Exception:
            continue
    return None


def _state_self_colliding(ctx: RobotContext, q: Sequence[float]) -> bool | None:
    if ctx.collision_checker is None:
        return None
    try:
        value = ctx.collision_checker(make_robot_state(ctx, q))
    except Exception:
        return None
    if value is None:
        return None
    return bool(value)


def _links_to_joint_names(links: Sequence[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for link in links:
        joint = _link_to_joint_name(str(link))
        if joint and joint not in seen:
            out.append(joint)
            seen.add(joint)
    return out


def _link_to_joint_name(link_name: str) -> str:
    mapping = {
        "panda_link1": "panda_joint1",
        "panda_link2": "panda_joint2",
        "panda_link3": "panda_joint3",
        "panda_link4": "panda_joint4",
        "panda_link5": "panda_joint5",
        "panda_link6": "panda_joint6",
        "panda_link7": "panda_joint7",
        "panda_link8": "panda_joint7",
        "panda_hand": "panda_joint7",
        "panda_leftfinger": "panda_finger_joint1",
        "panda_rightfinger": "panda_finger_joint2",
    }
    return mapping.get(str(link_name), "")


def _joint_to_link_frame(joint_name: str) -> str:
    mapping = {
        "panda_joint1": "panda_link1",
        "panda_joint2": "panda_link2",
        "panda_joint3": "panda_link3",
        "panda_joint4": "panda_link4",
        "panda_joint5": "panda_link5",
        "panda_joint6": "panda_link6",
        "panda_joint7": "panda_link7",
        "panda_finger_joint1": "panda_leftfinger",
        "panda_finger_joint2": "panda_rightfinger",
    }
    return mapping.get(str(joint_name), "panda_link0")


def _fallback_highlight_joints(
    ctx: RobotContext,
    edge: CollisionEdge,
    fallback_joint_count: int,
) -> list[str]:
    count = max(int(fallback_joint_count), 1)
    delta = np.abs(np.asarray(edge.to_ik, dtype=float) - np.asarray(edge.from_ik, dtype=float))
    if delta.size == 0:
        return []
    order = np.argsort(delta)[::-1]
    out: list[str] = []
    for idx in order[: min(count, len(ctx.joint_names))]:
        if float(delta[int(idx)]) <= 1e-9:
            continue
        out.append(str(ctx.joint_names[int(idx)]))
    return out


def _build_status_markers(
    *,
    node: Any,
    frame_id: str,
    position: Sequence[float],
    edge: CollisionEdge,
    plan: JointPlanResult,
    highlight_info: CollisionHighlightInfo,
    highlight_radius: float,
    highlight_marker_slots: int,
) -> Any:
    from visualization_msgs.msg import Marker, MarkerArray

    xyz = [float(value) for value in position]
    if len(xyz) != 3:
        raise ValueError(f"marker_position must contain 3 values, got {len(xyz)}")

    marker = Marker()
    marker.header.stamp = node.get_clock().now().to_msg()
    marker.header.frame_id = str(frame_id)
    marker.ns = "collision_edge_h5_pilz_ptp"
    marker.id = 0
    marker.type = Marker.TEXT_VIEW_FACING
    marker.action = Marker.ADD
    marker.pose.position.x = xyz[0]
    marker.pose.position.y = xyz[1]
    marker.pose.position.z = xyz[2]
    marker.pose.orientation.w = 1.0
    marker.scale.z = 0.07
    marker.color.r = 1.0
    marker.color.g = 0.28
    marker.color.b = 0.12
    marker.color.a = 1.0

    trajectory_time = float(plan.trajectory_time_s)
    if math.isfinite(trajectory_time):
        time_text = f"{trajectory_time:.4f}s"
    else:
        time_text = "nan"
    marker.text = (
        f"collision #{int(edge.collision_ordinal)} row {int(edge.row_index)}\n"
        f"status={int(edge.status)} Pilz PTP={plan.status} time={time_text}\n"
        f"self_collision={'yes' if highlight_info.colliding else 'no'}"
    )
    if highlight_info.joints:
        marker.text += "\n" + "joints: " + ", ".join(highlight_info.joints)
    elif highlight_info.links:
        marker.text += "\n" + "links: " + ", ".join(highlight_info.links)
    elif highlight_info.note:
        marker.text += "\n" + str(highlight_info.note)

    marker_array = MarkerArray()
    marker_array.markers.append(marker)
    marker_array.markers.extend(
        _build_highlight_markers(
            node=node,
            highlight_info=highlight_info,
            radius=highlight_radius,
            marker_slots=highlight_marker_slots,
        )
    )
    return marker_array


def _build_highlight_markers(
    *,
    node: Any,
    highlight_info: CollisionHighlightInfo,
    radius: float,
    marker_slots: int,
) -> list[Any]:
    from visualization_msgs.msg import Marker

    stamp = node.get_clock().now().to_msg()
    targets = _highlight_targets(highlight_info)
    markers: list[Any] = []
    slots = max(int(marker_slots), 1)
    diameter = max(float(radius), 0.01)

    for slot in range(slots):
        has_target = slot < len(targets)
        frame_id, label_text = targets[slot] if has_target else ("panda_link0", "")

        sphere = Marker()
        sphere.header.stamp = stamp
        sphere.header.frame_id = str(frame_id)
        sphere.ns = "collision_edge_highlight"
        sphere.id = 100 + int(slot)
        sphere.pose.orientation.w = 1.0
        if has_target:
            sphere.type = Marker.SPHERE
            sphere.action = Marker.ADD
            sphere.scale.x = diameter
            sphere.scale.y = diameter
            sphere.scale.z = diameter
            sphere.color.r = 1.0
            sphere.color.g = 0.02
            sphere.color.b = 0.02
            sphere.color.a = 0.88
        else:
            sphere.action = Marker.DELETE
        markers.append(sphere)

        label = Marker()
        label.header.stamp = stamp
        label.header.frame_id = str(frame_id)
        label.ns = "collision_edge_highlight_labels"
        label.id = 200 + int(slot)
        label.pose.position.z = diameter * 0.72
        label.pose.orientation.w = 1.0
        if has_target:
            label.type = Marker.TEXT_VIEW_FACING
            label.action = Marker.ADD
            label.scale.z = max(diameter * 0.35, 0.035)
            label.color.r = 1.0
            label.color.g = 0.9
            label.color.b = 0.15
            label.color.a = 1.0
            label.text = str(label_text)
        else:
            label.action = Marker.DELETE
        markers.append(label)
    return markers


def _highlight_targets(highlight_info: CollisionHighlightInfo) -> list[tuple[str, str]]:
    targets: list[tuple[str, str]] = []
    used_frames: set[str] = set()
    for link in highlight_info.links:
        frame = str(link)
        if frame and frame not in used_frames:
            label = _link_to_joint_name(frame) or frame
            targets.append((frame, label))
            used_frames.add(frame)
    for joint in highlight_info.joints:
        frame = _joint_to_link_frame(str(joint))
        if frame and frame not in used_frames:
            targets.append((frame, str(joint)))
            used_frames.add(frame)
    return targets


def _publish_markers(*, node: Any, publisher: Any, marker_msg: Any) -> None:
    for marker in list(getattr(marker_msg, "markers", [])):
        marker.header.stamp = node.get_clock().now().to_msg()
    publisher.publish(marker_msg)


def _play_edge(
    *,
    node: Any,
    joint_state_publisher: Any,
    display_publisher: Any,
    marker_publisher: Any,
    display_msg: Any,
    ctx: RobotContext,
    edge: CollisionEdge,
    plan: JointPlanResult,
    marker_frame_id: str,
    marker_position: Sequence[float],
    extra_joint_names: Sequence[str],
    extra_joint_positions: Sequence[float],
    playback_speed: float,
    publish_rate_hz: float,
    startup_delay_s: float,
    loop: bool,
    fallback_segment_duration_s: float,
    display_publish_period_s: float,
    highlight_self_collision: bool,
    highlight_check_rate_hz: float,
    highlight_max_contacts: int,
    highlight_radius: float,
    highlight_marker_slots: int,
    fallback_highlight_joint_count: int,
) -> None:
    import rclpy

    timed_points = _extract_timed_joint_points(
        plan=plan,
        ordered_joint_names=ctx.joint_names,
        start_q=edge.from_ik,
        goal_q=edge.to_ik,
        fallback_segment_duration_s=fallback_segment_duration_s,
    )
    duration_s = max(float(timed_points[-1].time_s), 0.0)
    rate_hz = max(float(publish_rate_hz), 1.0)
    speed = max(float(playback_speed), 1e-6)
    display_period = max(float(display_publish_period_s), 0.1)
    highlight_period = 1.0 / max(float(highlight_check_rate_hz), 0.1)
    highlight_info = CollisionHighlightInfo(colliding=False, note="not checked")

    next_display_time = 0.0
    next_highlight_check_time = 0.0
    startup_until = perf_counter() + max(float(startup_delay_s), 0.0)
    while rclpy.ok() and perf_counter() < startup_until:
        now = perf_counter()
        if bool(highlight_self_collision) and now >= next_highlight_check_time:
            highlight_info = _detect_collision_highlight(
                ctx=ctx,
                q=edge.from_ik,
                edge=edge,
                max_contacts=highlight_max_contacts,
                fallback_joint_count=fallback_highlight_joint_count,
            )
            next_highlight_check_time = now + highlight_period
        if now >= next_display_time:
            _publish_display_trajectory(node=node, publisher=display_publisher, msg=display_msg)
            marker_msg = _build_status_markers(
                node=node,
                frame_id=marker_frame_id,
                position=marker_position,
                edge=edge,
                plan=plan,
                highlight_info=highlight_info,
                highlight_radius=highlight_radius,
                highlight_marker_slots=highlight_marker_slots,
            )
            _publish_markers(node=node, publisher=marker_publisher, marker_msg=marker_msg)
            next_display_time = now + display_period
        _publish_joint_state(
            node=node,
            publisher=joint_state_publisher,
            joint_names=ctx.joint_names,
            q=edge.from_ik,
            extra_joint_names=extra_joint_names,
            extra_joint_positions=extra_joint_positions,
        )
        rclpy.spin_once(node, timeout_sec=0.0)
        time.sleep(1.0 / rate_hz)

    while rclpy.ok():
        segment_start = perf_counter()
        while rclpy.ok():
            now = perf_counter()
            elapsed_s = (now - segment_start) * speed
            q = _interpolate(timed_points, elapsed_s)
            if bool(highlight_self_collision) and now >= next_highlight_check_time:
                highlight_info = _detect_collision_highlight(
                    ctx=ctx,
                    q=q,
                    edge=edge,
                    max_contacts=highlight_max_contacts,
                    fallback_joint_count=fallback_highlight_joint_count,
                )
                next_highlight_check_time = now + highlight_period
            _publish_joint_state(
                node=node,
                publisher=joint_state_publisher,
                joint_names=ctx.joint_names,
                q=q,
                extra_joint_names=extra_joint_names,
                extra_joint_positions=extra_joint_positions,
            )
            if now >= next_display_time:
                _publish_display_trajectory(
                    node=node,
                    publisher=display_publisher,
                    msg=display_msg,
                )
                marker_msg = _build_status_markers(
                    node=node,
                    frame_id=marker_frame_id,
                    position=marker_position,
                    edge=edge,
                    plan=plan,
                    highlight_info=highlight_info,
                    highlight_radius=highlight_radius,
                    highlight_marker_slots=highlight_marker_slots,
                )
                _publish_markers(node=node, publisher=marker_publisher, marker_msg=marker_msg)
                next_display_time = now + display_period
            rclpy.spin_once(node, timeout_sec=0.0)
            if elapsed_s >= duration_s:
                break
            time.sleep(1.0 / rate_hz)

        _publish_joint_state(
            node=node,
            publisher=joint_state_publisher,
            joint_names=ctx.joint_names,
            q=edge.to_ik,
            extra_joint_names=extra_joint_names,
            extra_joint_positions=extra_joint_positions,
        )
        _publish_display_trajectory(node=node, publisher=display_publisher, msg=display_msg)
        if bool(highlight_self_collision):
            highlight_info = _detect_collision_highlight(
                ctx=ctx,
                q=edge.to_ik,
                edge=edge,
                max_contacts=highlight_max_contacts,
                fallback_joint_count=fallback_highlight_joint_count,
            )
        marker_msg = _build_status_markers(
            node=node,
            frame_id=marker_frame_id,
            position=marker_position,
            edge=edge,
            plan=plan,
            highlight_info=highlight_info,
            highlight_radius=highlight_radius,
            highlight_marker_slots=highlight_marker_slots,
        )
        _publish_markers(node=node, publisher=marker_publisher, marker_msg=marker_msg)
        rclpy.spin_once(node, timeout_sec=0.0)
        if not bool(loop):
            break


def main() -> None:
    import rclpy
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

    rclpy.init()
    node = rclpy.create_node("collision_edge_h5_visualization")
    ctx = None
    try:
        edge_h5_path = str(
            node.declare_parameter("edge_h5_path", DEFAULT_EDGE_H5_PATH).value
        )
        collision_index = int(node.declare_parameter("collision_index", 0).value)
        input_index_base = int(node.declare_parameter("input_index_base", 0).value)
        collision_status_value = int(
            node.declare_parameter("collision_status_value", 1).value
        )
        chunk_rows = int(node.declare_parameter("chunk_rows", 200_000).value)
        arm_joint_count = int(node.declare_parameter("arm_joint_count", 7).value)
        input_in_degrees = _as_bool(
            node.declare_parameter("input_in_degrees", False).value
        )
        group = str(node.declare_parameter("group", "panda_arm").value)
        tip_link = str(node.declare_parameter("tip_link", "panda_link8").value)
        model_id = str(node.declare_parameter("model_id", "moveit_resources_panda").value)
        fail_on_planning_error = _as_bool(
            node.declare_parameter("fail_on_planning_error", False).value
        )
        display_topic = str(
            node.declare_parameter("display_topic", "/display_planned_path").value
        )
        marker_topic = str(
            node.declare_parameter("marker_topic", "/rviz_visual_tools").value
        )
        marker_frame_id = str(
            node.declare_parameter("marker_frame_id", "panda_link0").value
        )
        marker_position = _as_float_list(
            node.declare_parameter("marker_position", "0.72,-0.55,0.16").value,
            expected=3,
        )
        playback_speed = float(node.declare_parameter("playback_speed", 1.0).value)
        publish_rate_hz = float(node.declare_parameter("publish_rate_hz", 30.0).value)
        startup_delay_s = float(node.declare_parameter("startup_delay_s", 2.0).value)
        loop = _as_bool(node.declare_parameter("loop", True).value)
        fallback_segment_duration_s = float(
            node.declare_parameter("fallback_segment_duration_s", 1.0).value
        )
        display_publish_period_s = float(
            node.declare_parameter("display_publish_period_s", 1.0).value
        )
        highlight_self_collision = _as_bool(
            node.declare_parameter("highlight_self_collision", True).value
        )
        highlight_check_rate_hz = float(
            node.declare_parameter("highlight_check_rate_hz", 10.0).value
        )
        highlight_max_contacts = int(
            node.declare_parameter("highlight_max_contacts", 32).value
        )
        highlight_radius = float(node.declare_parameter("highlight_radius", 0.11).value)
        highlight_marker_slots = int(
            node.declare_parameter("highlight_marker_slots", 16).value
        )
        fallback_highlight_joint_count = int(
            node.declare_parameter("fallback_highlight_joint_count", 3).value
        )
        extra_joint_names = _as_str_list(
            node.declare_parameter("extra_joint_names", DEFAULT_GRIPPER_JOINTS).value
        )
        extra_joint_positions = _as_float_list(
            node.declare_parameter("extra_joint_positions", "0.0,0.0").value,
            expected=len(extra_joint_names),
        )

        edge = _load_collision_edge(
            h5_path=edge_h5_path,
            collision_ordinal=collision_index,
            input_index_base=input_index_base,
            collision_status_value=collision_status_value,
            expected_dof=arm_joint_count,
            input_in_degrees=input_in_degrees,
            chunk_rows=chunk_rows,
        )

        ctx = load_robot_context(
            node_name="collision_edge_h5_visualization_moveit",
            group=group,
            tip_link=tip_link,
            require_collision_checker=False,
            enable_collision_checker=bool(highlight_self_collision),
        )
        if int(ctx.dof) != int(arm_joint_count):
            raise ValueError(
                f"MoveIt group dof={int(ctx.dof)} does not match "
                f"arm_joint_count={int(arm_joint_count)}"
            )

        planner = JointTargetPlanner(ctx)
        node.get_logger().info(
            "Loaded collision edge: "
            f"path={_resolve_path(edge_h5_path)} "
            f"collision_index={int(edge.collision_ordinal)} "
            f"row_index={int(edge.row_index)} "
            f"status={int(edge.status)} "
            f"group={ctx.group} tip_link={ctx.tip_link} "
            f"highlight_self_collision={bool(highlight_self_collision)}"
        )
        plan = planner.plan(edge.from_ik, edge.to_ik)
        if plan.status != "ok":
            message = f"Pilz PTP planning failed for edge row {edge.row_index}: {plan.note}"
            if fail_on_planning_error:
                raise RuntimeError(message)
            node.get_logger().warning(message + "; publishing fallback joint interpolation")
        else:
            node.get_logger().info(
                "Pilz PTP planned collision edge: "
                f"trajectory_time={float(plan.trajectory_time_s):.6f}s "
                f"planning_elapsed={float(plan.planning_elapsed_s):.6f}s"
            )

        display_msg = _build_display_trajectory(
            model_id=model_id,
            ctx=ctx,
            edge=edge,
            plan=plan,
            extra_joint_names=extra_joint_names,
            extra_joint_positions=extra_joint_positions,
            fallback_segment_duration_s=fallback_segment_duration_s,
        )

        latched_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        from moveit_msgs.msg import DisplayTrajectory
        from sensor_msgs.msg import JointState
        from visualization_msgs.msg import MarkerArray

        display_publisher = node.create_publisher(
            DisplayTrajectory,
            display_topic,
            latched_qos,
        )
        marker_publisher = node.create_publisher(MarkerArray, marker_topic, latched_qos)
        joint_state_publisher = node.create_publisher(JointState, "/joint_states", 10)

        _play_edge(
            node=node,
            joint_state_publisher=joint_state_publisher,
            display_publisher=display_publisher,
            marker_publisher=marker_publisher,
            display_msg=display_msg,
            ctx=ctx,
            edge=edge,
            plan=plan,
            marker_frame_id=marker_frame_id,
            marker_position=marker_position,
            extra_joint_names=extra_joint_names,
            extra_joint_positions=extra_joint_positions,
            playback_speed=playback_speed,
            publish_rate_hz=publish_rate_hz,
            startup_delay_s=startup_delay_s,
            loop=loop,
            fallback_segment_duration_s=fallback_segment_duration_s,
            display_publish_period_s=display_publish_period_s,
            highlight_self_collision=highlight_self_collision,
            highlight_check_rate_hz=highlight_check_rate_hz,
            highlight_max_contacts=highlight_max_contacts,
            highlight_radius=highlight_radius,
            highlight_marker_slots=highlight_marker_slots,
            fallback_highlight_joint_count=fallback_highlight_joint_count,
        )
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
