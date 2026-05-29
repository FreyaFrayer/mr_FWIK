from __future__ import annotations

import math
import importlib
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional, Sequence, Tuple

import numpy as np


_PANDA_DESCRIPTION_PACKAGE = "moveit_resources_panda_description"
_PANDA_URDF_RELATIVE_PATH = Path("urdf") / "panda.urdf"

_PANDA_DYNAMICS = {
    "panda_joint1": (2.1750, 3.75),
    "panda_joint2": (2.1750, 1.875),
    "panda_joint3": (2.1750, 2.5),
    "panda_joint4": (2.1750, 3.125),
    "panda_joint5": (2.6100, 3.75),
    "panda_joint6": (2.6100, 5.0),
    "panda_joint7": (2.6100, 5.0),
}


@dataclass(frozen=True)
class JointLimit:
    min_position: float
    max_position: float
    max_velocity: float
    max_acceleration: float

    def clamp(self, value: float) -> float:
        return float(min(max(float(value), self.min_position), self.max_position))


@dataclass(frozen=True)
class RobotContext:
    moveit_py: Any
    robot_model: Any
    group: str
    tip_link: str
    joint_names: Sequence[str]
    joint_limits: Sequence[JointLimit]
    limit_mode: str = "soft"
    collision_checker: Optional[Callable[[Any], Optional[bool]]] = None
    path_validity_checker: Optional[Callable[[Any, str], Optional[bool]]] = None
    collision_checker_reason: str = ""
    path_validity_checker_reason: str = ""

    @property
    def dof(self) -> int:
        return int(len(self.joint_names))

    @property
    def lower_bounds(self) -> np.ndarray:
        return np.asarray([limit.min_position for limit in self.joint_limits], dtype=float)

    @property
    def upper_bounds(self) -> np.ndarray:
        return np.asarray([limit.max_position for limit in self.joint_limits], dtype=float)

    @property
    def velocity_limits(self) -> np.ndarray:
        return np.asarray([limit.max_velocity for limit in self.joint_limits], dtype=float)

    @property
    def acceleration_limits(self) -> np.ndarray:
        return np.asarray([limit.max_acceleration for limit in self.joint_limits], dtype=float)


def load_robot_context(
    *,
    node_name: str = "future_window_ik",
    group: str = "panda_arm",
    tip_link: str = "",
    require_collision_checker: bool = False,
    enable_collision_checker: bool = False,
    soft_limit: bool = True,
) -> RobotContext:
    """Load MoveItPy robot context from injected robot_description parameters."""

    _ensure_moveit_core_bindings_loaded()

    from moveit.planning import MoveItPy

    moveit_py = MoveItPy(node_name=node_name)
    robot_model = moveit_py.get_robot_model()
    if not robot_model.has_joint_model_group(group):
        raise RuntimeError(
            f"MoveIt group '{group}' not found. Available groups: {robot_model.joint_model_group_names}"
        )

    jmg = robot_model.get_joint_model_group(group)
    joint_names = list(getattr(jmg, "active_joint_model_names", getattr(jmg, "joint_model_names", [])))
    if not tip_link:
        link_names = list(getattr(jmg, "link_model_names", []))
        if not link_names:
            raise RuntimeError("Cannot infer tip_link because JointModelGroup has no link_model_names.")
        tip_link = str(link_names[-1])

    limit_mode = "soft" if bool(soft_limit) else "hard"
    joint_limits = _extract_joint_limits(
        jmg,
        joint_names,
        use_soft_limits=bool(soft_limit),
    )
    ctx_without_collision = RobotContext(
        moveit_py=moveit_py,
        robot_model=robot_model,
        group=str(group),
        tip_link=str(tip_link),
        joint_names=joint_names,
        joint_limits=joint_limits,
        limit_mode=limit_mode,
    )
    should_build_collision_checker = bool(enable_collision_checker or require_collision_checker)
    if should_build_collision_checker:
        collision_checker, reason = build_state_collision_checker(ctx_without_collision)
        path_validity_checker, path_reason = build_path_validity_checker(ctx_without_collision)
    else:
        collision_checker, reason = None, "self-collision checking disabled"
        path_validity_checker, path_reason = None, "path validity checking disabled"
    if collision_checker is None and require_collision_checker:
        raise RuntimeError("Self-collision checker is required but unavailable: " + str(reason))

    return RobotContext(
        moveit_py=moveit_py,
        robot_model=robot_model,
        group=str(group),
        tip_link=str(tip_link),
        joint_names=joint_names,
        joint_limits=joint_limits,
        limit_mode=limit_mode,
        collision_checker=collision_checker,
        path_validity_checker=path_validity_checker,
        collision_checker_reason=str(reason),
        path_validity_checker_reason=str(path_reason),
    )


def _ensure_moveit_core_bindings_loaded() -> None:
    """Import MoveIt core pybind modules before MoveItPy returns their C++ types."""

    for module_name in (
        "moveit.core.robot_model",
        "moveit.core.robot_state",
    ):
        try:
            importlib.import_module(module_name)
        except Exception:
            continue


def make_robot_state(ctx: RobotContext, q: Sequence[float]):
    from moveit.core.robot_state import RobotState

    q_arr = np.asarray(q, dtype=float)
    if q_arr.shape[0] != ctx.dof:
        raise ValueError(f"joint vector length {q_arr.shape[0]} != dof {ctx.dof}")
    q_arr = np.minimum(np.maximum(q_arr, ctx.lower_bounds), ctx.upper_bounds)

    state = RobotState(ctx.robot_model)
    state.set_to_default_values()
    state.set_joint_group_positions(ctx.group, q_arr.tolist())
    state.update()
    return state


def compute_condition_ratio(state: Any, ctx: RobotContext) -> float:
    jacobian = compute_jacobian(state, ctx)
    singular_values = np.linalg.svd(jacobian, compute_uv=False)
    if singular_values.size == 0:
        return 0.0
    sigma_max = float(np.max(singular_values))
    sigma_min = float(np.min(singular_values))
    if sigma_max <= 1e-12:
        return 0.0
    return float(sigma_min / sigma_max)


def compute_jacobian(state: Any, ctx: RobotContext) -> np.ndarray:
    reference = np.zeros(3, dtype=float)
    attempts = [
        ((ctx.group, ctx.tip_link, reference, False), {}),
        ((ctx.group, reference), {}),
    ]
    last_error: Optional[BaseException] = None
    for args, kwargs in attempts:
        try:
            jacobian = state.get_jacobian(*args, **kwargs)
            arr = np.asarray(jacobian, dtype=float)
            if arr.ndim != 2 or arr.shape[1] != ctx.dof or arr.shape[0] < 6:
                raise RuntimeError(f"unexpected Jacobian shape {arr.shape}")
            return arr[:6, :]
        except TypeError as exc:
            last_error = exc
        except Exception as exc:
            last_error = exc
    raise RuntimeError(f"Could not compute Jacobian: {last_error}")


def build_state_collision_checker(ctx: RobotContext) -> Tuple[Optional[Callable[[Any], Optional[bool]]], str]:
    psm = _get_planning_scene_monitor(ctx)
    if psm is None:
        return None, "planning_scene_monitor is not available from MoveItPy"

    def _check(state: Any) -> Optional[bool]:
        state.update()
        return _query_state_collision_with_monitor(psm, state=state, group=ctx.group)

    return _check, ""


def build_path_validity_checker(
    ctx: RobotContext,
) -> Tuple[Optional[Callable[[Any, str], Optional[bool]]], str]:
    psm = _get_planning_scene_monitor(ctx)
    if psm is None:
        return None, "planning_scene_monitor is not available from MoveItPy"

    def _check(trajectory: Any, group: str) -> Optional[bool]:
        if trajectory is None:
            return None
        return _query_path_validity_with_monitor(
            psm,
            trajectory=trajectory,
            group=str(group),
        )

    return _check, ""


def _get_planning_scene_monitor(ctx: RobotContext) -> Any | None:
    for attr_name in ("get_planning_scene_monitor", "getPlanningSceneMonitor", "planning_scene_monitor"):
        try:
            attr = getattr(ctx.moveit_py, attr_name)
            psm = attr() if callable(attr) else attr
            if psm is not None:
                return psm
        except Exception:
            continue
    return None


def _query_state_collision_with_monitor(
    psm: Any,
    *,
    state: Any,
    group: str,
) -> Optional[bool]:
    flag = _query_state_collision_on_target(psm, state=state, group=group)
    if flag is not None:
        return bool(flag)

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
                flag = _query_state_collision_on_target(scene, state=state, group=group)
                if flag is not None:
                    return bool(flag)
        except Exception:
            continue

    for getter_name in ("get_planning_scene", "getPlanningScene", "planning_scene"):
        try:
            getter = getattr(psm, getter_name)
            scene = getter() if callable(getter) else getter
        except Exception:
            continue
        if scene is None:
            continue
        flag = _query_state_collision_on_target(scene, state=state, group=group)
        if flag is not None:
            return bool(flag)

    return None


def _query_path_validity_with_monitor(
    psm: Any,
    *,
    trajectory: Any,
    group: str,
) -> Optional[bool]:
    valid = _query_path_validity_on_target(psm, trajectory=trajectory, group=group)
    if valid is not None:
        return bool(valid)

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
                valid = _query_path_validity_on_target(
                    scene,
                    trajectory=trajectory,
                    group=group,
                )
                if valid is not None:
                    return bool(valid)
        except Exception:
            continue

    for getter_name in ("get_planning_scene", "getPlanningScene", "planning_scene"):
        try:
            getter = getattr(psm, getter_name)
            scene = getter() if callable(getter) else getter
        except Exception:
            continue
        if scene is None:
            continue
        valid = _query_path_validity_on_target(scene, trajectory=trajectory, group=group)
        if valid is not None:
            return bool(valid)

    return None


def resolve_panda_urdf_path() -> Path:
    candidates: list[Path] = []
    try:
        from ament_index_python.packages import get_package_share_directory

        candidates.append(
            Path(get_package_share_directory(_PANDA_DESCRIPTION_PACKAGE))
            / _PANDA_URDF_RELATIVE_PATH
        )
    except Exception:
        pass

    candidates.append(
        Path(__file__).resolve().parents[2]
        / "moveit_resources"
        / "panda_description"
        / _PANDA_URDF_RELATIVE_PATH
    )

    for path in candidates:
        if path.exists():
            return path
    searched = ", ".join(str(path) for path in candidates)
    raise FileNotFoundError(f"Could not find Panda URDF. Searched: {searched}")


def _resolve_panda_urdf_path() -> Path:
    return resolve_panda_urdf_path()


def _load_panda_position_bounds(
    required_joint_names: Sequence[str] | None = None,
    *,
    use_soft_limits: bool = True,
) -> dict[str, tuple[float, float]]:
    urdf_path = _resolve_panda_urdf_path()
    try:
        root = ET.parse(str(urdf_path)).getroot()
    except ET.ParseError as exc:
        raise RuntimeError(f"Failed to parse Panda URDF: {urdf_path}") from exc

    required = (
        {str(name) for name in required_joint_names}
        if required_joint_names is not None
        else None
    )
    bounds: dict[str, tuple[float, float]] = {}
    for joint in root.findall("joint"):
        name = str(joint.attrib.get("name", "")).strip()
        if not name:
            continue
        if required is not None and name not in required:
            continue
        limit = joint.find("limit")
        if limit is None:
            continue
        safety = joint.find("safety_controller")
        try:
            hard_lower = float(limit.attrib["lower"])
            hard_upper = float(limit.attrib["upper"])
        except (KeyError, ValueError) as exc:
            raise RuntimeError(
                f"Invalid hard joint limits for joint {name!r} in {urdf_path}"
            ) from exc
        if not (
            math.isfinite(hard_lower)
            and math.isfinite(hard_upper)
            and hard_lower < hard_upper
        ):
            raise RuntimeError(
                f"Invalid hard joint limits for joint {name!r} in {urdf_path}: "
                f"[{hard_lower}, {hard_upper}]"
            )
        if not bool(use_soft_limits):
            bounds[name] = (hard_lower, hard_upper)
            continue
        if safety is None:
            raise RuntimeError(
                f"Missing soft joint limits for joint {name!r} in {urdf_path}: "
                "expected safety_controller soft_lower_limit/soft_upper_limit"
            )
        try:
            lower = float(safety.attrib["soft_lower_limit"])
            upper = float(safety.attrib["soft_upper_limit"])
        except (KeyError, ValueError) as exc:
            raise RuntimeError(
                f"Invalid soft joint limits for joint {name!r} in {urdf_path}: "
                "expected finite soft_lower_limit and soft_upper_limit"
            ) from exc
        if not (math.isfinite(lower) and math.isfinite(upper) and lower < upper):
            raise RuntimeError(
                f"Invalid soft joint limits for joint {name!r} in {urdf_path}: "
                f"[{lower}, {upper}]"
            )
        eps = 1e-9
        if lower < hard_lower - eps or upper > hard_upper + eps:
            raise RuntimeError(
                f"Soft joint limits for joint {name!r} in {urdf_path} are outside "
                f"hard position limits: soft=[{lower}, {upper}] "
                f"hard=[{hard_lower}, {hard_upper}]"
            )
        bounds[name] = (lower, upper)
    return bounds


def _extract_joint_limits(
    jmg: Any,
    joint_names: Sequence[str],
    *,
    use_soft_limits: bool = True,
) -> list[JointLimit]:
    urdf_bounds = _load_panda_position_bounds(
        joint_names,
        use_soft_limits=bool(use_soft_limits),
    )
    missing = [str(name) for name in joint_names if str(name) not in urdf_bounds]
    if missing:
        mode = "soft" if bool(use_soft_limits) else "hard"
        raise RuntimeError(
            f"Missing Panda URDF {mode} position limits for active joint(s): "
            + ", ".join(missing)
        )

    try:
        bounds = list(jmg.active_joint_model_bounds)
    except Exception:
        bounds = []

    limits: list[JointLimit] = []
    for index, joint_name_raw in enumerate(joint_names):
        joint_name = str(joint_name_raw)
        fallback_dyn = _PANDA_DYNAMICS.get(joint_name, (2.0, 3.0))
        lo, hi = urdf_bounds[joint_name]
        vmax, amax = fallback_dyn

        if index < len(bounds):
            bound = bounds[index]
            vmax = _read_positive_attr(
                bound,
                ("max_velocity", "max_velocity_", "velocity", "max_velocity_limit"),
                fallback=float(vmax),
            )
            amax = _read_positive_attr(
                bound,
                ("max_acceleration", "max_acceleration_", "acceleration", "max_acceleration_limit"),
                fallback=float(amax),
            )

        limits.append(
            JointLimit(
                min_position=float(lo),
                max_position=float(hi),
                max_velocity=float(vmax),
                max_acceleration=float(amax),
            )
        )
    return limits


def _read_positive_attr(obj: Any, names: Sequence[str], *, fallback: float) -> float:
    for name in names:
        if not hasattr(obj, name):
            continue
        try:
            value = float(getattr(obj, name))
            if value > 1e-9 and math.isfinite(value):
                return value
        except Exception:
            continue
    return float(fallback)


def _query_state_collision_on_target(target: Any, *, state: Any, group: str) -> Optional[bool]:
    flag = _query_state_self_collision_on_target(target, state=state, group=group)
    if flag is not None:
        return bool(flag)

    for method_name in ("is_state_colliding", "isStateColliding"):
        fn = getattr(target, method_name, None)
        if fn is None:
            continue
        candidates = [
            ((), {"robot_state": state, "joint_model_group_name": str(group)}),
            ((), {"robot_state": state, "group_name": str(group)}),
            ((), {"robot_state": state, "group": str(group)}),
            ((), {"robot_state": state}),
            ((state, str(group)), {}),
            ((state,), {}),
        ]
        for args, kwargs in candidates:
            try:
                flag = _normalize_collision_result(fn(*args, **kwargs))
            except TypeError:
                continue
            except Exception:
                continue
            if flag is not None:
                return bool(flag)
    return None


def _query_state_self_collision_on_target(target: Any, *, state: Any, group: str) -> Optional[bool]:
    for method_name in (
        "check_self_collision",
        "checkSelfCollision",
        "is_state_self_colliding",
        "isStateSelfColliding",
    ):
        fn = getattr(target, method_name, None)
        if fn is None:
            continue

        candidates = [
            ((), {"robot_state": state, "joint_model_group_name": str(group)}),
            ((), {"robot_state": state, "group_name": str(group)}),
            ((), {"robot_state": state, "group": str(group)}),
            ((), {"robot_state": state}),
            ((state, str(group)), {}),
            ((state,), {}),
        ]

        request_result = _make_collision_request_result(group)
        if request_result is not None:
            request, result = request_result
            candidates.extend(
                [
                    ((request, result, state), {}),
                    ((request, result, state, str(group)), {}),
                ]
            )

        for args, kwargs in candidates:
            uses_result_arg = (
                request_result is not None
                and len(args) >= 3
                and args[1] is request_result[1]
            )
            result_arg = args[1] if uses_result_arg else None
            try:
                returned = fn(*args, **kwargs)
                flag = _normalize_collision_result(returned)
                if flag is None and result_arg is not None:
                    flag = _normalize_collision_result(result_arg)
            except TypeError:
                continue
            except Exception:
                continue
            if flag is not None:
                return bool(flag)
    return None


def _query_path_validity_on_target(
    target: Any,
    *,
    trajectory: Any,
    group: str,
) -> Optional[bool]:
    for method_name in ("is_path_valid", "isPathValid"):
        fn = getattr(target, method_name, None)
        if fn is None:
            continue
        candidates = [
            ((trajectory, str(group)), {}),
            ((trajectory,), {}),
            ((), {"robot_trajectory": trajectory, "group_name": str(group)}),
            ((), {"robot_trajectory": trajectory, "joint_model_group_name": str(group)}),
            ((), {"trajectory": trajectory, "group_name": str(group)}),
            ((), {"trajectory": trajectory, "group": str(group)}),
            ((), {"path": trajectory, "group_name": str(group)}),
            ((), {"robot_trajectory": trajectory}),
            ((), {"trajectory": trajectory}),
        ]
        for args, kwargs in candidates:
            try:
                flag = _normalize_validity_result(fn(*args, **kwargs))
            except TypeError:
                continue
            except Exception:
                continue
            if flag is not None:
                return bool(flag)
    return None


def _make_collision_request_result(group: str) -> tuple[Any, Any] | None:
    try:
        module = importlib.import_module("moveit.core.collision_detection")
        request_cls = getattr(module, "CollisionRequest")
        result_cls = getattr(module, "CollisionResult")
        request = request_cls()
        result = result_cls()
        for attr_name in ("group_name", "group", "joint_model_group_name"):
            try:
                setattr(request, attr_name, str(group))
            except Exception:
                continue
        return request, result
    except Exception:
        return None


def _normalize_validity_result(value: Any) -> Optional[bool]:
    if isinstance(value, bool):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return bool(int(value))
    if isinstance(value, tuple) and value:
        return _normalize_validity_result(value[0])
    for attr_name in ("valid", "is_valid", "success", "ok"):
        try:
            if hasattr(value, attr_name):
                return _normalize_validity_result(getattr(value, attr_name))
        except Exception:
            continue
    return None


def _normalize_collision_result(value: Any) -> Optional[bool]:
    if isinstance(value, bool):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return bool(int(value))
    if isinstance(value, tuple) and value:
        return _normalize_collision_result(value[0])
    for attr_name in ("collision", "is_collision", "colliding", "is_colliding"):
        try:
            if hasattr(value, attr_name):
                return _normalize_collision_result(getattr(value, attr_name))
        except Exception:
            continue
    return None
