#!/usr/bin/env python3

"""Generate one valid random robot configuration and FK pose.

The generator samples active joints inside their position limits, rejects
self-colliding states, rejects singular states using the geometric Jacobian,
and returns the end-effector pose as
position + quaternion (x, y, z, qx, qy, qz, qw).
"""

from __future__ import annotations

import argparse
import json
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from moveit.core.robot_state import RobotState
from moveit.planning import MoveItPy


_PANDA_DESCRIPTION_PACKAGE = "moveit_resources_panda_description"
_PANDA_URDF_RELATIVE_PATH = Path("urdf") / "panda.urdf"


@dataclass(frozen=True)
class JointLimit:
    min_position: float
    max_position: float

    def clamp(self, value: float) -> float:
        return float(min(max(float(value), self.min_position), self.max_position))


@dataclass(frozen=True)
class RobotContext:
    moveit_py: MoveItPy
    robot_model: Any
    group: str
    tip_link: str
    frame_id: str
    joint_names: Sequence[str]
    joint_limits: Sequence[JointLimit]

    @property
    def dof(self) -> int:
        return int(len(self.joint_names))

    @property
    def lower_bounds(self) -> np.ndarray:
        return np.asarray([limit.min_position for limit in self.joint_limits], dtype=float)

    @property
    def upper_bounds(self) -> np.ndarray:
        return np.asarray([limit.max_position for limit in self.joint_limits], dtype=float)


def _normalize_quaternion_xyzw(values: Sequence[float]) -> Tuple[float, float, float, float]:
    x, y, z, w = [float(v) for v in values[:4]]
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if (not math.isfinite(n)) or n <= 1e-12:
        return (0.0, 0.0, 0.0, 1.0)
    return (x / n, y / n, z / n, w / n)


def _finite_float_or_none(value: float) -> Optional[float]:
    value = float(value)
    return value if math.isfinite(value) else None


def parse_float_list(text: str) -> List[float]:
    """Parse comma/space separated floats from a launch or CLI argument."""

    if not str(text).strip():
        return []
    cleaned = str(text).strip().replace("[", "").replace("]", "").replace(";", ",")
    values: List[float] = []
    for token in cleaned.replace(",", " ").split():
        values.append(float(token))
    return values


def _infer_tip_link_from_jmg(jmg: Any) -> str:
    link_names = list(getattr(jmg, "link_model_names", []))
    if not link_names:
        raise RuntimeError("JointModelGroup has no link_model_names; cannot infer tip link.")
    return str(link_names[-1])


def _robot_model_frame(robot_model: Any) -> str:
    for attr_name in ("get_model_frame", "getModelFrame", "model_frame"):
        try:
            attr = getattr(robot_model, attr_name)
            value = attr() if callable(attr) else attr
            if value:
                return str(value)
        except Exception:
            continue
    return "world"


def _extract_joint_names(jmg: Any) -> List[str]:
    names = getattr(jmg, "active_joint_model_names", None)
    if names is None:
        names = getattr(jmg, "joint_model_names", [])
    return [str(name) for name in list(names)]


def _fallback_bounds_by_name(
    joint_names: Sequence[str],
    fallback_lower: Sequence[float],
    fallback_upper: Sequence[float],
) -> Dict[str, Tuple[float, float]]:
    if not fallback_lower and not fallback_upper:
        return {}
    if len(fallback_lower) != len(joint_names) or len(fallback_upper) != len(joint_names):
        raise RuntimeError(
            "Fallback joint bounds must match the active joint count: "
            f"got lower={len(fallback_lower)}, upper={len(fallback_upper)}, joints={len(joint_names)}."
        )
    return {
        str(name): (float(lo), float(hi))
        for name, lo, hi in zip(joint_names, fallback_lower, fallback_upper)
    }


def _resolve_panda_urdf_path() -> Path:
    candidates: List[Path] = []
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


def _load_panda_soft_position_bounds() -> Dict[str, Tuple[float, float]]:
    urdf_path = _resolve_panda_urdf_path()
    try:
        root = ET.parse(str(urdf_path)).getroot()
    except ET.ParseError as exc:
        raise RuntimeError(f"Failed to parse Panda URDF: {urdf_path}") from exc

    bounds: Dict[str, Tuple[float, float]] = {}
    for joint in root.findall("joint"):
        name = str(joint.attrib.get("name", "")).strip()
        if not name:
            continue
        safety = joint.find("safety_controller")
        if safety is None:
            continue
        try:
            lower = float(safety.attrib["soft_lower_limit"])
            upper = float(safety.attrib["soft_upper_limit"])
        except (KeyError, ValueError) as exc:
            raise RuntimeError(
                f"Invalid soft limits for joint {name!r} in {urdf_path}"
            ) from exc
        if not (math.isfinite(lower) and math.isfinite(upper) and lower < upper):
            raise RuntimeError(
                f"Invalid soft limits for joint {name!r} in {urdf_path}: "
                f"[{lower}, {upper}]"
            )
        bounds[name] = (lower, upper)
    return bounds


def _extract_joint_limits(
    jmg: Any,
    joint_names: Sequence[str],
    *,
    fallback_lower: Sequence[float] = (),
    fallback_upper: Sequence[float] = (),
) -> List[JointLimit]:
    limits: List[JointLimit] = []
    fallback_by_name = _fallback_bounds_by_name(joint_names, fallback_lower, fallback_upper)
    urdf_bounds = _load_panda_soft_position_bounds()
    missing = [str(name) for name in joint_names if str(name) not in urdf_bounds]
    if missing:
        raise RuntimeError(
            "Missing Panda URDF soft limits for active joint(s): " + ", ".join(missing)
        )

    for i, name in enumerate(joint_names):
        lo, hi = urdf_bounds[str(name)]

        if str(name) in fallback_by_name:
            fb_lo, fb_hi = fallback_by_name[str(name)]
            lo = max(float(lo), float(fb_lo))
            hi = min(float(hi), float(fb_hi))

        if lo >= hi:
            raise RuntimeError(f"Invalid position bounds for {name}: [{lo}, {hi}]")
        limits.append(JointLimit(lo, hi))

    return limits


def _enforce_state_bounds(state: RobotState, *, robot_model: Any, group: str) -> None:
    jmg = None
    try:
        jmg = robot_model.get_joint_model_group(str(group))
    except Exception:
        jmg = None

    for method_name in ("enforce_bounds", "enforceBounds"):
        fn = getattr(state, method_name, None)
        if fn is None:
            continue

        candidates = [
            ((), {}),
            ((str(group),), {}),
            ((), {"group_name": str(group)}),
            ((jmg,), {}) if jmg is not None else None,
            ((), {"joint_model_group": jmg}) if jmg is not None else None,
        ]
        for candidate in candidates:
            if candidate is None:
                continue
            args, kwargs = candidate
            try:
                out = fn(*args, **kwargs)
                if out is False:
                    continue
                return
            except TypeError:
                continue
            except Exception:
                continue


def load_robot_context(
    *,
    node_name: str = "task_generate_one_point",
    group: str,
    tip_link: str = "",
    expected_dof: int = 0,
    fallback_lower: Sequence[float] = (),
    fallback_upper: Sequence[float] = (),
) -> RobotContext:
    """Load robot metadata from MoveItPy.

    MoveItPy must receive robot_description, robot_description_semantic and
    robot_description_kinematics parameters from the provided launch files.
    """

    if not str(group).strip():
        raise RuntimeError("A non-empty MoveIt joint group name is required.")

    moveit_py = MoveItPy(node_name=str(node_name))
    robot_model = moveit_py.get_robot_model()

    if not robot_model.has_joint_model_group(str(group)):
        available = list(getattr(robot_model, "joint_model_group_names", []))
        raise RuntimeError(f"Group '{group}' not found. Available groups: {available}")

    jmg = robot_model.get_joint_model_group(str(group))
    joint_names = _extract_joint_names(jmg)
    if int(expected_dof) > 0 and len(joint_names) != int(expected_dof):
        raise RuntimeError(
            f"Expected group '{group}' to have {int(expected_dof)} active joints, got {len(joint_names)}."
        )

    if not str(tip_link).strip():
        tip_link = _infer_tip_link_from_jmg(jmg)

    return RobotContext(
        moveit_py=moveit_py,
        robot_model=robot_model,
        group=str(group),
        tip_link=str(tip_link),
        frame_id=_robot_model_frame(robot_model),
        joint_names=joint_names,
        joint_limits=_extract_joint_limits(
            jmg,
            joint_names,
            fallback_lower=fallback_lower,
            fallback_upper=fallback_upper,
        ),
    )


def make_robot_state_from_joints(ctx: RobotContext, joint_positions: Sequence[float]) -> RobotState:
    if len(joint_positions) != ctx.dof:
        raise ValueError(f"Expected {ctx.dof} joint values, got {len(joint_positions)}.")

    q = np.asarray([float(v) for v in joint_positions], dtype=float)
    for i, limit in enumerate(ctx.joint_limits):
        q[i] = limit.clamp(float(q[i]))

    state = RobotState(ctx.robot_model)
    state.set_to_default_values()
    state.set_joint_group_positions(ctx.group, q)
    state.update()
    _enforce_state_bounds(state, robot_model=ctx.robot_model, group=ctx.group)
    state.update()
    return state


def _normalize_collision_check_output(out: Any) -> Optional[bool]:
    if isinstance(out, bool):
        return bool(out)
    if isinstance(out, (int, np.integer)):
        return bool(int(out))
    if isinstance(out, tuple) and len(out) > 0:
        return _normalize_collision_check_output(out[0])

    for attr_name in ("collision", "is_collision", "colliding", "is_colliding"):
        try:
            if hasattr(out, attr_name):
                return _normalize_collision_check_output(getattr(out, attr_name))
        except Exception:
            continue
    return None


def _query_state_collision_on_target(target: Any, *, state: RobotState, group: str) -> Optional[bool]:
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
                flag = _normalize_collision_check_output(fn(*args, **kwargs))
            except TypeError:
                continue
            except Exception:
                continue
            if flag is not None:
                return bool(flag)
    return None


def build_state_collision_checker(
    ctx: RobotContext,
) -> Tuple[Optional[Callable[[RobotState], Optional[bool]]], str]:
    psm = None
    for attr_name in (
        "get_planning_scene_monitor",
        "getPlanningSceneMonitor",
        "planning_scene_monitor",
    ):
        try:
            attr = getattr(ctx.moveit_py, attr_name)
            psm = attr() if callable(attr) else attr
            if psm is not None:
                break
        except Exception:
            continue

    if psm is None:
        return None, "planning_scene_monitor is not available from MoveItPy"

    def _check(state: RobotState) -> Optional[bool]:
        state.update()

        flag = _query_state_collision_on_target(psm, state=state, group=ctx.group)
        if flag is not None:
            return bool(flag)

        for lock_name in (
            "read_only",
            "readOnly",
            "locked_planning_scene_ro",
            "lockedPlanningSceneRO",
        ):
            lock_fn = getattr(psm, lock_name, None)
            if lock_fn is None:
                continue
            try:
                lock = lock_fn()
            except Exception:
                continue
            try:
                with lock as scene:
                    flag2 = _query_state_collision_on_target(scene, state=state, group=ctx.group)
                    if flag2 is not None:
                        return bool(flag2)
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
            flag3 = _query_state_collision_on_target(scene, state=state, group=ctx.group)
            if flag3 is not None:
                return bool(flag3)

        return None

    return _check, ""


def compute_jacobian(state: RobotState, ctx: RobotContext) -> np.ndarray:
    reference = np.zeros(3, dtype=float)
    attempts = [
        ((ctx.group, ctx.tip_link, reference, False), {}),
        ((ctx.group, reference), {}),
    ]
    last_error: Optional[BaseException] = None
    for args, kwargs in attempts:
        try:
            jacobian = state.get_jacobian(*args, **kwargs)
            jacobian_array = np.asarray(jacobian, dtype=float)
            if jacobian_array.ndim != 2:
                raise RuntimeError(f"Jacobian has invalid shape {jacobian_array.shape}.")
            if jacobian_array.shape[1] != ctx.dof:
                raise RuntimeError(
                    f"Jacobian has {jacobian_array.shape[1]} columns, expected {ctx.dof}."
                )
            if jacobian_array.shape[0] < 6:
                raise RuntimeError(
                    f"Jacobian has {jacobian_array.shape[0]} rows, expected at least 6."
                )
            return jacobian_array[:6, :]
        except TypeError as exc:
            last_error = exc
            continue
        except Exception as exc:
            last_error = exc
            continue
    raise RuntimeError(f"Could not compute Jacobian for singularity check: {last_error}")


def singularity_metrics(
    state: RobotState,
    ctx: RobotContext,
    *,
    min_singular_value: float,
    max_condition_number: float,
) -> Dict[str, Any]:
    jacobian = compute_jacobian(state, ctx)
    singular_values = np.linalg.svd(jacobian, compute_uv=False)
    min_sigma = float(np.min(singular_values)) if singular_values.size else 0.0
    max_sigma = float(np.max(singular_values)) if singular_values.size else 0.0
    condition_number = math.inf if min_sigma <= 1e-12 else max_sigma / min_sigma
    rank = int(np.sum(singular_values > float(min_singular_value)))
    is_singular = (
        rank < 6
        or min_sigma < float(min_singular_value)
        or condition_number > float(max_condition_number)
    )

    return {
        "is_singular": bool(is_singular),
        "rank": int(rank),
        "min_singular_value": float(min_sigma),
        "max_singular_value": float(max_sigma),
        "condition_number": _finite_float_or_none(condition_number),
        "singular_values": [float(v) for v in singular_values.tolist()],
        "threshold_min_singular_value": float(min_singular_value),
        "threshold_max_condition_number": float(max_condition_number),
    }


def pose_payload_from_state(state: RobotState, ctx: RobotContext) -> Dict[str, Any]:
    pose = state.get_pose(ctx.tip_link)
    qx, qy, qz, qw = _normalize_quaternion_xyzw(
        (
            pose.orientation.x,
            pose.orientation.y,
            pose.orientation.z,
            pose.orientation.w,
        )
    )
    x = float(pose.position.x)
    y = float(pose.position.y)
    z = float(pose.position.z)
    return {
        "frame_id": str(ctx.frame_id),
        "tip_link": str(ctx.tip_link),
        "position": {"x": x, "y": y, "z": z},
        "orientation": {"x": qx, "y": qy, "z": qz, "w": qw},
        "pose_vector": [x, y, z, qx, qy, qz, qw],
    }


def generate_random_task_point(
    ctx: RobotContext,
    *,
    rng: np.random.Generator,
    name: str = "p01",
    max_attempts: int = 10000,
    min_singular_value: float = 1e-4,
    max_condition_number: float = 10000.0,
    require_collision_checker: bool = True,
) -> Dict[str, Any]:
    """Sample one collision-free, non-singular robot configuration."""

    collision_checker, collision_reason = build_state_collision_checker(ctx)
    if collision_checker is None and require_collision_checker:
        raise RuntimeError(
            "Self-collision checking is required but unavailable: " + str(collision_reason)
        )

    lower = ctx.lower_bounds
    upper = ctx.upper_bounds
    collision_rejections = 0
    singularity_rejections = 0

    for attempt in range(1, int(max_attempts) + 1):
        q = rng.uniform(lower, upper).astype(float)
        state = make_robot_state_from_joints(ctx, q)

        if collision_checker is not None:
            colliding = collision_checker(state)
            if colliding is None:
                if require_collision_checker:
                    raise RuntimeError("Self-collision checker became unavailable at runtime.")
            elif bool(colliding):
                collision_rejections += 1
                continue

        metrics = singularity_metrics(
            state,
            ctx,
            min_singular_value=float(min_singular_value),
            max_condition_number=float(max_condition_number),
        )
        if bool(metrics["is_singular"]):
            singularity_rejections += 1
            continue

        q_final = [float(v) for v in state.get_joint_group_positions(ctx.group)]
        return {
            "name": str(name),
            "group": str(ctx.group),
            "joint_names": [str(v) for v in ctx.joint_names],
            "joint_positions": q_final,
            "pose": pose_payload_from_state(state, ctx),
            "singularity": metrics,
            "checks": {
                "attempts": int(attempt),
                "self_collision_checked": bool(collision_checker is not None),
                "self_collision_rejections": int(collision_rejections),
                "singularity_rejections": int(singularity_rejections),
            },
        }

    raise RuntimeError(
        "Failed to sample a collision-free, non-singular robot configuration "
        f"after {int(max_attempts)} attempts. "
        f"collision_rejections={collision_rejections}, "
        f"singularity_rejections={singularity_rejections}"
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="p01", help="Point name to store in the output JSON.")
    parser.add_argument("--output", default="", help="Optional JSON output path.")
    parser.add_argument("--seed", type=int, default=7, help="Random seed.")
    parser.add_argument("--group", required=True, help="MoveIt joint group.")
    parser.add_argument("--tip-link", default="", help="End-effector link; empty means infer from group.")
    parser.add_argument("--expected-dof", type=int, default=0, help="Expected active joint count; 0 disables the check.")
    parser.add_argument("--joint-lower", default="", help="Optional fallback lower bounds, comma/space separated.")
    parser.add_argument("--joint-upper", default="", help="Optional fallback upper bounds, comma/space separated.")
    parser.add_argument("--max-attempts", type=int, default=10000)
    parser.add_argument("--min-singular-value", type=float, default=1e-4)
    parser.add_argument("--max-condition-number", type=float, default=10000.0)
    parser.add_argument(
        "--allow-missing-collision-check",
        action="store_true",
        help="Allow sampling to continue if MoveItPy cannot expose a collision checker.",
    )
    args, _unknown = parser.parse_known_args()
    return args


def main() -> None:
    args = _parse_args()
    ctx: Optional[RobotContext] = None
    try:
        ctx = load_robot_context(
            node_name="task_generate_one_point",
            group=str(args.group),
            tip_link=str(args.tip_link),
            expected_dof=int(args.expected_dof),
            fallback_lower=parse_float_list(str(args.joint_lower)),
            fallback_upper=parse_float_list(str(args.joint_upper)),
        )
        sample = generate_random_task_point(
            ctx,
            rng=np.random.default_rng(int(args.seed)),
            name=str(args.name),
            max_attempts=int(args.max_attempts),
            min_singular_value=float(args.min_singular_value),
            max_condition_number=float(args.max_condition_number),
            require_collision_checker=not bool(args.allow_missing_collision_check),
        )

        output = str(args.output).strip()
        if output:
            path = Path(output).expanduser()
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(sample, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            print(f"[generate_one_point] wrote {path}")

        print(json.dumps(sample, indent=2, sort_keys=True))
    finally:
        if ctx is not None:
            try:
                ctx.moveit_py.shutdown()
            except Exception:
                pass


if __name__ == "__main__":
    main()
