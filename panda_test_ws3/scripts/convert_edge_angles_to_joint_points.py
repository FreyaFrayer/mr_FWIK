#!/usr/bin/env python3
"""Convert IK edge joint-angle NumPy data to Panda joint coordinates.

Input:
  - x.npy: shape (N, 2, 7), float-like

Output:
  - <prefix>_x.npy: shape (N, 2, 7, 3), float32
  - <prefix>_y.npy: copied/subset labels when a matching y.npy is available
  - <prefix>_numpy_meta.json

The default FK backend parses the Panda arm URDF from the MoveIt resources
package. The optional MoveIt backend uses MoveItPy RobotState FK and is intended
for small validation runs because it is much slower for million-row datasets.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
from numpy.lib.format import open_memmap


SCRIPT_DIR = Path(__file__).resolve().parent
WORKSPACE_ROOT = SCRIPT_DIR.parent
DATA_ROOT = WORKSPACE_ROOT.parent
DEFAULT_X = DATA_ROOT / "edge_collision_ai" / "ai_dataset2" / "self_collision_ws3_small_x.npy"
DEFAULT_OUTPUT_LINKS = tuple(f"panda_link{i}" for i in range(1, 8))
DEFAULT_PANDA_JOINTS = tuple(f"panda_joint{i}" for i in range(1, 8))


@dataclass(frozen=True)
class JointSpec:
    name: str
    parent: str
    child: str
    xyz: np.ndarray
    rpy: np.ndarray
    axis: np.ndarray
    lower: float | None = None
    upper: float | None = None


def _ensure_local_imports() -> None:
    package_src = WORKSPACE_ROOT / "src" / "future_window_ik"
    if package_src.exists():
        sys.path.insert(0, str(package_src))


def _split_csv(text: str | Sequence[str] | None) -> list[str]:
    if text is None:
        return []
    if isinstance(text, str):
        raw = text.replace(";", ",").split(",")
    else:
        raw = list(text)
    return [str(part).strip() for part in raw if str(part).strip()]


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def _workspace_parent() -> Path:
    return WORKSPACE_ROOT.parent


def _resolve_urdf_path(raw: str) -> Path:
    text = str(raw or "").strip()
    if text and text.lower() != "auto":
        path = Path(text).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(path)
        return path

    candidates: list[Path] = []
    try:
        from ament_index_python.packages import get_package_share_directory

        candidates.append(
            Path(get_package_share_directory("moveit_resources_panda_description"))
            / "urdf"
            / "panda.urdf"
        )
    except Exception:
        pass

    candidates.extend(
        [
            WORKSPACE_ROOT
            / "src"
            / "moveit_resources"
            / "panda_description"
            / "urdf"
            / "panda.urdf",
            _workspace_parent()
            / "panda_test"
            / "src"
            / "moveit_resources"
            / "panda_description"
            / "urdf"
            / "panda.urdf",
        ]
    )
    for path in candidates:
        if path.exists():
            return path.resolve()
    searched = ", ".join(str(path) for path in candidates)
    raise FileNotFoundError("Could not find Panda URDF. Searched: " + searched)


def _parse_float_vector(text: str | None, *, size: int, default: Iterable[float]) -> np.ndarray:
    if text is None:
        values = list(default)
    else:
        stripped = str(text).strip()
        values = list(default) if not stripped else [float(part) for part in stripped.split()]
    arr = np.asarray(values, dtype=float)
    if arr.shape != (size,):
        raise ValueError(f"expected {size} values, got {arr.shape}: {text!r}")
    return arr


def _parse_panda_urdf(urdf_path: Path) -> dict[str, JointSpec]:
    try:
        root = ET.parse(str(urdf_path)).getroot()
    except ET.ParseError as exc:
        raise RuntimeError(f"Failed to parse Panda URDF: {urdf_path}") from exc

    specs: dict[str, JointSpec] = {}
    for joint in root.findall("joint"):
        name = str(joint.attrib.get("name", "")).strip()
        if not name:
            continue
        parent = joint.find("parent")
        child = joint.find("child")
        if parent is None or child is None:
            continue
        origin = joint.find("origin")
        axis = joint.find("axis")
        limit = joint.find("limit")
        safety = joint.find("safety_controller")
        lower: float | None = None
        upper: float | None = None
        if limit is not None:
            try:
                lower = float(limit.attrib["lower"])
                upper = float(limit.attrib["upper"])
                if safety is not None:
                    lower = float(safety.attrib.get("soft_lower_limit", lower))
                    upper = float(safety.attrib.get("soft_upper_limit", upper))
            except (KeyError, ValueError):
                lower = None
                upper = None
        specs[name] = JointSpec(
            name=name,
            parent=str(parent.attrib.get("link", "")).strip(),
            child=str(child.attrib.get("link", "")).strip(),
            xyz=_parse_float_vector(
                None if origin is None else origin.attrib.get("xyz"),
                size=3,
                default=(0.0, 0.0, 0.0),
            ),
            rpy=_parse_float_vector(
                None if origin is None else origin.attrib.get("rpy"),
                size=3,
                default=(0.0, 0.0, 0.0),
            ),
            axis=_parse_float_vector(
                None if axis is None else axis.attrib.get("xyz"),
                size=3,
                default=(0.0, 0.0, 1.0),
            ),
            lower=lower,
            upper=upper,
        )
    return specs


def _rot_x(angle: float) -> np.ndarray:
    c = math.cos(angle)
    s = math.sin(angle)
    return np.asarray(
        [[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]],
        dtype=np.float64,
    )


def _rot_y(angle: float) -> np.ndarray:
    c = math.cos(angle)
    s = math.sin(angle)
    return np.asarray(
        [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]],
        dtype=np.float64,
    )


def _rot_z(angle: float) -> np.ndarray:
    c = math.cos(angle)
    s = math.sin(angle)
    return np.asarray(
        [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def _rpy_matrix(rpy: np.ndarray) -> np.ndarray:
    roll, pitch, yaw = [float(v) for v in rpy]
    return _rot_z(yaw) @ _rot_y(pitch) @ _rot_x(roll)


def _axis_rotation_batch(axis: np.ndarray, theta: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(axis))
    if norm <= 1e-12:
        raise ValueError(f"invalid joint axis {axis.tolist()}")
    x, y, z = [float(v) for v in (axis / norm)]
    theta = np.asarray(theta, dtype=np.float64)
    c = np.cos(theta)
    s = np.sin(theta)
    one_c = 1.0 - c
    out = np.empty((theta.shape[0], 3, 3), dtype=np.float64)
    out[:, 0, 0] = c + x * x * one_c
    out[:, 0, 1] = x * y * one_c - z * s
    out[:, 0, 2] = x * z * one_c + y * s
    out[:, 1, 0] = y * x * one_c + z * s
    out[:, 1, 1] = c + y * y * one_c
    out[:, 1, 2] = y * z * one_c - x * s
    out[:, 2, 0] = z * x * one_c - y * s
    out[:, 2, 1] = z * y * one_c + x * s
    out[:, 2, 2] = c + z * z * one_c
    return out


def _normalise_input_joint_names(raw: str) -> list[str]:
    names = _split_csv(raw)
    if not names:
        return list(DEFAULT_PANDA_JOINTS)
    if len(names) != 7:
        raise ValueError(f"--joint-names must contain 7 names, got {len(names)}")
    if len(set(names)) != len(names):
        raise ValueError("--joint-names contains duplicates")
    return names


def _reorder_columns(
    q: np.ndarray,
    *,
    input_joint_names: Sequence[str],
    model_joint_names: Sequence[str],
) -> np.ndarray:
    if list(input_joint_names) == list(model_joint_names):
        return np.asarray(q, dtype=np.float64)
    index = {name: i for i, name in enumerate(input_joint_names)}
    try:
        order = [index[name] for name in model_joint_names]
    except KeyError as exc:
        raise ValueError(
            f"input joint names {list(input_joint_names)} do not cover model joint {exc.args[0]!r}"
        ) from exc
    return np.asarray(q[:, order], dtype=np.float64)


class UrdfFKBackend:
    name = "urdf"

    def __init__(
        self,
        *,
        urdf_path: Path,
        output_links: Sequence[str],
        input_joint_names: Sequence[str],
        clip_to_limits: bool,
    ) -> None:
        specs = _parse_panda_urdf(urdf_path)
        missing = [name for name in DEFAULT_PANDA_JOINTS if name not in specs]
        if missing:
            raise RuntimeError(f"Panda URDF is missing joints: {', '.join(missing)}")
        self.urdf_path = urdf_path
        self.joints = [specs[name] for name in DEFAULT_PANDA_JOINTS]
        self.model_joint_names = [joint.name for joint in self.joints]
        self.output_links = [str(link) for link in output_links]
        self.input_joint_names = list(input_joint_names)
        self.clip_to_limits = bool(clip_to_limits)
        self._origin_rotations = [_rpy_matrix(joint.rpy) for joint in self.joints]
        self._child_to_index = {joint.child: i for i, joint in enumerate(self.joints)}
        unknown_links = [link for link in self.output_links if link not in self._child_to_index]
        if unknown_links:
            raise ValueError(
                "URDF backend currently supports Panda arm child links only; unknown: "
                + ", ".join(unknown_links)
            )

    def _clip(self, q: np.ndarray) -> np.ndarray:
        if not self.clip_to_limits:
            return q
        out = np.array(q, dtype=np.float64, copy=True)
        for idx, joint in enumerate(self.joints):
            if joint.lower is not None and joint.upper is not None:
                out[:, idx] = np.clip(out[:, idx], float(joint.lower), float(joint.upper))
        return out

    def forward(self, q: np.ndarray) -> np.ndarray:
        q_model = _reorder_columns(
            np.asarray(q, dtype=np.float64),
            input_joint_names=self.input_joint_names,
            model_joint_names=self.model_joint_names,
        )
        q_model = self._clip(q_model)
        count = int(q_model.shape[0])
        rotations = np.broadcast_to(np.eye(3, dtype=np.float64), (count, 3, 3)).copy()
        positions = np.zeros((count, 3), dtype=np.float64)
        child_positions: dict[str, np.ndarray] = {}

        for joint_index, joint in enumerate(self.joints):
            positions = positions + np.einsum("nij,j->ni", rotations, joint.xyz)
            after_origin_rotation = rotations @ self._origin_rotations[joint_index]
            child_positions[joint.child] = positions.copy()
            joint_rotation = _axis_rotation_batch(joint.axis, q_model[:, joint_index])
            rotations = after_origin_rotation @ joint_rotation

        out = np.empty((count, len(self.output_links), 3), dtype=np.float32)
        for out_index, link_name in enumerate(self.output_links):
            out[:, out_index, :] = child_positions[link_name].astype(np.float32, copy=False)
        return out


def _transform_to_xyz(transform: Any, *, link_name: str) -> np.ndarray:
    try:
        arr = np.asarray(transform, dtype=np.float64)
        if arr.shape == (4, 4):
            return arr[:3, 3]
        if arr.shape == (3,):
            return arr
        if arr.shape == (7,):
            return arr[:3]
    except Exception:
        pass

    for attr_name in ("translation", "trans"):
        if not hasattr(transform, attr_name):
            continue
        value = getattr(transform, attr_name)
        value = value() if callable(value) else value
        try:
            arr = np.asarray(value, dtype=np.float64)
            if arr.shape == (3,):
                return arr
        except Exception:
            pass
        if all(hasattr(value, axis) for axis in ("x", "y", "z")):
            return np.asarray([value.x, value.y, value.z], dtype=np.float64)

    position = getattr(transform, "position", None)
    if position is not None and all(hasattr(position, axis) for axis in ("x", "y", "z")):
        return np.asarray([position.x, position.y, position.z], dtype=np.float64)

    pose = getattr(transform, "pose", None)
    if pose is not None:
        return _transform_to_xyz(pose, link_name=link_name)

    raise RuntimeError(
        f"Could not extract xyz from MoveIt transform for {link_name!r}: "
        f"{type(transform).__name__}"
    )


class MoveItFKBackend:
    name = "moveit"

    def __init__(
        self,
        *,
        group: str,
        tip_link: str,
        output_links: Sequence[str],
        input_joint_names: Sequence[str],
        clip_to_limits: bool,
    ) -> None:
        _ensure_local_imports()
        from future_window_ik.robot_context import load_robot_context
        from moveit.core.robot_state import RobotState

        self.ctx = load_robot_context(
            node_name="future_window_ik_angle_to_points_moveit",
            group=str(group),
            tip_link=str(tip_link),
            require_collision_checker=False,
            enable_collision_checker=False,
        )
        self.robot_state_cls = RobotState
        self.output_links = [str(link) for link in output_links]
        self.input_joint_names = list(input_joint_names)
        self.model_joint_names = list(self.ctx.joint_names)
        self.clip_to_limits = bool(clip_to_limits)
        missing = [link for link in self.output_links if not str(link).strip()]
        if missing:
            raise ValueError(f"invalid output link names: {missing}")

    def shutdown(self) -> None:
        if getattr(self.ctx, "moveit_py", None) is not None:
            try:
                self.ctx.moveit_py.shutdown()
            except Exception:
                pass

    def _clip(self, q: np.ndarray) -> np.ndarray:
        if not self.clip_to_limits:
            return q
        lo = np.asarray([limit.min_position for limit in self.ctx.joint_limits], dtype=np.float64)
        hi = np.asarray([limit.max_position for limit in self.ctx.joint_limits], dtype=np.float64)
        return np.minimum(np.maximum(q, lo), hi)

    def _link_xyz(self, state: Any, link_name: str) -> np.ndarray:
        errors: list[str] = []
        for method_name in (
            "get_global_link_transform",
            "getGlobalLinkTransform",
            "get_frame_transform",
            "getFrameTransform",
            "get_pose",
            "getPose",
        ):
            method = getattr(state, method_name, None)
            if method is None:
                continue
            try:
                return _transform_to_xyz(method(link_name), link_name=link_name)
            except TypeError as exc:
                errors.append(f"{method_name}: {exc}")
            except Exception as exc:
                errors.append(f"{method_name}: {type(exc).__name__}: {exc}")
        raise RuntimeError(
            f"Could not read FK transform for {link_name!r}. Tried MoveIt RobotState methods: "
            + "; ".join(errors)
        )

    def forward(self, q: np.ndarray) -> np.ndarray:
        q_model = _reorder_columns(
            np.asarray(q, dtype=np.float64),
            input_joint_names=self.input_joint_names,
            model_joint_names=self.model_joint_names,
        )
        q_model = self._clip(q_model)
        state = self.robot_state_cls(self.ctx.robot_model)
        state.set_to_default_values()
        out = np.empty((q_model.shape[0], len(self.output_links), 3), dtype=np.float32)
        for row_index, q_row in enumerate(q_model):
            state.set_joint_group_positions(self.ctx.group, q_row.tolist())
            state.update()
            for link_index, link_name in enumerate(self.output_links):
                out[row_index, link_index, :] = self._link_xyz(state, link_name).astype(np.float32)
        return out


def _infer_y_path(x_path: Path) -> Path | None:
    name = x_path.name
    if name.endswith("_x.npy"):
        candidate = x_path.with_name(name[: -len("_x.npy")] + "_y.npy")
        if candidate.exists():
            return candidate
    return None


def _infer_prefix(x_path: Path, raw_prefix: str) -> str:
    text = str(raw_prefix or "").strip()
    if text:
        return text
    stem = x_path.stem
    if stem.endswith("_x"):
        stem = stem[:-2]
    return stem + "_joint_points"


def _copy_or_subset_y(
    *,
    source_y: Path,
    output_y: Path,
    row_count: int,
    overwrite: bool,
) -> np.dtype:
    labels = np.load(source_y, mmap_mode="r")
    if labels.ndim != 1:
        raise ValueError(f"{source_y} must have shape (N,), got {labels.shape}")
    if labels.shape[0] < row_count:
        raise ValueError(f"{source_y} has {labels.shape[0]} rows, need {row_count}")
    if labels.shape[0] == row_count:
        if source_y.resolve() == output_y.resolve():
            return labels.dtype
        if output_y.exists() and not overwrite:
            raise FileExistsError(output_y)
        shutil.copy2(source_y, output_y)
        return labels.dtype
    y_mm = open_memmap(output_y, mode="w+", dtype=labels.dtype, shape=(row_count,))
    y_mm[:] = labels[:row_count]
    y_mm.flush()
    return labels.dtype


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert (N,2,7) Panda IK edge angles to (N,2,7,3) joint coordinates."
    )
    parser.add_argument("--x", "--input-x", dest="input_x", default=str(DEFAULT_X))
    parser.add_argument(
        "--y",
        "--input-y",
        dest="input_y",
        default="auto",
        help="Label .npy to copy. Use 'auto' for sibling *_y.npy, or empty to skip.",
    )
    parser.add_argument(
        "--output-dir",
        default="",
        help="Output directory. Empty means the input x.npy directory.",
    )
    parser.add_argument("--prefix", default="", help="Output prefix. Empty infers from x.npy.")
    parser.add_argument(
        "--backend",
        choices=("urdf", "moveit"),
        default="urdf",
        help="FK backend. 'urdf' is vectorized; 'moveit' uses MoveItPy RobotState FK.",
    )
    parser.add_argument(
        "--urdf",
        default="auto",
        help="Panda URDF path. 'auto' uses moveit_resources_panda_description when available.",
    )
    parser.add_argument("--group", default="panda_arm", help="MoveIt group for --backend moveit.")
    parser.add_argument("--tip-link", default="panda_link8", help="MoveIt tip link.")
    parser.add_argument(
        "--joint-names",
        default=",".join(DEFAULT_PANDA_JOINTS),
        help="Input x.npy joint column order.",
    )
    parser.add_argument(
        "--joint-links",
        default=",".join(DEFAULT_OUTPUT_LINKS),
        help="Output link frame origins to store as joint points.",
    )
    parser.add_argument("--chunk-size", type=int, default=100_000)
    parser.add_argument(
        "--limit-rows",
        type=int,
        default=0,
        help="Convert only the first N rows. 0 means all rows.",
    )
    parser.add_argument(
        "--clip-to-urdf-limits",
        action="store_true",
        help="Clip joint values to Panda URDF soft limits before FK.",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args, unknown = _build_arg_parser().parse_known_args(argv)
    if unknown and "--ros-args" not in unknown:
        raise SystemExit("unrecognized arguments: " + " ".join(str(item) for item in unknown))
    if int(args.chunk_size) <= 0:
        raise ValueError("--chunk-size must be positive")
    if int(args.limit_rows) < 0:
        raise ValueError("--limit-rows must be non-negative")

    input_x = Path(args.input_x).expanduser().resolve()
    if not input_x.exists():
        raise FileNotFoundError(input_x)
    output_dir = Path(args.output_dir).expanduser().resolve() if str(args.output_dir).strip() else input_x.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    prefix = _infer_prefix(input_x, args.prefix)
    output_x = output_dir / f"{prefix}_x.npy"
    output_y = output_dir / f"{prefix}_y.npy"
    output_meta = output_dir / f"{prefix}_numpy_meta.json"

    requested_y = str(args.input_y or "").strip()
    input_y: Path | None
    if not requested_y:
        input_y = None
    elif requested_y.lower() == "auto":
        input_y = _infer_y_path(input_x)
    else:
        input_y = Path(requested_y).expanduser().resolve()
        if not input_y.exists():
            raise FileNotFoundError(input_y)

    if not bool(args.overwrite):
        outputs_to_write = [output_x, output_meta]
        if input_y is not None:
            outputs_to_write.append(output_y)
        existing = [path for path in outputs_to_write if path.exists()]
        if existing:
            raise FileExistsError(
                "Output already exists. Use --overwrite to replace: "
                + ", ".join(str(path) for path in existing)
            )

    input_joint_names = _normalise_input_joint_names(args.joint_names)
    output_links = _split_csv(args.joint_links)
    if len(output_links) != 7:
        raise ValueError(f"--joint-links must contain 7 links, got {len(output_links)}")

    urdf_path = _resolve_urdf_path(args.urdf)
    backend: UrdfFKBackend | MoveItFKBackend
    rclpy = None
    start_time = time.time()

    try:
        if str(args.backend) == "moveit":
            import rclpy as _rclpy  # type: ignore[import-not-found]

            rclpy = _rclpy
            rclpy.init()
            backend = MoveItFKBackend(
                group=str(args.group),
                tip_link=str(args.tip_link),
                output_links=output_links,
                input_joint_names=input_joint_names,
                clip_to_limits=bool(args.clip_to_urdf_limits),
            )
        else:
            backend = UrdfFKBackend(
                urdf_path=urdf_path,
                output_links=output_links,
                input_joint_names=input_joint_names,
                clip_to_limits=bool(args.clip_to_urdf_limits),
            )

        x = np.load(input_x, mmap_mode="r")
        if x.ndim != 3 or x.shape[1:] != (2, 7):
            raise ValueError(f"{input_x} must have shape (N, 2, 7), got {x.shape}")
        row_count = int(x.shape[0])
        if int(args.limit_rows) > 0:
            row_count = min(row_count, int(args.limit_rows))
        out_shape = (row_count, 2, len(output_links), 3)
        out = open_memmap(output_x, mode="w+", dtype=np.float32, shape=out_shape)

        print(
            "[angle_to_points] "
            f"source={input_x} output={output_x} rows={row_count} "
            f"backend={backend.name} urdf={urdf_path}",
            flush=True,
        )
        for start in range(0, row_count, int(args.chunk_size)):
            end = min(start + int(args.chunk_size), row_count)
            q = np.asarray(x[start:end], dtype=np.float64).reshape(-1, 7)
            points = backend.forward(q).reshape(end - start, 2, len(output_links), 3)
            out[start:end, :, :, :] = points
            print(f"[angle_to_points] converted {end}/{row_count} rows", flush=True)
        out.flush()

        copied_y = False
        y_dtype: np.dtype | None = None
        if input_y is not None:
            y_dtype = _copy_or_subset_y(
                source_y=input_y,
                output_y=output_y,
                row_count=row_count,
                overwrite=bool(args.overwrite),
            )
            copied_y = True
            print(f"[angle_to_points] copied labels: {output_y}", flush=True)

        meta = {
            "source_x": str(input_x),
            "source_y": str(input_y) if input_y is not None else None,
            "x_path": str(output_x),
            "y_path": str(output_y) if copied_y else None,
            "source_x_shape": list(x.shape),
            "x_shape": list(out_shape),
            "y_shape": [row_count] if copied_y else None,
            "x_dtype": "float32",
            "y_dtype": str(y_dtype) if y_dtype is not None else None,
            "coordinate_frame": "Panda model frame; panda_link0 is at the origin in the bundled MoveIt launch files",
            "layout": "[edge_row, endpoint(from=0/to=1), joint_link, xyz]",
            "backend": backend.name,
            "urdf_path": str(urdf_path),
            "group": str(args.group),
            "tip_link": str(args.tip_link),
            "input_joint_names": input_joint_names,
            "model_joint_names": list(getattr(backend, "model_joint_names", DEFAULT_PANDA_JOINTS)),
            "output_links": output_links,
            "clip_to_urdf_limits": bool(args.clip_to_urdf_limits),
            "chunk_size": int(args.chunk_size),
            "limit_rows": int(args.limit_rows),
            "elapsed_seconds": round(time.time() - start_time, 3),
        }
        output_meta.write_text(
            json.dumps(meta, indent=2, sort_keys=True, default=_json_default),
            encoding="utf-8",
        )
        print(f"[angle_to_points] metadata: {output_meta}", flush=True)
        print(f"[angle_to_points] done in {meta['elapsed_seconds']} seconds", flush=True)
        return 0
    finally:
        if "backend" in locals() and hasattr(backend, "shutdown"):
            backend.shutdown()
        if rclpy is not None:
            try:
                rclpy.shutdown()
            except Exception:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
