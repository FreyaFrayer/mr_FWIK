from __future__ import annotations

import importlib.util
import math
import os
import re
import tempfile
from pathlib import Path
from time import perf_counter
from typing import Any, Sequence

import numpy as np

from future_window_ik.types import TaskPoint

from .streams import DecisionResult


_URDF_SETTING_RE = re.compile(r"^(\s*)urdf\s*:\s*(.*?)(\s+#.*)?$")


class RelaxedIKDecisionStream:
    """Resident RelaxedIK adapter for the shared three-stream pipeline.

    This class deliberately does not implement a future window, a DP graph, or
    candidate retry.  It keeps one RelaxedIK solver object alive, resets the
    solver state to the pipeline's current_q for each step, and calls the
    upstream RelaxedIK Python wrapper exactly once for the current task point.
    """

    def __init__(
        self,
        config: Any,
        relaxedik_solver_or_node: Any | None = None,
        robot_model: Any | None = None,
        planning_scene: Any | None = None,
        *,
        core_path: str | os.PathLike[str] | None = None,
        setting_file_path: str | os.PathLike[str] | None = None,
        logger: Any | None = None,
    ) -> None:
        self.config = config
        self.robot_model = robot_model
        self.planning_scene = planning_scene
        self.logger = logger

        self.robot_context = robot_model if hasattr(robot_model, "dof") else None
        self.dof = self._required_dof()
        self.lower_bounds = self._required_bounds("lower_bounds")
        self.upper_bounds = self._required_bounds("upper_bounds")
        self._validate_bound_pair()

        solver = relaxedik_solver_or_node
        if solver is None:
            resolved_core_path = self._resolve_core_path(core_path)
            resolved_setting_file = self._resolve_setting_file(
                resolved_core_path,
                setting_file_path,
            )
            effective_setting_file, effective_urdf_path = self._prepare_effective_setting_file(
                resolved_setting_file
            )
            solver = self._make_direct_solver(resolved_core_path, effective_setting_file)
            urdf_note = (
                f" effective_urdf={effective_urdf_path}"
                if effective_urdf_path is not None
                else ""
            )
            self._info(
                "RelaxedIK direct solver initialized: "
                f"core_path={resolved_core_path} "
                f"original_setting_file={resolved_setting_file} "
                f"setting_file={effective_setting_file}"
                f"{urdf_note}"
            )

        if not callable(getattr(solver, "solve_position", None)) and hasattr(solver, "relaxed_ik"):
            solver = getattr(solver, "relaxed_ik")

        if not callable(getattr(solver, "solve_position", None)):
            raise TypeError(
                "RelaxedIKDecisionStream requires a solver with solve_position(), "
                "or a node-like object exposing .relaxed_ik.solve_position()."
            )

        self.solver = solver

    def decide(
        self,
        current_q: Sequence[float],
        task_point: TaskPoint,
        sample_id: int,
        task_point_id: int,
    ) -> DecisionResult:
        del sample_id, task_point_id
        start_time = perf_counter()
        try:
            current = self._validate_current_q(current_q)
            self._reset_solver(current)
            positions, orientations, tolerances = self._task_point_to_relaxedik_arrays(task_point)

            raw_solution = self.solver.solve_position(positions, orientations, tolerances)
            chosen_q = self._validate_solution(raw_solution)

            return DecisionResult(
                chosen_q=chosen_q,
                chosen_path_rank=0,
                decision_time_sec=float(perf_counter() - start_time),
                edge_collision_status=0,
                num_collision_rejected=0,
                step_status="success",
                planning_result=None,
                trajectory_duration_sec=-1.0,
            )
        except Exception as exc:
            return DecisionResult(
                chosen_q=None,
                chosen_path_rank=-1,
                decision_time_sec=float(perf_counter() - start_time),
                edge_collision_status=-1,
                num_collision_rejected=0,
                step_status="failed_relaxedik_solve",
                planning_result=None,
                trajectory_duration_sec=-1.0,
                failure_reason=str(exc),
            )

    def _required_dof(self) -> int:
        if self.robot_context is None:
            raise ValueError(
                "RelaxedIKDecisionStream requires a robot context exposing dof "
                "and configured joint limits"
            )
        try:
            dof = int(getattr(self.robot_context, "dof"))
        except Exception as exc:
            raise ValueError("RelaxedIKDecisionStream robot context has no valid dof") from exc
        if dof <= 0:
            raise ValueError(f"RelaxedIKDecisionStream robot context has invalid dof={dof}")
        return dof

    def _required_bounds(self, attr_name: str) -> np.ndarray:
        try:
            values = np.asarray(getattr(self.robot_context, attr_name), dtype=float).reshape(-1)
        except Exception as exc:
            raise ValueError(
                f"RelaxedIKDecisionStream requires robot context {attr_name} "
                "configured joint limits"
            ) from exc
        if values.shape != (self.dof,):
            raise ValueError(
                f"RelaxedIKDecisionStream robot context {attr_name} shape "
                f"{values.shape} does not match robot dof {self.dof}"
            )
        if not np.all(np.isfinite(values)):
            raise ValueError(
                f"RelaxedIKDecisionStream robot context {attr_name} contains non-finite values"
            )
        return values

    def _validate_bound_pair(self) -> None:
        if not bool(np.all(self.lower_bounds < self.upper_bounds)):
            limit_mode = str(getattr(self.robot_context, "limit_mode", "configured"))
            raise ValueError(f"RelaxedIKDecisionStream robot {limit_mode} joint limits are invalid")

    def _validate_current_q(self, current_q: Sequence[float]) -> np.ndarray:
        q = np.asarray(current_q, dtype=float).reshape(-1)
        if q.ndim != 1:
            raise ValueError(f"current_q must be a 1D joint vector, got shape={q.shape}")
        if self.dof > 0 and q.shape != (self.dof,):
            raise ValueError(f"current_q shape {q.shape} does not match robot dof {self.dof}")
        if not np.all(np.isfinite(q)):
            raise ValueError("current_q contains non-finite values")
        self._check_bounds(q, "current_q")
        return q

    def _validate_solution(self, raw_solution: Any) -> np.ndarray:
        q = np.asarray(raw_solution, dtype=float).reshape(-1)
        if self.dof > 0 and q.shape != (self.dof,):
            raise ValueError(f"RelaxedIK solution shape {q.shape} does not match robot dof {self.dof}")
        if not np.all(np.isfinite(q)):
            raise ValueError("RelaxedIK solution contains non-finite values")
        self._check_bounds(q, "RelaxedIK solution")
        return q

    def _check_bounds(self, q: np.ndarray, label: str) -> None:
        eps = 1e-9
        if not bool(np.all(q >= self.lower_bounds - eps) and np.all(q <= self.upper_bounds + eps)):
            limit_mode = str(getattr(self.robot_context, "limit_mode", "soft"))
            raise ValueError(f"{label} is outside robot {limit_mode} joint limits")

    def _reset_solver(self, current_q: np.ndarray) -> None:
        reset_fn = getattr(self.solver, "reset", None)
        if not callable(reset_fn):
            return
        values = [float(v) for v in current_q.tolist()]
        try:
            reset_fn(values)
        except TypeError:
            # ROS Jazzy compatibility change: older RelaxedIK wrappers exposed
            # a low-level reset(array, length) signature.  Keep that wrapper
            # path usable without changing RelaxedIK's solver implementation.
            import ctypes

            arr = (ctypes.c_double * len(values))()
            for index, value in enumerate(values):
                arr[index] = value
            reset_fn(arr, len(values))

    def _task_point_to_relaxedik_arrays(
        self,
        task_point: TaskPoint,
    ) -> tuple[list[float], list[float], list[float]]:
        pose = np.asarray(task_point.pose_xyzw, dtype=float).reshape(-1)
        if pose.shape != (7,):
            raise ValueError(f"task pose shape {pose.shape} does not match [x,y,z,qx,qy,qz,qw]")
        if not np.all(np.isfinite(pose)):
            raise ValueError("task pose contains non-finite values")
        quat_norm = float(np.linalg.norm(pose[3:7]))
        if not math.isfinite(quat_norm) or quat_norm <= 1e-12:
            raise ValueError("task pose quaternion has zero or non-finite norm")
        positions = [float(pose[0]), float(pose[1]), float(pose[2])]
        orientations = [float(pose[3]), float(pose[4]), float(pose[5]), float(pose[6])]
        tolerances = [0.0] * 6
        return positions, orientations, tolerances

    def _make_direct_solver(self, core_path: Path, setting_file_path: Path) -> Any:
        wrapper_path = core_path / "wrappers" / "python_wrapper.py"
        spec = importlib.util.spec_from_file_location(
            "_future_window_pipeline_relaxedik_python_wrapper",
            str(wrapper_path),
        )
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot import RelaxedIK python wrapper from {wrapper_path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        solver_cls = getattr(module, "RelaxedIKRust")
        # RelaxedIK core keeps resolving relative URDF names from process cwd.
        # Enter the core directory during construction so existing examples
        # still work; Panda pipeline settings use an absolute URDF path.
        previous_cwd = Path.cwd()
        try:
            os.chdir(core_path)
            return solver_cls(str(setting_file_path))
        finally:
            os.chdir(previous_cwd)

    def _prepare_effective_setting_file(self, setting_file_path: Path) -> tuple[Path, Path | None]:
        setting_text = setting_file_path.read_text(encoding="utf-8")
        urdf_value = self._read_setting_urdf_value(setting_text, setting_file_path)
        if urdf_value != "panda.urdf":
            return setting_file_path, None

        from future_window_ik import robot_context

        panda_urdf_path = robot_context.resolve_panda_urdf_path().resolve()
        effective_setting = self._rewrite_setting_urdf(
            setting_text,
            str(panda_urdf_path),
            setting_file_path,
        )

        temp_dir = tempfile.TemporaryDirectory(prefix="future_window_relaxedik_")
        self._relaxedik_effective_setting_dir = temp_dir
        effective_path = Path(temp_dir.name) / f"{setting_file_path.stem}_effective.yaml"

        effective_path.write_text(
            effective_setting,
            encoding="utf-8",
        )
        return effective_path, panda_urdf_path

    @staticmethod
    def _read_setting_urdf_value(setting_text: str, setting_file_path: Path) -> str:
        for line in setting_text.splitlines():
            stripped = line.lstrip()
            if not stripped or stripped.startswith("#"):
                continue
            match = _URDF_SETTING_RE.match(line)
            if match is None:
                continue
            value = match.group(2).strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
                value = value[1:-1]
            return value
        raise RuntimeError(f"RelaxedIK setting file is missing top-level urdf: {setting_file_path}")

    @staticmethod
    def _rewrite_setting_urdf(
        setting_text: str,
        urdf_path: str,
        setting_file_path: Path,
    ) -> str:
        lines = setting_text.splitlines(keepends=True)
        for index, line in enumerate(lines):
            body = line.rstrip("\r\n")
            newline = line[len(body):]
            stripped = body.lstrip()
            if not stripped or stripped.startswith("#"):
                continue
            match = _URDF_SETTING_RE.match(body)
            if match is None:
                continue
            lines[index] = f"{match.group(1)}urdf: {urdf_path}{newline}"
            return "".join(lines)
        raise RuntimeError(f"RelaxedIK setting file is missing top-level urdf: {setting_file_path}")

    def _resolve_core_path(self, core_path: str | os.PathLike[str] | None) -> Path:
        requested = str(core_path or os.environ.get("RELAXED_IK_CORE_PATH", "")).strip()
        if requested:
            path = Path(requested).expanduser()
            if not path.is_absolute():
                path = Path.cwd() / path
            return self._require_core_path(path)

        candidates: list[Path] = []
        try:
            from ament_index_python.packages import get_package_share_directory

            candidates.append(Path(get_package_share_directory("relaxed_ik_ros2")) / "relaxed_ik_core")
        except Exception:
            pass

        roots = [Path.cwd(), *Path.cwd().parents, Path(__file__).resolve(), *Path(__file__).resolve().parents]
        seen: set[Path] = set()
        for root in roots:
            base = root if root.is_dir() else root.parent
            for candidate in (
                base / "relaxed_ik_ros2" / "relaxed_ik_core",
                base / "relaxed_ik_ros2-master" / "relaxed_ik_core",
                base / "RelaxedIK" / "src" / "relaxed_ik_ros2" / "relaxed_ik_core",
                base / "src" / "relaxed_ik_ros2" / "relaxed_ik_core",
            ):
                if candidate not in seen:
                    seen.add(candidate)
                    candidates.append(candidate)

        for candidate in candidates:
            if self._looks_like_core_path(candidate):
                return candidate.resolve()

        searched = ", ".join(str(path) for path in candidates)
        raise FileNotFoundError(
            "Could not find RelaxedIK core wrapper. Initialize the relaxed_ik_core "
            "submodule, build relaxed_ik_core, install relaxed_ik_ros2, or pass "
            f"relaxedik_core_path. Searched: {searched}"
        )

    def _require_core_path(self, path: Path) -> Path:
        if not self._looks_like_core_path(path):
            raise FileNotFoundError(
                f"{path} is not a usable RelaxedIK core path; expected wrappers/python_wrapper.py"
            )
        return path.resolve()

    @staticmethod
    def _looks_like_core_path(path: Path) -> bool:
        return bool((path / "wrappers" / "python_wrapper.py").is_file())

    def _resolve_setting_file(
        self,
        core_path: Path,
        setting_file_path: str | os.PathLike[str] | None,
    ) -> Path:
        raw = str(setting_file_path or "").strip()
        if raw:
            path = Path(raw).expanduser()
            if not path.is_absolute():
                path = core_path / "configs" / path
            if not path.is_file():
                raise FileNotFoundError(f"RelaxedIK setting file does not exist: {path}")
            return path.resolve()

        for relative in (
            Path("example_settings") / "panda_jazzy.yaml",
            Path("example_settings") / "panda.yaml",
            Path("settings.yaml"),
        ):
            candidate = core_path / "configs" / relative
            if candidate.is_file():
                return candidate.resolve()
        raise FileNotFoundError(
            f"Could not find a default RelaxedIK setting file under {core_path / 'configs'}"
        )

    def _info(self, message: str) -> None:
        logger = self.logger
        if logger is None:
            return
        fn = getattr(logger, "info", None)
        if callable(fn):
            fn(message)
