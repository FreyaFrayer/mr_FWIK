from __future__ import annotations

import importlib.util
import math
import os
from pathlib import Path
from time import perf_counter
from typing import Any, Sequence

import numpy as np

from future_window_ik.types import TaskPoint

from .streams import DecisionResult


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
        self.dof = int(getattr(self.robot_context, "dof", 0) or 0)
        self.lower_bounds = self._optional_bounds("lower_bounds")
        self.upper_bounds = self._optional_bounds("upper_bounds")

        solver = relaxedik_solver_or_node
        if solver is None:
            resolved_core_path = self._resolve_core_path(core_path)
            resolved_setting_file = self._resolve_setting_file(
                resolved_core_path,
                setting_file_path,
            )
            solver = self._make_direct_solver(resolved_core_path, resolved_setting_file)
            self._info(
                "RelaxedIK direct solver initialized: "
                f"core_path={resolved_core_path} setting_file={resolved_setting_file}"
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

    def _optional_bounds(self, attr_name: str) -> np.ndarray | None:
        if self.robot_context is None:
            return None
        try:
            values = np.asarray(getattr(self.robot_context, attr_name), dtype=float).reshape(-1)
        except Exception:
            return None
        if values.size == 0 or not np.all(np.isfinite(values)):
            return None
        return values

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
        if self.lower_bounds is None or self.upper_bounds is None:
            return
        if q.shape != self.lower_bounds.shape or q.shape != self.upper_bounds.shape:
            return
        eps = 1e-9
        if not bool(np.all(q >= self.lower_bounds - eps) and np.all(q <= self.upper_bounds + eps)):
            raise ValueError(f"{label} is outside robot joint limits")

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
        # RelaxedIK core resolves `configs/urdfs/<urdf>` from process cwd
        # during solver construction.  Keep that upstream convention intact by
        # entering the core directory only while creating the resident solver.
        previous_cwd = Path.cwd()
        try:
            os.chdir(core_path)
            return solver_cls(str(setting_file_path))
        finally:
            os.chdir(previous_cwd)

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
