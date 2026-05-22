#!/usr/bin/env python3

from __future__ import annotations

import csv
import math
import os
import shutil
import subprocess
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from typing import Any, Sequence

import numpy as np


SUMMARY_COLUMNS = [
    "sample_id",
    "sample_index",
    "num_points",
    "avg_ik_time_s",
    "ik_time_sum_s",
    "total_execution_time_s",
    "planning_elapsed_sum_s",
    "total_collision_count",
    "ik_failure_count",
    "planning_failure_count",
    "successful_segment_count",
    "failed_segment_count",
    "stampede_solved_all",
    "stampede_last_solved_layer",
]

DETAIL_COLUMNS = [
    "sample_id",
    "sample_index",
    "task_point_index",
    "ik_status",
    "ik_time_s",
    "calculation_time_s",
    "execution_status",
    "execution_time_s",
    "planning_elapsed_s",
    "start_col",
    "goal_col",
    "path_col",
    "segment_collision",
    "joint_positions",
    "note",
]


@dataclass(frozen=True)
class StampedeIKRow:
    sample_id: int
    sample_index: int
    task_point_index: int
    ik_status: str
    ik_time_s: float
    calculation_time_s: float
    joint_positions: Sequence[float] | None
    stampede_solved_all: bool
    stampede_last_solved_layer: int
    note: str = ""


@dataclass(frozen=True)
class SegmentRow:
    sample_id: int
    sample_index: int
    task_point_index: int
    ik_status: str
    ik_time_s: float
    calculation_time_s: float
    execution_status: str
    execution_time_s: float
    planning_elapsed_s: float
    start_col: bool | None
    goal_col: bool | None
    path_col: bool | None
    segment_collision: int
    joint_positions: Sequence[float] | None
    note: str = ""


@dataclass(frozen=True)
class SampleSummaryRow:
    sample_id: int
    sample_index: int
    num_points: int
    avg_ik_time_s: float
    ik_time_sum_s: float
    total_execution_time_s: float
    planning_elapsed_sum_s: float
    total_collision_count: int
    ik_failure_count: int
    planning_failure_count: int
    successful_segment_count: int
    failed_segment_count: int
    stampede_solved_all: bool
    stampede_last_solved_layer: int


def _stampede_base() -> Path:
    try:
        from ament_index_python.packages import get_package_share_directory

        return Path(get_package_share_directory("stampede"))
    except Exception:
        pass
    return Path(__file__).resolve().parents[1]


def _load_stampede_helpers() -> SimpleNamespace:
    from stampede_support.batch_helpers import (
        path_has_self_collision,
        sample_points,
        state_self_colliding,
        validate_run_counts,
        validate_start_q,
    )
    from stampede_support.dataset import TaskPointDataset
    from stampede_support.planning import JointTargetPlanner
    from stampede_support.robot_context import load_robot_context

    return SimpleNamespace(
        TaskPointDataset=TaskPointDataset,
        JointTargetPlanner=JointTargetPlanner,
        load_robot_context=load_robot_context,
        path_has_self_collision=path_has_self_collision,
        state_self_colliding=state_self_colliding,
        sample_points=sample_points,
        validate_run_counts=validate_run_counts,
        validate_start_q=validate_start_q,
    )


def _as_bool(value: object) -> bool:
    if isinstance(value, bool):
        return bool(value)
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def _format_default_output_name(
    *,
    num_sample: int,
    num_points: int,
    timestamp: str | None = None,
) -> str:
    stamp = timestamp or datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"Stampede_pilz_summary_sample{int(num_sample):03d}_points{int(num_points):03d}_{stamp}.csv"


def _resolve_path(raw_path: str, *, base: Path) -> Path:
    path = Path(str(raw_path or "")).expanduser()
    if path.is_absolute():
        return path
    return (base / path).resolve()


def _resolve_user_path(raw_path: str, *, base: Path, must_exist: bool = False) -> Path:
    path = Path(str(raw_path or "")).expanduser()
    if path.is_absolute():
        resolved = path.resolve()
        if must_exist and not resolved.exists():
            raise FileNotFoundError(str(resolved))
        return resolved

    candidates: list[Path] = []
    pwd = os.environ.get("PWD")
    if pwd:
        candidates.append(Path(pwd).expanduser() / path)
    candidates.extend([Path.cwd() / path, base / path])

    seen: set[str] = set()
    unique_candidates: list[Path] = []
    for candidate in candidates:
        key = str(candidate)
        if key in seen:
            continue
        seen.add(key)
        unique_candidates.append(candidate)
        if candidate.exists():
            return candidate.resolve()

    fallback = unique_candidates[0].resolve() if unique_candidates else (base / path).resolve()
    if must_exist:
        searched = ", ".join(str(candidate.resolve()) for candidate in unique_candidates)
        raise FileNotFoundError(f"{fallback} does not exist; searched: {searched}")
    return fallback


def _is_executable_file(path: Path) -> bool:
    try:
        return path.is_file() and os.access(str(path), os.X_OK)
    except Exception:
        return False


def _command_path_candidates(command: str, *, base: Path) -> list[Path]:
    raw = str(command or "").strip()
    if not raw:
        return []

    path = Path(raw).expanduser()
    if path.is_absolute():
        return [path]

    if "/" in raw or "\\" in raw:
        out: list[Path] = []
        pwd = os.environ.get("PWD")
        if pwd:
            out.append(Path(pwd).expanduser() / path)
        out.extend([Path.cwd() / path, base / path])
        return out

    found = shutil.which(raw)
    return [Path(found)] if found else []


def _resolve_julia_executable(raw_executable: str, *, base: Path) -> str:
    requested = str(raw_executable or "").strip() or "julia"
    if requested.lower() == "auto":
        requested = "julia"

    candidates: list[Path] = []
    candidates.extend(_command_path_candidates(requested, base=base))

    for env_name in ("JULIA", "JULIA_EXE"):
        env_value = os.environ.get(env_name, "").strip()
        if env_value:
            candidates.extend(_command_path_candidates(env_value, base=base))

    julia_bindir = os.environ.get("JULIA_BINDIR", "").strip()
    if julia_bindir:
        candidates.append(Path(julia_bindir).expanduser() / "julia")

    home = Path.home()
    candidates.extend(
        [
            home / ".juliaup" / "bin" / "julia",
            home / ".local" / "bin" / "julia",
            home / "julia" / "bin" / "julia",
            Path("/usr/local/bin/julia"),
            Path("/usr/bin/julia"),
            Path("/snap/bin/julia"),
            Path("/opt/julia/bin/julia"),
        ]
    )
    candidates.extend(home.glob("julia*/bin/julia"))
    for pattern in ("/opt/julia*/bin/julia", "/usr/local/julia*/bin/julia"):
        candidates.extend(Path(path) for path in sorted(Path("/").glob(pattern.lstrip("/"))))

    seen: set[str] = set()
    searched: list[str] = []
    for candidate in candidates:
        resolved = candidate.expanduser()
        key = str(resolved)
        if key in seen:
            continue
        seen.add(key)
        searched.append(str(resolved))
        if _is_executable_file(resolved):
            return str(resolved.resolve())

    search_text = ", ".join(searched) if searched else requested
    raise RuntimeError(
        "Julia executable not found. Install Julia or pass "
        "julia_executable:=/absolute/path/to/julia. "
        f"Requested {raw_executable!r}; searched: {search_text}"
    )


def _resolve_output_path(raw_path: str, *, base: Path, default_name: str) -> Path:
    raw = str(raw_path or "").strip()
    path = Path(raw).expanduser() if raw else Path("csv_dir") / default_name
    if raw and (raw.endswith(("/", "\\")) or path.is_dir()):
        path = path / default_name
    return path if path.is_absolute() else (base / path).resolve()


def _resolve_detail_output_path(raw_path: str, *, summary_csv: Path) -> Path | None:
    raw = str(raw_path or "auto").strip()
    if raw.lower() in {"", "none", "false", "off", "0"}:
        return None
    default_name = f"{summary_csv.stem}_segments.csv"
    if raw.lower() == "auto":
        return summary_csv.with_name(default_name)
    path = Path(raw).expanduser()
    if raw.endswith(("/", "\\")) or path.is_dir():
        path = path / default_name
    return path if path.is_absolute() else (Path.cwd() / path).resolve()


def _format_float(value: float | None) -> str:
    if value is None:
        return ""
    try:
        number = float(value)
    except Exception:
        return ""
    if not math.isfinite(number):
        return ""
    return f"{number:.12g}"


def _format_joint_positions(values: Sequence[float] | None) -> str:
    if values is None:
        return ""
    return " ".join(f"{float(v):.12g}" for v in values)


def _format_collision(value: bool | None) -> str:
    if value is None:
        return ""
    return "1" if bool(value) else "0"


def _parse_float_list(text: str) -> list[float] | None:
    raw = str(text or "").strip()
    if not raw:
        return None
    try:
        values = [float(v) for v in raw.replace(";", " ").split()]
    except ValueError:
        return None
    return values if values else None


def _write_stampede_inputs(
    *,
    dataset: Any,
    helpers: SimpleNamespace,
    work_dir: Path,
    sample_start_index: int,
    num_sample: int,
    num_points: int,
    sample_id_base: int,
    duration: float,
) -> dict[int, tuple[int, np.ndarray, Sequence[Any]]]:
    motions_dir = work_dir / "motions"
    motions_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = work_dir / "manifest.tsv"
    sample_records: dict[int, tuple[int, np.ndarray, Sequence[Any]]] = {}

    with manifest_path.open("w", encoding="utf-8", newline="") as manifest:
        manifest.write("sample_index\tsample_id\tmotion_file\n")
        for sample_index in range(int(sample_start_index), int(sample_start_index) + int(num_sample)):
            sample_id = int(sample_index) + int(sample_id_base)
            points = helpers.sample_points(dataset, sample_index, num_points)
            start_q = np.asarray(dataset.initial_joint_positions(sample_index), dtype=float)
            sample_records[int(sample_index)] = (sample_id, start_q, points)

            motion_rel = Path("motions") / f"sample_{sample_index:06d}.motion"
            motion_path = work_dir / motion_rel
            with motion_path.open("w", encoding="utf-8", newline="") as motion:
                for local_idx, point in enumerate(points):
                    pose = np.asarray(point.pose_xyzw, dtype=float).reshape(-1)
                    if pose.shape != (7,):
                        raise ValueError(
                            f"sample_index={sample_index} point={local_idx + 1} pose shape {pose.shape} != (7,)"
                        )
                    t = 0.0 if num_points <= 1 else float(duration) * float(local_idx) / float(num_points - 1)
                    x, y, z, qx, qy, qz, qw = [float(v) for v in pose.tolist()]
                    motion.write(
                        f"{t:.12g};{x:.17g},{y:.17g},{z:.17g};"
                        f"{qw:.17g},{qx:.17g},{qy:.17g},{qz:.17g}\n"
                    )
            manifest.write(f"{sample_index}\t{sample_id}\t{motion_rel.as_posix()}\n")

    return sample_records


def _run_stampede_ik(
    *,
    base: Path,
    work_dir: Path,
    output_csv: Path,
    julia_executable: str,
    robot_info_file: str,
    relaxedik_src: str,
    duration: float,
    max_stay_idx: int,
    pos_tol: float,
    rot_tol: float,
    scaling_factor: float,
    pose_reference: str,
    fail_fast: bool,
    logger: Any,
) -> None:
    script = base / "src" / "stampede_batch_ik.jl"
    if not script.exists():
        raise FileNotFoundError(str(script))

    cmd = [
        str(julia_executable),
        str(script),
        "--manifest",
        str(work_dir / "manifest.tsv"),
        "--output",
        str(output_csv),
        "--robot-info-file",
        str(robot_info_file),
        "--duration",
        str(float(duration)),
        "--max-stay-idx",
        str(int(max_stay_idx)),
        "--pos-tol",
        str(float(pos_tol)),
        "--rot-tol",
        str(float(rot_tol)),
        "--scaling-factor",
        str(float(scaling_factor)),
        "--pose-reference",
        str(pose_reference),
    ]
    if str(relaxedik_src).strip():
        cmd.extend(["--relaxedik-src", str(Path(relaxedik_src).expanduser())])
    if fail_fast:
        cmd.append("--fail-fast")

    logger.info("running Stampede IK: " + " ".join(cmd))
    subprocess.run(cmd, cwd=str(base), check=True)


def _read_stampede_ik_csv(path: Path) -> dict[int, list[StampedeIKRow]]:
    out: dict[int, list[StampedeIKRow]] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for raw in reader:
            sample_index = int(raw["sample_index"])
            row = StampedeIKRow(
                sample_id=int(raw["sample_id"]),
                sample_index=sample_index,
                task_point_index=int(raw["task_point_index"]),
                ik_status=str(raw.get("ik_status", "")),
                ik_time_s=float(raw.get("ik_time_s") or 0.0),
                calculation_time_s=float(raw.get("calculation_time_s") or 0.0),
                joint_positions=_parse_float_list(str(raw.get("joint_positions", ""))),
                stampede_solved_all=_as_bool(raw.get("stampede_solved_all", False)),
                stampede_last_solved_layer=int(raw.get("stampede_last_solved_layer") or 0),
                note=str(raw.get("note", "")),
            )
            out.setdefault(sample_index, []).append(row)
    for rows in out.values():
        rows.sort(key=lambda item: int(item.task_point_index))
    return out


def _warn(logger: Any, message: str) -> None:
    for method_name in ("warning", "warn"):
        fn = getattr(logger, method_name, None)
        if fn is not None:
            fn(message)
            return
    print(message)


def _run_one_sample(
    *,
    ctx: Any,
    planner: Any,
    helpers: SimpleNamespace,
    sample_id: int,
    sample_index: int,
    start_q: Sequence[float],
    ik_rows: Sequence[StampedeIKRow],
    interpolation_steps: int,
    fail_on_ik_error: bool,
    fail_on_planning_error: bool,
    logger: Any,
) -> tuple[SampleSummaryRow, list[SegmentRow]]:
    current_q = np.asarray(start_q, dtype=float)
    detail_rows: list[SegmentRow] = []
    ik_by_point = {int(row.task_point_index): row for row in ik_rows}
    num_points = len(ik_rows)
    stampede_solved_all = bool(ik_rows[-1].stampede_solved_all) if ik_rows else False
    stampede_last_solved_layer = int(ik_rows[-1].stampede_last_solved_layer) if ik_rows else 0

    for task_point_index in range(1, num_points + 1):
        ik = ik_by_point.get(task_point_index)
        if ik is None:
            ik = StampedeIKRow(
                sample_id=sample_id,
                sample_index=sample_index,
                task_point_index=task_point_index,
                ik_status="missing",
                ik_time_s=0.0,
                calculation_time_s=0.0,
                joint_positions=None,
                stampede_solved_all=stampede_solved_all,
                stampede_last_solved_layer=stampede_last_solved_layer,
                note="missing Stampede IK row",
            )

        if ik.ik_status != "ok" or ik.joint_positions is None:
            message = (
                f"Stampede IK failed at sample_id={sample_id}, "
                f"task_point_index={task_point_index}: {ik.note}"
            )
            if bool(fail_on_ik_error):
                raise RuntimeError(message)
            _warn(logger, message)
            detail_rows.append(
                SegmentRow(
                    sample_id=sample_id,
                    sample_index=sample_index,
                    task_point_index=task_point_index,
                    ik_status=ik.ik_status,
                    ik_time_s=float(ik.ik_time_s),
                    calculation_time_s=float(ik.calculation_time_s),
                    execution_status="skipped",
                    execution_time_s=math.nan,
                    planning_elapsed_s=math.nan,
                    start_col=None,
                    goal_col=None,
                    path_col=None,
                    segment_collision=0,
                    joint_positions=None,
                    note=ik.note,
                )
            )
            continue

        goal_q = np.asarray(ik.joint_positions, dtype=float)
        plan = planner.plan(current_q, goal_q)
        if plan.status != "ok":
            message = (
                f"Pilz PTP planning failed at sample_id={sample_id}, "
                f"task_point_index={task_point_index}: {plan.note}"
            )
            if bool(fail_on_planning_error):
                raise RuntimeError(message)
            _warn(logger, message)

        start_col = helpers.state_self_colliding(ctx, current_q)
        goal_col = helpers.state_self_colliding(ctx, goal_q)
        path_col: bool | None = False
        if start_col is False and goal_col is False and plan.status == "ok":
            path_col = helpers.path_has_self_collision(
                ctx=ctx,
                plan=plan,
                start_q=current_q,
                goal_q=goal_q,
                interpolation_steps=int(interpolation_steps),
            )
        elif start_col is None or goal_col is None:
            path_col = None
        segment_collision = 1 if start_col is True or goal_col is True or path_col is True else 0
        detail_rows.append(
            SegmentRow(
                sample_id=sample_id,
                sample_index=sample_index,
                task_point_index=task_point_index,
                ik_status=ik.ik_status,
                ik_time_s=float(ik.ik_time_s),
                calculation_time_s=float(ik.calculation_time_s),
                execution_status=str(plan.status),
                execution_time_s=float(plan.trajectory_time_s),
                planning_elapsed_s=float(plan.planning_elapsed_s),
                start_col=start_col,
                goal_col=goal_col,
                path_col=path_col,
                segment_collision=int(segment_collision),
                joint_positions=goal_q.tolist(),
                note=str(plan.note or ik.note),
            )
        )
        current_q = np.asarray(
            plan.final_joint_positions if plan.status == "ok" else goal_q,
            dtype=float,
        )

    finite_execution_times = [
        float(row.execution_time_s)
        for row in detail_rows
        if row.execution_status == "ok" and math.isfinite(float(row.execution_time_s))
    ]
    planning_elapsed_values = [
        float(row.planning_elapsed_s)
        for row in detail_rows
        if math.isfinite(float(row.planning_elapsed_s))
    ]
    ik_time_sum_s = math.fsum(float(row.ik_time_s) for row in detail_rows)
    successful_segment_count = int(sum(1 for row in detail_rows if row.execution_status == "ok"))
    failed_segment_count = int(sum(1 for row in detail_rows if row.execution_status != "ok"))
    summary = SampleSummaryRow(
        sample_id=int(sample_id),
        sample_index=int(sample_index),
        num_points=int(num_points),
        avg_ik_time_s=float(ik_time_sum_s / max(1, len(detail_rows))),
        ik_time_sum_s=float(ik_time_sum_s),
        total_execution_time_s=float(math.fsum(finite_execution_times)),
        planning_elapsed_sum_s=float(math.fsum(planning_elapsed_values)),
        total_collision_count=int(sum(int(row.segment_collision) for row in detail_rows)),
        ik_failure_count=int(sum(1 for row in detail_rows if row.ik_status != "ok")),
        planning_failure_count=int(sum(1 for row in detail_rows if row.execution_status == "failed")),
        successful_segment_count=successful_segment_count,
        failed_segment_count=failed_segment_count,
        stampede_solved_all=stampede_solved_all,
        stampede_last_solved_layer=stampede_last_solved_layer,
    )
    return summary, detail_rows


def _write_summary_csv(path: Path, rows: Sequence[SampleSummaryRow]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "sample_id": int(row.sample_id),
                    "sample_index": int(row.sample_index),
                    "num_points": int(row.num_points),
                    "avg_ik_time_s": _format_float(row.avg_ik_time_s),
                    "ik_time_sum_s": _format_float(row.ik_time_sum_s),
                    "total_execution_time_s": _format_float(row.total_execution_time_s),
                    "planning_elapsed_sum_s": _format_float(row.planning_elapsed_sum_s),
                    "total_collision_count": int(row.total_collision_count),
                    "ik_failure_count": int(row.ik_failure_count),
                    "planning_failure_count": int(row.planning_failure_count),
                    "successful_segment_count": int(row.successful_segment_count),
                    "failed_segment_count": int(row.failed_segment_count),
                    "stampede_solved_all": int(bool(row.stampede_solved_all)),
                    "stampede_last_solved_layer": int(row.stampede_last_solved_layer),
                }
            )


def _write_detail_csv(path: Path, rows: Sequence[SegmentRow]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=DETAIL_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "sample_id": int(row.sample_id),
                    "sample_index": int(row.sample_index),
                    "task_point_index": int(row.task_point_index),
                    "ik_status": str(row.ik_status),
                    "ik_time_s": _format_float(row.ik_time_s),
                    "calculation_time_s": _format_float(row.calculation_time_s),
                    "execution_status": str(row.execution_status),
                    "execution_time_s": _format_float(row.execution_time_s),
                    "planning_elapsed_s": _format_float(row.planning_elapsed_s),
                    "start_col": _format_collision(row.start_col),
                    "goal_col": _format_collision(row.goal_col),
                    "path_col": _format_collision(row.path_col),
                    "segment_collision": int(row.segment_collision),
                    "joint_positions": _format_joint_positions(row.joint_positions),
                    "note": str(row.note),
                }
            )


def main() -> None:
    import rclpy

    rclpy.init()
    node = rclpy.create_node("stampede_batch_performance")
    base = _resolve_path(str(node.declare_parameter("stampede_base", str(_stampede_base())).value), base=_stampede_base())
    helpers = _load_stampede_helpers()

    dataset_path_arg = str(node.declare_parameter("dataset_path", "../task_point_dataset_200.h5").value)
    output_csv_arg = str(node.declare_parameter("output_csv", "").value)
    detail_csv_arg = str(node.declare_parameter("detail_csv", "auto").value)
    work_dir_arg = str(node.declare_parameter("work_dir", "").value)
    keep_work_dir = _as_bool(node.declare_parameter("keep_work_dir", True).value)
    num_sample = int(node.declare_parameter("num_sample", 200).value)
    num_points = int(node.declare_parameter("num_points", 20).value)
    sample_start_index = int(node.declare_parameter("sample_start_index", 0).value)
    sample_id_base = int(node.declare_parameter("sample_id_base", 1).value)
    group = str(node.declare_parameter("group", "panda_arm").value)
    tip_link = str(node.declare_parameter("tip_link", "panda_link8").value)
    interpolation_steps = int(node.declare_parameter("interpolation_steps", 6).value)
    fail_on_ik_error = _as_bool(node.declare_parameter("fail_on_ik_error", False).value)
    fail_on_planning_error = _as_bool(node.declare_parameter("fail_on_planning_error", False).value)
    require_collision_checker = _as_bool(
        node.declare_parameter("require_collision_checker", True).value
    )

    julia_executable = str(node.declare_parameter("julia_executable", "julia").value)
    robot_info_file = str(node.declare_parameter("robot_info_file", "panda").value)
    relaxedik_src = str(node.declare_parameter("relaxedik_src", "").value)
    stampede_duration = float(node.declare_parameter("stampede_duration", 15.0).value)
    stampede_max_stay_idx = int(node.declare_parameter("stampede_max_stay_idx", 7).value)
    stampede_pos_tol = float(node.declare_parameter("stampede_pos_tol", 0.0001).value)
    stampede_rot_tol = float(node.declare_parameter("stampede_rot_tol", 0.0001).value)
    stampede_scaling_factor = float(node.declare_parameter("stampede_scaling_factor", 1.0).value)
    stampede_pose_reference = str(node.declare_parameter("stampede_pose_reference", "absolute").value)
    stampede_fail_fast = _as_bool(node.declare_parameter("stampede_fail_fast", False).value)

    default_name = _format_default_output_name(num_sample=num_sample, num_points=num_points)
    dataset_path = _resolve_user_path(dataset_path_arg, base=base, must_exist=True)
    julia_executable_resolved = _resolve_julia_executable(julia_executable, base=base)
    relaxedik_src_resolved = (
        str(_resolve_user_path(relaxedik_src, base=base, must_exist=True))
        if relaxedik_src.strip()
        else ""
    )
    output_csv = _resolve_output_path(output_csv_arg, base=base, default_name=default_name)
    detail_csv = _resolve_detail_output_path(detail_csv_arg, summary_csv=output_csv)
    work_dir = (
        _resolve_user_path(work_dir_arg, base=base)
        if work_dir_arg.strip()
        else output_csv.with_name(f"{output_csv.stem}_work")
    )
    stampede_ik_csv = work_dir / "stampede_ik_rows.csv"

    ctx = None
    sample_wall_t0 = perf_counter()
    try:
        work_dir.mkdir(parents=True, exist_ok=True)
        ctx = helpers.load_robot_context(
            node_name="stampede_batch_performance_moveit",
            group=group,
            tip_link=tip_link,
            require_collision_checker=bool(require_collision_checker),
        )
        planner = helpers.JointTargetPlanner(ctx)

        summary_rows: list[SampleSummaryRow] = []
        detail_rows: list[SegmentRow] = []
        with helpers.TaskPointDataset(dataset_path) as dataset:
            helpers.validate_run_counts(
                dataset=dataset,
                sample_start_index=sample_start_index,
                num_sample=num_sample,
                num_points=num_points,
            )
            sample_end = int(sample_start_index) + int(num_sample)
            node.get_logger().info(
                "Stampede batch performance benchmark: "
                f"base={base} "
                f"dataset={dataset_path} "
                f"samples={sample_start_index + 1}..{sample_end} "
                f"num_points={num_points} "
                "execution_time_source=pilz/PTP "
                f"work_dir={work_dir} "
                f"output_csv={output_csv} detail_csv={detail_csv or 'disabled'}"
            )
            sample_records = _write_stampede_inputs(
                dataset=dataset,
                helpers=helpers,
                work_dir=work_dir,
                sample_start_index=sample_start_index,
                num_sample=num_sample,
                num_points=num_points,
                sample_id_base=sample_id_base,
                duration=stampede_duration,
            )

        _run_stampede_ik(
            base=base,
            work_dir=work_dir,
            output_csv=stampede_ik_csv,
            julia_executable=julia_executable_resolved,
            robot_info_file=robot_info_file,
            relaxedik_src=relaxedik_src_resolved,
            duration=stampede_duration,
            max_stay_idx=stampede_max_stay_idx,
            pos_tol=stampede_pos_tol,
            rot_tol=stampede_rot_tol,
            scaling_factor=stampede_scaling_factor,
            pose_reference=stampede_pose_reference,
            fail_fast=stampede_fail_fast,
            logger=node.get_logger(),
        )
        ik_rows_by_sample = _read_stampede_ik_csv(stampede_ik_csv)

        for sample_index in range(int(sample_start_index), int(sample_start_index) + int(num_sample)):
            sample_id, raw_start_q, _points = sample_records[int(sample_index)]
            start_q = helpers.validate_start_q(ctx, raw_start_q)
            ik_rows = ik_rows_by_sample.get(int(sample_index), [])
            if not ik_rows:
                raise RuntimeError(f"Stampede produced no IK rows for sample_index={sample_index}")
            summary, sample_details = _run_one_sample(
                ctx=ctx,
                planner=planner,
                helpers=helpers,
                sample_id=int(sample_id),
                sample_index=int(sample_index),
                start_q=start_q,
                ik_rows=ik_rows,
                interpolation_steps=interpolation_steps,
                fail_on_ik_error=fail_on_ik_error,
                fail_on_planning_error=fail_on_planning_error,
                logger=node.get_logger(),
            )
            summary_rows.append(summary)
            detail_rows.extend(sample_details)
            node.get_logger().info(
                f"sample {sample_index + 1:03d}/{sample_start_index + num_sample:03d} finished: "
                f"avg_ik={summary.avg_ik_time_s:.6g}s "
                f"total_execution={summary.total_execution_time_s:.6g}s "
                f"collisions={summary.total_collision_count} "
                f"ik_failures={summary.ik_failure_count}"
            )

        _write_summary_csv(output_csv, summary_rows)
        node.get_logger().info(f"wrote summary CSV: {output_csv} rows={len(summary_rows)}")
        if detail_csv is not None:
            _write_detail_csv(detail_csv, detail_rows)
            node.get_logger().info(f"wrote detail CSV: {detail_csv} rows={len(detail_rows)}")
        node.get_logger().info(
            f"Stampede/Pilz batch completed in {perf_counter() - sample_wall_t0:.6g}s; "
            f"raw Stampede IK rows: {stampede_ik_csv}"
        )
    finally:
        if ctx is not None:
            try:
                ctx.moveit_py.shutdown()
            except Exception:
                pass
        if work_dir.exists() and not keep_work_dir:
            shutil.rmtree(work_dir, ignore_errors=True)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
