#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Batch runner for future_window_ik_performance.launch.py.

Default experiment grid:
  - samples/data ids: 1..200 from ../task_point_dataset.h5
  - window_size: 1..20

The script runs one ROS 2 launch per (sample, window_size), parses that run's
performance CSV, and writes a checkpointed aggregate CSV:

    ws,1,2,...,200
    1,<time>,<time>,...
    ...
    20,<time>,<time>,...

It also writes a matching self-collision segment count summary:

    ws,1,2,...,200
    1,<count>,<count>,...
    ...
    20,<count>,<count>,...
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Sequence


@dataclass(frozen=True)
class RunMetrics:
    total_execution_time_s: float
    self_collision_segment_count: int


def _now_str() -> str:
    return datetime.now().astimezone().isoformat(sep=" ", timespec="seconds")


def _ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def _parse_int_list(spec: str) -> list[int]:
    raw = str(spec or "").strip()
    if not raw:
        return []

    match = re.fullmatch(r"\s*(\d+)\s*-\s*(\d+)\s*", raw)
    if match:
        start = int(match.group(1))
        end = int(match.group(2))
        step = 1 if start <= end else -1
        return list(range(start, end + step, step))

    parts = [part for part in re.split(r"[\s,]+", raw) if part]
    return [int(part) for part in parts]


def _infer_h5_sample_count(dataset_path: Path) -> int:
    try:
        import h5py  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "Cannot infer sample count because h5py is not installed. "
            "Pass --sample-count 200 explicitly or run from the ROS environment "
            "that has h5py available."
        ) from exc

    with h5py.File(str(dataset_path), "r") as handle:
        for name in ("task_poses", "poses", "samples"):
            if name not in handle:
                continue
            shape = handle[name].shape
            if len(shape) == 2:
                return 1
            if len(shape) == 3:
                return int(shape[0])
            raise ValueError(f"HDF5 dataset {name!r} has unsupported shape {shape}")

    raise KeyError(
        f"{dataset_path} has no task pose dataset; expected task_poses, poses, or samples"
    )


def _format_float(value: float | str | None) -> str:
    if value is None or value == "":
        return ""
    try:
        number = float(value)
    except Exception:
        return ""
    if not math.isfinite(number):
        return ""
    return f"{number:.12g}"


def _format_int(value: int | str | None) -> str:
    if value is None or value == "":
        return ""
    try:
        return str(int(value))
    except Exception:
        return ""


def _truthy_csv_value(value: object) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes", "y", "on"}


def _read_run_metrics(csv_path: Path) -> RunMetrics:
    with csv_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    last_total = math.nan
    execution_sum = 0.0
    saw_execution = False
    last_collision_count: int | None = None
    segment_collision_sum = 0
    for row in rows:
        raw_total = str(row.get("total_execution_time_s", "")).strip()
        if raw_total:
            last_total = float(raw_total)

        raw_execution = str(row.get("execution_time_s", "")).strip()
        if raw_execution:
            execution_sum += float(raw_execution)
            saw_execution = True

        raw_collision_count = str(row.get("sample_self_collision_segment_count", "")).strip()
        if raw_collision_count:
            last_collision_count = int(float(raw_collision_count))

        if _truthy_csv_value(row.get("segment_self_collision", "")):
            segment_collision_sum += 1

    if math.isfinite(last_total):
        total_execution_time_s = float(last_total)
    elif saw_execution:
        total_execution_time_s = float(execution_sum)
    else:
        raise ValueError(f"No total_execution_time_s or execution_time_s values in {csv_path}")

    return RunMetrics(
        total_execution_time_s=total_execution_time_s,
        self_collision_segment_count=(
            int(last_collision_count)
            if last_collision_count is not None
            else int(segment_collision_sum)
        ),
    )


def _read_total_execution_time(csv_path: Path) -> float:
    return float(_read_run_metrics(csv_path).total_execution_time_s)


def _write_summary_csv(
    *,
    summary_csv: Path,
    sample_indices: Sequence[int],
    window_sizes: Sequence[int],
    totals_by_ws: Dict[int, Dict[int, float]],
) -> None:
    _ensure_dir(summary_csv.parent)
    data_ids = [int(index) + 1 for index in sample_indices]
    header = ["ws", *[str(data_id) for data_id in data_ids]]

    with summary_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for ws in window_sizes:
            row: list[str] = [str(int(ws))]
            by_sample = totals_by_ws.get(int(ws), {})
            for sample_index in sample_indices:
                row.append(_format_float(by_sample.get(int(sample_index), "")))
            writer.writerow(row)


def _write_collision_summary_csv(
    *,
    summary_csv: Path,
    sample_indices: Sequence[int],
    window_sizes: Sequence[int],
    collisions_by_ws: Dict[int, Dict[int, int]],
) -> None:
    _ensure_dir(summary_csv.parent)
    data_ids = [int(index) + 1 for index in sample_indices]
    header = ["ws", *[str(data_id) for data_id in data_ids]]

    with summary_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for ws in window_sizes:
            row: list[str] = [str(int(ws))]
            by_sample = collisions_by_ws.get(int(ws), {})
            for sample_index in sample_indices:
                row.append(_format_int(by_sample.get(int(sample_index), "")))
            writer.writerow(row)


def _write_all_summaries(
    *,
    summary_csv: Path,
    collision_summary_csv: Path,
    sample_indices: Sequence[int],
    window_sizes: Sequence[int],
    totals_by_ws: Dict[int, Dict[int, float]],
    collisions_by_ws: Dict[int, Dict[int, int]],
) -> None:
    _write_summary_csv(
        summary_csv=summary_csv,
        sample_indices=sample_indices,
        window_sizes=window_sizes,
        totals_by_ws=totals_by_ws,
    )
    _write_collision_summary_csv(
        summary_csv=collision_summary_csv,
        sample_indices=sample_indices,
        window_sizes=window_sizes,
        collisions_by_ws=collisions_by_ws,
    )


def _run_one_launch(
    *,
    pkg: str,
    launch_file: str,
    dataset_path: Path,
    output_csv: Path,
    log_file: Path | None,
    sample_index: int,
    task_num: int,
    window_size: int,
    extra_launch_args: Sequence[str],
    timeout_s: float,
    dry_run: bool,
) -> int:
    cmd = [
        "ros2",
        "launch",
        str(pkg),
        str(launch_file),
        f"dataset_path:={str(dataset_path)}",
        f"output_csv:={str(output_csv)}",
        f"task_num:={int(task_num)}",
        f"sample_start_index:={int(sample_index)}",
        "sample_limit:=1",
        f"window_size:={int(window_size)}",
    ]
    cmd.extend(str(arg) for arg in extra_launch_args if str(arg).strip())

    print(f"[batch] command: {' '.join(cmd)}")
    if dry_run:
        return 0

    _ensure_dir(output_csv.parent)
    timeout_arg = None if float(timeout_s) <= 0.0 else float(timeout_s)

    if log_file is None:
        try:
            proc = subprocess.run(cmd, timeout=timeout_arg)
        except subprocess.TimeoutExpired:
            print(f"[batch][ERROR] run timed out after {float(timeout_s):.3g}s", file=sys.stderr)
            return 124
        return int(proc.returncode)

    _ensure_dir(log_file.parent)
    with log_file.open("w", encoding="utf-8") as handle:
        try:
            proc = subprocess.run(cmd, stdout=handle, stderr=subprocess.STDOUT, timeout=timeout_arg)
        except subprocess.TimeoutExpired:
            handle.write(f"\n[batch][ERROR] run timed out after {float(timeout_s):.3g}s\n")
            print(f"[batch][ERROR] run timed out after {float(timeout_s):.3g}s", file=sys.stderr)
            return 124
    return int(proc.returncode)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run future_window_ik_performance.launch.py for every selected "
            "dataset sample and window_size, then aggregate total execution "
            "time into one CSV table."
        )
    )
    parser.add_argument("--pkg", default="future_window_ik", help="ROS 2 package name.")
    parser.add_argument(
        "--launch",
        default="future_window_ik_performance.launch.py",
        help="Launch file name.",
    )
    parser.add_argument(
        "--dataset-path",
        default="../task_point_dataset.h5",
        help="HDF5 dataset path. Default is correct when running from panda_test/.",
    )
    parser.add_argument("--task-num", type=int, default=20, help="Task points per sample.")
    parser.add_argument(
        "--sample-start-index",
        type=int,
        default=0,
        help="Zero-based first sample index.",
    )
    parser.add_argument(
        "--sample-count",
        type=int,
        default=200,
        help="Number of samples to run. Use 0 to infer all samples from HDF5.",
    )
    parser.add_argument(
        "--window-sizes",
        default="",
        help="Explicit window sizes, e.g. '1-20' or '1,3,5'. Overrides --ws-start/end.",
    )
    parser.add_argument("--ws-start", type=int, default=1, help="First window_size.")
    parser.add_argument("--ws-end", type=int, default=20, help="Last window_size.")
    parser.add_argument(
        "--output-root",
        default="batch_future_window_ik",
        help="Directory for per-run CSV, logs, and aggregate CSV.",
    )
    parser.add_argument(
        "--summary-csv",
        default="",
        help="Aggregate CSV path. Defaults to <output-root>/execution_time_summary.csv.",
    )
    parser.add_argument(
        "--collision-summary-csv",
        default="",
        help=(
            "Self-collision segment count aggregate CSV path. Defaults to "
            "<output-root>/self_collision_segment_summary.csv."
        ),
    )
    parser.add_argument("--top-num", type=int, default=10, help="Launch top_num.")
    parser.add_argument(
        "--candidate-count",
        type=int,
        default=100,
        help="Launch candidate_count.",
    )
    parser.add_argument(
        "--num-solutions",
        type=int,
        default=0,
        help="Launch num_solutions. Use 0 to follow candidate_count.",
    )
    parser.add_argument(
        "--max-attempts-per-point",
        type=int,
        default=800,
        help="Launch max_attempts_per_point.",
    )
    parser.add_argument(
        "--intermediate-collision-checks",
        type=int,
        default=3,
        help="Launch intermediate_collision_checks.",
    )
    parser.add_argument(
        "--fail-on-planning-error",
        choices=("true", "false"),
        default="true",
        help="Launch fail_on_planning_error.",
    )
    parser.add_argument(
        "--require-collision-checker",
        choices=("true", "false"),
        default="true",
        help="Launch require_collision_checker.",
    )
    parser.add_argument(
        "--planner-id",
        default="PTP",
        help="Launch planner_id.",
    )
    parser.add_argument(
        "--planning-pipelines",
        default="pilz_industrial_motion_planner",
        help="Launch planning_pipelines.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rerun even when a per-run CSV already exists and can be parsed.",
    )
    parser.add_argument(
        "--keep-going",
        action="store_true",
        help="Continue after a failed run and leave that cell blank.",
    )
    parser.add_argument(
        "--no-logs",
        action="store_true",
        help="Print ros2 launch output to the console instead of per-run log files.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print commands without running ros2 launch.",
    )
    parser.add_argument(
        "--run-timeout-s",
        type=float,
        default=0.0,
        help="Per ros2 launch timeout in seconds. Use 0 to disable.",
    )
    parser.add_argument(
        "--extra",
        default="",
        help="Extra launch args appended verbatim, e.g. 'num_solutions:=100'.",
    )
    parser.add_argument(
        "launch_args",
        nargs=argparse.REMAINDER,
        help="Extra launch args after '--', e.g. -- num_solutions:=100.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)

    dataset_path = Path(args.dataset_path).expanduser()
    dataset_check_path = dataset_path if dataset_path.is_absolute() else Path.cwd() / dataset_path
    if not dataset_check_path.exists():
        print(f"[batch][ERROR] dataset not found: {dataset_path}", file=sys.stderr)
        return 2

    sample_start_index = int(args.sample_start_index)
    if sample_start_index < 0:
        print(
            f"[batch][ERROR] sample-start-index must be non-negative, got {sample_start_index}",
            file=sys.stderr,
        )
        return 2

    sample_count = int(args.sample_count)
    if sample_count == 0:
        inferred_total = _infer_h5_sample_count(dataset_check_path)
        sample_count = int(inferred_total) - sample_start_index
    if sample_count <= 0:
        print(f"[batch][ERROR] sample-count must be positive, got {sample_count}", file=sys.stderr)
        return 2

    sample_indices = list(range(sample_start_index, sample_start_index + sample_count))

    if str(args.window_sizes).strip():
        window_sizes = _parse_int_list(str(args.window_sizes))
    else:
        step = 1 if int(args.ws_start) <= int(args.ws_end) else -1
        window_sizes = list(range(int(args.ws_start), int(args.ws_end) + step, step))

    if not window_sizes:
        print("[batch][ERROR] no window sizes selected", file=sys.stderr)
        return 2
    if min(window_sizes) <= 0:
        print("[batch][ERROR] window_size must be positive", file=sys.stderr)
        return 2
    if max(window_sizes) > int(args.task_num):
        print(
            f"[batch][ERROR] max window_size={max(window_sizes)} exceeds "
            f"task_num={int(args.task_num)}",
            file=sys.stderr,
        )
        return 2

    output_root = Path(args.output_root).expanduser().resolve()
    run_csv_root = output_root / "run_csv"
    log_root = output_root / "logs"
    summary_csv = (
        Path(args.summary_csv).expanduser().resolve()
        if str(args.summary_csv).strip()
        else output_root / "execution_time_summary.csv"
    )
    collision_summary_csv = (
        Path(args.collision_summary_csv).expanduser().resolve()
        if str(args.collision_summary_csv).strip()
        else output_root / "self_collision_segment_summary.csv"
    )

    extra_launch_args = [
        f"top_num:={int(args.top_num)}",
        f"candidate_count:={int(args.candidate_count)}",
        f"num_solutions:={int(args.num_solutions)}",
        f"max_attempts_per_point:={int(args.max_attempts_per_point)}",
        f"intermediate_collision_checks:={int(args.intermediate_collision_checks)}",
        f"fail_on_planning_error:={str(args.fail_on_planning_error).lower()}",
        f"require_collision_checker:={str(args.require_collision_checker).lower()}",
        f"planner_id:={str(args.planner_id)}",
        f"planning_pipelines:={str(args.planning_pipelines)}",
    ]
    extra_launch_args.extend(part for part in str(args.extra).split() if part.strip())
    extra_launch_args.extend(part for part in args.launch_args if part != "--")

    totals_by_ws: Dict[int, Dict[int, float]] = {int(ws): {} for ws in window_sizes}
    collisions_by_ws: Dict[int, Dict[int, int]] = {int(ws): {} for ws in window_sizes}
    total_runs = len(sample_indices) * len(window_sizes)
    completed = 0

    print("[batch] settings")
    print(f"  dataset_path       = {dataset_path}")
    print(f"  samples            = {sample_indices[0] + 1}..{sample_indices[-1] + 1}")
    print(f"  task_num           = {int(args.task_num)}")
    print(f"  window_sizes       = {window_sizes}")
    print(f"  output_root        = {output_root}")
    print(f"  summary_csv        = {summary_csv}")
    print(f"  collision_summary  = {collision_summary_csv}")
    print(f"  per-run logs       = {'disabled' if args.no_logs else log_root}")
    print(f"  run_timeout_s      = {float(args.run_timeout_s):.3g}")
    print(f"  launch args        = {extra_launch_args}")

    _write_all_summaries(
        summary_csv=summary_csv,
        collision_summary_csv=collision_summary_csv,
        sample_indices=sample_indices,
        window_sizes=window_sizes,
        totals_by_ws=totals_by_ws,
        collisions_by_ws=collisions_by_ws,
    )

    for sample_index in sample_indices:
        for ws in window_sizes:
            completed += 1
            data_id = int(sample_index) + 1
            output_csv = run_csv_root / f"ws_{int(ws):02d}" / f"task_{data_id:03d}.csv"
            log_file = None if args.no_logs else log_root / f"ws_{int(ws):02d}_task_{data_id:03d}.log"

            print(
                f"\n[batch] {completed}/{total_runs} START "
                f"@ {_now_str()} | ws={int(ws)} task={data_id}"
            )

            if output_csv.exists() and not args.force:
                try:
                    metrics = _read_run_metrics(output_csv)
                    totals_by_ws[int(ws)][int(sample_index)] = metrics.total_execution_time_s
                    collisions_by_ws[int(ws)][int(sample_index)] = (
                        metrics.self_collision_segment_count
                    )
                    print(
                        f"[batch] reuse existing CSV: {output_csv} "
                        f"total={metrics.total_execution_time_s:.12g} "
                        f"self_collision_segments={metrics.self_collision_segment_count}"
                    )
                    _write_all_summaries(
                        summary_csv=summary_csv,
                        collision_summary_csv=collision_summary_csv,
                        sample_indices=sample_indices,
                        window_sizes=window_sizes,
                        totals_by_ws=totals_by_ws,
                        collisions_by_ws=collisions_by_ws,
                    )
                    continue
                except Exception as exc:
                    print(f"[batch] existing CSV is not usable, rerunning: {exc}")

            rc = _run_one_launch(
                pkg=str(args.pkg),
                launch_file=str(args.launch),
                dataset_path=dataset_path,
                output_csv=output_csv,
                log_file=log_file,
                sample_index=int(sample_index),
                task_num=int(args.task_num),
                window_size=int(ws),
                extra_launch_args=extra_launch_args,
                timeout_s=float(args.run_timeout_s),
                dry_run=bool(args.dry_run),
            )
            if rc != 0:
                message = (
                    f"[batch][ERROR] ros2 launch failed with returncode={rc} "
                    f"for ws={int(ws)} task={data_id}"
                )
                print(message, file=sys.stderr)
                if log_file is not None:
                    print(f"[batch][ERROR] log: {log_file}", file=sys.stderr)
                if not args.keep_going:
                    _write_all_summaries(
                        summary_csv=summary_csv,
                        collision_summary_csv=collision_summary_csv,
                        sample_indices=sample_indices,
                        window_sizes=window_sizes,
                        totals_by_ws=totals_by_ws,
                        collisions_by_ws=collisions_by_ws,
                    )
                    return rc
                _write_all_summaries(
                    summary_csv=summary_csv,
                    collision_summary_csv=collision_summary_csv,
                    sample_indices=sample_indices,
                    window_sizes=window_sizes,
                    totals_by_ws=totals_by_ws,
                    collisions_by_ws=collisions_by_ws,
                )
                continue

            if args.dry_run:
                continue

            try:
                metrics = _read_run_metrics(output_csv)
                totals_by_ws[int(ws)][int(sample_index)] = metrics.total_execution_time_s
                collisions_by_ws[int(ws)][int(sample_index)] = (
                    metrics.self_collision_segment_count
                )
                print(
                    f"[batch] {completed}/{total_runs} DONE "
                    f"@ {_now_str()} | ws={int(ws)} task={data_id} "
                    f"total={metrics.total_execution_time_s:.12g} "
                    f"self_collision_segments={metrics.self_collision_segment_count}"
                )
            except Exception as exc:
                print(
                    f"[batch][ERROR] failed to parse {output_csv}: {exc}",
                    file=sys.stderr,
                )
                if not args.keep_going:
                    return 1
            finally:
                _write_all_summaries(
                    summary_csv=summary_csv,
                    collision_summary_csv=collision_summary_csv,
                    sample_indices=sample_indices,
                    window_sizes=window_sizes,
                    totals_by_ws=totals_by_ws,
                    collisions_by_ws=collisions_by_ws,
                )

    print(f"\n[batch] summary CSV written: {summary_csv}")
    print(f"[batch] collision summary CSV written: {collision_summary_csv}")
    print("[batch] all done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
