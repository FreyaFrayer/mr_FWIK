#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Batch runner for mcc_performance.launch.py.

Default experiment:
  - samples/data ids: 1..200 from ../task_point_dataset.h5
  - task_num: 20 task points per sample

The script runs one ROS 2 launch per sample, parses that run's performance CSV,
and writes a checkpointed aggregate CSV:

    sample_id,1,2,...,200
    total_replan_count,<count>,<count>,...
    ...
    successful_execution_time_avg_s,<time>,<time>,...
"""

from __future__ import annotations

import argparse
import csv
import math
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, Sequence


SUMMARY_METRIC_ROWS = [
    "total_replan_count",
    "replan_segment_count",
    "failed_segment_count",
    "successful_segment_count",
    "total_find_time_s",
    "successful_execution_time_sum_s",
    "successful_execution_time_avg_s",
    "total_execution_time_s",
]


def _now_str() -> str:
    return datetime.now().astimezone().isoformat(sep=" ", timespec="seconds")


def _ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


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


def _read_sample_metrics(csv_path: Path) -> Dict[str, float]:
    with csv_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"No rows in {csv_path}")

    metrics = _metrics_from_rows(rows)
    detail_csv = csv_path.with_name(f"{csv_path.stem}_segments.csv")
    if detail_csv.exists():
        with detail_csv.open(newline="", encoding="utf-8") as handle:
            detail_rows = list(csv.DictReader(handle))
        detail_metrics = _metrics_from_rows(detail_rows)
        for key, value in detail_metrics.items():
            metrics[key] = value

    if "total_execution_time_s" not in metrics:
        if "successful_execution_time_sum_s" in metrics:
            metrics["total_execution_time_s"] = metrics["successful_execution_time_sum_s"]
        else:
            raise ValueError(
                f"No total_execution_time_s or successful_execution_time_sum_s in {csv_path}"
            )
    if "successful_execution_time_sum_s" not in metrics:
        metrics["successful_execution_time_sum_s"] = metrics["total_execution_time_s"]
    if (
        "successful_execution_time_avg_s" not in metrics
        and metrics.get("successful_segment_count", 0.0) > 0.0
    ):
        metrics["successful_execution_time_avg_s"] = (
            metrics["successful_execution_time_sum_s"] / metrics["successful_segment_count"]
        )

    for key in ("total_replan_count", "replan_segment_count"):
        metrics.setdefault(key, 0.0)
    return metrics


def _metrics_from_rows(rows: Sequence[dict[str, str]]) -> Dict[str, float]:
    if not rows:
        return {}

    if any("task_point_index" in row for row in rows):
        return _metrics_from_segment_rows(rows)

    row = rows[-1]
    metrics: Dict[str, float] = {}
    _copy_metric(row, metrics, "total_replan_count")
    _copy_metric(row, metrics, "replan_segment_count")
    _copy_metric(row, metrics, "failed_segment_count")
    _copy_metric(row, metrics, "successful_segment_count")
    _copy_metric(row, metrics, "successful_execution_time_sum_s")
    _copy_metric(row, metrics, "successful_execution_time_avg_s")
    _copy_metric(row, metrics, "total_execution_time_s")

    if "failed_segment_count" not in metrics:
        ik_failures = _first_finite(row, ("ik_failure_count",))
        planning_failures = _first_finite(row, ("planning_failure_count",))
        if ik_failures is not None or planning_failures is not None:
            metrics["failed_segment_count"] = float(ik_failures or 0.0) + float(
                planning_failures or 0.0
            )

    total_find = _first_finite(row, ("total_find_time_s", "ik_time_sum_s", "find_time_sum_s"))
    if total_find is not None:
        metrics["total_find_time_s"] = float(total_find)

    if "successful_execution_time_sum_s" not in metrics and "total_execution_time_s" in metrics:
        metrics["successful_execution_time_sum_s"] = metrics["total_execution_time_s"]
    if "successful_segment_count" not in metrics:
        num_points = _first_finite(row, ("num_points",))
        failed = metrics.get("failed_segment_count")
        if num_points is not None and failed is not None:
            metrics["successful_segment_count"] = max(0.0, float(num_points) - float(failed))
    if (
        "successful_execution_time_avg_s" not in metrics
        and metrics.get("successful_segment_count", 0.0) > 0.0
        and "successful_execution_time_sum_s" in metrics
    ):
        metrics["successful_execution_time_avg_s"] = (
            metrics["successful_execution_time_sum_s"] / metrics["successful_segment_count"]
        )
    return metrics


def _metrics_from_segment_rows(rows: Sequence[dict[str, str]]) -> Dict[str, float]:
    total_replan_count = 0.0
    replan_segment_count = 0.0
    failed_segment_count = 0.0
    successful_segment_count = 0.0
    total_find_time_s = 0.0
    successful_execution_time_sum_s = 0.0

    for row in rows:
        execution_status = str(row.get("execution_status", "")).strip().lower()
        execution_time = _first_finite(row, ("execution_time_s",))
        if execution_time is not None and execution_status in {"", "ok", "success"}:
            successful_segment_count += 1.0
            successful_execution_time_sum_s += float(execution_time)
        else:
            failed_segment_count += 1.0

        replan_count = _first_finite(row, ("replan_count",))
        if replan_count is not None:
            total_replan_count += float(replan_count)
            if float(replan_count) > 0.0:
                replan_segment_count += 1.0

        find_time = _first_finite(row, ("ik_time_s", "find_time_s", "calculation_time_s"))
        if find_time is not None:
            total_find_time_s += float(find_time)

    metrics = {
        "total_replan_count": total_replan_count,
        "replan_segment_count": replan_segment_count,
        "failed_segment_count": failed_segment_count,
        "successful_segment_count": successful_segment_count,
        "total_find_time_s": total_find_time_s,
        "successful_execution_time_sum_s": successful_execution_time_sum_s,
        "total_execution_time_s": successful_execution_time_sum_s,
    }
    if successful_segment_count > 0.0:
        metrics["successful_execution_time_avg_s"] = (
            successful_execution_time_sum_s / successful_segment_count
        )
    return metrics


def _copy_metric(row: dict[str, str], metrics: Dict[str, float], key: str) -> None:
    value = _first_finite(row, (key,))
    if value is not None:
        metrics[key] = float(value)


def _first_finite(row: dict[str, str], keys: Sequence[str]) -> float | None:
    for key in keys:
        raw = str(row.get(key, "")).strip()
        if not raw:
            continue
        try:
            value = float(raw)
        except Exception:
            continue
        if math.isfinite(value):
            return float(value)
    return None


def _write_summary_csv(
    *,
    summary_csv: Path,
    sample_indices: Sequence[int],
    metrics_by_sample: Dict[int, Dict[str, float]],
) -> None:
    _ensure_dir(summary_csv.parent)
    data_ids = [int(index) + 1 for index in sample_indices]

    with summary_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sample_id", *[str(data_id) for data_id in data_ids]])
        for metric_name in SUMMARY_METRIC_ROWS:
            writer.writerow(
                [
                    metric_name,
                    *[
                        _format_float(
                            metrics_by_sample.get(int(sample_index), {}).get(metric_name, "")
                        )
                        for sample_index in sample_indices
                    ],
                ]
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
    mode: str,
    extra_launch_args: Sequence[str],
    dry_run: bool,
) -> int:
    cmd = [
        "ros2",
        "launch",
        str(pkg),
        str(launch_file),
        f"dataset_path:={str(dataset_path)}",
        f"output_csv:={str(output_csv)}",
        f"sample_start_index:={int(sample_index)}",
    ]
    if "pilz_summary" in str(launch_file):
        cmd.extend([f"num_points:={int(task_num)}", "num_sample:=1"])
    else:
        cmd.extend([f"task_num:={int(task_num)}", "sample_limit:=1"])
    if str(mode).strip():
        cmd.append(f"mode:={str(mode).strip()}")
    cmd.extend(str(arg) for arg in extra_launch_args if str(arg).strip())

    print(f"[batch] command: {' '.join(cmd)}")
    if dry_run:
        return 0

    _ensure_dir(output_csv.parent)
    if log_file is None:
        proc = subprocess.run(cmd)
        return int(proc.returncode)

    _ensure_dir(log_file.parent)
    with log_file.open("w", encoding="utf-8") as handle:
        proc = subprocess.run(cmd, stdout=handle, stderr=subprocess.STDOUT)
    return int(proc.returncode)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run mcc_performance.launch.py for every selected dataset sample, "
            "then aggregate total execution time into one CSV table."
        )
    )
    parser.add_argument("--pkg", default="mcc_performance", help="ROS 2 package name.")
    parser.add_argument(
        "--launch",
        default="mcc_performance.launch.py",
        help="Launch file name.",
    )
    parser.add_argument(
        "--dataset-path",
        default="../task_point_dataset.h5",
        help="HDF5 dataset path. Default is correct when running from MCC/.",
    )
    parser.add_argument("--task-num", type=int, default=20, help="Task points per sample.")
    parser.add_argument(
        "--mode",
        choices=("simple", "retry", "nearest"),
        default="",
        help=(
            "Forward MCC Pilz mode to launch as mode:=<value>. "
            "Use with mcc_pilz_summary_performance.launch.py."
        ),
    )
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
        "--output-root",
        default="batch_mcc_performance",
        help="Directory for per-run CSV, logs, and aggregate CSV.",
    )
    parser.add_argument(
        "--summary-csv",
        default="",
        help="Aggregate CSV path. Defaults to <output-root>/execution_time_summary.csv.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rerun even when a per-run CSV already exists and can be parsed.",
    )
    parser.add_argument(
        "--keep-going",
        action="store_true",
        help="Continue after a failed run and leave that sample blank.",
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
        "--extra",
        default="",
        help="Extra launch args appended verbatim, e.g. 'planning_time:=5.0'.",
    )
    parser.add_argument(
        "launch_args",
        nargs=argparse.REMAINDER,
        help="Extra launch args after '--', e.g. -- planning_time:=5.0.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)

    task_num = int(args.task_num)
    if task_num <= 0:
        print(f"[batch][ERROR] task-num must be positive, got {task_num}", file=sys.stderr)
        return 2
    if task_num > 50:
        print(f"[batch][ERROR] task-num must be <= 50, got {task_num}", file=sys.stderr)
        return 2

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

    output_root = Path(args.output_root).expanduser().resolve()
    run_csv_root = output_root / "run_csv"
    log_root = output_root / "logs"
    summary_csv = (
        Path(args.summary_csv).expanduser().resolve()
        if str(args.summary_csv).strip()
        else output_root / "execution_time_summary.csv"
    )

    extra_launch_args = [part for part in str(args.extra).split() if part.strip()]
    extra_launch_args.extend(part for part in args.launch_args if part != "--")

    metrics_by_sample: Dict[int, Dict[str, float]] = {}
    total_runs = len(sample_indices)
    completed = 0

    print("[batch] settings")
    print(f"  dataset_path       = {dataset_path}")
    print(f"  samples            = {sample_indices[0] + 1}..{sample_indices[-1] + 1}")
    print(f"  task_num           = {task_num}")
    print(f"  output_root        = {output_root}")
    print(f"  summary_csv        = {summary_csv}")
    print(f"  per-run logs       = {'disabled' if args.no_logs else log_root}")
    if str(args.mode).strip():
        print(f"  mode               = {args.mode}")
    if extra_launch_args:
        print(f"  extra launch args  = {extra_launch_args}")

    _write_summary_csv(
        summary_csv=summary_csv,
        sample_indices=sample_indices,
        metrics_by_sample=metrics_by_sample,
    )

    for sample_index in sample_indices:
        completed += 1
        data_id = int(sample_index) + 1
        output_csv = run_csv_root / f"task_{data_id:03d}.csv"
        log_file = None if args.no_logs else log_root / f"task_{data_id:03d}.log"

        print(f"\n[batch] {completed}/{total_runs} START @ {_now_str()} | task={data_id}")

        if output_csv.exists() and not args.force:
            try:
                sample_metrics = _read_sample_metrics(output_csv)
                metrics_by_sample[int(sample_index)] = sample_metrics
                print(
                    f"[batch] reuse existing CSV: {output_csv} "
                    f"success_total={sample_metrics.get('successful_execution_time_sum_s', math.nan):.12g} "
                    f"replans={sample_metrics.get('total_replan_count', 0):.12g} "
                    f"failed_segments={sample_metrics.get('failed_segment_count', math.nan):.12g}"
                )
                _write_summary_csv(
                    summary_csv=summary_csv,
                    sample_indices=sample_indices,
                    metrics_by_sample=metrics_by_sample,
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
            task_num=task_num,
            mode=str(args.mode),
            extra_launch_args=extra_launch_args,
            dry_run=bool(args.dry_run),
        )
        if rc != 0:
            message = f"[batch][ERROR] ros2 launch failed with returncode={rc} for task={data_id}"
            print(message, file=sys.stderr)
            if log_file is not None:
                print(f"[batch][ERROR] log: {log_file}", file=sys.stderr)
            if not args.keep_going:
                _write_summary_csv(
                    summary_csv=summary_csv,
                    sample_indices=sample_indices,
                    metrics_by_sample=metrics_by_sample,
                )
                return rc
            continue

        if args.dry_run:
            continue

        try:
            sample_metrics = _read_sample_metrics(output_csv)
            metrics_by_sample[int(sample_index)] = sample_metrics
            print(
                f"[batch] {completed}/{total_runs} DONE @ {_now_str()} | task={data_id} "
                f"success_total={sample_metrics.get('successful_execution_time_sum_s', math.nan):.12g} "
                f"success_avg={sample_metrics.get('successful_execution_time_avg_s', math.nan):.12g} "
                f"replans={sample_metrics.get('total_replan_count', 0):.12g} "
                f"failed_segments={sample_metrics.get('failed_segment_count', math.nan):.12g}"
            )
        except Exception as exc:
            print(f"[batch][ERROR] failed to parse {output_csv}: {exc}", file=sys.stderr)
            if not args.keep_going:
                return 1
        finally:
            _write_summary_csv(
                summary_csv=summary_csv,
                sample_indices=sample_indices,
                metrics_by_sample=metrics_by_sample,
            )

    print(f"\n[batch] summary CSV written: {summary_csv}")
    print("[batch] all done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
