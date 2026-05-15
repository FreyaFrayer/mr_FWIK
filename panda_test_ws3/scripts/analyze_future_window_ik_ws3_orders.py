#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Analyze chosen IK ids by single-step trapezoid-time rank.

Input CSV columns:

    sample_id,start_task_point_id,future1_id,...,futureN_id

For each sliding-window row, the script ranks all candidate IK solutions for the
next task point by trapezoidal segment time from the current configuration, then
records the rank/order of the selected candidate for each future column,
updating the current configuration to the previously selected IK.
"""

from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np


def _ensure_local_package_importable() -> None:
    package_src = Path(__file__).resolve().parents[1] / "src" / "future_window_ik"
    if package_src.exists():
        sys.path.insert(0, str(package_src))


_ensure_local_package_importable()

from future_window_ik.dataset import TaskPointDataset  # noqa: E402


_PANDA_JOINT_NAMES = [
    "panda_joint1",
    "panda_joint2",
    "panda_joint3",
    "panda_joint4",
    "panda_joint5",
    "panda_joint6",
    "panda_joint7",
]

_FALLBACK_PANDA_DYNAMICS = {
    "panda_joint1": (2.1750, 3.75),
    "panda_joint2": (2.1750, 1.875),
    "panda_joint3": (2.1750, 2.5),
    "panda_joint4": (2.1750, 3.125),
    "panda_joint5": (2.6100, 3.75),
    "panda_joint6": (2.6100, 5.0),
    "panda_joint7": (2.6100, 5.0),
}


@dataclass(frozen=True)
class SelectedIdsRow:
    sample_id: int
    start_task_point_id: int
    future_ids: tuple[int, ...]


@dataclass(frozen=True)
class OrderRow:
    sample_id: int
    start_task_point_id: int
    future_orders: tuple[int, ...]


class IKSolutionH5:
    dataset_name = "ik_solutions"

    def __init__(self, path: str | Path, *, num_solutions: int = 0) -> None:
        try:
            import h5py  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "This script requires h5py. Run it from the ROS/colcon Python "
                "environment for future_window_ik or install h5py."
            ) from exc

        self.path = Path(path).expanduser().resolve()
        if not self.path.exists():
            raise FileNotFoundError(str(self.path))
        self._h5 = h5py.File(str(self.path), "r")
        if self.dataset_name not in self._h5:
            raise KeyError(f"{self.path} has no /{self.dataset_name} dataset")
        self._dataset = self._h5[self.dataset_name]
        if len(self._dataset.shape) != 4:
            raise ValueError(
                f"/{self.dataset_name} must have shape "
                "(num_samples, num_task_points, num_solutions, dof), "
                f"got {self._dataset.shape}"
            )
        if int(self._dataset.shape[3]) != 7:
            raise ValueError(f"/{self.dataset_name} last dimension must be 7")

        available = int(self._dataset.shape[2])
        requested = int(num_solutions)
        self.num_solutions = available if requested <= 0 else requested
        if self.num_solutions > available:
            raise ValueError(
                f"num_solutions={self.num_solutions} exceeds database solutions={available}"
            )
        self.index_base = int(self._dataset.attrs.get("index_base", 0))

    def close(self) -> None:
        self._h5.close()

    def __enter__(self) -> "IKSolutionH5":
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    @property
    def sample_count(self) -> int:
        return int(self._dataset.shape[0])

    @property
    def task_point_count(self) -> int:
        return int(self._dataset.shape[1])

    def candidates(self, sample_index: int, task_point_index: int) -> np.ndarray:
        self._check_index(sample_index, task_point_index)
        return np.asarray(
            self._dataset[
                int(sample_index),
                int(task_point_index),
                : self.num_solutions,
                :,
            ],
            dtype=float,
        )

    def candidate(self, sample_index: int, task_point_index: int, candidate_id: int) -> np.ndarray:
        candidate_index = int(candidate_id) - int(self.index_base)
        if candidate_index < 0 or candidate_index >= self.num_solutions:
            raise IndexError(
                f"candidate_id={candidate_id} maps to index={candidate_index}, "
                f"outside [0, {self.num_solutions})"
            )
        candidates = self.candidates(sample_index, task_point_index)
        q = np.asarray(candidates[candidate_index, :], dtype=float)
        if not np.all(np.isfinite(q)):
            raise ValueError(
                "selected candidate is not finite: "
                f"sample_index={sample_index} task_point_index={task_point_index} "
                f"candidate_id={candidate_id}"
            )
        return q

    def _check_index(self, sample_index: int, task_point_index: int) -> None:
        if int(sample_index) < 0 or int(sample_index) >= self.sample_count:
            raise IndexError(f"sample_index={sample_index} outside [0, {self.sample_count})")
        if int(task_point_index) < 0 or int(task_point_index) >= self.task_point_count:
            raise IndexError(
                f"task_point_index={task_point_index} outside [0, {self.task_point_count})"
            )


def _default_joint_limits_yaml() -> Path:
    return (
        Path(__file__).resolve().parents[1]
        / "src"
        / "moveit_resources"
        / "panda_moveit_config"
        / "config"
        / "joint_limits.yaml"
    )


def _load_joint_dynamics(
    path: str | Path,
    *,
    joint_names: Sequence[str],
) -> tuple[np.ndarray, np.ndarray]:
    yaml_path = Path(path).expanduser().resolve()
    if not yaml_path.exists():
        raise FileNotFoundError(str(yaml_path))

    try:
        import yaml  # type: ignore[import-not-found]
        with yaml_path.open("r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle) or {}
    except ImportError:
        data = _load_joint_limits_simple_yaml(yaml_path)

    raw_limits = data.get("joint_limits", {})
    if not isinstance(raw_limits, Mapping):
        raise ValueError(f"{yaml_path} has no mapping at key 'joint_limits'")

    max_velocities: list[float] = []
    max_accelerations: list[float] = []
    for index, joint_name_raw in enumerate(joint_names):
        joint_name = str(joint_name_raw)
        fallback_name = _PANDA_JOINT_NAMES[index]
        fallback_velocity, fallback_acceleration = _FALLBACK_PANDA_DYNAMICS[fallback_name]
        values = raw_limits.get(joint_name, {})
        if not isinstance(values, Mapping):
            values = {}
        max_velocities.append(
            _positive_float(
                values.get("max_velocity"),
                fallback=fallback_velocity,
                name=f"{joint_name}.max_velocity",
            )
        )
        max_accelerations.append(
            _positive_float(
                values.get("max_acceleration"),
                fallback=fallback_acceleration,
                name=f"{joint_name}.max_acceleration",
            )
        )

    return (
        np.asarray(max_velocities, dtype=float),
        np.asarray(max_accelerations, dtype=float),
    )


def _load_joint_limits_simple_yaml(path: Path) -> dict[str, dict[str, dict[str, float | bool]]]:
    """Parse the simple joint_limits.yaml layout used by this workspace."""

    joint_limits: dict[str, dict[str, float | bool]] = {}
    in_joint_limits = False
    current_joint: str | None = None

    with path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.split("#", 1)[0].rstrip()
            if not line.strip():
                continue
            stripped = line.strip()
            indent = len(line) - len(line.lstrip(" "))

            if indent == 0:
                in_joint_limits = stripped == "joint_limits:"
                current_joint = None
                continue
            if not in_joint_limits:
                continue
            if indent == 2 and stripped.endswith(":"):
                current_joint = stripped[:-1].strip()
                joint_limits[current_joint] = {}
                continue
            if indent >= 4 and current_joint is not None and ":" in stripped:
                key, raw_value = [part.strip() for part in stripped.split(":", 1)]
                joint_limits[current_joint][key] = _parse_simple_yaml_scalar(raw_value)

    return {"joint_limits": joint_limits}


def _parse_simple_yaml_scalar(value: str) -> float | bool | str:
    lowered = str(value).strip().lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    try:
        return float(value)
    except ValueError:
        return value


def _positive_float(value: object, *, fallback: float, name: str) -> float:
    if value is None:
        return float(fallback)
    out = float(value)
    if not np.isfinite(out) or out <= 0.0:
        raise ValueError(f"{name} must be positive and finite, got {value!r}")
    return out


def _trapezoid_times_from_current(
    current_q: Sequence[float],
    candidates: np.ndarray,
    max_velocity: Sequence[float],
    max_acceleration: Sequence[float],
) -> np.ndarray:
    current = np.asarray(current_q, dtype=float).reshape((1, -1))
    candidates = np.asarray(candidates, dtype=float)
    if candidates.ndim != 2:
        raise ValueError(f"candidates must be 2D, got shape={candidates.shape}")
    if candidates.shape[1] != current.shape[1]:
        raise ValueError(f"dof mismatch: current={current.shape}, candidates={candidates.shape}")

    vmax = np.maximum(np.asarray(max_velocity, dtype=float).reshape((1, -1)), 1e-9)
    amax = np.maximum(np.asarray(max_acceleration, dtype=float).reshape((1, -1)), 1e-9)
    dq = np.abs(candidates - current)
    dcrit = (vmax * vmax) / amax
    t_tri = 2.0 * np.sqrt(dq / amax)
    t_trap = (dq / vmax) + (vmax / amax)
    times = np.max(np.where(dq <= dcrit, t_tri, t_trap), axis=1)
    times[~np.all(np.isfinite(candidates), axis=1)] = np.inf
    return np.asarray(times, dtype=float)


def _candidate_order(
    *,
    current_q: Sequence[float],
    candidates: np.ndarray,
    selected_id: int,
    candidate_id_base: int,
    order_base: int,
    max_velocity: Sequence[float],
    max_acceleration: Sequence[float],
) -> int:
    selected_index = int(selected_id) - int(candidate_id_base)
    if selected_index < 0 or selected_index >= int(candidates.shape[0]):
        raise IndexError(
            f"selected_id={selected_id} maps to index={selected_index}, "
            f"outside candidates shape={candidates.shape}"
        )
    if not np.all(np.isfinite(candidates[selected_index, :])):
        raise ValueError(f"selected_id={selected_id} points to a non-finite IK candidate")

    times = _trapezoid_times_from_current(
        current_q,
        candidates,
        max_velocity,
        max_acceleration,
    )
    sorted_indices = np.argsort(times, kind="mergesort")
    matches = np.flatnonzero(sorted_indices == selected_index)
    if matches.size != 1:
        raise RuntimeError(f"could not rank selected_id={selected_id}")
    return int(matches[0]) + int(order_base)


def _future_id_fieldnames(window_size: int) -> list[str]:
    return [f"future{index}_id" for index in range(1, int(window_size) + 1)]


def _future_order_fieldnames(window_size: int) -> list[str]:
    return [f"future{index}_order" for index in range(1, int(window_size) + 1)]


def _infer_window_size(fieldnames: Sequence[str] | None) -> int:
    names = set(fieldnames or [])
    window_size = 0
    while f"future{window_size + 1}_id" in names:
        window_size += 1
    if window_size <= 0:
        raise ValueError("selected-id CSV has no future*_id columns")
    return window_size


def _read_selected_rows(path: Path, *, window_size: int) -> tuple[int, list[SelectedIdsRow]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        requested_window_size = int(window_size)
        if requested_window_size < 0:
            raise ValueError(f"window_size must be non-negative, got {requested_window_size}")
        resolved_window_size = (
            _infer_window_size(reader.fieldnames)
            if requested_window_size == 0
            else requested_window_size
        )
        required = {
            "sample_id",
            "start_task_point_id",
            *_future_id_fieldnames(resolved_window_size),
        }
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path} missing required columns: {sorted(missing)}")
        rows = [
            SelectedIdsRow(
                sample_id=int(row["sample_id"]),
                start_task_point_id=int(row["start_task_point_id"]),
                future_ids=tuple(
                    int(row[field]) for field in _future_id_fieldnames(resolved_window_size)
                ),
            )
            for row in reader
        ]
        return resolved_window_size, rows


def _write_order_rows(path: Path, rows: Sequence[OrderRow], *, window_size: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    order_fields = _future_order_fieldnames(window_size)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["sample_id", "start_task_point_id", *order_fields],
        )
        writer.writeheader()
        for row in rows:
            if len(row.future_orders) != int(window_size):
                raise ValueError(
                    f"row future order count {len(row.future_orders)} does not match "
                    f"window_size={int(window_size)}"
                )
            output = {
                "sample_id": int(row.sample_id),
                "start_task_point_id": int(row.start_task_point_id),
            }
            output.update(
                {
                    field: int(value)
                    for field, value in zip(order_fields, row.future_orders)
                }
            )
            writer.writerow(output)


def _analyze_rows(
    *,
    selected_rows: Sequence[SelectedIdsRow],
    dataset: TaskPointDataset,
    ik_db: IKSolutionH5,
    window_size: int,
    sample_id_base: int,
    candidate_id_base: int,
    order_base: int,
    max_velocity: Sequence[float],
    max_acceleration: Sequence[float],
    validate_chain: bool,
) -> list[OrderRow]:
    window_size = int(window_size)
    if window_size <= 0:
        raise ValueError(f"window_size must be positive, got {window_size}")
    out: list[OrderRow] = []
    last_sample_id: int | None = None
    task_point_index = 0
    previous_future1_id: int | None = None

    for input_index, row in enumerate(selected_rows, start=1):
        if row.sample_id != last_sample_id:
            last_sample_id = int(row.sample_id)
            task_point_index = 0
            previous_future1_id = None

        if validate_chain and previous_future1_id is not None:
            if int(row.start_task_point_id) != int(previous_future1_id):
                raise ValueError(
                    "selected id CSV chain is inconsistent at input row "
                    f"{input_index}: start_task_point_id={row.start_task_point_id}, "
                    f"previous future1_id={previous_future1_id}"
                )

        sample_index = int(row.sample_id) - int(sample_id_base)
        if len(row.future_ids) != window_size:
            raise ValueError(
                f"input row {input_index} has {len(row.future_ids)} future ids, "
                f"expected window_size={window_size}"
            )
        if task_point_index + window_size > ik_db.task_point_count:
            raise IndexError(
                f"window starting at task_point_index={task_point_index} exceeds "
                f"IK database task_point_count={ik_db.task_point_count}"
            )

        if task_point_index == 0:
            current_q = dataset.initial_joint_positions(sample_index)
        else:
            current_q = ik_db.candidate(
                sample_index,
                task_point_index - 1,
                row.start_task_point_id,
            )

        future_ids = [int(value) for value in row.future_ids]
        orders: list[int] = []
        for offset, future_id in enumerate(future_ids):
            target_task_point_index = task_point_index + offset
            candidates = ik_db.candidates(sample_index, target_task_point_index)
            order = _candidate_order(
                current_q=current_q,
                candidates=candidates,
                selected_id=future_id,
                candidate_id_base=candidate_id_base,
                order_base=order_base,
                max_velocity=max_velocity,
                max_acceleration=max_acceleration,
            )
            orders.append(int(order))
            current_q = ik_db.candidate(sample_index, target_task_point_index, future_id)

        out.append(
            OrderRow(
                sample_id=int(row.sample_id),
                start_task_point_id=int(row.start_task_point_id),
                future_orders=tuple(int(value) for value in orders),
            )
        )
        previous_future1_id = int(row.future_ids[0])
        task_point_index += 1

    return out


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Rank selected sliding-window IK ids by trapezoidal motion time "
            "against all candidates for each next task point."
        )
    )
    parser.add_argument(
        "--window-size",
        type=int,
        default=0,
        help=(
            "Sliding window size represented by future*_id columns. "
            "0 infers it from the input CSV."
        ),
    )
    parser.add_argument(
        "--selected-ids-csv",
        default="future_window_ik_ws3_selected_ids.csv",
        help="Input CSV with sample_id,start_task_point_id,future1_id,...,futureN_id.",
    )
    parser.add_argument("--dataset-path", default="task_point_dataset_200.h5")
    parser.add_argument("--ik-solutions-h5", default="ik_solutions_200.h5")
    parser.add_argument(
        "--output-csv",
        default="",
        help=(
            "Output CSV path. Empty means "
            "future_window_ik_ws{window_size}_selected_orders.csv."
        ),
    )
    parser.add_argument(
        "--joint-limits-yaml",
        default=str(_default_joint_limits_yaml()),
        help="MoveIt joint_limits.yaml used to read max_velocity/max_acceleration.",
    )
    parser.add_argument(
        "--num-solutions",
        type=int,
        default=200,
        help="Number of candidate slots to rank. 0 means all slots in /ik_solutions.",
    )
    parser.add_argument(
        "--sample-id-base",
        type=int,
        default=1,
        help="sample_id base in the selected-id CSV. Default 1 maps sample_id=1 to HDF5 index 0.",
    )
    parser.add_argument(
        "--candidate-id-base",
        choices=("auto", "0", "1"),
        default="auto",
        help="Candidate id base used in selected-id CSV. auto reads /ik_solutions.attrs['index_base'].",
    )
    parser.add_argument(
        "--order-base",
        type=int,
        default=1,
        help="Rank base written to output. Default 1 means fastest candidate has order 1.",
    )
    parser.add_argument(
        "--no-validate-chain",
        action="store_true",
        help="Do not require each row's start_task_point_id to equal the previous row's future1_id.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)

    selected_csv = Path(args.selected_ids_csv).expanduser()
    window_size, selected_rows = _read_selected_rows(
        selected_csv,
        window_size=int(args.window_size),
    )
    output_csv_raw = str(args.output_csv).strip()
    if not output_csv_raw:
        output_csv_raw = f"future_window_ik_ws{window_size}_selected_orders.csv"
    output_csv = Path(output_csv_raw).expanduser()

    with TaskPointDataset(args.dataset_path) as dataset, IKSolutionH5(
        args.ik_solutions_h5,
        num_solutions=int(args.num_solutions),
    ) as ik_db:
        if dataset.sample_count != ik_db.sample_count:
            raise ValueError(
                f"sample count mismatch: dataset={dataset.sample_count}, "
                f"ik_database={ik_db.sample_count}"
            )
        joint_names = dataset.joint_names or list(_PANDA_JOINT_NAMES)
        if len(joint_names) != 7:
            raise ValueError(f"expected 7 Panda joint names, got {len(joint_names)}")
        max_velocity, max_acceleration = _load_joint_dynamics(
            args.joint_limits_yaml,
            joint_names=joint_names,
        )
        candidate_id_base = (
            int(ik_db.index_base)
            if str(args.candidate_id_base) == "auto"
            else int(args.candidate_id_base)
        )

        print(
            "[orders] "
            f"selected={selected_csv} dataset={args.dataset_path} "
            f"ik_database={args.ik_solutions_h5} rows={len(selected_rows)} "
            f"window_size={window_size} "
            f"num_solutions={ik_db.num_solutions} "
            f"candidate_id_base={candidate_id_base} order_base={int(args.order_base)}"
        )
        order_rows = _analyze_rows(
            selected_rows=selected_rows,
            dataset=dataset,
            ik_db=ik_db,
            window_size=window_size,
            sample_id_base=int(args.sample_id_base),
            candidate_id_base=candidate_id_base,
            order_base=int(args.order_base),
            max_velocity=max_velocity,
            max_acceleration=max_acceleration,
            validate_chain=not bool(args.no_validate_chain),
        )

    _write_order_rows(output_csv, order_rows, window_size=window_size)
    print(f"[orders] wrote {output_csv} rows={len(order_rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
