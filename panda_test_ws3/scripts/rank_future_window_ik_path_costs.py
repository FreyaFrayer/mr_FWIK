#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Rank the top-k trapezoid-time IK paths for every sliding window.

For each sample and each full window, this script builds the same layered IK
graph as the offline selector. Instead of keeping only the best path, it keeps
the lowest-cost paths by total rest-to-rest trapezoid segment time inside the
window and writes:

    sample_id,start_task_point_id,path_rank,future1_id,...,futureN_id

The sliding chain advances with the rank-1 path's future1 solution, matching the
existing selected-id CSV semantics.
"""

from __future__ import annotations

import argparse
import csv
import heapq
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np


def _ensure_local_imports() -> None:
    root = Path(__file__).resolve().parents[1]
    package_src = root / "src" / "future_window_ik"
    script_dir = Path(__file__).resolve().parent
    for path in (package_src, script_dir):
        if path.exists():
            sys.path.insert(0, str(path))


_ensure_local_imports()

from future_window_ik.dataset import TaskPointDataset  # noqa: E402
from future_window_ik.time_model import trapezoid_segment_time_matrix_s  # noqa: E402
from future_window_ik.types import CandidateLayer, FutureWindowIKConfig, IKSolution, TaskPoint  # noqa: E402
from select_future_window_ik_ws3_from_database import (  # noqa: E402
    DEFAULT_WINDOW_SIZE,
    DatabaseFutureWindowIK,
    IKSolutionDatabase,
    _candidate_id,
    _make_offline_panda_context,
    _parse_start_q,
    _resolve_task_num,
    _sample_points,
)


DEFAULT_PATH_COUNT = 10


@dataclass(frozen=True)
class _PathEntry:
    cost: float
    indices: tuple[int, ...]


@dataclass(frozen=True)
class PathRankRow:
    sample_id: int
    start_task_point_id: int
    path_rank: int
    future_ids: tuple[int, ...]


def _path_sort_key(entry: _PathEntry) -> tuple[float, tuple[int, ...]]:
    return (float(entry.cost), tuple(int(value) for value in entry.indices))


def _keep_top_k(entries: Sequence[_PathEntry], k: int) -> list[_PathEntry]:
    k = max(1, int(k))
    if len(entries) <= k:
        return sorted(entries, key=_path_sort_key)
    return list(heapq.nsmallest(k, entries, key=_path_sort_key))


def _candidate_positions(layer: CandidateLayer) -> np.ndarray:
    return np.asarray(
        [solution.joint_positions for solution in layer.candidates],
        dtype=float,
    )


def _build_window_graph(
    *,
    selector: DatabaseFutureWindowIK,
    points: Sequence[TaskPoint],
) -> tuple[list[CandidateLayer], list[np.ndarray]]:
    point_ids = [int(point.point_id) for point in points]
    selector.pool.reset_stats()
    selector.pool.begin_window(point_ids)

    layers = [
        selector.pool.get_or_build_layer(
            point.point_id,
            lambda point=point: selector._sample_layer(point),
        )
        for point in points
    ]
    empty_layers = [layer.point.point_id for layer in layers if len(layer.candidates) == 0]
    if empty_layers:
        raise RuntimeError(f"IK database has no usable candidates for point ids {empty_layers}")

    edge_matrices: list[np.ndarray] = []
    for prev_layer, next_layer in zip(layers[:-1], layers[1:]):
        edge = selector.pool.get_or_build_edge(
            prev_layer.point.point_id,
            next_layer.point.point_id,
            lambda prev_layer=prev_layer, next_layer=next_layer: selector._edge_cost_matrix(
                prev_layer,
                next_layer,
            ),
        )
        edge_matrices.append(np.asarray(edge, dtype=float))

    return layers, edge_matrices


def _initial_costs(
    *,
    selector: DatabaseFutureWindowIK,
    current_q: np.ndarray,
    first_layer: CandidateLayer,
) -> np.ndarray:
    cached = selector._initial_edge_costs(current_q=current_q, first_layer=first_layer)
    if cached is not None:
        return np.asarray(cached, dtype=float)

    first_q = _candidate_positions(first_layer)
    costs = trapezoid_segment_time_matrix_s(
        np.asarray(current_q, dtype=float).reshape((1, -1)),
        first_q,
        selector.ctx.velocity_limits,
        selector.ctx.acceleration_limits,
    )
    return np.asarray(costs[0, :], dtype=float)


def _top_k_paths(
    *,
    initial_costs: np.ndarray,
    edge_matrices: Sequence[np.ndarray],
    top_k: int,
) -> list[_PathEntry]:
    top_k = max(1, int(top_k))
    first_costs = np.asarray(initial_costs, dtype=float)
    if first_costs.ndim != 1:
        raise ValueError(f"initial_costs must be 1D, got shape={first_costs.shape}")

    per_node: list[list[_PathEntry]] = [
        [_PathEntry(cost=float(cost), indices=(int(index),))]
        if np.isfinite(float(cost))
        else []
        for index, cost in enumerate(first_costs)
    ]

    for layer_idx, edge_raw in enumerate(edge_matrices, start=1):
        edge = np.asarray(edge_raw, dtype=float)
        if edge.ndim != 2:
            raise ValueError(f"edge matrix before layer {layer_idx} must be 2D")
        if edge.shape[0] != len(per_node):
            raise RuntimeError(
                f"edge matrix row mismatch before layer {layer_idx}: "
                f"edge={edge.shape}, previous_nodes={len(per_node)}"
            )

        next_paths: list[list[_PathEntry]] = [[] for _ in range(int(edge.shape[1]))]
        finite_edges = np.isfinite(edge)
        for prev_index, entries in enumerate(per_node):
            if not entries:
                continue
            targets = np.flatnonzero(finite_edges[prev_index, :])
            for target_raw in targets:
                target_index = int(target_raw)
                edge_cost = float(edge[prev_index, target_index])
                bucket = next_paths[target_index]
                for entry in entries:
                    total = float(entry.cost) + edge_cost
                    if np.isfinite(total):
                        bucket.append(
                            _PathEntry(
                                cost=float(total),
                                indices=(*entry.indices, target_index),
                            )
                        )

        per_node = [_keep_top_k(entries, top_k) for entries in next_paths]

    return _keep_top_k(
        [entry for entries in per_node for entry in entries],
        top_k,
    )


def _selected_path_from_indices(
    layers: Sequence[CandidateLayer],
    indices: Sequence[int],
) -> list[IKSolution]:
    if len(layers) != len(indices):
        raise ValueError(f"path length {len(indices)} does not match layers={len(layers)}")
    out: list[IKSolution] = []
    for layer_index, candidate_index_raw in enumerate(indices):
        candidate_index = int(candidate_index_raw)
        candidates = list(layers[layer_index].candidates)
        if candidate_index < 0 or candidate_index >= len(candidates):
            raise IndexError(
                f"path candidate index {candidate_index} outside layer {layer_index} "
                f"candidate count {len(candidates)}"
            )
        out.append(candidates[candidate_index])
    return out


def _future_id_fieldnames(window_size: int) -> list[str]:
    return [f"future{index}_id" for index in range(1, int(window_size) + 1)]


def _rows_for_sample(
    *,
    selector: DatabaseFutureWindowIK,
    points: Sequence[TaskPoint],
    sample_id: int,
    start_q: Sequence[float],
    start_id: int,
    candidate_id_base: int,
    window_size: int,
    top_k: int,
) -> list[PathRankRow]:
    current_q = selector._validate_current_q(start_q)
    current_id = int(start_id)
    rows: list[PathRankRow] = []
    window_size = int(window_size)
    top_k = max(1, int(top_k))
    if window_size <= 0:
        raise ValueError(f"window_size must be positive, got {window_size}")
    last_full_start = int(len(points)) - window_size
    selector._selected_outbound_costs = None

    for local_idx in range(last_full_start + 1):
        window = list(points[local_idx : local_idx + window_size])
        layers, edge_matrices = _build_window_graph(selector=selector, points=window)
        ranked_paths = _top_k_paths(
            initial_costs=_initial_costs(
                selector=selector,
                current_q=current_q,
                first_layer=layers[0],
            ),
            edge_matrices=edge_matrices,
            top_k=top_k,
        )
        if not ranked_paths:
            raise RuntimeError(
                f"No finite IK path through window starting at task point {local_idx}"
            )

        for rank, path in enumerate(ranked_paths, start=1):
            selected_path = _selected_path_from_indices(layers, path.indices)
            future_ids = tuple(
                _candidate_id(int(solution.index), candidate_id_base=candidate_id_base)
                for solution in selected_path
            )
            rows.append(
                PathRankRow(
                    sample_id=int(sample_id),
                    start_task_point_id=int(current_id),
                    path_rank=int(rank),
                    future_ids=tuple(int(value) for value in future_ids),
                )
            )

        best = ranked_paths[0]
        best_path = _selected_path_from_indices(layers, best.indices)
        selector._remember_selected_outbound_costs(
            selected_indices=list(best.indices),
            selected_path=best_path,
            layers=layers,
            edge_matrices=edge_matrices,
        )
        current_q = np.asarray(best_path[0].joint_positions, dtype=float)
        current_id = _candidate_id(
            int(best_path[0].index),
            candidate_id_base=candidate_id_base,
        )

    return rows


def _write_rows(path: Path, rows: Sequence[PathRankRow], *, window_size: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    future_fields = _future_id_fieldnames(window_size)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "sample_id",
                "start_task_point_id",
                "path_rank",
                *future_fields,
            ],
        )
        writer.writeheader()
        for row in rows:
            if len(row.future_ids) != int(window_size):
                raise ValueError(
                    f"row future id count {len(row.future_ids)} does not match "
                    f"window_size={int(window_size)}"
                )
            output = {
                "sample_id": int(row.sample_id),
                "start_task_point_id": int(row.start_task_point_id),
                "path_rank": int(row.path_rank),
            }
            output.update(
                {
                    field: int(value)
                    for field, value in zip(future_fields, row.future_ids)
                }
            )
            writer.writerow(output)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Rank the top trapezoid-time IK candidate paths for every sliding "
            "FutureWindowIK window from a precomputed /ik_solutions database."
        )
    )
    parser.add_argument("--dataset-path", default="task_point_dataset_200.h5")
    parser.add_argument("--ik-solutions-h5", default="ik_solutions_200.h5")
    parser.add_argument(
        "--window-size",
        type=int,
        default=DEFAULT_WINDOW_SIZE,
        help=f"Sliding window size. Default {DEFAULT_WINDOW_SIZE}.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_PATH_COUNT,
        help=f"Number of ranked paths to write per window. Default {DEFAULT_PATH_COUNT}.",
    )
    parser.add_argument(
        "--output-csv",
        default="",
        help=(
            "CSV output path. Empty means "
            "future_window_ik_ws{window_size}_top{top_k}_paths.csv."
        ),
    )
    parser.add_argument(
        "--task-num",
        type=int,
        default=0,
        help="Task points per sample. 0 means min(dataset task count, IK database task count).",
    )
    parser.add_argument("--sample-start-index", type=int, default=0)
    parser.add_argument(
        "--sample-limit",
        type=int,
        default=0,
        help="Number of samples to process. 0 means all remaining samples.",
    )
    parser.add_argument(
        "--sample-num",
        type=int,
        default=0,
        help=(
            "Read only the first N samples from the dataset. "
            "0 disables this shortcut and uses --sample-start-index/--sample-limit."
        ),
    )
    parser.add_argument(
        "--num-solutions",
        type=int,
        default=200,
        help="Candidate slots per task point to use. 0 means all slots in /ik_solutions.",
    )
    parser.add_argument(
        "--candidate-id-base",
        choices=("auto", "0", "1"),
        default="auto",
        help="Output id base for future*_id. auto reads /ik_solutions.attrs['index_base'].",
    )
    parser.add_argument(
        "--sample-id-base",
        type=int,
        default=1,
        help="Output sample_id base. Default 1 maps HDF5 sample index 0 to sample_id=1.",
    )
    parser.add_argument(
        "--start-id",
        type=int,
        default=0,
        help="start_task_point_id for the first window row of each sample.",
    )
    parser.add_argument(
        "--start-q",
        default="",
        help=(
            "Optional comma-separated 7 joint values used for all samples when "
            "the dataset has no initial_joint_positions."
        ),
    )
    parser.add_argument(
        "--fail-on-incomplete",
        action="store_true",
        help="Fail if any task point has fewer finite candidates than --num-solutions.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_arg_parser()
    args, unknown = parser.parse_known_args(argv)
    if unknown and "--ros-args" not in unknown:
        parser.error("unrecognized arguments: " + " ".join(str(value) for value in unknown))

    window_size = int(args.window_size)
    if window_size <= 0:
        parser.error(f"--window-size must be positive, got {window_size}")
    top_k = int(args.top_k)
    if top_k <= 0:
        parser.error(f"--top-k must be positive, got {top_k}")
    sample_num = int(args.sample_num)
    if sample_num < 0:
        parser.error(f"--sample-num must be non-negative, got {sample_num}")

    output_csv_raw = str(args.output_csv).strip()
    if not output_csv_raw:
        output_csv_raw = f"future_window_ik_ws{window_size}_top{top_k}_paths.csv"
    output_csv = Path(output_csv_raw).expanduser()
    explicit_start_q = _parse_start_q(args.start_q)

    rows: list[PathRankRow] = []
    with TaskPointDataset(args.dataset_path) as dataset, IKSolutionDatabase(
        args.ik_solutions_h5,
        num_solutions=int(args.num_solutions),
    ) as database:
        if dataset.sample_count != database.sample_count:
            raise ValueError(
                f"sample count mismatch: dataset={dataset.sample_count}, "
                f"ik_database={database.sample_count}"
            )

        task_num = _resolve_task_num(
            dataset,
            database,
            int(args.task_num),
            window_size=window_size,
        )
        if sample_num > 0:
            sample_start = 0
            sample_end = min(dataset.sample_count, sample_num)
        else:
            sample_start = int(args.sample_start_index)
            if sample_start < 0 or sample_start >= dataset.sample_count:
                raise ValueError(
                    f"sample_start_index={sample_start} outside [0, {dataset.sample_count})"
                )
            sample_end = dataset.sample_count
            if int(args.sample_limit) > 0:
                sample_end = min(sample_end, sample_start + int(args.sample_limit))

        candidate_id_base = (
            int(database.index_base)
            if str(args.candidate_id_base) == "auto"
            else int(args.candidate_id_base)
        )
        ctx = _make_offline_panda_context(dataset.joint_names)
        selector = DatabaseFutureWindowIK(
            ctx,
            FutureWindowIKConfig(
                window_size=window_size,
                candidate_count=int(database.num_solutions),
                require_singularity_check=False,
            ),
            database=database,
            fail_on_incomplete=bool(args.fail_on_incomplete),
        )

        print(
            "[path-rank] "
            f"dataset={args.dataset_path} ik_database={args.ik_solutions_h5} "
            f"samples={sample_start + 1}..{sample_end} "
            f"task_num={task_num} window_size={window_size} top_k={top_k} "
            f"num_solutions={database.num_solutions} "
            f"candidate_id_base={candidate_id_base}"
        )

        for sample_index in range(sample_start, sample_end):
            points = _sample_points(dataset, sample_index=sample_index, task_num=task_num)
            if dataset.has_initial_joint_positions:
                start_q = dataset.initial_joint_positions(sample_index)
            elif explicit_start_q is not None:
                start_q = explicit_start_q
            else:
                raise RuntimeError(
                    "Dataset has no initial joint positions. Pass --start-q q1,...,q7."
                )

            sample_id = int(sample_index) + int(args.sample_id_base)
            rows.extend(
                _rows_for_sample(
                    selector=selector,
                    points=points,
                    sample_id=sample_id,
                    start_q=start_q,
                    start_id=int(args.start_id),
                    candidate_id_base=candidate_id_base,
                    window_size=window_size,
                    top_k=top_k,
                )
            )
            if (
                sample_index == sample_start
                or sample_index + 1 == sample_end
                or (sample_index + 1 - sample_start) % 10 == 0
            ):
                print(
                    "[path-rank] "
                    f"sample {sample_index + 1}/{sample_end} done "
                    f"rows={len(rows)}"
                )

    _write_rows(output_csv, rows, window_size=window_size)
    print(f"[path-rank] wrote {output_csv} rows={len(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
