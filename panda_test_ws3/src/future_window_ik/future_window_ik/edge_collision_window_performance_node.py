from __future__ import annotations

import csv
import importlib
import math
import os
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Any, Sequence

import numpy as np

from .collision_result_recorder import evaluate_execution_self_collision
from .dataset import TaskPointDataset
from .planning import JointTargetPlanner
from .robot_context import RobotContext, load_robot_context
from .time_model import trapezoid_segment_time_matrix_s


SUMMARY_COLUMNS = [
    "sample_id",
    "sample_index",
    "num_points",
    "num_solutions",
    "window_size",
    "edge_collision_enabled",
    "avg_selection_time_s",
    "selection_time_sum_s",
    "total_execution_time_s",
    "total_collision_count",
    "planning_failure_count",
    "edge_collision_checked_path_count",
    "edge_collision_rejected_path_count",
    "edge_collision_fallback_count",
]

DETAIL_COLUMNS = [
    "sample_id",
    "sample_index",
    "task_point_index",
    "chosen_ik_id",
    "selection_time_s",
    "path_rank",
    "ranked_path_count",
    "edge_collision_checked_paths",
    "edge_collision_rejected_paths",
    "edge_collision_max_probability",
    "edge_collision_pred_label",
    "edge_collision_result",
    "edge_collision_fallback",
    "execution_status",
    "execution_time_s",
    "planning_elapsed_s",
    "ik_col",
    "path_col",
    "segment_collision",
    "note",
]


@dataclass(frozen=True)
class LayerData:
    task_point_index: int
    q: np.ndarray
    candidate_ids: np.ndarray


@dataclass(frozen=True)
class RankedWindowPath:
    total_cost_s: float
    layer_indices: tuple[int, ...]
    candidate_ids: tuple[int, ...]
    q_path: tuple[np.ndarray, ...]


@dataclass(frozen=True)
class PathCollisionPrediction:
    has_collision: bool
    max_probability: float
    pred_label: int
    pred_meaning: str


@dataclass(frozen=True)
class SelectionResult:
    q: np.ndarray
    chosen_ik_id: int
    selection_time_s: float
    path_rank: int
    ranked_path_count: int
    edge_checked_paths: int
    edge_rejected_paths: int
    edge_max_probability: float | None
    edge_pred_label: int | None
    edge_result: str
    fallback_used: bool


@dataclass(frozen=True)
class SegmentRow:
    sample_id: int
    sample_index: int
    task_point_index: int
    chosen_ik_id: int
    selection_time_s: float
    path_rank: int
    ranked_path_count: int
    edge_collision_checked_paths: int
    edge_collision_rejected_paths: int
    edge_collision_max_probability: float | None
    edge_collision_pred_label: int | None
    edge_collision_result: str
    edge_collision_fallback: int
    execution_status: str
    execution_time_s: float
    planning_elapsed_s: float
    ik_col: int
    path_col: int
    segment_collision: int
    note: str = ""


@dataclass(frozen=True)
class SampleSummaryRow:
    sample_id: int
    sample_index: int
    num_points: int
    num_solutions: int
    window_size: int
    edge_collision_enabled: bool
    avg_selection_time_s: float
    selection_time_sum_s: float
    total_execution_time_s: float
    total_collision_count: int
    planning_failure_count: int
    edge_collision_checked_path_count: int
    edge_collision_rejected_path_count: int
    edge_collision_fallback_count: int


class IKSolutionDatabase:
    dataset_name = "ik_solutions"

    def __init__(self, path: str | Path) -> None:
        try:
            import h5py  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError("IK database reading requires h5py.") from exc

        raw_path = Path(path).expanduser()
        self.path = raw_path if raw_path.is_absolute() else Path.cwd() / raw_path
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
        self.index_base = int(self._dataset.attrs.get("index_base", 0))

    def close(self) -> None:
        self._h5.close()

    def __enter__(self) -> "IKSolutionDatabase":
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    @property
    def sample_count(self) -> int:
        return int(self._dataset.shape[0])

    @property
    def task_point_count(self) -> int:
        return int(self._dataset.shape[1])

    @property
    def solution_count(self) -> int:
        return int(self._dataset.shape[2])

    def layer(
        self,
        *,
        sample_index: int,
        task_point_index: int,
        num_solutions: int,
        lower_bounds: Sequence[float],
        upper_bounds: Sequence[float],
        fail_on_incomplete: bool,
    ) -> LayerData:
        self._check_index(sample_index, task_point_index)
        num_solutions = int(num_solutions)
        if num_solutions <= 0 or num_solutions > self.solution_count:
            raise ValueError(
                f"num_solutions={num_solutions} outside [1, {self.solution_count}]"
            )

        raw = np.asarray(
            self._dataset[int(sample_index), int(task_point_index), :num_solutions, :],
            dtype=float,
        )
        finite_mask = np.all(np.isfinite(raw), axis=1)
        lower = np.asarray(lower_bounds, dtype=float).reshape((1, -1))
        upper = np.asarray(upper_bounds, dtype=float).reshape((1, -1))
        bounds_mask = np.all(raw >= lower - 1e-9, axis=1) & np.all(raw <= upper + 1e-9, axis=1)
        valid_mask = finite_mask & bounds_mask

        valid_count = int(np.count_nonzero(valid_mask))
        if bool(fail_on_incomplete) and valid_count != num_solutions:
            finite_count = int(np.count_nonzero(finite_mask))
            in_bounds_count = int(np.count_nonzero(finite_mask & bounds_mask))
            raise RuntimeError(
                "IK database point does not have the requested number of valid candidates: "
                f"sample_index={sample_index} task_point_index={task_point_index} "
                f"finite={finite_count}/{num_solutions} "
                f"in_bounds={in_bounds_count}/{num_solutions}"
            )
        if valid_count <= 0:
            raise RuntimeError(
                "IK database point has no valid candidates: "
                f"sample_index={sample_index} task_point_index={task_point_index}"
            )

        raw_indices = np.nonzero(valid_mask)[0].astype(int)
        candidate_ids = raw_indices + int(self.index_base)
        return LayerData(
            task_point_index=int(task_point_index),
            q=np.asarray(raw[valid_mask, :], dtype=float),
            candidate_ids=np.asarray(candidate_ids, dtype=int),
        )

    def _check_index(self, sample_index: int, task_point_index: int) -> None:
        if int(sample_index) < 0 or int(sample_index) >= self.sample_count:
            raise IndexError(f"sample_index={sample_index} outside [0, {self.sample_count})")
        if int(task_point_index) < 0 or int(task_point_index) >= self.task_point_count:
            raise IndexError(
                f"task_point_index={task_point_index} outside [0, {self.task_point_count})"
            )


class EdgeCollisionPredictor:
    """PyTorch checkpoint wrapper for q_from/q_to edge self-collision prediction."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        device: str = "cpu",
        threshold: float | None = None,
        torch_venv_path: str | Path = "",
    ) -> None:
        self.device = str(device or "cpu")
        raw_path = Path(model_path).expanduser()
        self.model_path = raw_path if raw_path.is_absolute() else Path.cwd() / raw_path
        if not self.model_path.exists():
            raise FileNotFoundError(str(self.model_path))

        torch, nn = _import_torch_with_venv_fallback(
            self.model_path,
            torch_venv_path=torch_venv_path,
        )
        self.torch = torch

        checkpoint = _torch_load(torch, self.model_path, map_location=self.device)
        model_config = dict(checkpoint["model_config"])
        self.mode = str(model_config["mode"])
        self.threshold = float(
            threshold
            if threshold is not None
            else checkpoint.get("args", {}).get("threshold", 0.2)
        )

        model_cls = _edge_collision_transformer_class(torch, nn)
        self.model = model_cls(
            input_dim=int(model_config["input_dim"]),
            mode=self.mode,
            d_model=int(model_config["d_model"]),
            nhead=int(model_config["nhead"]),
            num_layers=int(model_config["num_layers"]),
            dim_feedforward=int(model_config["dim_feedforward"]),
            dropout=float(model_config["dropout"]),
        ).to(self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

        normalization = checkpoint["normalization"]
        self.mean = np.asarray(normalization["mean"], dtype=np.float32).reshape((1, 1, -1))
        self.std = np.asarray(normalization["std"], dtype=np.float32).reshape((1, 1, -1))
        self.std = np.where(np.abs(self.std) <= 1e-12, 1.0, self.std).astype(np.float32)
        if self.mean.shape[-1] != 7 or self.std.shape[-1] != 7:
            raise ValueError(
                f"edge collision normalization must have 7 joints, "
                f"got mean={self.mean.shape} std={self.std.shape}"
            )

    def predict_edges(self, edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        edges = np.asarray(edges, dtype=np.float32)
        if edges.ndim != 3 or tuple(edges.shape[1:]) != (2, 7):
            raise ValueError(f"edges must have shape (N, 2, 7), got {edges.shape}")
        x_norm = (edges - self.mean) / self.std
        batch = self.torch.from_numpy(x_norm.astype(np.float32)).to(self.device)

        with self.torch.inference_mode():
            logits = self.model(batch)
            if self.mode == "collision_status":
                probs = self.torch.softmax(logits, dim=1)[:, 1]
                labels = self.torch.argmax(logits, dim=1)
            else:
                probs = self.torch.sigmoid(logits.squeeze(1))
                labels = (probs >= float(self.threshold)).to(dtype=self.torch.int64)
        return (
            probs.detach().cpu().numpy().astype(float),
            labels.detach().cpu().numpy().astype(int),
        )

    def predict_path(self, path_nodes: Sequence[np.ndarray]) -> PathCollisionPrediction:
        if len(path_nodes) < 2:
            return PathCollisionPrediction(
                has_collision=False,
                max_probability=0.0,
                pred_label=0,
                pred_meaning="free",
            )
        edges = np.stack(
            [
                np.stack(
                    (
                        np.asarray(path_nodes[i], dtype=np.float32),
                        np.asarray(path_nodes[i + 1], dtype=np.float32),
                    ),
                    axis=0,
                )
                for i in range(len(path_nodes) - 1)
            ],
            axis=0,
        )
        probabilities, labels = self.predict_edges(edges)
        pred_label = int(np.max(labels)) if labels.size else 0
        return PathCollisionPrediction(
            has_collision=bool(pred_label),
            max_probability=float(np.max(probabilities)) if probabilities.size else 0.0,
            pred_label=pred_label,
            pred_meaning="collision" if pred_label else "free",
        )


def _edge_collision_transformer_class(torch: Any, nn: Any):
    class EdgeCollisionTransformer(nn.Module):
        def __init__(
            self,
            input_dim: int,
            mode: str,
            d_model: int = 128,
            nhead: int = 4,
            num_layers: int = 3,
            dim_feedforward: int = 256,
            dropout: float = 0.10,
        ) -> None:
            super().__init__()
            if d_model % nhead != 0:
                raise ValueError("d_model must be divisible by nhead")
            output_dim = 2 if mode == "collision_status" else 1
            self.input_proj = nn.Linear(input_dim, d_model)
            self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
            self.endpoint_embedding = nn.Embedding(2, d_model)
            self.position_embedding = nn.Parameter(torch.zeros(1, 3, d_model))
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(
                encoder_layer,
                num_layers=num_layers,
                enable_nested_tensor=False,
            )
            self.head = nn.Sequential(
                nn.LayerNorm(d_model),
                nn.Linear(d_model, d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model, output_dim),
            )
            nn.init.trunc_normal_(self.cls_token, std=0.02)
            nn.init.trunc_normal_(self.position_embedding, std=0.02)
            nn.init.normal_(self.endpoint_embedding.weight, std=0.02)

        def forward(self, x: Any) -> Any:
            batch_size = x.shape[0]
            endpoint_ids = torch.arange(2, device=x.device)
            endpoint_tokens = self.input_proj(x) + self.endpoint_embedding(endpoint_ids)[None]
            cls_tokens = self.cls_token.expand(batch_size, -1, -1)
            tokens = torch.cat((cls_tokens, endpoint_tokens), dim=1)
            tokens = tokens + self.position_embedding
            encoded = self.encoder(tokens)
            return self.head(encoded[:, 0])

    return EdgeCollisionTransformer


def _import_torch_with_venv_fallback(
    model_path: Path,
    *,
    torch_venv_path: str | Path = "",
) -> tuple[Any, Any]:
    try:
        import torch
        from torch import nn

        return torch, nn
    except ModuleNotFoundError as first_exc:
        added_paths = _add_candidate_venv_site_packages(
            model_path,
            torch_venv_path=torch_venv_path,
        )
        importlib.invalidate_caches()
        try:
            import torch
            from torch import nn

            return torch, nn
        except ModuleNotFoundError as second_exc:
            candidates = "\n  ".join(str(path) for path in added_paths) or "(none found)"
            raise RuntimeError(
                "edge_collision is enabled, but PyTorch is not importable from the "
                "Python environment used by ros2 launch.\n"
                f"sys.executable: {sys.executable}\n"
                f"VIRTUAL_ENV: {os.environ.get('VIRTUAL_ENV', '') or '(not set)'}\n"
                "Tried adding virtualenv site-packages:\n"
                f"  {candidates}\n"
                "Install torch into this Python, or run after activating/rebuilding with "
                "the venv that contains torch, for example:\n"
                "  python -m pip install torch\n"
                "  colcon build --symlink-install"
            ) from second_exc
        except Exception as second_exc:
            raise RuntimeError(
                "Found a candidate PyTorch installation after adding virtualenv paths, "
                f"but importing it failed with {type(second_exc).__name__}: {second_exc}\n"
                f"sys.executable: {sys.executable}\n"
                f"VIRTUAL_ENV: {os.environ.get('VIRTUAL_ENV', '') or '(not set)'}"
            ) from second_exc
    except Exception:
        raise


def _add_candidate_venv_site_packages(
    model_path: Path,
    *,
    torch_venv_path: str | Path = "",
) -> list[Path]:
    roots: list[Path] = []
    if str(torch_venv_path or "").strip():
        roots.append(Path(torch_venv_path).expanduser().resolve())
    for raw in (
        os.environ.get("VIRTUAL_ENV", ""),
        str(Path.cwd()),
        str(model_path.parent),
        str(Path(__file__).resolve().parent),
    ):
        if not raw:
            continue
        path = Path(raw).expanduser().resolve()
        roots.append(path)
        roots.extend(path.parents)

    seen_roots: set[Path] = set()
    added: list[Path] = []
    for root in roots:
        if root in seen_roots:
            continue
        seen_roots.add(root)
        venv_roots = [root] if root.name in {".venv", "venv"} else [root / ".venv", root / "venv"]
        for venv_root in venv_roots:
            for site_packages in sorted((venv_root / "lib").glob("python*/site-packages")):
                if site_packages.is_dir() and str(site_packages) not in sys.path:
                    sys.path.insert(0, str(site_packages))
                    added.append(site_packages)
    return added


def _torch_load(torch: Any, path: Path, *, map_location: str) -> dict[str, Any]:
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def _as_bool(value: object) -> bool:
    if isinstance(value, bool):
        return bool(value)
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def _optional_threshold(raw: float) -> float | None:
    value = float(raw)
    if not math.isfinite(value) or value < 0.0:
        return None
    return value


def _format_default_output_name(
    *,
    num_sample: int,
    num_points: int,
    num_solutions: int,
    window_size: int,
    edge_collision: bool,
    timestamp: str | None = None,
) -> str:
    stamp = timestamp or datetime.now().strftime("%Y%m%d_%H%M%S")
    edge_flag = "ec1" if bool(edge_collision) else "ec0"
    return (
        f"FWIK_edge_perf_"
        f"sample{int(num_sample):03d}_"
        f"points{int(num_points):03d}_"
        f"ik{int(num_solutions):03d}_"
        f"ws{int(window_size):03d}_"
        f"{edge_flag}_{stamp}.csv"
    )


def _resolve_output_path(raw_path: str, *, default_name: str) -> Path:
    raw = str(raw_path or "").strip()
    path = Path(raw).expanduser() if raw else Path("csv_dir") / default_name
    if raw and (raw.endswith(("/", "\\")) or path.is_dir()):
        path = path / default_name
    return path if path.is_absolute() else Path.cwd() / path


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
    return path if path.is_absolute() else Path.cwd() / path


def _validate_run_counts(
    *,
    dataset: TaskPointDataset,
    database: IKSolutionDatabase,
    sample_start_index: int,
    num_sample: int,
    num_points: int,
    num_solutions: int,
    window_size: int,
) -> None:
    if dataset.sample_count != database.sample_count:
        raise ValueError(
            f"sample count mismatch: dataset={dataset.sample_count}, "
            f"ik_database={database.sample_count}"
        )
    if int(sample_start_index) < 0 or int(sample_start_index) >= dataset.sample_count:
        raise ValueError(
            f"sample_start_index={sample_start_index} outside [0, {dataset.sample_count})"
        )
    if int(num_sample) <= 0:
        raise ValueError(f"num_sample must be positive, got {num_sample}")
    if int(sample_start_index) + int(num_sample) > dataset.sample_count:
        raise ValueError(
            f"sample range [{sample_start_index}, {sample_start_index + num_sample}) "
            f"exceeds dataset sample_count={dataset.sample_count}"
        )
    max_points = min(int(dataset.points_per_sample), int(database.task_point_count))
    if int(num_points) <= 0 or int(num_points) > max_points:
        raise ValueError(f"num_points must be in [1, {max_points}], got {num_points}")
    if int(num_solutions) <= 0 or int(num_solutions) > database.solution_count:
        raise ValueError(
            f"num_solutions must be in [1, {database.solution_count}], got {num_solutions}"
        )
    if int(window_size) <= 0:
        raise ValueError(f"window_size must be positive, got {window_size}")
    if not dataset.has_initial_joint_positions:
        raise RuntimeError("task-point dataset must provide initial_joint_positions or samples[:,0,:]")


def _load_window_layers(
    *,
    database: IKSolutionDatabase,
    ctx: RobotContext,
    sample_index: int,
    first_task_point_index: int,
    horizon: int,
    num_solutions: int,
    fail_on_incomplete: bool,
) -> list[LayerData]:
    return [
        database.layer(
            sample_index=int(sample_index),
            task_point_index=int(first_task_point_index) + offset,
            num_solutions=int(num_solutions),
            lower_bounds=ctx.lower_bounds,
            upper_bounds=ctx.upper_bounds,
            fail_on_incomplete=bool(fail_on_incomplete),
        )
        for offset in range(int(horizon))
    ]


def _rank_window_paths(
    *,
    current_q: Sequence[float],
    layers: Sequence[LayerData],
    velocity_limits: Sequence[float],
    acceleration_limits: Sequence[float],
) -> list[RankedWindowPath]:
    if not layers:
        raise ValueError("layers is empty")

    current = np.asarray(current_q, dtype=float).reshape((1, -1))
    initial_costs = trapezoid_segment_time_matrix_s(
        current,
        layers[0].q,
        velocity_limits,
        acceleration_limits,
    )[0]

    edge_matrices = [
        trapezoid_segment_time_matrix_s(
            prev_layer.q,
            next_layer.q,
            velocity_limits,
            acceleration_limits,
        )
        for prev_layer, next_layer in zip(layers[:-1], layers[1:])
    ]

    if not edge_matrices:
        suffix_costs = np.zeros((layers[0].q.shape[0],), dtype=float)
        next_choices: list[np.ndarray] = []
    else:
        suffix_costs = np.zeros((layers[-1].q.shape[0],), dtype=float)
        next_choices = [np.zeros((layers[i].q.shape[0],), dtype=int) for i in range(len(layers) - 1)]
        for edge_idx in range(len(edge_matrices) - 1, -1, -1):
            totals = edge_matrices[edge_idx] + suffix_costs.reshape((1, -1))
            parent = np.argmin(totals, axis=1).astype(int)
            rows = np.arange(totals.shape[0], dtype=int)
            suffix_costs = totals[rows, parent]
            next_choices[edge_idx] = parent

    total_costs = initial_costs + suffix_costs
    order = np.argsort(total_costs)
    ranked: list[RankedWindowPath] = []
    for first_index in order:
        first_index = int(first_index)
        total_cost = float(total_costs[first_index])
        if not math.isfinite(total_cost):
            continue

        layer_indices = [first_index]
        current_index = first_index
        for edge_idx in range(len(next_choices)):
            current_index = int(next_choices[edge_idx][current_index])
            layer_indices.append(current_index)

        q_path = tuple(
            np.asarray(layer.q[int(candidate_index), :], dtype=float)
            for layer, candidate_index in zip(layers, layer_indices)
        )
        candidate_ids = tuple(
            int(layer.candidate_ids[int(candidate_index)])
            for layer, candidate_index in zip(layers, layer_indices)
        )
        ranked.append(
            RankedWindowPath(
                total_cost_s=total_cost,
                layer_indices=tuple(int(v) for v in layer_indices),
                candidate_ids=candidate_ids,
                q_path=q_path,
            )
        )
    if not ranked:
        raise RuntimeError("No finite IK path through the future window.")
    return ranked


def _select_path(
    *,
    current_q: Sequence[float],
    ranked_paths: Sequence[RankedWindowPath],
    predictor: EdgeCollisionPredictor | None,
) -> SelectionResult:
    t0 = perf_counter()
    edge_checked_paths = 0
    edge_rejected_paths = 0
    selected_path: RankedWindowPath | None = None
    selected_rank = 1
    selected_prediction: PathCollisionPrediction | None = None
    first_prediction: PathCollisionPrediction | None = None
    fallback_used = False

    if predictor is None:
        selected_path = ranked_paths[0]
        selected_prediction = None
    else:
        for rank, path in enumerate(ranked_paths, start=1):
            prediction = predictor.predict_path([np.asarray(current_q, dtype=float), *path.q_path])
            if rank == 1:
                first_prediction = prediction
            edge_checked_paths += 1
            if prediction.has_collision:
                edge_rejected_paths += 1
                continue
            selected_path = path
            selected_rank = int(rank)
            selected_prediction = prediction
            break

        if selected_path is None:
            fallback_used = True
            selected_path = ranked_paths[0]
            selected_rank = 1
            selected_prediction = first_prediction
            if selected_prediction is None:
                selected_prediction = predictor.predict_path(
                    [np.asarray(current_q, dtype=float), *selected_path.q_path]
                )
                edge_checked_paths += 1

    selection_time_s = float(perf_counter() - t0)
    if selected_path is None:
        raise RuntimeError("internal error: no selected path")

    return SelectionResult(
        q=np.asarray(selected_path.q_path[0], dtype=float),
        chosen_ik_id=int(selected_path.candidate_ids[0]),
        selection_time_s=selection_time_s,
        path_rank=int(selected_rank),
        ranked_path_count=int(len(ranked_paths)),
        edge_checked_paths=int(edge_checked_paths),
        edge_rejected_paths=int(edge_rejected_paths),
        edge_max_probability=(
            None if selected_prediction is None else float(selected_prediction.max_probability)
        ),
        edge_pred_label=None if selected_prediction is None else int(selected_prediction.pred_label),
        edge_result="disabled" if selected_prediction is None else str(selected_prediction.pred_meaning),
        fallback_used=bool(fallback_used),
    )


def _run_one_sample(
    *,
    ctx: RobotContext,
    planner: JointTargetPlanner,
    database: IKSolutionDatabase,
    predictor: EdgeCollisionPredictor | None,
    sample_id: int,
    sample_index: int,
    start_q: Sequence[float],
    num_points: int,
    num_solutions: int,
    window_size: int,
    interpolation_steps: int,
    fail_on_incomplete: bool,
    fail_on_planning_error: bool,
    logger: Any,
) -> tuple[SampleSummaryRow, list[SegmentRow]]:
    current_q = np.asarray(start_q, dtype=float)
    detail_rows: list[SegmentRow] = []

    for task_point_index in range(int(num_points)):
        horizon = min(int(window_size), int(num_points) - int(task_point_index))
        t0 = perf_counter()
        layers = _load_window_layers(
            database=database,
            ctx=ctx,
            sample_index=int(sample_index),
            first_task_point_index=int(task_point_index),
            horizon=int(horizon),
            num_solutions=int(num_solutions),
            fail_on_incomplete=bool(fail_on_incomplete),
        )
        ranked_paths = _rank_window_paths(
            current_q=current_q,
            layers=layers,
            velocity_limits=ctx.velocity_limits,
            acceleration_limits=ctx.acceleration_limits,
        )
        selection = _select_path(
            current_q=current_q,
            ranked_paths=ranked_paths,
            predictor=predictor,
        )
        selection_time_s = float(perf_counter() - t0)

        if selection.fallback_used:
            _warn(
                logger,
                "all ranked window paths were predicted colliding; "
                f"using top-ranked path at sample_id={sample_id} "
                f"task_point_index={task_point_index + 1}",
            )

        plan = planner.plan(current_q, selection.q)
        if plan.status != "ok":
            message = (
                f"Pilz PTP planning failed at sample_id={sample_id}, "
                f"task_point_index={task_point_index + 1}: {plan.note}"
            )
            if bool(fail_on_planning_error):
                raise RuntimeError(message)
            _warn(logger, message)

        ik_col, path_col = evaluate_execution_self_collision(
            ctx=ctx,
            start_q=current_q,
            goal_q=selection.q,
            plan=plan,
            interpolation_steps=int(interpolation_steps),
        )
        segment_collision = 1 if bool(ik_col) or bool(path_col) else 0
        detail_rows.append(
            SegmentRow(
                sample_id=int(sample_id),
                sample_index=int(sample_index),
                task_point_index=int(task_point_index + 1),
                chosen_ik_id=int(selection.chosen_ik_id),
                selection_time_s=float(selection_time_s),
                path_rank=int(selection.path_rank),
                ranked_path_count=int(selection.ranked_path_count),
                edge_collision_checked_paths=int(selection.edge_checked_paths),
                edge_collision_rejected_paths=int(selection.edge_rejected_paths),
                edge_collision_max_probability=selection.edge_max_probability,
                edge_collision_pred_label=selection.edge_pred_label,
                edge_collision_result=str(selection.edge_result),
                edge_collision_fallback=1 if selection.fallback_used else 0,
                execution_status=str(plan.status),
                execution_time_s=float(plan.trajectory_time_s),
                planning_elapsed_s=float(plan.planning_elapsed_s),
                ik_col=int(ik_col),
                path_col=int(path_col),
                segment_collision=int(segment_collision),
                note=str(plan.note),
            )
        )
        current_q = np.asarray(
            plan.final_joint_positions if plan.status == "ok" else selection.q,
            dtype=float,
        )

    selection_time_sum_s = math.fsum(float(row.selection_time_s) for row in detail_rows)
    finite_execution_times = [
        float(row.execution_time_s)
        for row in detail_rows
        if math.isfinite(float(row.execution_time_s))
    ]
    summary = SampleSummaryRow(
        sample_id=int(sample_id),
        sample_index=int(sample_index),
        num_points=int(num_points),
        num_solutions=int(num_solutions),
        window_size=int(window_size),
        edge_collision_enabled=predictor is not None,
        avg_selection_time_s=float(selection_time_sum_s / max(1, len(detail_rows))),
        selection_time_sum_s=float(selection_time_sum_s),
        total_execution_time_s=float(math.fsum(finite_execution_times)),
        total_collision_count=int(sum(int(row.segment_collision) for row in detail_rows)),
        planning_failure_count=int(sum(1 for row in detail_rows if row.execution_status != "ok")),
        edge_collision_checked_path_count=int(
            sum(int(row.edge_collision_checked_paths) for row in detail_rows)
        ),
        edge_collision_rejected_path_count=int(
            sum(int(row.edge_collision_rejected_paths) for row in detail_rows)
        ),
        edge_collision_fallback_count=int(
            sum(int(row.edge_collision_fallback) for row in detail_rows)
        ),
    )
    return summary, detail_rows


def _warn(logger: Any, message: str) -> None:
    for method_name in ("warning", "warn"):
        fn = getattr(logger, method_name, None)
        if fn is not None:
            fn(message)
            return
    print(message)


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
                    "num_solutions": int(row.num_solutions),
                    "window_size": int(row.window_size),
                    "edge_collision_enabled": int(bool(row.edge_collision_enabled)),
                    "avg_selection_time_s": _format_float(row.avg_selection_time_s),
                    "selection_time_sum_s": _format_float(row.selection_time_sum_s),
                    "total_execution_time_s": _format_float(row.total_execution_time_s),
                    "total_collision_count": int(row.total_collision_count),
                    "planning_failure_count": int(row.planning_failure_count),
                    "edge_collision_checked_path_count": int(row.edge_collision_checked_path_count),
                    "edge_collision_rejected_path_count": int(row.edge_collision_rejected_path_count),
                    "edge_collision_fallback_count": int(row.edge_collision_fallback_count),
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
                    "chosen_ik_id": int(row.chosen_ik_id),
                    "selection_time_s": _format_float(row.selection_time_s),
                    "path_rank": int(row.path_rank),
                    "ranked_path_count": int(row.ranked_path_count),
                    "edge_collision_checked_paths": int(row.edge_collision_checked_paths),
                    "edge_collision_rejected_paths": int(row.edge_collision_rejected_paths),
                    "edge_collision_max_probability": _format_float(
                        row.edge_collision_max_probability
                    ),
                    "edge_collision_pred_label": (
                        "" if row.edge_collision_pred_label is None else int(row.edge_collision_pred_label)
                    ),
                    "edge_collision_result": str(row.edge_collision_result),
                    "edge_collision_fallback": int(row.edge_collision_fallback),
                    "execution_status": str(row.execution_status),
                    "execution_time_s": _format_float(row.execution_time_s),
                    "planning_elapsed_s": _format_float(row.planning_elapsed_s),
                    "ik_col": int(row.ik_col),
                    "path_col": int(row.path_col),
                    "segment_collision": int(row.segment_collision),
                    "note": str(row.note),
                }
            )


def main() -> None:
    import rclpy

    rclpy.init()
    node = rclpy.create_node("future_window_ik_edge_collision_performance")

    dataset_path = str(node.declare_parameter("dataset_path", "task_point_dataset_200.h5").value)
    ik_solutions_h5_path = str(
        node.declare_parameter("ik_solutions_h5_path", "ik_solutions_200.h5").value
    )
    edge_collision_model_path = str(
        node.declare_parameter("edge_collision_model_path", "model_92.pt").value
    )
    output_csv_arg = str(node.declare_parameter("output_csv", "").value)
    detail_csv_arg = str(node.declare_parameter("detail_csv", "auto").value)
    num_sample = int(node.declare_parameter("num_sample", 50).value)
    num_points = int(node.declare_parameter("num_points", 20).value)
    num_solutions = int(node.declare_parameter("num_solutions", 100).value)
    sample_start_index = int(node.declare_parameter("sample_start_index", 0).value)
    window_size = int(node.declare_parameter("window_size", 3).value)
    edge_collision = _as_bool(node.declare_parameter("edge_collision", False).value)
    edge_collision_threshold = _optional_threshold(
        float(node.declare_parameter("edge_collision_threshold", -1.0).value)
    )
    edge_collision_device = str(node.declare_parameter("edge_collision_device", "cpu").value)
    torch_venv_path = str(node.declare_parameter("torch_venv_path", "").value)
    group = str(node.declare_parameter("group", "panda_arm").value)
    tip_link = str(node.declare_parameter("tip_link", "panda_link8").value)
    interpolation_steps = int(node.declare_parameter("interpolation_steps", 6).value)
    require_collision_checker = _as_bool(
        node.declare_parameter("require_collision_checker", True).value
    )
    fail_on_planning_error = _as_bool(
        node.declare_parameter("fail_on_planning_error", False).value
    )
    fail_on_incomplete = _as_bool(node.declare_parameter("fail_on_incomplete", True).value)
    sample_id_base = int(node.declare_parameter("sample_id_base", 1).value)

    default_name = _format_default_output_name(
        num_sample=num_sample,
        num_points=num_points,
        num_solutions=num_solutions,
        window_size=window_size,
        edge_collision=edge_collision,
    )
    output_csv = _resolve_output_path(output_csv_arg, default_name=default_name)
    detail_csv = _resolve_detail_output_path(detail_csv_arg, summary_csv=output_csv)

    ctx: RobotContext | None = None
    try:
        ctx = load_robot_context(
            node_name="future_window_ik_edge_collision_performance_moveit",
            group=group,
            tip_link=tip_link,
            require_collision_checker=bool(require_collision_checker),
            enable_collision_checker=True,
        )
        planner = JointTargetPlanner(ctx)
        predictor = (
            EdgeCollisionPredictor(
                edge_collision_model_path,
                device=edge_collision_device,
                threshold=edge_collision_threshold,
                torch_venv_path=torch_venv_path,
            )
            if bool(edge_collision)
            else None
        )

        summary_rows: list[SampleSummaryRow] = []
        detail_rows: list[SegmentRow] = []
        with TaskPointDataset(dataset_path) as dataset, IKSolutionDatabase(
            ik_solutions_h5_path
        ) as database:
            _validate_run_counts(
                dataset=dataset,
                database=database,
                sample_start_index=sample_start_index,
                num_sample=num_sample,
                num_points=num_points,
                num_solutions=num_solutions,
                window_size=window_size,
            )

            sample_end = int(sample_start_index) + int(num_sample)
            node.get_logger().info(
                "Edge-collision window performance benchmark: "
                f"dataset={Path(dataset_path).expanduser()} "
                f"ik_solutions={Path(ik_solutions_h5_path).expanduser()} "
                f"samples={sample_start_index + 1}..{sample_end} "
                f"num_points={num_points} num_solutions={num_solutions} "
                f"window_size={window_size} edge_collision={bool(edge_collision)} "
                f"model={edge_collision_model_path if edge_collision else 'disabled'} "
                f"output_csv={output_csv} detail_csv={detail_csv or 'disabled'}"
            )

            for sample_index in range(int(sample_start_index), sample_end):
                sample_id = int(sample_index) + int(sample_id_base)
                start_q = dataset.initial_joint_positions(sample_index)
                summary, sample_details = _run_one_sample(
                    ctx=ctx,
                    planner=planner,
                    database=database,
                    predictor=predictor,
                    sample_id=sample_id,
                    sample_index=sample_index,
                    start_q=start_q,
                    num_points=num_points,
                    num_solutions=num_solutions,
                    window_size=window_size,
                    interpolation_steps=interpolation_steps,
                    fail_on_incomplete=fail_on_incomplete,
                    fail_on_planning_error=fail_on_planning_error,
                    logger=node.get_logger(),
                )
                summary_rows.append(summary)
                detail_rows.extend(sample_details)
                node.get_logger().info(
                    f"sample {sample_index + 1:03d}/{sample_end:03d} finished: "
                    f"avg_selection={summary.avg_selection_time_s:.6g}s "
                    f"total_execution={summary.total_execution_time_s:.6g}s "
                    f"collisions={summary.total_collision_count}"
                )

        _write_summary_csv(output_csv, summary_rows)
        node.get_logger().info(f"wrote summary CSV: {output_csv} rows={len(summary_rows)}")
        if detail_csv is not None:
            _write_detail_csv(detail_csv, detail_rows)
            node.get_logger().info(f"wrote detail CSV: {detail_csv} rows={len(detail_rows)}")
    finally:
        if ctx is not None:
            try:
                ctx.moveit_py.shutdown()
            except Exception:
                pass
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
