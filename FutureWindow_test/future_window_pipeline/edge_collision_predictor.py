from __future__ import annotations

import importlib
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np


@dataclass(frozen=True)
class PathCollisionPrediction:
    has_collision: bool
    max_probability: float
    pred_label: int
    pred_meaning: str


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
        self._torch_device = torch.device(self.device)
        self.model = model_cls(
            input_dim=int(model_config["input_dim"]),
            mode=self.mode,
            d_model=int(model_config["d_model"]),
            nhead=int(model_config["nhead"]),
            num_layers=int(model_config["num_layers"]),
            dim_feedforward=int(model_config["dim_feedforward"]),
            dropout=float(model_config["dropout"]),
        ).to(self._torch_device)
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
        self._mean_tensor = torch.as_tensor(
            self.mean,
            dtype=torch.float32,
            device=self._torch_device,
        )
        self._std_tensor = torch.as_tensor(
            self.std,
            dtype=torch.float32,
            device=self._torch_device,
        )
        self._edge_input_buffer = None

    def predict_edges(self, edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        edges = np.asarray(edges, dtype=np.float32)
        if edges.ndim != 3 or tuple(edges.shape[1:]) != (2, 7):
            raise ValueError(f"edges must have shape (N, 2, 7), got {edges.shape}")
        if edges.shape[0] == 0:
            return np.empty((0,), dtype=float), np.empty((0,), dtype=int)
        batch = self._prepare_edge_batch(edges)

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

    def _prepare_edge_batch(self, edges: np.ndarray) -> Any:
        edges = np.ascontiguousarray(edges, dtype=np.float32)
        batch = self._resident_edge_input(edges.shape[0])
        source = self.torch.from_numpy(edges)
        batch.copy_(source)
        batch.sub_(self._mean_tensor).div_(self._std_tensor)
        return batch

    def _resident_edge_input(self, num_edges: int) -> Any:
        capacity = int(num_edges)
        current = self._edge_input_buffer
        if current is not None and int(current.shape[0]) >= capacity:
            return current[:capacity]

        next_capacity = max(1, capacity)
        if current is not None:
            next_capacity = max(next_capacity, int(current.shape[0]) * 2)
        self._edge_input_buffer = self.torch.empty(
            (next_capacity, 2, 7),
            dtype=self.torch.float32,
            device=self._torch_device,
        )
        return self._edge_input_buffer[:capacity]

    def predict_edge(self, q_from: Sequence[float], q_to: Sequence[float]) -> tuple[float, int]:
        edge = np.stack(
            (
                np.asarray(q_from, dtype=np.float32),
                np.asarray(q_to, dtype=np.float32),
            ),
            axis=0,
        )[None, :, :]
        probabilities, labels = self.predict_edges(edge)
        return float(probabilities[0]), int(labels[0])

    def predict_path(self, path_nodes: Sequence[Sequence[float]]) -> PathCollisionPrediction:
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
    except ModuleNotFoundError:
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
                "Install torch into this Python, or pass torch_venv_path to the venv "
                "that contains torch."
            ) from second_exc
        except Exception as second_exc:
            raise RuntimeError(
                "Found a candidate PyTorch installation after adding virtualenv paths, "
                f"but importing it failed with {type(second_exc).__name__}: {second_exc}\n"
                f"sys.executable: {sys.executable}\n"
                f"VIRTUAL_ENV: {os.environ.get('VIRTUAL_ENV', '') or '(not set)'}"
            ) from second_exc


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
