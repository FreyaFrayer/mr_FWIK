from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .types import TaskPoint


class TaskPointDataset:
    """Reader for HDF5 task-point files.

    Supported layouts:
      - task_poses[sample_index, point_index, 7] plus initial_joint_positions[sample_index, 7]
      - samples[sample_index, point_index + 1, 7], where samples[:, 0, :] is initial q
      - legacy: poses[sample_index, point_index, 7] or poses[point_index, 7]
    """

    _INITIAL_JOINT_DATASETS = (
        "initial_joint_positions",
        "initial_q",
        "initial_configuration",
        "start_joint_positions",
        "start_q",
        "q0",
    )

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).expanduser().resolve()
        if not self.path.exists():
            raise FileNotFoundError(str(self.path))
        try:
            import h5py  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "TaskPointDataset requires h5py. Install python3-h5py or pip install h5py."
            ) from exc

        self._h5 = h5py.File(str(self.path), "r")
        self._pose_dataset_name, self._poses_are_embedded_in_samples = self._select_pose_dataset()
        self._initial_dataset_name, self._initial_embedded_in_samples = self._select_initial_dataset()
        self._validate_pose_dataset()
        self._validate_initial_dataset()

    def _select_pose_dataset(self) -> tuple[str, bool]:
        for name in ("task_poses", "poses"):
            if name in self._h5:
                return name, False
        if "samples" in self._h5:
            return "samples", True
        raise KeyError(
            f"missing task pose dataset in {self.path}; expected one of "
            "'task_poses', 'poses', or 'samples'"
        )

    def _select_initial_dataset(self) -> tuple[str | None, bool]:
        for name in self._INITIAL_JOINT_DATASETS:
            if name in self._h5:
                return name, False
        if "samples" in self._h5:
            return "samples", True
        return None, False

    def _validate_pose_dataset(self) -> None:
        shape = self._shape(self._pose_dataset_name)
        if len(shape) not in (2, 3):
            raise ValueError(
                f"'{self._pose_dataset_name}' must be 2D or 3D, got shape={shape}"
            )
        if shape[-1] != 7:
            raise ValueError(
                f"'{self._pose_dataset_name}' last dimension must be 7 "
                f"[x,y,z,qx,qy,qz,qw], got {shape}"
            )
        if self._poses_are_embedded_in_samples:
            point_axis = 0 if len(shape) == 2 else 1
            if shape[point_axis] < 2:
                raise ValueError(
                    f"'samples' must contain one initial q plus at least one task pose, "
                    f"got shape={shape}"
                )

    def _validate_initial_dataset(self) -> None:
        if self._initial_dataset_name is None:
            return

        shape = self._shape(self._initial_dataset_name)
        if self._initial_embedded_in_samples:
            if len(shape) not in (2, 3) or shape[-1] != 7:
                raise ValueError(
                    f"'samples' initial configuration source must be 2D or 3D with "
                    f"last dimension 7, got shape={shape}"
                )
            return

        if len(shape) == 1:
            if shape[0] != 7:
                raise ValueError(
                    f"'{self._initial_dataset_name}' must contain 7 joints, got shape={shape}"
                )
            return
        if len(shape) == 2 and shape[-1] == 7:
            if shape[0] != self.sample_count:
                raise ValueError(
                    f"'{self._initial_dataset_name}' first dimension must match "
                    f"sample_count={self.sample_count}, got shape={shape}"
                )
            return
        raise ValueError(
            f"'{self._initial_dataset_name}' must have shape (7,) or (sample_count, 7), "
            f"got shape={shape}"
        )

    def close(self) -> None:
        self._h5.close()

    def __enter__(self) -> "TaskPointDataset":
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    @property
    def sample_count(self) -> int:
        poses = self._h5[self._pose_dataset_name]
        if len(poses.shape) == 2:
            return 1
        return int(poses.shape[0])

    @property
    def points_per_sample(self) -> int:
        poses = self._h5[self._pose_dataset_name]
        point_axis = 0 if len(poses.shape) == 2 else 1
        count = int(poses.shape[point_axis])
        return count - 1 if self._poses_are_embedded_in_samples else count

    @property
    def dof(self) -> int:
        if self.has_initial_joint_positions:
            return int(self._shape(self._initial_dataset_name or "")[-1])
        if "joint_positions" not in self._h5:
            return 0
        return int(self._h5["joint_positions"].shape[-1])

    @property
    def has_joint_positions(self) -> bool:
        return "joint_positions" in self._h5

    @property
    def has_initial_joint_positions(self) -> bool:
        return self._initial_dataset_name is not None

    @property
    def joint_names(self) -> list[str]:
        raw = self._read_attr("joint_names_json", "[]")
        try:
            return [str(v) for v in json.loads(str(raw))]
        except Exception:
            return []

    @property
    def pose_columns(self) -> list[str]:
        raw = self._read_attr("pose_columns_json", "[]")
        try:
            return [str(v) for v in json.loads(str(raw))]
        except Exception:
            return ["x", "y", "z", "qx", "qy", "qz", "qw"]

    def poses(self, sample_index: int) -> np.ndarray:
        self._check_sample_index(sample_index)
        poses = self._h5[self._pose_dataset_name]
        if len(poses.shape) == 2:
            data = poses[1:, :] if self._poses_are_embedded_in_samples else poses[:, :]
            return np.asarray(data, dtype=np.float64)
        data = (
            poses[int(sample_index), 1:, :]
            if self._poses_are_embedded_in_samples
            else poses[int(sample_index), :, :]
        )
        return np.asarray(data, dtype=np.float64)

    def initial_joint_positions(self, sample_index: int) -> np.ndarray:
        if self._initial_dataset_name is None:
            raise KeyError(
                f"{self.path} has no initial joint configuration. Expected one of "
                f"{', '.join(self._INITIAL_JOINT_DATASETS)} or a 'samples' dataset "
                "with samples[:, 0, :] as the initial configuration."
            )
        self._check_sample_index(sample_index)
        dataset = self._h5[self._initial_dataset_name]
        if self._initial_embedded_in_samples:
            if len(dataset.shape) == 2:
                return np.asarray(dataset[0, :], dtype=np.float64)
            return np.asarray(dataset[int(sample_index), 0, :], dtype=np.float64)
        if len(dataset.shape) == 1:
            return np.asarray(dataset[:], dtype=np.float64)
        return np.asarray(dataset[int(sample_index), :], dtype=np.float64)

    def joint_positions(self, sample_index: int) -> np.ndarray:
        if "joint_positions" not in self._h5:
            raise KeyError(
                f"{self.path} has no 'joint_positions'. Provide current_joint_positions "
                "explicitly when running FutureWindowIK."
            )
        self._check_sample_index(sample_index)
        joint_positions = self._h5["joint_positions"]
        if len(joint_positions.shape) == 2:
            return np.asarray(joint_positions[:, :], dtype=np.float64)
        return np.asarray(joint_positions[int(sample_index), :, :], dtype=np.float64)

    def task_points(self, sample_index: int) -> list[TaskPoint]:
        poses = self.poses(sample_index)
        names = self.names(sample_index)
        out: list[TaskPoint] = []
        for idx, pose in enumerate(poses):
            name = names[idx] if idx < len(names) else f"p{idx + 1:02d}"
            out.append(
                TaskPoint(
                    point_id=int(idx),
                    pose_xyzw=pose.tolist(),
                    name=str(name),
                    sample_index=int(sample_index),
                    task_point_index=int(idx),
                )
            )
        return out

    def names(self, sample_index: int) -> list[str]:
        self._check_sample_index(sample_index)
        if "names" not in self._h5:
            return [f"p{i + 1:02d}" for i in range(self.points_per_sample)]
        names_ds = self._h5["names"]
        if len(names_ds.shape) == 1:
            raw: Sequence[Any] = names_ds[:]
        else:
            raw = names_ds[int(sample_index), :]
        names: list[str] = []
        for item in raw:
            if isinstance(item, bytes):
                names.append(item.decode("utf-8"))
            else:
                names.append(str(item))
        if len(names) == self.points_per_sample + 1 and self.has_initial_joint_positions:
            names = names[1:]
        return names

    def _check_sample_index(self, sample_index: int) -> None:
        if int(sample_index) < 0 or int(sample_index) >= self.sample_count:
            raise IndexError(f"sample_index {sample_index} outside [0, {self.sample_count})")

    def _shape(self, name: str) -> tuple[int, ...]:
        return tuple(int(v) for v in self._h5[name].shape)

    def _read_attr(self, name: str, default: Any) -> Any:
        value = self._h5.attrs.get(name, default)
        if isinstance(value, bytes):
            return value.decode("utf-8")
        return value
