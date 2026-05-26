from __future__ import annotations

from pathlib import Path

import numpy as np

from .types import TaskPoint


class TaskPointDataset:
    """Reader for task_point_dataset.npz."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).expanduser().resolve()
        self._npz = np.load(str(self.path), allow_pickle=False)
        self._task_poses = self._npz["task_poses"]
        self._initial_joint_positions = self._npz["initial_joint_positions"]

    def close(self) -> None:
        if self._npz is not None:
            self._npz.close()
            self._npz = None

    def __enter__(self) -> "TaskPointDataset":
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    @property
    def sample_count(self) -> int:
        return int(self._task_poses.shape[0])

    @property
    def points_per_sample(self) -> int:
        return int(self._task_poses.shape[1])

    @property
    def dof(self) -> int:
        return int(self._initial_joint_positions.shape[-1])

    @property
    def has_initial_joint_positions(self) -> bool:
        return True

    def poses(self, sample_index: int) -> np.ndarray:
        data = self._task_poses[int(sample_index), :, :]
        return np.asarray(data, dtype=np.float64)

    def initial_joint_positions(self, sample_index: int) -> np.ndarray:
        data = self._initial_joint_positions[int(sample_index), :]
        return np.asarray(data, dtype=np.float64)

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
        del sample_index
        return [f"p{i + 1:02d}" for i in range(self.points_per_sample)]
