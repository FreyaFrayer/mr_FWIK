from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

from .types import IKSolution, TaskPoint


class IKSolutionH5Recorder:
    """Write sampled IK candidates to /ik_solutions in an HDF5 file."""

    dataset_name = "ik_solutions"

    def __init__(
        self,
        path: str | Path,
        *,
        num_samples: int,
        num_task_points: int,
        num_solutions: int,
        dof: int = 7,
    ) -> None:
        try:
            import h5py  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "IK solution recording requires h5py. Install python3-h5py or pip install h5py."
            ) from exc

        raw_path = Path(path).expanduser()
        self.path = raw_path if raw_path.is_absolute() else Path.cwd() / raw_path
        self.path.parent.mkdir(parents=True, exist_ok=True)

        self.num_samples = max(1, int(num_samples))
        self.num_task_points = max(1, int(num_task_points))
        self.num_solutions = max(1, int(num_solutions))
        self.dof = max(1, int(dof))
        self.shape = (
            self.num_samples,
            self.num_task_points,
            self.num_solutions,
            self.dof,
        )

        self._h5 = h5py.File(str(self.path), "a")
        self._dataset = self._open_or_create_dataset()

    def close(self) -> None:
        self._h5.close()

    def __enter__(self) -> "IKSolutionH5Recorder":
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    def record(self, point: TaskPoint, candidates: Sequence[IKSolution]) -> None:
        if point.sample_index is None or point.task_point_index is None:
            raise RuntimeError(
                "IK solution recording requires TaskPoint.sample_index and task_point_index"
            )

        sample_index = int(point.sample_index)
        task_point_index = int(point.task_point_index)
        if sample_index < 0 or sample_index >= self.num_samples:
            raise IndexError(
                f"sample_index={sample_index} outside [0, {self.num_samples})"
            )
        if task_point_index < 0 or task_point_index >= self.num_task_points:
            raise IndexError(
                f"task_point_index={task_point_index} outside [0, {self.num_task_points})"
            )

        values = np.full((self.num_solutions, self.dof), np.nan, dtype=np.float64)
        for index, solution in enumerate(list(candidates)[: self.num_solutions]):
            q = np.asarray(solution.joint_positions, dtype=np.float64)
            if q.shape != (self.dof,):
                raise ValueError(
                    f"IK solution joint vector shape {q.shape} does not match dof={self.dof}"
                )
            values[index, :] = q

        self._dataset[sample_index, task_point_index, :, :] = values
        self._h5.flush()

    def _open_or_create_dataset(self):
        if self.dataset_name in self._h5:
            dataset = self._h5[self.dataset_name]
            if tuple(int(v) for v in dataset.shape) == self.shape:
                self._write_attrs(dataset)
                return dataset
            del self._h5[self.dataset_name]

        dataset = self._h5.create_dataset(
            self.dataset_name,
            shape=self.shape,
            dtype="f8",
            fillvalue=np.nan,
        )
        dataset[...] = np.nan
        self._write_attrs(dataset)
        return dataset

    def _write_attrs(self, dataset) -> None:
        dataset.attrs["axis_0"] = "sample_index"
        dataset.attrs["axis_1"] = "task_point_index"
        dataset.attrs["axis_2"] = "ik_solution_index"
        dataset.attrs["axis_3"] = "joint_index"
        dataset.attrs["index_base"] = 0
        dataset.attrs["missing_value"] = "NaN"
