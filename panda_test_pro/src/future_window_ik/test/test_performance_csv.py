from __future__ import annotations

import csv

import numpy as np

from future_window_ik import planning as planning_module
from future_window_ik.performance_node import (
    BenchmarkRow,
    _format_default_output_name,
    _resolve_output_path,
    _with_total_execution_time,
    _write_csv,
)
from future_window_ik.planning import JointPlanResult, inspect_plan_self_collision


def test_total_execution_time_is_recorded_on_last_task_point_row(tmp_path) -> None:
    rows = _with_total_execution_time(
        [
            _row(task_point_index=1, execution_time_s=0.25),
            _row(task_point_index=2, execution_time_s=0.50, segment_self_collision=True),
            _row(task_point_index=3, execution_time_s=1.25),
        ]
    )

    assert [row.total_execution_time_s for row in rows] == [None, None, 2.0]
    assert [row.sample_self_collision_segment_count for row in rows] == [None, None, 1]

    output_csv = tmp_path / "performance.csv"
    _write_csv(output_csv, rows)

    with output_csv.open(newline="", encoding="utf-8") as handle:
        written_rows = list(csv.DictReader(handle))

    assert "total_execution_time_s" in written_rows[0]
    assert [row["total_execution_time_s"] for row in written_rows] == ["", "", "2"]
    assert "segment_self_collision" in written_rows[0]
    assert [row["segment_self_collision"] for row in written_rows] == ["0", "1", "0"]
    assert "sample_self_collision_segment_count" in written_rows[0]
    assert [row["sample_self_collision_segment_count"] for row in written_rows] == ["", "", "1"]


def test_default_output_name_includes_task_solution_window_and_timestamp() -> None:
    assert (
        _format_default_output_name(
            task_index=1,
            num_solutions=100,
            window_size=3,
            timestamp="20260502_143012",
        )
        == "FWIK_t001_ns100_ws003_20260502_143012.csv"
    )


def test_resolve_output_path_uses_generated_name_for_directory(tmp_path) -> None:
    output_path = _resolve_output_path(
        str(tmp_path),
        task_index=1,
        num_solutions=100,
        window_size=3,
    )

    assert output_path.parent == tmp_path
    assert output_path.name.startswith("FWIK_t001_ns100_ws003_")
    assert output_path.suffix == ".csv"


def test_resolve_output_path_uses_csv_dir_for_default_name(monkeypatch, tmp_path) -> None:
    monkeypatch.chdir(tmp_path)

    output_path = _resolve_output_path(
        "",
        task_index=1,
        num_solutions=100,
        window_size=3,
    )

    assert output_path.parent.resolve() == (tmp_path / "csv_dir").resolve()
    assert output_path.name.startswith("FWIK_t001_ns100_ws003_")
    assert output_path.suffix == ".csv"


def test_inspect_plan_self_collision_counts_segment_once(monkeypatch) -> None:
    monkeypatch.setattr(planning_module, "make_robot_state", lambda ctx, q: np.asarray(q, dtype=float))
    ctx = _CollisionContext(collision_checker=lambda state: bool(float(state[0]) >= 0.5))
    plan = JointPlanResult(
        status="ok",
        trajectory_time_s=1.0,
        planning_elapsed_s=0.1,
        final_joint_positions=[1.0, 0.0],
        trajectory_msg=_TrajectoryMsg([[0.25, 0.0], [0.75, 0.0], [1.0, 0.0]]),
    )

    report = inspect_plan_self_collision(
        ctx,
        plan,
        start_q=[0.0, 0.0],
        goal_q=[1.0, 0.0],
        interpolation_steps=0,
    )

    assert report.has_self_collision is True
    assert report.collision_states == 1


def _row(
    *,
    task_point_index: int,
    execution_time_s: float,
    segment_self_collision: bool = False,
) -> BenchmarkRow:
    return BenchmarkRow(
        data_id=1,
        task_point_index=task_point_index,
        position_error_m=0.0,
        orientation_error_rad=0.0,
        selection_time_s=0.0,
        execution_time_s=execution_time_s,
        segment_self_collision=segment_self_collision,
    )


class _CollisionContext:
    def __init__(self, collision_checker) -> None:
        self.joint_names = ["j0", "j1"]
        self.collision_checker = collision_checker


class _TrajectoryMsg:
    def __init__(self, positions: list[list[float]]) -> None:
        self.joint_trajectory = _JointTrajectory(positions)


class _JointTrajectory:
    def __init__(self, positions: list[list[float]]) -> None:
        self.joint_names = ["j0", "j1"]
        self.points = [_TrajectoryPoint(q) for q in positions]


class _TrajectoryPoint:
    def __init__(self, positions: list[float]) -> None:
        self.positions = positions
