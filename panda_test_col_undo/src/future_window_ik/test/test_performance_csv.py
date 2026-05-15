from __future__ import annotations

import csv

from future_window_ik.performance_node import (
    BenchmarkRow,
    _format_default_output_name,
    _resolve_output_path,
    _with_total_execution_time,
    _write_csv,
)


def test_total_execution_time_is_recorded_on_last_task_point_row(tmp_path) -> None:
    rows = _with_total_execution_time(
        [
            _row(task_point_index=1, execution_time_s=0.25),
            _row(task_point_index=2, execution_time_s=0.50),
            _row(task_point_index=3, execution_time_s=1.25),
        ]
    )

    assert [row.total_execution_time_s for row in rows] == [None, None, 2.0]

    output_csv = tmp_path / "performance.csv"
    _write_csv(output_csv, rows)

    with output_csv.open(newline="", encoding="utf-8") as handle:
        written_rows = list(csv.DictReader(handle))

    assert "total_execution_time_s" in written_rows[0]
    assert [row["total_execution_time_s"] for row in written_rows] == ["", "", "2"]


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


def _row(*, task_point_index: int, execution_time_s: float) -> BenchmarkRow:
    return BenchmarkRow(
        data_id=1,
        task_point_index=task_point_index,
        position_error_m=0.0,
        orientation_error_rad=0.0,
        selection_time_s=0.0,
        execution_time_s=execution_time_s,
    )
