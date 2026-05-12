from __future__ import annotations

import csv

from mcc_performance.performance_node import (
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

    assert list(written_rows[0].keys()) == [
        "data_id",
        "task_point_index",
        "position_error_m",
        "orientation_error_rad",
        "calculation_time_s",
        "execution_time_s",
        "total_execution_time_s",
    ]
    assert [row["total_execution_time_s"] for row in written_rows] == ["", "", "2"]


def test_default_output_name_includes_sample_task_count_and_timestamp() -> None:
    assert (
        _format_default_output_name(
            task_index=1,
            task_num=20,
            timestamp="20260503_143012",
        )
        == "MCC_t001_n020_20260503_143012.csv"
    )


def test_resolve_output_path_uses_generated_name_for_directory(tmp_path) -> None:
    output_path = _resolve_output_path(
        str(tmp_path),
        task_index=1,
        task_num=20,
    )

    assert output_path.parent == tmp_path
    assert output_path.name.startswith("MCC_t001_n020_")
    assert output_path.suffix == ".csv"


def _row(*, task_point_index: int, execution_time_s: float) -> BenchmarkRow:
    return BenchmarkRow(
        data_id=1,
        task_point_index=task_point_index,
        position_error_m=0.0,
        orientation_error_rad=0.0,
        calculation_time_s=0.001,
        execution_time_s=execution_time_s,
    )

