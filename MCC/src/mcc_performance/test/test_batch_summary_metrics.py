from __future__ import annotations

import csv
import importlib.util
from pathlib import Path


def test_batch_summary_csv_records_sample_metrics(tmp_path) -> None:
    batch = _load_batch_script()
    sample_csv = tmp_path / "task_001.csv"
    with sample_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "sample_id",
                "num_points",
                "ik_time_sum_s",
                "total_execution_time_s",
                "failed_segment_count",
                "successful_segment_count",
                "total_replan_count",
                "replan_segment_count",
                "successful_execution_time_sum_s",
                "successful_execution_time_avg_s",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "sample_id": 1,
                "num_points": 3,
                "ik_time_sum_s": 0.6,
                "total_execution_time_s": 4.0,
                "failed_segment_count": 1,
                "successful_segment_count": 2,
                "total_replan_count": 3,
                "replan_segment_count": 2,
                "successful_execution_time_sum_s": 4.0,
                "successful_execution_time_avg_s": 2.0,
            }
        )

    metrics = batch._read_sample_metrics(sample_csv)
    assert metrics["total_replan_count"] == 3
    assert metrics["replan_segment_count"] == 2
    assert metrics["failed_segment_count"] == 1
    assert metrics["successful_segment_count"] == 2
    assert metrics["total_find_time_s"] == 0.6
    assert metrics["successful_execution_time_sum_s"] == 4.0
    assert metrics["successful_execution_time_avg_s"] == 2.0

    summary_csv = tmp_path / "execution_time_summary.csv"
    batch._write_summary_csv(
        summary_csv=summary_csv,
        sample_indices=[0],
        metrics_by_sample={0: metrics},
    )
    rows = list(csv.reader(summary_csv.open(newline="", encoding="utf-8")))

    assert rows[0] == ["sample_id", "1"]
    assert ["total_replan_count", "3"] in rows
    assert ["replan_segment_count", "2"] in rows
    assert ["successful_execution_time_avg_s", "2"] in rows


def _load_batch_script():
    script = Path(__file__).resolve().parents[3] / "scripts" / "batch_mcc_performance.py"
    spec = importlib.util.spec_from_file_location("batch_mcc_performance", script)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module
