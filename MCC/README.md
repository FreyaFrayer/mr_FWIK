# MCC Performance Benchmark

This workspace contains a ROS 2 Python package, `mcc_performance`, for measuring
MoveIt Cartesian Controller behavior with:

1. Trac-IK for each Cartesian task-point pose.
2. Pilz `PTP` for the joint-space path from the current configuration to the
   selected IK solution in the Pilz summary benchmark.

The benchmark reads `task_point_dataset.h5`, uses the sample initial joint
configuration, truncates each sample to `task_num` task points, and writes:

- per-sample CSV rows:
  `data_id, task_point_index, position_error_m, orientation_error_rad, calculation_time_s, execution_time_s, total_execution_time_s`
- a batch summary CSV with one row of sample ids and one row of total execution
  times.

Build from `MCC/`:

```bash
colcon build --symlink-install
source install/setup.bash
```

Run one sample:

```bash
ros2 launch mcc_performance mcc_performance.launch.py \
  dataset_path:=../task_point_dataset.h5 \
  sample_start_index:=0 \
  sample_limit:=1 \
  task_num:=20 \
  output_csv:=mcc_task_001.csv
```

Run the Pilz summary benchmark with explicit IK/Pilz selection mode:

```bash
ros2 launch mcc_performance mcc_pilz_summary_performance.launch.py \
  dataset_path:=../task_point_dataset_200.h5 \
  num_sample:=1 \
  num_points:=20 \
  mode:=retry
```

Pilz summary `mode` values:

- `simple`: find one Trac-IK solution, then run one Pilz `PTP` plan.
- `retry`: if Pilz fails, find a new IK solution and plan again until success
  or `max_ik_attempts` attempts.
- `nearest`: collect up to `max_ik_attempts` IK solutions first, sort them by
  trapezoidal joint-time from the current state, then try Pilz from nearest to
  farthest.

The segment CSV records `calculation_time_s` for each segment as IK search plus
all Pilz planning attempts, along with `planning_attempts`, `replan_count`, and
candidate counts. The per-sample summary CSV records failure/success counts,
`total_replan_count`, `replan_segment_count`, total IK find time, and successful
segment execution totals/averages. The batch `execution_time_summary.csv` is
updated after each sample with those same per-sample metrics.

After each Trac-IK result, the benchmark checks self-collision. Colliding IK
solutions are discarded and Trac-IK is retried with a new seed; all retry and
collision-check time is included in `calculation_time_s`. Tune the retry limit
with `max_ik_attempts:=100`.

Run the default batch:

```bash
python3 scripts/batch_mcc_performance.py
```

`task_num` defaults to 20 and values greater than 50 are rejected.
