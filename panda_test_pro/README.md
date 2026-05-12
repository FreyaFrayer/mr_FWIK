# panda_test MoveIt2 Workspace

This workspace contains the `future_window_ik` package for Panda 7-DoF
lookahead IK solution selection.

## Build

The package expects a ROS 2 + MoveIt 2 environment with MoveItPy available.
`panda_test/src/moveit_resources` is a source link to
`../dataset_G/src/moveit_resources`, so colcon can build the Panda description
and MoveIt config packages in this workspace.

```bash
cd panda_test
colcon build --symlink-install
source install/setup.bash
```

## Dataset Demo

```bash
ros2 launch future_window_ik future_window_ik_dataset.launch.py \
  dataset_path:=../task_point_dataset.h5 \
  group:=panda_arm \
  tip_link:=panda_link8 \
  window_size:=3 \
  top_num:=10 \
  candidate_count:=16
```

The HDF5 reader supports the generated format with `task_poses` plus
`initial_joint_positions`, or `samples` where `samples[:, 0, :]` stores the
initial 7-axis joint configuration and `samples[:, 1:, :]` stores task poses.
For legacy HDF5 files that only contain `poses`, pass the start configuration
explicitly as `current_joint_positions:=q1,q2,q3,q4,q5,q6,q7`. An explicit
`current_joint_positions` value always overrides the dataset start.

`FutureWindowIK` keeps a branch window of `window_size` task points. For each
branch it ranks the next point's IK candidates by trapezoid joint-motion time,
keeps the first `top_num`, then removes candidates and interpolated branch
edges that are in self-collision. Intermediate-state penalty terms are optional
and disabled by default. Enable them independently with `enable_self_collision_penalty:=true`,
`enable_singularity_penalty:=true`, or
`enable_near_joint_limit_penalty:=true`; their weights remain `w_col`, `w_sin`,
and `w_lim`.

## Performance CSV

```bash
ros2 launch future_window_ik future_window_ik_performance.launch.py \
  dataset_path:=../task_point_dataset.h5 \
  task_num:=20 \
  window_size:=3 \
  top_num:=10 \
  num_solutions:=100
```

The performance node reads every sample from `task_point_dataset.h5`, truncates
each sample to the first `task_num` task points, uses the sample's initial joint
configuration when present, runs `FutureWindowIK`, and uses Pilz PTP
joint-to-joint planning to measure execution time. Legacy `poses`-only datasets
still fall back to sampling a valid random start joint configuration. When
`output_csv` is not specified, the CSV is written under `./csv_dir/` with a
generated filename:
`FWIK_t001_ns100_ws003_YYYYMMDD_HHMMSS.csv`, where `t` is
`sample_start_index`, `ns` is `num_solutions`/`candidate_count`, and `ws` is
`window_size`. The CSV columns are:

```text
data_id,task_point_index,position_error_m,orientation_error_rad,selection_time_s,execution_time_s,segment_self_collision,total_execution_time_s,sample_self_collision_segment_count
```

`segment_self_collision` is `1` when any checked state on that task segment's
Pilz PTP trajectory is in self-collision. One task segment contributes at most
one to `sample_self_collision_segment_count`, even if multiple checked states
collide.

## Batch Performance Sweep

Run this from the `panda_test` workspace after building and sourcing ROS:

```bash
python3 scripts/batch_future_window_ik_performance.py
```

By default it runs `../task_point_dataset.h5` samples 1..200, sweeps
`window_size` from 1..20, stores per-run CSV files and logs under
`batch_future_window_ik/`, and writes the aggregate table to:

```text
batch_future_window_ik/execution_time_summary.csv
```

The aggregate CSV has `ws` as the first column and task numbers as column
headers. Each cell is the `total_execution_time_s` parsed from that
single-run performance CSV. The batch script also writes
`self_collision_segment_summary.csv` with the same shape; each cell is that
sample's `sample_self_collision_segment_count`.

Common launch parameters are exposed directly:

```bash
python3 scripts/batch_future_window_ik_performance.py \
  --top-num 30 \
  --candidate-count 200 \
  --max-attempts-per-point 1500 \
  --keep-going
```

Extra launch arguments can still be appended after `--`.
