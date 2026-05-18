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
  window_size:=5 \
  candidate_count:=16
```

The HDF5 reader supports the generated format with `task_poses` plus
`initial_joint_positions`, or `samples` where `samples[:, 0, :]` stores the
initial 7-axis joint configuration and `samples[:, 1:, :]` stores task poses.
For legacy HDF5 files that only contain `poses`, pass the start configuration
explicitly as `current_joint_positions:=q1,q2,q3,q4,q5,q6,q7`. An explicit
`current_joint_positions` value always overrides the dataset start.

Self-collision filtering is disabled by default during IK selection and start
state validation. Intermediate-state penalty terms are optional and disabled by
default. Enable them independently with `enable_self_collision_penalty:=true`,
`enable_singularity_penalty:=true`, or
`enable_near_joint_limit_penalty:=true`; their weights remain `w_col`, `w_sin`,
and `w_lim`.

Sampled IK candidates are recorded by default to `data/ik_solutions.h5` in the
dataset `/ik_solutions` with shape
`(num_samples, num_task_points, num_solutions, 7)`. Missing candidate slots are
stored as `NaN`. Pass `ik_solutions_h5_path:=""` to disable recording, or set it
to another HDF5 path.

Pilz execution also records the chosen IK id and self-collision flags by default
to `data/result_and_collision.h5`. The dataset `/result_and_collision` has shape
`(num_samples, num_task_points, 1, 1, 1)` and a compound dtype with fields
`chosen_ik_id`, `ik_col`, and `path_col`. `ik_col` is `1` when the chosen target
configuration is self-colliding. `path_col` is `1` when both the start and target
configuration are collision-free but an interpolated point along the planned
motion is self-colliding.

## Performance CSV

```bash
ros2 launch future_window_ik future_window_ik_performance.launch.py \
  dataset_path:=../task_point_dataset.h5 \
  task_num:=20 \
  window_size:=3 \
  num_solutions:=100
```

The performance node reads every sample from `task_point_dataset.h5`, truncates
each sample to the first `task_num` task points, uses the sample's initial joint
configuration when present, runs `FutureWindowIK`, and uses Pilz joint-to-joint
planning to measure execution time. Legacy `poses`-only datasets still fall back
to sampling a valid random start joint configuration. When `output_csv` is not
specified, the CSV is written under `./csv_dir/` with a generated filename:
`FWIK_t001_ns100_ws003_YYYYMMDD_HHMMSS.csv`, where `t` is
`sample_start_index`, `ns` is `num_solutions`/`candidate_count`, and `ws` is
`window_size`. The CSV columns are:

```text
data_id,task_point_index,position_error_m,orientation_error_rad,selection_time_s,execution_time_s,total_execution_time_s
```

## IK Solution Database

Generate an IK-only database without running future-window selection or Pilz
execution:

```bash
ros2 launch future_window_ik future_window_ik_build_ik_database.launch.py \
  dataset_path:=../task_point_dataset.h5 \
  num_solutions:=100 \
  ik_solutions_h5_path:=data/ik_solutions.h5
```

The output dataset is `/ik_solutions` with shape
`(num_samples, num_task_points, num_solutions, 7)`. `task_num:=0` means all
task points in each sample; use `sample_start_index` and `sample_limit` to build
a subset while preserving the original sample index positions in the output.
Panda position limits are constrained to the URDF `safety_controller` soft
limits through `config/joint_limits.yaml`, so regenerate the IK database after
changing those limits.

## Offline Sliding-Window IK ID Selection

After building an IK database, select candidate ids from the precomputed
solutions without re-running IK:

```bash
python3 scripts/select_future_window_ik_ws3_from_database.py \
  --dataset-path ../task_point_dataset_200.h5 \
  --ik-solutions-h5 ../ik_solutions_200.h5 \
  --window-size 3 \
  --output-csv data/future_window_ik_ws3_selected_ids.csv \
  --planner trapezoid
```

The script uses `FutureWindowIK` with configurable `--window-size` and writes one
future-id column per window slot:

```text
sample_id,start_task_point_id,future1_id,...,futureN_id
```

The first `start_task_point_id` for each sample is `0`. On each slide, the
previous `future1_id` becomes the next row's `start_task_point_id`.
When `--output-csv` or `--validation-csv` is omitted, the filename uses the
chosen window size, such as `future_window_ik_ws5_selected_ids.csv`.

`--planner trapezoid` is the default and uses the joint-space trapezoid time
model for DP edge costs. `--planner pilz` uses Pilz joint planning for edge
costs and marks an edge infeasible (`inf`) when Pilz planning fails or the
checked trajectory is self-colliding. The Pilz mode requires the ROS/MoveIt
environment and is much more expensive because each candidate edge may invoke a
planner call; start with a small `--sample-limit` or `--num-solutions`.

Run Pilz mode through launch so the node receives the MoveIt robot description
and planner parameters:

```bash
ros2 launch future_window_ik future_window_ik_select_from_database.launch.py \
  planner:=pilz \
  window_size:=3 \
  dataset_path:=../task_point_dataset_200.h5 \
  ik_solutions_h5_path:=../ik_solutions_200.h5 \
  output_csv:=../future_window_ik_ws3_selected_ids_pilz.csv \
  sample_limit:=1 \
  num_solutions:=20
```

To keep trapezoid DP selection but validate the executed sliding-window sequence
with Pilz afterward, enable `validate_with_pilz`. This writes the selected ids,
a per-task Pilz validation CSV, and `/result_and_collision`:

```bash
ros2 launch future_window_ik future_window_ik_select_from_database.launch.py \
  planner:=trapezoid \
  validate_with_pilz:=true \
  window_size:=3 \
  dataset_path:=../task_point_dataset_200.h5 \
  ik_solutions_h5_path:=../ik_solutions_200.h5 \
  output_csv:=../future_window_ik_ws3_selected_ids.csv \
  validation_csv:=../future_window_ik_ws3_pilz_validation.csv \
  result_and_collision_h5_path:=../result_and_collision.h5
```

To rank each selected id against all 200 candidates for the corresponding next
task point by single-step trapezoid motion time:

```bash
python3 scripts/analyze_future_window_ik_ws3_orders.py \
  --selected-ids-csv ../future_window_ik_ws3_selected_ids.csv \
  --dataset-path ../task_point_dataset_200.h5 \
  --ik-solutions-h5 ../ik_solutions_200.h5 \
  --window-size 3 \
  --output-csv ../future_window_ik_ws3_selected_orders.csv
```

The output columns are:

```text
sample_id,start_task_point_id,future1_order,...,futureN_order
```

For the order analyzer, `--window-size 0` infers the window size from the
`future*_id` columns in the selected-id CSV.

To record the top 10 full-window paths by total trapezoid motion time for each
sliding window:

```bash
python3 scripts/rank_future_window_ik_path_costs.py \
  --dataset-path ../task_point_dataset_200.h5 \
  --ik-solutions-h5 ../ik_solutions_200.h5 \
  --window-size 3 \
  --sample-num 20 \
  --output-csv ../future_window_ik_ws3_top10_paths.csv
```

The output columns are:

```text
sample_id,start_task_point_id,path_rank,future1_id,...,futureN_id
```

`path_rank` is 1 for the lowest-cost path and 10 for the tenth-lowest-cost path.
The next sliding window advances with the rank-1 path's `future1_id`, matching
the selected-id CSV chain. `--sample-num N` limits processing to the first `N`
samples in the dataset.

## Self-Collision Risk Dataset

Generate the edge-level Pilz PTP self-collision table from
`task_point_dataset_200.h5` and `ik_solutions_200.h5`:

```bash
ros2 launch future_window_ik future_window_ik_generate_self_collision_dataset.launch.py \
  dataset_path:=../task_point_dataset_200.h5 \
  ik_solutions_h5_path:=../ik_solutions_200.h5 \
  output_h5:=../self_collision_ws3_200.h5 \
  window_size:=3 \
  num_solutions:=200 \
  overwrite:=true
```

The default output writes `/edge_collision_dataset` with fields
`sample_id,from_task_point_id,to_task_point_id,from_ik_id,to_ik_id,edge_collision_status`.
To also aggregate ws3 candidate risk labels from the edge table, pass
`stage:=all`; this writes `/candidate_collision_probability` with fields
`sample_id,task_point_id,current_ik_id,num_total_paths,num_collision_paths,collision_probability`.
For `window_size:=3` and 200 IK candidates, `num_total_paths` is `200^3 =
8000000`.

Edge generation is expensive because each adjacent IK pair invokes Pilz PTP.
Use a small subset first:

```bash
ros2 launch future_window_ik future_window_ik_generate_self_collision_dataset.launch.py \
  sample_num:=1 \
  num_solutions:=20 \
  output_h5:=../self_collision_ws3_20_smoke.h5 \
  overwrite:=true
```

`sample_num:=N` reads the first `N` samples from `../task_point_dataset_200.h5`.
The generator prints text progress bars to stderr for overall edge generation,
the active edge pair, and probability aggregation. The launch file defaults
`ros_log_level:=error` so MoveIt INFO/WARN logs do not hide the progress
messages; set `ros_log_level:=warn` or `ros_log_level:=info` only when
debugging MoveIt internals.
Interrupted runs can continue with `resume:=true`. After all edge rows are
complete, probabilities can be recomputed without planning:

```bash
ros2 launch future_window_ik future_window_ik_generate_self_collision_dataset.launch.py \
  output_h5:=../self_collision_ws3_200.h5 \
  stage:=probabilities
```

## Visualize All IK Solutions for One Task Point

After building and sourcing the workspace, visualize every finite IK solution
stored for one sample/task point in `ik_solutions_200.h5`:

```bash
ros2 launch future_window_ik future_window_ik_visualize_ik_solutions_h5.launch.py \
  ik_solutions_h5_path:=../ik_solutions_200.h5 \
  dataset_path:=../task_point_dataset_200.h5 \
  sample_index:=0 \
  task_point_index:=0
```

`sample_index` and `task_point_index` are zero-based by default. If you prefer
one-based launch arguments, add `input_index_base:=1`. The node publishes all
finite candidates as a MoveIt `DisplayTrajectory` on `/display_planned_path`
and cycles the current robot state through the same solutions on `/joint_states`.
Use `solution_limit:=N` to preview only the first `N` finite candidates.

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
single-run performance CSV. Extra launch arguments can be appended after `--`:

```bash
python3 scripts/batch_future_window_ik_performance.py -- num_solutions:=100 candidate_count:=100
```
