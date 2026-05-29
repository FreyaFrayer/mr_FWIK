# FutureWindow Pipeline

This package contains a resident three-stream FutureWindowIK benchmark:

- `TaskStream`: loads each sample's full task-point sequence once, then serves lookahead windows from memory.
- `FWIKDecisionStream`: keeps one `FutureWindowIK` object resident and generates runtime IK candidates for each current lookahead window. It does not read an IK solution HDF5/NPY/CSV database.
- `ExecutionStream`: keeps the Pilz/PTP planner resident and uses only the returned trajectory duration as execution time.
- `PipelineTimer`: computes `step_overlap_time_sec = max(decision_time_sec, execution_time_sec)` and sample-level totals.

The step CSV intentionally contains only:

```text
sample_id, task_point_id, chosen_path_rank, decision_time_sec,
execution_time_sec, step_overlap_time_sec, edge_collision_status,
num_collision_rejected, step_status
```

Run through ROS 2 after building/sourcing this workspace:

```bash
ros2 launch future_window_pipeline future_window_pipeline.launch.py
```

MCC mode selection uses `method:=mcc mcc_mode:=simple|nearest|retry`.  The launch
also accepts `mode:=nearest` as a `mcc_mode` alias and `method:=nearest|retry` as
MCC-mode shorthand.

The launch file has no `ik_solutions_h5_path` argument; IK candidates are generated
online through MoveIt/IK for every decision window.

The task stream reads `task_point_dataset.npz` by default.  The expected NumPy
keys are `task_poses[sample, point, 7]` and
`initial_joint_positions[sample, 7]`.

FWIK edge-collision model filtering is enabled by default through
`edge_collision:=true` and loads `model_92.pt` from this package.  Disable it with
`edge_collision:=false`; in that case the decision stream uses the top-ranked
FutureWindowIK path directly and performs no separate edge-collision filter.
By default, collision screening is limited to the first `col_win_size:=2`
adjacent joint-space edges inside the FWIK window; `col_win_size` must be in
`[1, window_size]`.
If all ranked paths are rejected and `col_win_size` is greater than 1, FWIK
falls back to a first-edge-only edge-collision pass before selecting a single
candidate.  With `col_win_size:=1`, there is no fallback and the step fails if
all first edges are predicted colliding.
When enabled, edge checks are progressive: `edge_collision_prefill_paths:=1`
checks only the top-ranked path first, and `edge_collision_chunk_paths:=8`
controls how many additional ranked paths are batched if more candidates are
needed.  Edge predictions are cached within each sample; tune the bounded cache
with `edge_collision_cache_max_edges:=50000`, or disable cross-segment caching
with `edge_collision_cache_max_edges:=0`.

The TRAC-IK parameters used by the launch file are vendored in this package at
`config/trac_ik_kinematics.yaml`, so the pipeline does not rely on a sibling
workspace copy of the Panda MoveIt configuration for IK solver settings.

`num_points:=0` means use every task point in each sample.  Pass a positive value
only when you intentionally want to benchmark a prefix of each sample.

The required `future_window_ik` Python core modules are vendored inside this
package, so the pipeline does not require an external `future_window_ik` source
checkout to be present or sourced at runtime.
