# RelaxedIK Workspace

ROS 2 Jazzy workspace for the RelaxedIK/RangedIK solver adapted to the local
Panda experiment environment.

```bash
cd /Users/freya/Desktop/data_window/00/RelaxedIK
source /opt/ros/jazzy/setup.bash
rosdep install --from-paths src --ignore-src -r -y
colcon build --symlink-install
source install/setup.bash
ros2 launch relaxed_ik_ros2 demo.launch.py
```

Source basis: https://github.com/uwgraphics/relaxed_ik_ros2

## Batch performance benchmark

The RelaxedIK batch node reads `../task_point_dataset_200.h5` by default, runs
200 samples, and uses the first 20 task points in each sample. RelaxedIK is used
only for IK; segment execution time and path self-collision checks are measured
with MoveIt/Pilz PTP.

```bash
cd /Users/freya/Desktop/data_window/00/RelaxedIK
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install
source install/setup.bash
ros2 launch relaxed_ik_ros2 batch_performance.launch.py
```

Default outputs are written under `csv_dir/`:

- `RelaxedIK_pilz_summary_sample200_points020_*.csv`
- `RelaxedIK_pilz_summary_sample200_points020_*_segments.csv`
