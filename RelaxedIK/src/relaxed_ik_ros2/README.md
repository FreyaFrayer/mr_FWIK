# RelaxedIK ROS 2 for Ubuntu 24.04 / ROS 2 Jazzy

This package is adapted from `uwgraphics/relaxed_ik_ros2` and includes the
RangedIK `relaxed_ik_core` Rust source used by that wrapper.

The default experiment configuration is Panda:

- settings: `relaxed_ik_core/configs/example_settings/panda_jazzy.yaml`
- URDF: `relaxed_ik_core/configs/urdfs/panda_jazzy.urdf`
- base link: `panda_link0`
- end-effector link: `panda_link8`

## Build

```bash
cd /Users/freya/Desktop/data_window/00/RelaxedIK
source /opt/ros/jazzy/setup.bash
rosdep install --from-paths src --ignore-src -r -y
colcon build --symlink-install
source install/setup.bash
```

`colcon build` invokes `cargo build` for `relaxed_ik_core` by default. If Rust is
not installed, install it first:

```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
source "$HOME/.cargo/env"
```

To build the Rust library manually instead:

```bash
cd src/relaxed_ik_ros2/relaxed_ik_core
cargo build
cd ../../..
colcon build --symlink-install --cmake-args -DRELAXED_IK_BUILD_CORE=OFF
```

## Run

```bash
ros2 launch relaxed_ik_ros2 demo.launch.py
```

The solver exposes:

- topic input: `/relaxed_ik/ee_pose_goals` (`relaxed_ik_ros2/msg/EEPoseGoals`)
- topic input: `/relaxed_ik/ee_vel_goals` (`relaxed_ik_ros2/msg/EEVelGoals`)
- service input: `/relaxed_ik/solve_pose` (`relaxed_ik_ros2/srv/IKPose`)
- output: `/relaxed_ik/joint_angle_solutions` (`sensor_msgs/msg/JointState`)

Keyboard velocity input is available after the launch:

```bash
ros2 run relaxed_ik_ros2 keyboard_input.py
```

## Batch benchmark

```bash
cd /Users/freya/Desktop/data_window/00/RelaxedIK
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install
source install/setup.bash
ros2 launch relaxed_ik_ros2 batch_performance.launch.py
```

The benchmark defaults to `../task_point_dataset_200.h5`, `num_sample:=200`,
and `num_points:=20`. It records per-point RelaxedIK solve time, sums the
sample execution time from Pilz PTP trajectory durations, and logs
`start_col`, `goal_col`, `path_col`, and `segment_collision` without treating
self-collision as an error.
