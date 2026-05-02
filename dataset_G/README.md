# dataset_G MoveIt Workspace

This workspace follows the `mr_WLA-0301` layout and contains Panda MoveIt
resources under `src/moveit_resources`.

## Packages

- `moveit_resources_panda_description`: Panda URDF/Xacro and visual/collision meshes.
- `moveit_resources_panda_moveit_config`: MoveIt SRDF, planning, controller, kinematics,
  RViz, and launch configuration for Panda.
- `task_point_generator`: Configurable robot task-point generator and RViz visualizer.

## Build

```bash
cd dataset_G
colcon build --symlink-install
source install/setup.bash
```

## Run Demo

```bash
ros2 launch moveit_resources_panda_moveit_config demo.launch.py
```

## Generate Task Points

The generator package is robot-parameterized. Pass the MoveIt config package,
robot name, planning group, and optional tip link/dof/joint fallback bounds from
the launch command.

Panda example: generate one valid random configuration and FK pose:

```bash
ros2 launch task_point_generator generate_one.launch.py \
  robot_name:=moveit_resources_panda \
  moveit_config_package:=moveit_resources_panda_moveit_config \
  kinematics_package:=moveit_resources_panda_moveit_config \
  kinematics_file:=config/trac_ik_kinematics.yaml \
  group:=panda_arm \
  tip_link:=panda_link8 \
  expected_dof:=7
```

Generate 50 points (`p01` ... `p50`) into `data/task_points`:

```bash
ros2 launch task_point_generator generate_50_points.launch.py \
  robot_name:=moveit_resources_panda \
  moveit_config_package:=moveit_resources_panda_moveit_config \
  kinematics_package:=moveit_resources_panda_moveit_config \
  kinematics_file:=config/trac_ik_kinematics.yaml \
  group:=panda_arm \
  tip_link:=panda_link8 \
  expected_dof:=7
```

Generate an HDF5 dataset with 200 task-point poses into
`data/task_point_dataset.h5`:

```bash
ros2 launch task_point_generator generate_h5_dataset.launch.py \
  robot_name:=moveit_resources_panda \
  moveit_config_package:=moveit_resources_panda_moveit_config \
  kinematics_package:=moveit_resources_panda_moveit_config \
  kinematics_file:=config/trac_ik_kinematics.yaml \
  group:=panda_arm \
  tip_link:=panda_link8 \
  expected_dof:=7
```

The HDF5 file stores only one dataset:

- `/poses`: shape `(200, 7)`, columns `[x, y, z, qx, qy, qz, qw]`.

Visualize one HDF5 task point with the Panda robot held at the `ready` posture:

```bash
ros2 launch task_point_generator visualize_h5_task_point.launch.py \
  dataset_file:=data/task_point_dataset.h5 \
  pose_index:=10 \
  fixed_frame:=panda_link0
```

For a dataset shaped like `(samples, points, 7)`, use
`sample_index:=... point_index:=...` instead of `pose_index`.

Visualize the 50 points and their connecting line in RViz:

```bash
ros2 launch task_point_generator visualize_points.launch.py \
  fixed_frame:=panda_link0
```

Visualize the 50 points, their connecting line, and animate the robot arm through
the saved joint configurations in order:

```bash
ros2 launch task_point_generator animate_points.launch.py \
  robot_name:=moveit_resources_panda \
  moveit_config_package:=moveit_resources_panda_moveit_config \
  kinematics_package:=moveit_resources_panda_moveit_config \
  kinematics_file:=config/trac_ik_kinematics.yaml \
  group:=panda_arm \
  tip_link:=panda_link8 \
  expected_dof:=7 \
  robot_description_package:=moveit_resources_panda_description \
  robot_description_file:=urdf/panda.urdf.xacro \
  fixed_frame:=panda_link0 \
  enable_collision_check:=true \
  extra_joint_names:=panda_finger_joint1,panda_finger_joint2 \
  extra_joint_positions:=0.035,0.035
```

In the animation view, the current point/segment marker is green when the
interpolated state is self-collision-free, red when MoveIt reports
self-collision, and yellow when the collision state is unknown.
