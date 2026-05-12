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
