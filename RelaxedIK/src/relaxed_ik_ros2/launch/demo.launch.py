import os

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _resolve_setting_path(package_share, value):
    if value:
        value = os.path.expanduser(str(value))
        if os.path.isabs(value):
            return value
        return os.path.join(package_share, "relaxed_ik_core", "configs", value)
    return os.path.join(package_share, "relaxed_ik_core", "configs", "settings.yaml")


def _launch_setup(context, *args, **kwargs):
    package_share = get_package_share_directory("relaxed_ik_ros2")
    setting_file_path = _resolve_setting_path(
        package_share,
        LaunchConfiguration("setting_file").perform(context),
    )

    with open(setting_file_path, "r", encoding="utf-8") as setting_file:
        settings = yaml.safe_load(setting_file)

    urdf_path = os.path.join(
        package_share,
        "relaxed_ik_core",
        "configs",
        "urdfs",
        settings["urdf"],
    )
    with open(urdf_path, "r", encoding="utf-8") as urdf_file:
        robot_description = urdf_file.read()

    return [
        Node(
            package="relaxed_ik_ros2",
            executable="relaxed_ik_rust.py",
            name="relaxed_ik_rust",
            output="screen",
            parameters=[
                {
                    "setting_file_path": setting_file_path,
                    "use_visualization": LaunchConfiguration("use_visualization"),
                }
            ],
        ),
        Node(
            package="robot_state_publisher",
            executable="robot_state_publisher",
            name="robot_state_publisher",
            output="screen",
            parameters=[
                {
                    "publish_frequency": 50.0,
                    "robot_description": robot_description,
                }
            ],
        ),
        Node(
            package="rviz2",
            executable="rviz2",
            name="rviz2",
            output="screen",
            arguments=["-d", os.path.join(package_share, "rviz", "relaxed_ik_viewer.rviz")],
            condition=IfCondition(LaunchConfiguration("use_rviz")),
        ),
        Node(
            package="relaxed_ik_ros2",
            executable="rviz_viewer.py",
            name="rviz_viewer",
            output="screen",
            parameters=[{"setting_file_path": setting_file_path}],
            condition=IfCondition(LaunchConfiguration("use_rviz")),
        ),
    ]


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument("setting_file", default_value="example_settings/panda_jazzy.yaml"),
            DeclareLaunchArgument("use_visualization", default_value="true"),
            DeclareLaunchArgument("use_rviz", default_value="true"),
            OpaqueFunction(function=_launch_setup),
        ]
    )
