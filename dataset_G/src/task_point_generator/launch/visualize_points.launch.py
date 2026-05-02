from __future__ import annotations

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def _static_tf_node(context):
    world_frame = LaunchConfiguration("world_frame").perform(context).strip()
    fixed_frame = LaunchConfiguration("fixed_frame").perform(context).strip()
    if not world_frame or not fixed_frame or world_frame == fixed_frame:
        return []
    return [
        Node(
            package="tf2_ros",
            executable="static_transform_publisher",
            name="task_points_static_transform_publisher",
            output="log",
            arguments=["0", "0", "0", "0", "0", "0", world_frame, fixed_frame],
        )
    ]


def _launch_setup(context, *args, **kwargs):
    nodes = []
    nodes.extend(_static_tf_node(context))
    nodes.extend(
        [
            Node(
                package="task_point_generator",
                executable="visualize_points_rviz",
                name="task_points_visualizer",
                output="screen",
                parameters=[
                    {"points_file": LaunchConfiguration("points_file")},
                    {"fixed_frame": LaunchConfiguration("fixed_frame")},
                    {
                        "publish_rate_hz": ParameterValue(
                            LaunchConfiguration("publish_rate_hz"),
                            value_type=float,
                        )
                    },
                    {
                        "point_diameter": ParameterValue(
                            LaunchConfiguration("point_diameter"),
                            value_type=float,
                        )
                    },
                    {
                        "line_width": ParameterValue(
                            LaunchConfiguration("line_width"),
                            value_type=float,
                        )
                    },
                    {
                        "show_labels": ParameterValue(
                            LaunchConfiguration("show_labels"),
                            value_type=bool,
                        )
                    },
                    {
                        "show_orientations": ParameterValue(
                            LaunchConfiguration("show_orientations"),
                            value_type=bool,
                        )
                    },
                ],
            ),
            Node(
                package="rviz2",
                executable="rviz2",
                name="rviz2",
                output="screen",
                arguments=["-d", LaunchConfiguration("rviz_config")],
            ),
        ]
    )
    return nodes


def generate_launch_description() -> LaunchDescription:
    pkg_share = get_package_share_directory("task_point_generator")
    default_rviz = os.path.join(pkg_share, "rviz", "task_points.rviz")

    return LaunchDescription(
        [
            DeclareLaunchArgument("points_file", default_value="data/task_points/points.json"),
            DeclareLaunchArgument("world_frame", default_value="world"),
            DeclareLaunchArgument("fixed_frame", default_value=""),
            DeclareLaunchArgument("rviz_config", default_value=default_rviz),
            DeclareLaunchArgument("publish_rate_hz", default_value="1.0"),
            DeclareLaunchArgument("point_diameter", default_value="0.035"),
            DeclareLaunchArgument("line_width", default_value="0.01"),
            DeclareLaunchArgument("show_labels", default_value="true"),
            DeclareLaunchArgument("show_orientations", default_value="true"),
            OpaqueFunction(function=_launch_setup),
        ]
    )
