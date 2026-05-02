from __future__ import annotations

import os
from typing import List

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import Command, FindExecutable, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def _robot_description_file(context) -> str:
    package_name = LaunchConfiguration("robot_description_package").perform(context)
    file_path = LaunchConfiguration("robot_description_file").perform(context)
    if not package_name.strip():
        raise RuntimeError("Launch argument 'robot_description_package' is required.")
    if not file_path.strip():
        raise RuntimeError("Launch argument 'robot_description_file' is required.")
    if os.path.isabs(file_path):
        return file_path
    return os.path.join(get_package_share_directory(package_name), file_path)


def _make_robot_description_param(desc_file: str, xacro_args: str):
    if desc_file.endswith(".xacro"):
        command = [FindExecutable(name="xacro"), " ", desc_file]
        if str(xacro_args).strip():
            command.extend([" ", str(xacro_args).strip()])
        return {"robot_description": Command(command)}

    with open(desc_file, "r", encoding="utf-8") as file:
        return {"robot_description": file.read()}


def _static_tf_node(context) -> List:
    world_frame = LaunchConfiguration("world_frame").perform(context).strip()
    fixed_frame = LaunchConfiguration("fixed_frame").perform(context).strip()
    if not world_frame or not fixed_frame or world_frame == fixed_frame:
        return []
    return [
        Node(
            package="tf2_ros",
            executable="static_transform_publisher",
            name="h5_task_point_static_transform_publisher",
            output="log",
            arguments=["0", "0", "0", "0", "0", "0", world_frame, fixed_frame],
        )
    ]


def _launch_setup(context, *args, **kwargs) -> List:
    desc_file = _robot_description_file(context)
    xacro_args = LaunchConfiguration("robot_description_xacro_args").perform(context)
    robot_description = _make_robot_description_param(desc_file, xacro_args)

    nodes: List = []
    nodes.extend(_static_tf_node(context))

    rsp = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        name="robot_state_publisher",
        output="screen",
        parameters=[
            robot_description,
            {"publish_frequency": 50.0},
        ],
    )

    viewer = Node(
        package="task_point_generator",
        executable="visualize_h5_task_point_rviz",
        name="h5_task_point_viewer",
        output="screen",
        parameters=[
            {"dataset_file": LaunchConfiguration("dataset_file")},
            {"dataset_key": LaunchConfiguration("dataset_key")},
            {
                "pose_index": ParameterValue(
                    LaunchConfiguration("pose_index"),
                    value_type=int,
                )
            },
            {
                "sample_index": ParameterValue(
                    LaunchConfiguration("sample_index"),
                    value_type=int,
                )
            },
            {
                "point_index": ParameterValue(
                    LaunchConfiguration("point_index"),
                    value_type=int,
                )
            },
            {"fixed_frame": LaunchConfiguration("fixed_frame")},
            {
                "publish_rate_hz": ParameterValue(
                    LaunchConfiguration("publish_rate_hz"),
                    value_type=float,
                )
            },
            {
                "show_context_points": ParameterValue(
                    LaunchConfiguration("show_context_points"),
                    value_type=bool,
                )
            },
            {
                "max_context_points": ParameterValue(
                    LaunchConfiguration("max_context_points"),
                    value_type=int,
                )
            },
            {
                "context_point_diameter": ParameterValue(
                    LaunchConfiguration("context_point_diameter"),
                    value_type=float,
                )
            },
            {
                "selected_point_diameter": ParameterValue(
                    LaunchConfiguration("selected_point_diameter"),
                    value_type=float,
                )
            },
            {
                "show_label": ParameterValue(
                    LaunchConfiguration("show_label"),
                    value_type=bool,
                )
            },
            {
                "show_orientation_axes": ParameterValue(
                    LaunchConfiguration("show_orientation_axes"),
                    value_type=bool,
                )
            },
            {
                "orientation_axis_length": ParameterValue(
                    LaunchConfiguration("orientation_axis_length"),
                    value_type=float,
                )
            },
            {
                "show_ground_projection": ParameterValue(
                    LaunchConfiguration("show_ground_projection"),
                    value_type=bool,
                )
            },
        ],
    )

    rviz = Node(
        package="rviz2",
        executable="rviz2",
        name="rviz2",
        output="screen",
        arguments=["-d", LaunchConfiguration("rviz_config")],
    )

    nodes.extend([rsp, viewer, rviz])
    return nodes


def generate_launch_description() -> LaunchDescription:
    pkg_share = get_package_share_directory("task_point_generator")
    default_rviz = os.path.join(pkg_share, "rviz", "h5_task_point.rviz")

    return LaunchDescription(
        [
            DeclareLaunchArgument("dataset_file", default_value="data/task_point_dataset.h5"),
            DeclareLaunchArgument("dataset_key", default_value="task_poses"),
            DeclareLaunchArgument("pose_index", default_value="0"),
            DeclareLaunchArgument("sample_index", default_value="0"),
            DeclareLaunchArgument("point_index", default_value="0"),
            DeclareLaunchArgument("robot_description_package", default_value="moveit_resources_panda_description"),
            DeclareLaunchArgument("robot_description_file", default_value="urdf/panda.urdf.xacro"),
            DeclareLaunchArgument("robot_description_xacro_args", default_value=""),
            DeclareLaunchArgument("world_frame", default_value="world"),
            DeclareLaunchArgument("fixed_frame", default_value="panda_link0"),
            DeclareLaunchArgument("rviz_config", default_value=default_rviz),
            DeclareLaunchArgument("publish_rate_hz", default_value="10.0"),
            DeclareLaunchArgument("show_context_points", default_value="true"),
            DeclareLaunchArgument("max_context_points", default_value="2000"),
            DeclareLaunchArgument("context_point_diameter", default_value="0.018"),
            DeclareLaunchArgument("selected_point_diameter", default_value="0.075"),
            DeclareLaunchArgument("show_label", default_value="true"),
            DeclareLaunchArgument("show_orientation_axes", default_value="true"),
            DeclareLaunchArgument("orientation_axis_length", default_value="0.12"),
            DeclareLaunchArgument("show_ground_projection", default_value="true"),
            OpaqueFunction(function=_launch_setup),
        ]
    )
