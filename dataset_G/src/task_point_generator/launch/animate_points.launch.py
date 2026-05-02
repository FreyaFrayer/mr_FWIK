from __future__ import annotations

import os
from typing import List

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import Command, FindExecutable, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from moveit_configs_utils import MoveItConfigsBuilder


def _load_yaml(package_name: str, file_path: str):
    package_path = get_package_share_directory(package_name)
    absolute_file_path = os.path.join(package_path, file_path)
    with open(absolute_file_path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def _split_csv(text: str):
    return [part.strip() for part in str(text).replace(";", ",").split(",") if part.strip()]


def _as_bool(text: str) -> bool:
    return str(text).strip().lower() in {"1", "true", "yes", "y", "on"}


def _require(name: str, value: str) -> str:
    if not str(value).strip():
        raise RuntimeError(f"Launch argument '{name}' is required.")
    return str(value)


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


def _moveit_params(context):
    moveit_config_package = _require(
        "moveit_config_package",
        LaunchConfiguration("moveit_config_package").perform(context),
    )
    robot_name = _require("robot_name", LaunchConfiguration("robot_name").perform(context))
    planning_pipelines = _split_csv(LaunchConfiguration("planning_pipelines").perform(context))
    kinematics_package = LaunchConfiguration("kinematics_package").perform(context)
    kinematics_file = LaunchConfiguration("kinematics_file").perform(context)

    moveit_cpp_yaml = os.path.join(
        get_package_share_directory("task_point_generator"),
        "config",
        "moveit_cpp_offline.yaml",
    )
    moveit_config = (
        MoveItConfigsBuilder(
            robot_name=str(robot_name),
            package_name=str(moveit_config_package),
        )
        .planning_pipelines(pipelines=planning_pipelines)
        .moveit_cpp(file_path=moveit_cpp_yaml)
        .to_moveit_configs()
    )
    params = moveit_config.to_dict()
    if kinematics_package and kinematics_file:
        params["robot_description_kinematics"] = _load_yaml(kinematics_package, kinematics_file)
    return params


def _launch_setup(context, *args, **kwargs) -> List:
    desc_file = _robot_description_file(context)
    xacro_args = LaunchConfiguration("robot_description_xacro_args").perform(context)
    robot_description = _make_robot_description_param(desc_file, xacro_args)
    world_frame = LaunchConfiguration("world_frame").perform(context).strip()
    fixed_frame = LaunchConfiguration("fixed_frame").perform(context).strip()

    nodes: List = []
    if world_frame and fixed_frame and world_frame != fixed_frame:
        nodes.append(
            Node(
                package="tf2_ros",
                executable="static_transform_publisher",
                name="task_points_static_transform_publisher",
                output="log",
                arguments=["0", "0", "0", "0", "0", "0", world_frame, fixed_frame],
            )
        )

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

    enable_collision_check = _as_bool(LaunchConfiguration("enable_collision_check").perform(context))
    animator_params = [
        {"points_file": LaunchConfiguration("points_file")},
        {"fixed_frame": LaunchConfiguration("fixed_frame")},
        {
            "publish_rate_hz": ParameterValue(
                LaunchConfiguration("publish_rate_hz"),
                value_type=float,
            )
        },
        {
            "segment_time_s": ParameterValue(
                LaunchConfiguration("segment_time_s"),
                value_type=float,
            )
        },
        {
            "hold_time_s": ParameterValue(
                LaunchConfiguration("hold_time_s"),
                value_type=float,
            )
        },
        {
            "loop": ParameterValue(
                LaunchConfiguration("loop"),
                value_type=bool,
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
        {
            "enable_collision_check": ParameterValue(
                LaunchConfiguration("enable_collision_check"),
                value_type=bool,
            )
        },
        {"group": LaunchConfiguration("group")},
        {"tip_link": LaunchConfiguration("tip_link")},
        {
            "expected_dof": ParameterValue(
                LaunchConfiguration("expected_dof"),
                value_type=int,
            )
        },
        {"joint_lower": LaunchConfiguration("joint_lower")},
        {"joint_upper": LaunchConfiguration("joint_upper")},
        {"extra_joint_names": LaunchConfiguration("extra_joint_names")},
        {"extra_joint_positions": LaunchConfiguration("extra_joint_positions")},
    ]
    if enable_collision_check:
        animator_params.append(_moveit_params(context))

    animator = Node(
        package="task_point_generator",
        executable="animate_points_rviz",
        name="task_points_animator",
        output="screen",
        parameters=animator_params,
    )

    rviz = Node(
        package="rviz2",
        executable="rviz2",
        name="rviz2",
        output="screen",
        arguments=["-d", LaunchConfiguration("rviz_config")],
    )

    nodes.extend([rsp, animator, rviz])
    return nodes


def generate_launch_description() -> LaunchDescription:
    pkg_share = get_package_share_directory("task_point_generator")
    default_rviz = os.path.join(pkg_share, "rviz", "task_points_animation.rviz")

    return LaunchDescription(
        [
            DeclareLaunchArgument("robot_name", default_value=""),
            DeclareLaunchArgument("moveit_config_package", default_value=""),
            DeclareLaunchArgument("kinematics_package", default_value=""),
            DeclareLaunchArgument("kinematics_file", default_value=""),
            DeclareLaunchArgument("planning_pipelines", default_value="pilz_industrial_motion_planner"),
            DeclareLaunchArgument("robot_description_package", default_value=""),
            DeclareLaunchArgument("robot_description_file", default_value=""),
            DeclareLaunchArgument("robot_description_xacro_args", default_value=""),
            DeclareLaunchArgument("points_file", default_value="data/task_points/points.json"),
            DeclareLaunchArgument("group", default_value=""),
            DeclareLaunchArgument("tip_link", default_value=""),
            DeclareLaunchArgument("expected_dof", default_value="0"),
            DeclareLaunchArgument("joint_lower", default_value=""),
            DeclareLaunchArgument("joint_upper", default_value=""),
            DeclareLaunchArgument("world_frame", default_value="world"),
            DeclareLaunchArgument("fixed_frame", default_value=""),
            DeclareLaunchArgument("rviz_config", default_value=default_rviz),
            DeclareLaunchArgument("publish_rate_hz", default_value="50.0"),
            DeclareLaunchArgument("segment_time_s", default_value="1.5"),
            DeclareLaunchArgument("hold_time_s", default_value="0.25"),
            DeclareLaunchArgument("loop", default_value="true"),
            DeclareLaunchArgument("enable_collision_check", default_value="true"),
            DeclareLaunchArgument("show_labels", default_value="true"),
            DeclareLaunchArgument("show_orientations", default_value="true"),
            DeclareLaunchArgument("extra_joint_names", default_value=""),
            DeclareLaunchArgument("extra_joint_positions", default_value=""),
            OpaqueFunction(function=_launch_setup),
        ]
    )
