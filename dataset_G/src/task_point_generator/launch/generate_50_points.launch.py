from __future__ import annotations

import os

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from moveit_configs_utils import MoveItConfigsBuilder


def _load_yaml(package_name: str, file_path: str):
    package_path = get_package_share_directory(package_name)
    absolute_file_path = os.path.join(package_path, file_path)
    with open(absolute_file_path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def _split_csv(text: str):
    return [part.strip() for part in str(text).replace(";", ",").split(",") if part.strip()]


def _require(name: str, value: str) -> str:
    if not str(value).strip():
        raise RuntimeError(f"Launch argument '{name}' is required.")
    return str(value)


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


def _launch_setup(context, *args, **kwargs):
    return [
        Node(
            package="task_point_generator",
            executable="generate_50_points",
            output="screen",
            parameters=[_moveit_params(context)],
            arguments=[
                "--count",
                LaunchConfiguration("count"),
                "--output-dir",
                LaunchConfiguration("output_dir"),
                "--seed",
                LaunchConfiguration("seed"),
                "--group",
                LaunchConfiguration("group"),
                "--tip-link",
                LaunchConfiguration("tip_link"),
                "--expected-dof",
                LaunchConfiguration("expected_dof"),
                "--joint-lower",
                LaunchConfiguration("joint_lower"),
                "--joint-upper",
                LaunchConfiguration("joint_upper"),
                "--max-attempts",
                LaunchConfiguration("max_attempts"),
                "--min-singular-value",
                LaunchConfiguration("min_singular_value"),
                "--max-condition-number",
                LaunchConfiguration("max_condition_number"),
            ],
        )
    ]


def generate_launch_description() -> LaunchDescription:
    return LaunchDescription(
        [
            DeclareLaunchArgument("robot_name", default_value=""),
            DeclareLaunchArgument("moveit_config_package", default_value=""),
            DeclareLaunchArgument("kinematics_package", default_value=""),
            DeclareLaunchArgument("kinematics_file", default_value=""),
            DeclareLaunchArgument("planning_pipelines", default_value="pilz_industrial_motion_planner"),
            DeclareLaunchArgument("count", default_value="50"),
            DeclareLaunchArgument("output_dir", default_value="data/task_points"),
            DeclareLaunchArgument("seed", default_value="7"),
            DeclareLaunchArgument("group", default_value=""),
            DeclareLaunchArgument("tip_link", default_value=""),
            DeclareLaunchArgument("expected_dof", default_value="0"),
            DeclareLaunchArgument("joint_lower", default_value=""),
            DeclareLaunchArgument("joint_upper", default_value=""),
            DeclareLaunchArgument("max_attempts", default_value="10000"),
            DeclareLaunchArgument("min_singular_value", default_value="1e-4"),
            DeclareLaunchArgument("max_condition_number", default_value="10000.0"),
            OpaqueFunction(function=_launch_setup),
        ]
    )
