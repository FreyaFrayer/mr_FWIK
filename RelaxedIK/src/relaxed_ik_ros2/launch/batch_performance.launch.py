from __future__ import annotations

import os
from pathlib import Path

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


def _default_data_path(filename: str) -> str:
    candidates = [
        Path.cwd() / filename,
        Path.cwd().parent / filename,
    ]
    for parent in Path.cwd().parents:
        candidates.append(parent / filename)
    for parent in Path(__file__).resolve().parents:
        candidates.append(parent / filename)
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    return str(Path("..") / filename)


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
        get_package_share_directory("relaxed_ik_ros2"),
        "config",
        "moveit_cpp_pilz.yaml",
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

    params.setdefault("plan_request_params", {})
    params["plan_request_params"]["planning_pipeline"] = "pilz_industrial_motion_planner"
    params["plan_request_params"]["planner_id"] = LaunchConfiguration("planner_id").perform(context)
    params["plan_request_params"]["planning_time"] = float(
        LaunchConfiguration("planning_time").perform(context)
    )
    params["plan_request_params"]["planning_attempts"] = int(
        LaunchConfiguration("planning_attempts").perform(context)
    )
    return params


def _launch_setup(context, *args, **kwargs):
    node_params = {
        "dataset_path": LaunchConfiguration("dataset_path"),
        "output_csv": LaunchConfiguration("output_csv"),
        "detail_csv": LaunchConfiguration("detail_csv"),
        "num_sample": LaunchConfiguration("num_sample"),
        "num_points": LaunchConfiguration("num_points"),
        "sample_start_index": LaunchConfiguration("sample_start_index"),
        "sample_id_base": LaunchConfiguration("sample_id_base"),
        "group": LaunchConfiguration("group"),
        "tip_link": LaunchConfiguration("tip_link"),
        "setting_file_path": LaunchConfiguration("setting_file"),
        "interpolation_steps": LaunchConfiguration("interpolation_steps"),
        "fail_on_ik_error": LaunchConfiguration("fail_on_ik_error"),
        "fail_on_planning_error": LaunchConfiguration("fail_on_planning_error"),
        "require_collision_checker": LaunchConfiguration("require_collision_checker"),
    }
    return [
        Node(
            package="relaxed_ik_ros2",
            executable="relaxed_ik_batch_performance.py",
            output="screen",
            parameters=[_moveit_params(context), node_params],
        )
    ]


def generate_launch_description() -> LaunchDescription:
    return LaunchDescription(
        [
            DeclareLaunchArgument("robot_name", default_value="moveit_resources_panda"),
            DeclareLaunchArgument(
                "moveit_config_package",
                default_value="moveit_resources_panda_moveit_config",
            ),
            DeclareLaunchArgument(
                "kinematics_package",
                default_value="moveit_resources_panda_moveit_config",
            ),
            DeclareLaunchArgument("kinematics_file", default_value="config/kinematics.yaml"),
            DeclareLaunchArgument("planning_pipelines", default_value="pilz_industrial_motion_planner"),
            DeclareLaunchArgument("planner_id", default_value="PTP"),
            DeclareLaunchArgument("planning_time", default_value="2.0"),
            DeclareLaunchArgument("planning_attempts", default_value="1"),
            DeclareLaunchArgument(
                "dataset_path",
                default_value=_default_data_path("task_point_dataset_200.h5"),
            ),
            DeclareLaunchArgument("output_csv", default_value=""),
            DeclareLaunchArgument("detail_csv", default_value="auto"),
            DeclareLaunchArgument("num_sample", default_value="200"),
            DeclareLaunchArgument("num_points", default_value="20"),
            DeclareLaunchArgument("sample_start_index", default_value="0"),
            DeclareLaunchArgument("sample_id_base", default_value="1"),
            DeclareLaunchArgument("group", default_value="panda_arm"),
            DeclareLaunchArgument("tip_link", default_value="panda_link8"),
            DeclareLaunchArgument("setting_file", default_value="example_settings/panda_jazzy.yaml"),
            DeclareLaunchArgument("interpolation_steps", default_value="6"),
            DeclareLaunchArgument("fail_on_ik_error", default_value="false"),
            DeclareLaunchArgument("fail_on_planning_error", default_value="false"),
            DeclareLaunchArgument("require_collision_checker", default_value="true"),
            OpaqueFunction(function=_launch_setup),
        ]
    )
