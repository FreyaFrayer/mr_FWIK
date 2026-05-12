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
        get_package_share_directory("mcc_performance"),
        "config",
        "moveit_cpp_ompl.yaml",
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
    params["plan_request_params"]["planning_pipeline"] = "ompl"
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
        "task_num": LaunchConfiguration("task_num"),
        "sample_start_index": LaunchConfiguration("sample_start_index"),
        "sample_limit": LaunchConfiguration("sample_limit"),
        "group": LaunchConfiguration("group"),
        "tip_link": LaunchConfiguration("tip_link"),
        "ik_timeout_s": LaunchConfiguration("ik_timeout_s"),
        "max_ik_attempts": LaunchConfiguration("max_ik_attempts"),
        "ik_random_seed": LaunchConfiguration("ik_random_seed"),
        "fail_on_ik_error": LaunchConfiguration("fail_on_ik_error"),
        "fail_on_planning_error": LaunchConfiguration("fail_on_planning_error"),
        "require_collision_checker": LaunchConfiguration("require_collision_checker"),
    }
    return [
        Node(
            package="mcc_performance",
            executable="mcc_performance",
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
            DeclareLaunchArgument("kinematics_file", default_value="config/trac_ik_kinematics.yaml"),
            DeclareLaunchArgument("planning_pipelines", default_value="ompl"),
            DeclareLaunchArgument("planner_id", default_value="RRTConnectkConfigDefault"),
            DeclareLaunchArgument("planning_time", default_value="2.0"),
            DeclareLaunchArgument("planning_attempts", default_value="1"),
            DeclareLaunchArgument("dataset_path", default_value="task_point_dataset.h5"),
            DeclareLaunchArgument("output_csv", default_value=""),
            DeclareLaunchArgument("task_num", default_value="20"),
            DeclareLaunchArgument("sample_start_index", default_value="0"),
            DeclareLaunchArgument("sample_limit", default_value="0"),
            DeclareLaunchArgument("group", default_value="panda_arm"),
            DeclareLaunchArgument("tip_link", default_value="panda_link8"),
            DeclareLaunchArgument("ik_timeout_s", default_value="0.05"),
            DeclareLaunchArgument("max_ik_attempts", default_value="100"),
            DeclareLaunchArgument("ik_random_seed", default_value="7"),
            DeclareLaunchArgument("fail_on_ik_error", default_value="true"),
            DeclareLaunchArgument("fail_on_planning_error", default_value="true"),
            DeclareLaunchArgument("require_collision_checker", default_value="true"),
            OpaqueFunction(function=_launch_setup),
        ]
    )
