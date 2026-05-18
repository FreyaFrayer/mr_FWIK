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


def _as_bool(value: str) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def _require(name: str, value: str) -> str:
    if not str(value).strip():
        raise RuntimeError(f"Launch argument '{name}' is required.")
    return str(value)


def _auto_output_path(value: str, *, window_size: str, num_solutions: str) -> str:
    text = str(value).strip()
    if text.lower() != "auto":
        return str(value)
    return f"../self_collision_ws{int(window_size)}_{int(num_solutions)}.h5"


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
        get_package_share_directory("future_window_ik"),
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
    window_size = LaunchConfiguration("window_size").perform(context)
    num_solutions = LaunchConfiguration("num_solutions").perform(context)
    sample_start = str(LaunchConfiguration("sample_start").perform(context)).strip()
    cli_args = [
        "--dataset-path",
        LaunchConfiguration("dataset_path").perform(context),
        "--ik-solutions-h5",
        LaunchConfiguration("ik_solutions_h5_path").perform(context),
        "--output-h5",
        _auto_output_path(
            LaunchConfiguration("output_h5").perform(context),
            window_size=window_size,
            num_solutions=num_solutions,
        ),
        "--window-size",
        window_size,
        "--task-num",
        LaunchConfiguration("task_num").perform(context),
        "--sample-num",
        LaunchConfiguration("sample_num").perform(context),
        "--sample-start-index",
        LaunchConfiguration("sample_start_index").perform(context),
        "--sample-limit",
        LaunchConfiguration("sample_limit").perform(context),
        "--num-solutions",
        num_solutions,
        "--candidate-id-base",
        LaunchConfiguration("candidate_id_base").perform(context),
        "--sample-id-base",
        LaunchConfiguration("sample_id_base").perform(context),
        "--group",
        LaunchConfiguration("group").perform(context),
        "--tip-link",
        LaunchConfiguration("tip_link").perform(context),
        "--interpolation-steps",
        LaunchConfiguration("interpolation_steps").perform(context),
        "--stage",
        LaunchConfiguration("stage").perform(context),
        "--planning-failure-policy",
        LaunchConfiguration("planning_failure_policy").perform(context),
        "--invalid-candidate-policy",
        LaunchConfiguration("invalid_candidate_policy").perform(context),
        "--unknown-state-policy",
        LaunchConfiguration("unknown_state_policy").perform(context),
        "--compression",
        LaunchConfiguration("compression").perform(context),
        "--progress-interval-s",
        LaunchConfiguration("progress_interval_s").perform(context),
    ]
    if sample_start:
        cli_args.extend(["--sample-start", sample_start])
    if _as_bool(LaunchConfiguration("overwrite").perform(context)):
        cli_args.append("--overwrite")
    if _as_bool(LaunchConfiguration("resume").perform(context)):
        cli_args.append("--resume")
    if _as_bool(LaunchConfiguration("recompute_probabilities").perform(context)):
        cli_args.append("--recompute-probabilities")
    ros_log_level = LaunchConfiguration("ros_log_level").perform(context)
    if str(ros_log_level).strip():
        cli_args.extend(["--ros-args", "--log-level", str(ros_log_level).strip()])

    return [
        Node(
            package="future_window_ik",
            executable="future_window_ik_generate_self_collision_dataset",
            output="screen",
            parameters=[_moveit_params(context)],
            arguments=cli_args,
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
            DeclareLaunchArgument("planning_pipelines", default_value="pilz_industrial_motion_planner"),
            DeclareLaunchArgument("planner_id", default_value="PTP"),
            DeclareLaunchArgument("planning_time", default_value="2.0"),
            DeclareLaunchArgument("planning_attempts", default_value="1"),
            DeclareLaunchArgument("dataset_path", default_value="../task_point_dataset_200.h5"),
            DeclareLaunchArgument("ik_solutions_h5_path", default_value="../ik_solutions_200.h5"),
            DeclareLaunchArgument("output_h5", default_value="auto"),
            DeclareLaunchArgument("window_size", default_value="3"),
            DeclareLaunchArgument("task_num", default_value="0"),
            DeclareLaunchArgument("sample_num", default_value="0"),
            DeclareLaunchArgument("sample_start", default_value=""),
            DeclareLaunchArgument("sample_start_index", default_value="0"),
            DeclareLaunchArgument("sample_limit", default_value="0"),
            DeclareLaunchArgument("num_solutions", default_value="200"),
            DeclareLaunchArgument("candidate_id_base", default_value="auto"),
            DeclareLaunchArgument("sample_id_base", default_value="0"),
            DeclareLaunchArgument("group", default_value="panda_arm"),
            DeclareLaunchArgument("tip_link", default_value="panda_link8"),
            DeclareLaunchArgument("interpolation_steps", default_value="6"),
            DeclareLaunchArgument("stage", default_value="edges"),
            DeclareLaunchArgument("planning_failure_policy", default_value="collision"),
            DeclareLaunchArgument("invalid_candidate_policy", default_value="collision"),
            DeclareLaunchArgument("unknown_state_policy", default_value="error"),
            DeclareLaunchArgument("compression", default_value="lzf"),
            DeclareLaunchArgument("overwrite", default_value="false"),
            DeclareLaunchArgument("resume", default_value="false"),
            DeclareLaunchArgument("recompute_probabilities", default_value="false"),
            DeclareLaunchArgument("progress_interval_s", default_value="30.0"),
            DeclareLaunchArgument("ros_log_level", default_value="error"),
            OpaqueFunction(function=_launch_setup),
        ]
    )
