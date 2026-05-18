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
    return params


def _launch_setup(context, *args, **kwargs):
    cli_args = [
        "--x",
        LaunchConfiguration("input_x").perform(context),
        "--y",
        LaunchConfiguration("input_y").perform(context),
        "--output-dir",
        LaunchConfiguration("output_dir").perform(context),
        "--prefix",
        LaunchConfiguration("prefix").perform(context),
        "--backend",
        LaunchConfiguration("backend").perform(context),
        "--urdf",
        LaunchConfiguration("urdf").perform(context),
        "--group",
        LaunchConfiguration("group").perform(context),
        "--tip-link",
        LaunchConfiguration("tip_link").perform(context),
        "--joint-names",
        LaunchConfiguration("joint_names").perform(context),
        "--joint-links",
        LaunchConfiguration("joint_links").perform(context),
        "--chunk-size",
        LaunchConfiguration("chunk_size").perform(context),
        "--limit-rows",
        LaunchConfiguration("limit_rows").perform(context),
    ]
    if _as_bool(LaunchConfiguration("clip_to_urdf_limits").perform(context)):
        cli_args.append("--clip-to-urdf-limits")
    if _as_bool(LaunchConfiguration("overwrite").perform(context)):
        cli_args.append("--overwrite")
    ros_log_level = LaunchConfiguration("ros_log_level").perform(context)
    if str(ros_log_level).strip():
        cli_args.extend(["--ros-args", "--log-level", str(ros_log_level).strip()])

    return [
        Node(
            package="future_window_ik",
            executable="future_window_ik_convert_edge_angles_to_points",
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
            DeclareLaunchArgument(
                "input_x",
                default_value="../edge_collision_ai/ai_dataset2/self_collision_ws3_small_x.npy",
            ),
            DeclareLaunchArgument("input_y", default_value="auto"),
            DeclareLaunchArgument("output_dir", default_value=""),
            DeclareLaunchArgument("prefix", default_value=""),
            DeclareLaunchArgument("backend", default_value="urdf"),
            DeclareLaunchArgument("urdf", default_value="auto"),
            DeclareLaunchArgument("group", default_value="panda_arm"),
            DeclareLaunchArgument("tip_link", default_value="panda_link8"),
            DeclareLaunchArgument(
                "joint_names",
                default_value=(
                    "panda_joint1,panda_joint2,panda_joint3,panda_joint4,"
                    "panda_joint5,panda_joint6,panda_joint7"
                ),
            ),
            DeclareLaunchArgument(
                "joint_links",
                default_value=(
                    "panda_link1,panda_link2,panda_link3,panda_link4,"
                    "panda_link5,panda_link6,panda_link7"
                ),
            ),
            DeclareLaunchArgument("chunk_size", default_value="100000"),
            DeclareLaunchArgument("limit_rows", default_value="0"),
            DeclareLaunchArgument("clip_to_urdf_limits", default_value="false"),
            DeclareLaunchArgument("overwrite", default_value="false"),
            DeclareLaunchArgument("ros_log_level", default_value="error"),
            OpaqueFunction(function=_launch_setup),
        ]
    )
