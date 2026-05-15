from __future__ import annotations

import os
from pathlib import Path

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.conditions import IfCondition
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


def _default_neighbor_file(filename: str, fallback: str) -> str:
    candidates: list[Path] = []
    for base in [Path.cwd(), *list(Path.cwd().parents)[:5]]:
        candidates.append(base / filename)
    launch_dir = Path(__file__).resolve().parent
    for base in [launch_dir, *list(launch_dir.parents)[:8]]:
        candidates.append(base / filename)
    for path in candidates:
        if path.exists():
            return str(path)
    return fallback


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


def _resolve_rviz_config(context) -> str:
    raw = str(LaunchConfiguration("rviz_config").perform(context)).strip()
    if not raw:
        raw = "moveit.rviz"
    path = Path(raw).expanduser()
    if path.is_absolute():
        return str(path)
    package = LaunchConfiguration("moveit_config_package").perform(context)
    return os.path.join(get_package_share_directory(str(package)), "launch", raw)


def _launch_setup(context, *args, **kwargs):
    moveit_params = _moveit_params(context)
    rviz_config = _resolve_rviz_config(context)
    node_params = {
        "ik_solutions_h5_path": LaunchConfiguration("ik_solutions_h5_path"),
        "h5_dataset_name": LaunchConfiguration("h5_dataset_name"),
        "dataset_path": LaunchConfiguration("dataset_path"),
        "sample_index": LaunchConfiguration("sample_index"),
        "task_point_index": LaunchConfiguration("task_point_index"),
        "input_index_base": LaunchConfiguration("input_index_base"),
        "solution_start_index": LaunchConfiguration("solution_start_index"),
        "solution_limit": LaunchConfiguration("solution_limit"),
        "display_topic": LaunchConfiguration("display_topic"),
        "publish_period_s": LaunchConfiguration("publish_period_s"),
        "time_step_s": LaunchConfiguration("time_step_s"),
        "input_in_degrees": LaunchConfiguration("input_in_degrees"),
        "publish_joint_states": LaunchConfiguration("publish_joint_states"),
        "joint_state_period_s": LaunchConfiguration("joint_state_period_s"),
        "include_gripper": LaunchConfiguration("include_gripper"),
        "gripper_opening": LaunchConfiguration("gripper_opening"),
        "marker_topic": LaunchConfiguration("marker_topic"),
        "marker_frame_id": LaunchConfiguration("marker_frame_id"),
    }

    return [
        Node(
            package="rviz2",
            executable="rviz2",
            name="rviz2",
            output="log",
            arguments=["-d", rviz_config],
            parameters=[moveit_params],
            condition=IfCondition(LaunchConfiguration("launch_rviz")),
        ),
        Node(
            package="tf2_ros",
            executable="static_transform_publisher",
            name="world_to_panda_link0",
            output="log",
            arguments=["0.0", "0.0", "0.0", "0.0", "0.0", "0.0", "world", "panda_link0"],
        ),
        Node(
            package="robot_state_publisher",
            executable="robot_state_publisher",
            name="robot_state_publisher",
            output="both",
            parameters=[{"robot_description": moveit_params["robot_description"]}],
        ),
        Node(
            package="moveit_ros_move_group",
            executable="move_group",
            output="screen",
            parameters=[moveit_params],
            arguments=["--ros-args", "--log-level", "info"],
            condition=IfCondition(LaunchConfiguration("launch_move_group")),
        ),
        Node(
            package="future_window_ik",
            executable="future_window_ik_visualize_ik_solutions_h5",
            name="ik_solutions_h5_visualization",
            output="screen",
            parameters=[moveit_params, node_params],
        ),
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
            DeclareLaunchArgument("rviz_config", default_value="moveit.rviz"),
            DeclareLaunchArgument("launch_rviz", default_value="true"),
            DeclareLaunchArgument("launch_move_group", default_value="true"),
            DeclareLaunchArgument(
                "ik_solutions_h5_path",
                default_value=_default_neighbor_file("ik_solutions_200.h5", "../ik_solutions_200.h5"),
            ),
            DeclareLaunchArgument("h5_dataset_name", default_value="ik_solutions"),
            DeclareLaunchArgument(
                "dataset_path",
                default_value=_default_neighbor_file("task_point_dataset_200.h5", ""),
            ),
            DeclareLaunchArgument("sample_index", default_value="0"),
            DeclareLaunchArgument("task_point_index", default_value="0"),
            DeclareLaunchArgument(
                "input_index_base",
                default_value="0",
                description="Set to 1 when sample_index/task_point_index launch args are 1-based.",
            ),
            DeclareLaunchArgument("solution_start_index", default_value="0"),
            DeclareLaunchArgument(
                "solution_limit",
                default_value="0",
                description="0 means visualize all finite IK solutions for the selected task point.",
            ),
            DeclareLaunchArgument("display_topic", default_value="/display_planned_path"),
            DeclareLaunchArgument("publish_period_s", default_value="1.0"),
            DeclareLaunchArgument("time_step_s", default_value="0.1"),
            DeclareLaunchArgument("input_in_degrees", default_value="false"),
            DeclareLaunchArgument("publish_joint_states", default_value="true"),
            DeclareLaunchArgument("joint_state_period_s", default_value="0.6"),
            DeclareLaunchArgument("include_gripper", default_value="true"),
            DeclareLaunchArgument("gripper_opening", default_value="0.0"),
            DeclareLaunchArgument("marker_topic", default_value="/ik_solution_task_point_markers"),
            DeclareLaunchArgument("marker_frame_id", default_value="panda_link0"),
            OpaqueFunction(function=_launch_setup),
        ]
    )
