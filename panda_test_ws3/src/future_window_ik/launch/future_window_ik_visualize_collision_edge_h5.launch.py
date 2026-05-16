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


def _resolve_rviz_config(context) -> str:
    raw = str(LaunchConfiguration("rviz_config").perform(context)).strip()
    if not raw:
        raw = "collision_edge_h5_playback.rviz"
    path = Path(raw).expanduser()
    if path.is_absolute():
        return str(path)
    package_rviz = os.path.join(get_package_share_directory("future_window_ik"), "launch", raw)
    if os.path.exists(package_rviz):
        return package_rviz
    package = LaunchConfiguration("moveit_config_package").perform(context)
    return os.path.join(get_package_share_directory(str(package)), "launch", raw)


def _launch_setup(context, *args, **kwargs):
    moveit_params = _moveit_params(context)
    rviz_config = _resolve_rviz_config(context)
    node_params = {
        "edge_h5_path": LaunchConfiguration("edge_h5_path"),
        "collision_index": LaunchConfiguration("collision_index"),
        "input_index_base": LaunchConfiguration("input_index_base"),
        "collision_status_value": LaunchConfiguration("collision_status_value"),
        "chunk_rows": LaunchConfiguration("chunk_rows"),
        "arm_joint_count": LaunchConfiguration("arm_joint_count"),
        "input_in_degrees": LaunchConfiguration("input_in_degrees"),
        "group": LaunchConfiguration("group"),
        "tip_link": LaunchConfiguration("tip_link"),
        "model_id": LaunchConfiguration("robot_name"),
        "fail_on_planning_error": LaunchConfiguration("fail_on_planning_error"),
        "display_topic": LaunchConfiguration("display_topic"),
        "marker_topic": LaunchConfiguration("marker_topic"),
        "marker_frame_id": LaunchConfiguration("marker_frame_id"),
        "marker_position": LaunchConfiguration("marker_position"),
        "playback_speed": LaunchConfiguration("playback_speed"),
        "publish_rate_hz": LaunchConfiguration("publish_rate_hz"),
        "startup_delay_s": LaunchConfiguration("startup_delay_s"),
        "loop": LaunchConfiguration("loop"),
        "fallback_segment_duration_s": LaunchConfiguration("fallback_segment_duration_s"),
        "display_publish_period_s": LaunchConfiguration("display_publish_period_s"),
        "highlight_self_collision": LaunchConfiguration("highlight_self_collision"),
        "highlight_check_rate_hz": LaunchConfiguration("highlight_check_rate_hz"),
        "highlight_max_contacts": LaunchConfiguration("highlight_max_contacts"),
        "highlight_radius": LaunchConfiguration("highlight_radius"),
        "highlight_marker_slots": LaunchConfiguration("highlight_marker_slots"),
        "fallback_highlight_joint_count": LaunchConfiguration("fallback_highlight_joint_count"),
        "extra_joint_names": LaunchConfiguration("extra_joint_names"),
        "extra_joint_positions": LaunchConfiguration("extra_joint_positions"),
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
            arguments=[
                "--x",
                "0.0",
                "--y",
                "0.0",
                "--z",
                "0.0",
                "--roll",
                "0.0",
                "--pitch",
                "0.0",
                "--yaw",
                "0.0",
                "--frame-id",
                "world",
                "--child-frame-id",
                "panda_link0",
            ],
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
            executable="future_window_ik_visualize_collision_edge_h5",
            name="collision_edge_h5_visualization",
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
            DeclareLaunchArgument("planner_id", default_value="PTP"),
            DeclareLaunchArgument("planning_time", default_value="2.0"),
            DeclareLaunchArgument("planning_attempts", default_value="1"),
            DeclareLaunchArgument("rviz_config", default_value="collision_edge_h5_playback.rviz"),
            DeclareLaunchArgument("launch_rviz", default_value="true"),
            DeclareLaunchArgument("launch_move_group", default_value="true"),
            DeclareLaunchArgument(
                "edge_h5_path",
                default_value=_default_neighbor_file(
                    "ik_edge_collision_dataset_ws3_20_f01.h5",
                    "../ik_edge_collision_dataset_ws3_20_f01.h5",
                ),
            ),
            DeclareLaunchArgument(
                "collision_index",
                default_value="0",
                description=(
                    "Zero-based ordinal among rows whose edge_collision_status "
                    "equals collision_status_value."
                ),
            ),
            DeclareLaunchArgument(
                "input_index_base",
                default_value="0",
                description="Set to 1 when collision_index launch arg is one-based.",
            ),
            DeclareLaunchArgument("collision_status_value", default_value="1"),
            DeclareLaunchArgument("chunk_rows", default_value="200000"),
            DeclareLaunchArgument("arm_joint_count", default_value="7"),
            DeclareLaunchArgument("input_in_degrees", default_value="false"),
            DeclareLaunchArgument("group", default_value="panda_arm"),
            DeclareLaunchArgument("tip_link", default_value="panda_link8"),
            DeclareLaunchArgument("fail_on_planning_error", default_value="false"),
            DeclareLaunchArgument("display_topic", default_value="/display_planned_path"),
            DeclareLaunchArgument("marker_topic", default_value="/rviz_visual_tools"),
            DeclareLaunchArgument("marker_frame_id", default_value="panda_link0"),
            DeclareLaunchArgument("marker_position", default_value="0.72,-0.55,0.16"),
            DeclareLaunchArgument("playback_speed", default_value="1.0"),
            DeclareLaunchArgument("publish_rate_hz", default_value="30.0"),
            DeclareLaunchArgument("startup_delay_s", default_value="2.0"),
            DeclareLaunchArgument("loop", default_value="true"),
            DeclareLaunchArgument("fallback_segment_duration_s", default_value="1.0"),
            DeclareLaunchArgument("display_publish_period_s", default_value="1.0"),
            DeclareLaunchArgument("highlight_self_collision", default_value="true"),
            DeclareLaunchArgument("highlight_check_rate_hz", default_value="10.0"),
            DeclareLaunchArgument("highlight_max_contacts", default_value="32"),
            DeclareLaunchArgument("highlight_radius", default_value="0.11"),
            DeclareLaunchArgument("highlight_marker_slots", default_value="16"),
            DeclareLaunchArgument("fallback_highlight_joint_count", default_value="3"),
            DeclareLaunchArgument(
                "extra_joint_names",
                default_value="panda_finger_joint1,panda_finger_joint2",
            ),
            DeclareLaunchArgument("extra_joint_positions", default_value="0.0,0.0"),
            OpaqueFunction(function=_launch_setup),
        ]
    )
