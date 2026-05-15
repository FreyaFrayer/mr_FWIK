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


def _default_dataset_path() -> str:
    launch_dir = Path(__file__).resolve().parent
    candidates = [
        launch_dir.parent / "task_point_dataset.h5",
    ]
    if len(launch_dir.parents) > 3:
        candidates.insert(1, launch_dir.parents[3] / "task_point_dataset.h5")
    for base in [Path.cwd(), *list(Path.cwd().parents)[:5]]:
        candidates.append(base / "task_point_dataset.h5")

    for path in candidates:
        if path.exists():
            return str(path)
    return str(Path("..") / "task_point_dataset.h5")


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
        "dataset_path": LaunchConfiguration("dataset_path"),
        "ik_solutions_h5_path": LaunchConfiguration("ik_solutions_h5_path"),
        "result_and_collision_h5_path": LaunchConfiguration("result_and_collision_h5_path"),
        "sample_index": LaunchConfiguration("sample_index"),
        "task_num": LaunchConfiguration("task_num"),
        "group": LaunchConfiguration("group"),
        "tip_link": LaunchConfiguration("tip_link"),
        "window_size": LaunchConfiguration("window_size"),
        "candidate_count": LaunchConfiguration("candidate_count"),
        "num_solutions": LaunchConfiguration("num_solutions"),
        "max_attempts_per_point": LaunchConfiguration("max_attempts_per_point"),
        "ik_timeout_s": LaunchConfiguration("ik_timeout_s"),
        "enable_uniqueness_filter": LaunchConfiguration("enable_uniqueness_filter"),
        "uniqueness_resolution_rad": LaunchConfiguration("uniqueness_resolution_rad"),
        "interpolation_steps": LaunchConfiguration("interpolation_steps"),
        "condition_ratio_min": LaunchConfiguration("condition_ratio_min"),
        "near_joint_limit_margin": LaunchConfiguration("near_joint_limit_margin"),
        "w_col": LaunchConfiguration("w_col"),
        "w_sin": LaunchConfiguration("w_sin"),
        "w_lim": LaunchConfiguration("w_lim"),
        "enable_self_collision_filter": LaunchConfiguration("enable_self_collision_filter"),
        "enable_self_collision_penalty": LaunchConfiguration("enable_self_collision_penalty"),
        "enable_singularity_penalty": LaunchConfiguration("enable_singularity_penalty"),
        "enable_near_joint_limit_penalty": LaunchConfiguration("enable_near_joint_limit_penalty"),
        "current_state_reuse_tolerance_rad": LaunchConfiguration(
            "current_state_reuse_tolerance_rad"
        ),
        "random_seed": LaunchConfiguration("random_seed"),
        "require_collision_checker": LaunchConfiguration("require_collision_checker"),
        "require_singularity_check": LaunchConfiguration("require_singularity_check"),
        "fail_on_planning_error": LaunchConfiguration("fail_on_planning_error"),
        "marker_topic": LaunchConfiguration("marker_topic"),
        "marker_frame_id": LaunchConfiguration("marker_frame_id"),
        "time_marker_position": LaunchConfiguration("time_marker_position"),
        "playback_speed": LaunchConfiguration("playback_speed"),
        "publish_rate_hz": LaunchConfiguration("publish_rate_hz"),
        "startup_delay_s": LaunchConfiguration("startup_delay_s"),
        "loop": LaunchConfiguration("loop"),
        "fallback_segment_duration_s": LaunchConfiguration("fallback_segment_duration_s"),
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
            name="static_transform_publisher",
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
            executable="future_window_ik_visualization",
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
            DeclareLaunchArgument("rviz_config", default_value="moveit.rviz"),
            DeclareLaunchArgument("launch_rviz", default_value="true"),
            DeclareLaunchArgument("launch_move_group", default_value="true"),
            DeclareLaunchArgument("dataset_path", default_value=_default_dataset_path()),
            DeclareLaunchArgument("ik_solutions_h5_path", default_value="data/ik_solutions.h5"),
            DeclareLaunchArgument(
                "result_and_collision_h5_path",
                default_value="data/result_and_collision.h5",
            ),
            DeclareLaunchArgument("sample_index", default_value="0"),
            DeclareLaunchArgument("task_num", default_value="20"),
            DeclareLaunchArgument("group", default_value="panda_arm"),
            DeclareLaunchArgument("tip_link", default_value="panda_link8"),
            DeclareLaunchArgument("window_size", default_value="3"),
            DeclareLaunchArgument("candidate_count", default_value="100"),
            DeclareLaunchArgument("num_solutions", default_value="0"),
            DeclareLaunchArgument("max_attempts_per_point", default_value="800"),
            DeclareLaunchArgument("ik_timeout_s", default_value="0.05"),
            DeclareLaunchArgument("enable_uniqueness_filter", default_value="false"),
            DeclareLaunchArgument("uniqueness_resolution_rad", default_value="0.001"),
            DeclareLaunchArgument("interpolation_steps", default_value="6"),
            DeclareLaunchArgument("condition_ratio_min", default_value="1e-4"),
            DeclareLaunchArgument("near_joint_limit_margin", default_value="0.05"),
            DeclareLaunchArgument("w_col", default_value="0.2"),
            DeclareLaunchArgument("w_sin", default_value="0.05"),
            DeclareLaunchArgument("w_lim", default_value="0.05"),
            DeclareLaunchArgument("enable_self_collision_filter", default_value="false"),
            DeclareLaunchArgument("enable_self_collision_penalty", default_value="false"),
            DeclareLaunchArgument("enable_singularity_penalty", default_value="false"),
            DeclareLaunchArgument("enable_near_joint_limit_penalty", default_value="false"),
            DeclareLaunchArgument("current_state_reuse_tolerance_rad", default_value="1e-6"),
            DeclareLaunchArgument("random_seed", default_value="7"),
            DeclareLaunchArgument("require_collision_checker", default_value="false"),
            DeclareLaunchArgument("require_singularity_check", default_value="true"),
            DeclareLaunchArgument("fail_on_planning_error", default_value="true"),
            DeclareLaunchArgument("marker_topic", default_value="/rviz_visual_tools"),
            DeclareLaunchArgument("marker_frame_id", default_value="panda_link0"),
            DeclareLaunchArgument("time_marker_position", default_value="0.75,-0.55,0.14"),
            DeclareLaunchArgument("playback_speed", default_value="1.0"),
            DeclareLaunchArgument("publish_rate_hz", default_value="30.0"),
            DeclareLaunchArgument("startup_delay_s", default_value="2.0"),
            DeclareLaunchArgument("loop", default_value="false"),
            DeclareLaunchArgument("fallback_segment_duration_s", default_value="1.0"),
            DeclareLaunchArgument(
                "extra_joint_names",
                default_value="panda_finger_joint1,panda_finger_joint2",
            ),
            DeclareLaunchArgument("extra_joint_positions", default_value="0.0,0.0"),
            OpaqueFunction(function=_launch_setup),
        ]
    )
