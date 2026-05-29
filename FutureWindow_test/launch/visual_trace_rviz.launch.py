from __future__ import annotations

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from moveit_configs_utils import MoveItConfigsBuilder


def _as_bool(value: str) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def _launch_setup(context, *args, **kwargs):
    del args, kwargs
    trace = str(LaunchConfiguration("trace").perform(context)).strip()
    if not trace:
        raise RuntimeError("Launch argument 'trace' is required.")

    rate = str(LaunchConfiguration("rate").perform(context)).strip() or "20.0"
    loop = _as_bool(LaunchConfiguration("loop").perform(context))
    frame_id = str(LaunchConfiguration("frame_id").perform(context)).strip() or "panda_link0"
    robot_name = str(LaunchConfiguration("robot_name").perform(context)).strip()
    moveit_config_package = str(
        LaunchConfiguration("moveit_config_package").perform(context)
    ).strip()

    moveit_config = (
        MoveItConfigsBuilder(
            robot_name=robot_name,
            package_name=moveit_config_package,
        )
        .to_moveit_configs()
        .to_dict()
    )
    robot_description = {"robot_description": moveit_config["robot_description"]}

    package_share = Path(get_package_share_directory("future_window_pipeline"))
    rviz_config = package_share / "config" / "visual_trace.rviz"

    player_args = ["--trace", trace, "--rate", rate, "--frame-id", frame_id]
    if loop:
        player_args.append("--loop")

    return [
        Node(
            package="robot_state_publisher",
            executable="robot_state_publisher",
            name="visual_trace_robot_state_publisher",
            output="screen",
            parameters=[robot_description],
        ),
        Node(
            package="future_window_pipeline",
            executable="visual_trace_rviz_player",
            name="visual_trace_rviz_player",
            output="screen",
            arguments=player_args,
        ),
        Node(
            package="rviz2",
            executable="rviz2",
            name="visual_trace_rviz",
            output="screen",
            arguments=["-d", str(rviz_config)],
        ),
    ]


def generate_launch_description() -> LaunchDescription:
    return LaunchDescription(
        [
            DeclareLaunchArgument("trace"),
            DeclareLaunchArgument("rate", default_value="20.0"),
            DeclareLaunchArgument("loop", default_value="false"),
            DeclareLaunchArgument("frame_id", default_value="panda_link0"),
            DeclareLaunchArgument("robot_name", default_value="moveit_resources_panda"),
            DeclareLaunchArgument(
                "moveit_config_package",
                default_value="moveit_resources_panda_moveit_config",
            ),
            OpaqueFunction(function=_launch_setup),
        ]
    )
