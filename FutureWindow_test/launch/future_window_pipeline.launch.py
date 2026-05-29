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
    candidates = [Path.cwd() / filename]
    for parent in Path(__file__).resolve().parents:
        candidates.append(parent / filename)
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    return filename


def _default_parent_venv_path() -> str:
    for parent in Path(__file__).resolve().parents:
        if parent.name == "FutureWindow_test":
            return str(parent.parent / ".venv")
    return str(Path.cwd().parent / ".venv")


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
        get_package_share_directory("future_window_pipeline"),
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
    node_params = {
        "dataset_path": LaunchConfiguration("dataset_path"),
        "output_dir": LaunchConfiguration("output_dir"),
        "step_csv": LaunchConfiguration("step_csv"),
        "summary_csv": LaunchConfiguration("summary_csv"),
        "visual_trace": LaunchConfiguration("visual_trace"),
        "visual_trace_path": LaunchConfiguration("visual_trace_path"),
        "visual_trace_interpolation_steps": LaunchConfiguration(
            "visual_trace_interpolation_steps"
        ),
        "method": LaunchConfiguration("method"),
        "mcc_mode": LaunchConfiguration("mcc_mode"),
        "mode": LaunchConfiguration("mode"),
        "relaxedik_core_path": LaunchConfiguration("relaxedik_core_path"),
        "relaxedik_setting_file": LaunchConfiguration("relaxedik_setting_file"),
        "num_sample": LaunchConfiguration("num_sample"),
        "num_points": LaunchConfiguration("num_points"),
        "sample_start_index": LaunchConfiguration("sample_start_index"),
        "sample_id_base": LaunchConfiguration("sample_id_base"),
        "group": LaunchConfiguration("group"),
        "tip_link": LaunchConfiguration("tip_link"),
        "soft_limit": LaunchConfiguration("soft_limit"),
        "window_size": LaunchConfiguration("window_size"),
        "num_ik_solutions": LaunchConfiguration("num_ik_solutions"),
        "candidate_count": LaunchConfiguration("candidate_count"),
        "future_paths_per_candidate": LaunchConfiguration("future_paths_per_candidate"),
        "max_attempts_per_point": LaunchConfiguration("max_attempts_per_point"),
        "ik_timeout_s": LaunchConfiguration("ik_timeout_s"),
        "enable_uniqueness_filter": LaunchConfiguration("enable_uniqueness_filter"),
        "uniqueness_resolution_rad": LaunchConfiguration("uniqueness_resolution_rad"),
        "random_seed": LaunchConfiguration("random_seed"),
        "condition_ratio_min": LaunchConfiguration("condition_ratio_min"),
        "enable_self_collision_filter": LaunchConfiguration("enable_self_collision_filter"),
        "current_state_reuse_tolerance_rad": LaunchConfiguration(
            "current_state_reuse_tolerance_rad"
        ),
        "require_collision_checker": LaunchConfiguration("require_collision_checker"),
        "require_singularity_check": LaunchConfiguration("require_singularity_check"),
    }
    method = LaunchConfiguration("method").perform(context).strip().lower()
    if method == "fwik":
        node_params.update(
            {
                "edge_collision": LaunchConfiguration("edge_collision"),
                "edge_collision_model_path": LaunchConfiguration("edge_collision_model_path"),
                "edge_collision_threshold": LaunchConfiguration("edge_collision_threshold"),
                "edge_collision_device": LaunchConfiguration("edge_collision_device"),
                "torch_venv_path": LaunchConfiguration("torch_venv_path"),
                "edge_collision_prefill_paths": LaunchConfiguration(
                    "edge_collision_prefill_paths"
                ),
                "edge_collision_chunk_paths": LaunchConfiguration("edge_collision_chunk_paths"),
                "edge_collision_cache_max_edges": LaunchConfiguration(
                    "edge_collision_cache_max_edges"
                ),
                "col_win_size": LaunchConfiguration("col_win_size"),
            }
        )
    return [
        Node(
            package="future_window_pipeline",
            executable="future_window_pipeline",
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
                default_value="future_window_pipeline",
            ),
            DeclareLaunchArgument("kinematics_file", default_value="config/trac_ik_kinematics.yaml"),
            DeclareLaunchArgument("planning_pipelines", default_value="pilz_industrial_motion_planner"),
            DeclareLaunchArgument("planner_id", default_value="PTP"),
            DeclareLaunchArgument("planning_time", default_value="2.0"),
            DeclareLaunchArgument("planning_attempts", default_value="1"),
            DeclareLaunchArgument(
                "dataset_path",
                default_value=_default_data_path("task_point_dataset.npz"),
            ),
            DeclareLaunchArgument("output_dir", default_value=""),
            DeclareLaunchArgument("step_csv", default_value=""),
            DeclareLaunchArgument("summary_csv", default_value=""),
            DeclareLaunchArgument("visual_trace", default_value="true"),
            DeclareLaunchArgument("visual_trace_path", default_value=""),
            DeclareLaunchArgument("visual_trace_interpolation_steps", default_value="50"),
            DeclareLaunchArgument("method", default_value="fwik"),
            DeclareLaunchArgument("mcc_mode", default_value="simple"),
            DeclareLaunchArgument("mode", default_value=""),
            DeclareLaunchArgument("relaxedik_core_path", default_value=""),
            DeclareLaunchArgument(
                "relaxedik_setting_file",
                default_value="example_settings/panda.yaml",
            ),
            DeclareLaunchArgument("edge_collision", default_value="true"),
            DeclareLaunchArgument(
                "edge_collision_model_path",
                default_value=_default_data_path("model_92.pt"),
            ),
            DeclareLaunchArgument("edge_collision_threshold", default_value="-1.0"),
            DeclareLaunchArgument("edge_collision_device", default_value="cpu"),
            DeclareLaunchArgument("torch_venv_path", default_value=_default_parent_venv_path()),
            DeclareLaunchArgument("edge_collision_prefill_paths", default_value="1"),
            DeclareLaunchArgument("edge_collision_chunk_paths", default_value="8"),
            DeclareLaunchArgument("edge_collision_cache_max_edges", default_value="50000"),
            DeclareLaunchArgument("col_win_size", default_value="2"),
            DeclareLaunchArgument("num_sample", default_value="50"),
            DeclareLaunchArgument("num_points", default_value="0"),
            DeclareLaunchArgument("sample_start_index", default_value="0"),
            DeclareLaunchArgument("sample_id_base", default_value="1"),
            DeclareLaunchArgument("group", default_value="panda_arm"),
            DeclareLaunchArgument("tip_link", default_value="panda_link8"),
            DeclareLaunchArgument("soft_limit", default_value="true"),
            DeclareLaunchArgument("window_size", default_value="3"),
            DeclareLaunchArgument("num_ik_solutions", default_value="50"),
            DeclareLaunchArgument("candidate_count", default_value="0"),
            DeclareLaunchArgument("future_paths_per_candidate", default_value="8"),
            DeclareLaunchArgument("max_attempts_per_point", default_value="800"),
            DeclareLaunchArgument("ik_timeout_s", default_value="0.001"),
            DeclareLaunchArgument("enable_uniqueness_filter", default_value="false"),
            DeclareLaunchArgument("uniqueness_resolution_rad", default_value="0.01"),
            DeclareLaunchArgument("random_seed", default_value="7"),
            DeclareLaunchArgument("condition_ratio_min", default_value="0.0001"),
            DeclareLaunchArgument("enable_self_collision_filter", default_value="false"),
            DeclareLaunchArgument("current_state_reuse_tolerance_rad", default_value="1e-6"),
            DeclareLaunchArgument("require_collision_checker", default_value="true"),
            DeclareLaunchArgument("require_singularity_check", default_value="true"),
            OpaqueFunction(function=_launch_setup),
        ]
    )
