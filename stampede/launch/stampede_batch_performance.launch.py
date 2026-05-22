from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from moveit_configs_utils import MoveItConfigsBuilder


def _base_dir() -> Path:
    return Path(__file__).resolve().parents[1]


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


def _as_bool(value: object) -> bool:
    if isinstance(value, bool):
        return bool(value)
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y", "on"}:
        return True
    if text in {"0", "false", "no", "n", "off"}:
        return False
    raise RuntimeError(f"Expected a boolean launch argument value, got {value!r}")


def _default_data_path(filename: str) -> str:
    base = _base_dir()
    candidates = [base / ".." / filename, Path.cwd() / filename]
    for parent in Path.cwd().parents:
        candidates.append(parent / filename)
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved.exists():
            return str(resolved)
    return str((base / ".." / filename).resolve())


def _moveit_params(context):
    moveit_config_package = _require(
        "moveit_config_package",
        LaunchConfiguration("moveit_config_package").perform(context),
    )
    robot_name = _require("robot_name", LaunchConfiguration("robot_name").perform(context))
    planning_pipelines = _split_csv(LaunchConfiguration("planning_pipelines").perform(context))
    kinematics_package = LaunchConfiguration("kinematics_package").perform(context)
    kinematics_file = LaunchConfiguration("kinematics_file").perform(context)

    moveit_cpp_yaml = _base_dir() / "config" / "moveit_cpp_pilz.yaml"
    moveit_config = (
        MoveItConfigsBuilder(
            robot_name=str(robot_name),
            package_name=str(moveit_config_package),
        )
        .planning_pipelines(pipelines=planning_pipelines)
        .moveit_cpp(file_path=str(moveit_cpp_yaml))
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


def _param_file(params: dict) -> str:
    handle = tempfile.NamedTemporaryFile(
        mode="w",
        prefix="stampede_batch_performance_",
        suffix=".yaml",
        delete=False,
        encoding="utf-8",
    )
    with handle:
        yaml.safe_dump({"/**": {"ros__parameters": params}}, handle, sort_keys=False)
    return handle.name


def _launch_setup(context, *args, **kwargs):
    base = Path(LaunchConfiguration("stampede_base").perform(context)).expanduser().resolve()
    script = base / "scripts" / "stampede_batch_performance.py"
    if not script.exists():
        raise RuntimeError(f"Stampede batch script does not exist: {script}")

    node_params = {
        "stampede_base": str(base),
        "dataset_path": LaunchConfiguration("dataset_path").perform(context),
        "output_csv": LaunchConfiguration("output_csv").perform(context),
        "detail_csv": LaunchConfiguration("detail_csv").perform(context),
        "work_dir": LaunchConfiguration("work_dir").perform(context),
        "keep_work_dir": _as_bool(LaunchConfiguration("keep_work_dir").perform(context)),
        "num_sample": int(LaunchConfiguration("num_sample").perform(context)),
        "num_points": int(LaunchConfiguration("num_points").perform(context)),
        "sample_start_index": int(LaunchConfiguration("sample_start_index").perform(context)),
        "sample_id_base": int(LaunchConfiguration("sample_id_base").perform(context)),
        "group": LaunchConfiguration("group").perform(context),
        "tip_link": LaunchConfiguration("tip_link").perform(context),
        "interpolation_steps": int(LaunchConfiguration("interpolation_steps").perform(context)),
        "fail_on_ik_error": _as_bool(LaunchConfiguration("fail_on_ik_error").perform(context)),
        "fail_on_planning_error": _as_bool(
            LaunchConfiguration("fail_on_planning_error").perform(context)
        ),
        "require_collision_checker": _as_bool(
            LaunchConfiguration("require_collision_checker").perform(context)
        ),
        "julia_executable": LaunchConfiguration("julia_executable").perform(context),
        "robot_info_file": LaunchConfiguration("robot_info_file").perform(context),
        "relaxedik_src": LaunchConfiguration("relaxedik_src").perform(context),
        "stampede_duration": float(LaunchConfiguration("stampede_duration").perform(context)),
        "stampede_max_stay_idx": int(LaunchConfiguration("stampede_max_stay_idx").perform(context)),
        "stampede_pos_tol": float(LaunchConfiguration("stampede_pos_tol").perform(context)),
        "stampede_rot_tol": float(LaunchConfiguration("stampede_rot_tol").perform(context)),
        "stampede_scaling_factor": float(
            LaunchConfiguration("stampede_scaling_factor").perform(context)
        ),
        "stampede_pose_reference": LaunchConfiguration("stampede_pose_reference").perform(context),
        "stampede_fail_fast": _as_bool(
            LaunchConfiguration("stampede_fail_fast").perform(context)
        ),
    }
    params = _moveit_params(context)
    params.update(node_params)
    params_file = _param_file(params)

    return [
        ExecuteProcess(
            cmd=[sys.executable, str(script), "--ros-args", "--params-file", params_file],
            cwd=str(base),
            output="screen",
        )
    ]


def generate_launch_description() -> LaunchDescription:
    base = _base_dir()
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
            DeclareLaunchArgument("stampede_base", default_value=str(base)),
            DeclareLaunchArgument(
                "dataset_path",
                default_value=_default_data_path("task_point_dataset_200.h5"),
            ),
            DeclareLaunchArgument("output_csv", default_value=""),
            DeclareLaunchArgument("detail_csv", default_value="auto"),
            DeclareLaunchArgument("work_dir", default_value=""),
            DeclareLaunchArgument("keep_work_dir", default_value="true"),
            DeclareLaunchArgument("num_sample", default_value="200"),
            DeclareLaunchArgument("num_points", default_value="20"),
            DeclareLaunchArgument("sample_start_index", default_value="0"),
            DeclareLaunchArgument("sample_id_base", default_value="1"),
            DeclareLaunchArgument("group", default_value="panda_arm"),
            DeclareLaunchArgument("tip_link", default_value="panda_link8"),
            DeclareLaunchArgument("interpolation_steps", default_value="6"),
            DeclareLaunchArgument("fail_on_ik_error", default_value="false"),
            DeclareLaunchArgument("fail_on_planning_error", default_value="false"),
            DeclareLaunchArgument("require_collision_checker", default_value="true"),
            DeclareLaunchArgument("julia_executable", default_value="julia"),
            DeclareLaunchArgument("robot_info_file", default_value="panda"),
            DeclareLaunchArgument("relaxedik_src", default_value=""),
            DeclareLaunchArgument("stampede_duration", default_value="15.0"),
            DeclareLaunchArgument("stampede_max_stay_idx", default_value="7"),
            DeclareLaunchArgument("stampede_pos_tol", default_value="0.0001"),
            DeclareLaunchArgument("stampede_rot_tol", default_value="0.0001"),
            DeclareLaunchArgument("stampede_scaling_factor", default_value="1.0"),
            DeclareLaunchArgument("stampede_pose_reference", default_value="absolute"),
            DeclareLaunchArgument("stampede_fail_fast", default_value="false"),
            OpaqueFunction(function=_launch_setup),
        ]
    )
