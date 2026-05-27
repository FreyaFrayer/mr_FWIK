from dataclasses import fields
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from future_window_pipeline.pipeline_node import (
    STEP_COLUMNS,
    SUMMARY_COLUMNS,
    _resolve_method_and_mcc_mode,
    _run_pipeline,
)
from future_window_pipeline.mcc_decision_stream import MCCDecisionStream, _MCCCandidate
from future_window_pipeline.relaxedik_decision_stream import RelaxedIKDecisionStream
from future_window_pipeline.streams import (
    DecisionResult,
    ExecutionResult,
    ExecutionStream,
    FWIKDecisionStream,
    PipelineTimer,
    RankedCandidatePath,
    StepRecord,
    TaskSample,
)
from future_window_pipeline.edge_collision_predictor import PathCollisionPrediction
from future_window_ik.cost_pool import WindowCostPool
from future_window_ik.dataset import TaskPointDataset
from future_window_ik.future_window_ik import FutureWindowIK
from future_window_ik.time_model import trapezoid_segment_time_s
from future_window_ik.types import CandidateLayer, FutureWindowIKConfig, IKSolution, TaskPoint


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_step_columns_match_streaming_contract() -> None:
    assert STEP_COLUMNS == [
        "sample_id",
        "task_point_id",
        "chosen_path_rank",
        "decision_time_sec",
        "execution_time_sec",
        "step_overlap_time_sec",
        "edge_collision_status",
        "num_collision_rejected",
        "step_status",
    ]
    assert "sample_status" not in STEP_COLUMNS
    assert "cumulative_pipeline_time_sec" not in STEP_COLUMNS


def test_summary_columns_include_failure_identification() -> None:
    assert "method" in SUMMARY_COLUMNS
    assert "mcc_mode" in SUMMARY_COLUMNS
    assert "sample_status" in SUMMARY_COLUMNS
    assert "failed_task_point_id" in SUMMARY_COLUMNS
    assert "failure_reason" in SUMMARY_COLUMNS
    assert "total_pipeline_time_sec" in SUMMARY_COLUMNS


def test_launch_uses_local_trac_ik_config_by_default() -> None:
    launch_text = (REPO_ROOT / "launch" / "future_window_pipeline.launch.py").read_text(
        encoding="utf-8"
    )
    kinematics_file_default = (
        'DeclareLaunchArgument("kinematics_file", '
        'default_value="config/trac_ik_kinematics.yaml")'
    )
    kinematics_package_default = (
        'DeclareLaunchArgument(\n'
        '                "kinematics_package",\n'
        '                default_value="future_window_pipeline",'
    )

    assert (REPO_ROOT / "config" / "trac_ik_kinematics.yaml").is_file()
    assert kinematics_file_default in launch_text
    assert kinematics_package_default in launch_text


def test_launch_enables_local_edge_collision_model_by_default() -> None:
    launch_text = (REPO_ROOT / "launch" / "future_window_pipeline.launch.py").read_text(
        encoding="utf-8"
    )

    assert (REPO_ROOT / "model_92.pt").is_file()
    assert 'DeclareLaunchArgument("edge_collision", default_value="true")' in launch_text
    assert 'DeclareLaunchArgument("edge_collision_prefill_paths", default_value="1")' in launch_text
    assert 'DeclareLaunchArgument("edge_collision_chunk_paths", default_value="8")' in launch_text
    assert (
        'DeclareLaunchArgument("edge_collision_cache_max_edges", default_value="50000")'
        in launch_text
    )
    assert 'DeclareLaunchArgument("col_win_size", default_value="2")' in launch_text
    assert 'default_value=_default_data_path("model_92.pt")' in launch_text
    assert "edge_interpolation_steps" not in launch_text
    assert 'if method == "fwik":' in launch_text
    assert "node_params.update" in launch_text


def test_launch_uses_numpy_task_point_dataset_by_default() -> None:
    launch_text = (REPO_ROOT / "launch" / "future_window_pipeline.launch.py").read_text(
        encoding="utf-8"
    )

    assert 'default_value=_default_data_path("task_point_dataset.npz")' in launch_text
    assert "task_point_dataset_200.h5" not in launch_text


def test_launch_uses_50_mcc_candidates_by_default() -> None:
    launch_text = (REPO_ROOT / "launch" / "future_window_pipeline.launch.py").read_text(
        encoding="utf-8"
    )

    assert 'DeclareLaunchArgument("num_ik_solutions", default_value="50")' in launch_text
    assert FutureWindowIKConfig().candidate_count == 50


def test_mcc_mode_can_be_selected_with_mcc_mode_or_mode_alias() -> None:
    assert _resolve_method_and_mcc_mode("mcc", "nearest") == ("mcc", "nearest")
    assert _resolve_method_and_mcc_mode("mcc", "simple", "retry") == ("mcc", "retry")
    assert _resolve_method_and_mcc_mode("fwik", "retry") == ("fwik", "none")


def test_mcc_mode_can_be_selected_with_method_shorthand() -> None:
    assert _resolve_method_and_mcc_mode("simple", "simple") == ("mcc", "simple")
    assert _resolve_method_and_mcc_mode("nearest", "simple") == ("mcc", "nearest")
    assert _resolve_method_and_mcc_mode("retry", "simple") == ("mcc", "retry")


def test_launch_declares_mode_alias_for_mcc_mode() -> None:
    launch_text = (REPO_ROOT / "launch" / "future_window_pipeline.launch.py").read_text(
        encoding="utf-8"
    )

    assert '"mode": LaunchConfiguration("mode")' in launch_text
    assert 'DeclareLaunchArgument("mode", default_value="")' in launch_text


def test_fwik_penalty_options_are_removed_from_launch_and_config() -> None:
    launch_text = (REPO_ROOT / "launch" / "future_window_pipeline.launch.py").read_text(
        encoding="utf-8"
    )
    removed_options = {
        "interpolation_steps",
        "near_joint_limit_margin",
        "w_col",
        "w_sin",
        "w_lim",
        "enable_self_collision_penalty",
        "enable_singularity_penalty",
        "enable_near_joint_limit_penalty",
    }

    config_fields = {field.name for field in fields(FutureWindowIKConfig)}
    assert removed_options.isdisjoint(config_fields)
    for option in removed_options:
        assert option not in launch_text


def test_task_point_dataset_reads_numpy_task_stream_schema() -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
        path = Path(tmp_dir) / "task_point_dataset.npz"
        task_poses = np.arange(2 * 3 * 7, dtype=np.float64).reshape(2, 3, 7)
        initial_joint_positions = np.arange(2 * 7, dtype=np.float64).reshape(2, 7)
        np.savez(
            path,
            task_poses=task_poses,
            initial_joint_positions=initial_joint_positions,
        )

        with TaskPointDataset(path) as dataset:
            assert dataset.sample_count == 2
            assert dataset.points_per_sample == 3
            assert dataset.dof == 7
            assert dataset.has_initial_joint_positions
            assert np.allclose(dataset.poses(1), task_poses[1])
            assert np.allclose(dataset.initial_joint_positions(0), initial_joint_positions[0])
            assert dataset.names(0) == ["p01", "p02", "p03"]
            task_points = dataset.task_points(1)
            assert [point.name for point in task_points] == ["p01", "p02", "p03"]
            assert task_points[0].sample_index == 1
            assert task_points[0].task_point_index == 0


def test_edge_collision_parameters_are_fwik_only() -> None:
    pipeline_text = (REPO_ROOT / "future_window_pipeline" / "pipeline_node.py").read_text(
        encoding="utf-8"
    )
    launch_text = (REPO_ROOT / "launch" / "future_window_pipeline.launch.py").read_text(
        encoding="utf-8"
    )

    before_fwik_branch = pipeline_text.split('if method == "fwik":', maxsplit=1)[0]
    assert 'declare_parameter("edge_collision"' not in before_fwik_branch
    assert 'declare_parameter("edge_collision_model_path"' not in before_fwik_branch
    assert 'declare_parameter("edge_collision_threshold"' not in before_fwik_branch
    assert 'declare_parameter("edge_collision_device"' not in before_fwik_branch
    assert 'declare_parameter("torch_venv_path"' not in before_fwik_branch
    assert 'declare_parameter("edge_collision_prefill_paths"' not in before_fwik_branch
    assert 'declare_parameter("edge_collision_chunk_paths"' not in before_fwik_branch
    assert 'declare_parameter("edge_collision_cache_max_edges"' not in before_fwik_branch
    assert 'declare_parameter("col_win_size"' not in before_fwik_branch

    launch_node_params = launch_text.split("method = LaunchConfiguration", maxsplit=1)[0]
    assert '"edge_collision": LaunchConfiguration("edge_collision")' not in launch_node_params
    assert '"edge_collision_model_path": LaunchConfiguration("edge_collision_model_path")' not in launch_node_params
    assert (
        '"edge_collision_prefill_paths": LaunchConfiguration("edge_collision_prefill_paths")'
        not in launch_node_params
    )
    assert (
        '"edge_collision_chunk_paths": LaunchConfiguration("edge_collision_chunk_paths")'
        not in launch_node_params
    )
    assert (
        '"edge_collision_cache_max_edges": LaunchConfiguration("edge_collision_cache_max_edges")'
        not in launch_node_params
    )
    assert '"col_win_size": LaunchConfiguration("col_win_size")' not in launch_node_params


def test_pipeline_timer_uses_overlap_not_sum() -> None:
    assert PipelineTimer.step_overlap_time_sec(0.25, 0.75) == 0.75
    assert PipelineTimer.step_overlap_time_sec(0.75, 0.25) == 0.75
    assert PipelineTimer.step_overlap_time_sec(0.25, -1.0) == 0.25


def test_pipeline_summary_includes_recorded_failed_step_overlap() -> None:
    summary = PipelineTimer.summarize(
        sample_id=1,
        method="relaxedik",
        mcc_mode="none",
        num_task_points=2,
        step_records=[
            StepRecord(1, 0, -1, 0.5, -1.0, 0.5, -1, 0, "failed_relaxedik_solve"),
            StepRecord(1, 1, 0, 0.25, 0.75, 0.75, 0, 0, "success"),
        ],
        sample_status="failed",
        failed_task_point_id=0,
        failure_reason="no ik",
    )

    assert summary.num_success_steps == 1
    assert summary.total_decision_time_sec == 0.75
    assert summary.total_execution_time_sec == 0.75
    assert summary.total_pipeline_time_sec == 1.25


def test_run_pipeline_records_mcc_failed_steps_and_continues_sample() -> None:
    class FakeTaskStream:
        sample = TaskSample(
            sample_id=1,
            sample_index=0,
            initial_q=np.zeros(7),
            task_points=tuple(
                TaskPoint(point_id=index, pose_xyzw=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
                for index in range(4)
            ),
        )

        def iter_samples(self):
            yield self.sample

        def get_task_point(self, sample, step_id):
            return sample.task_points[int(step_id)]

    class FakeDecisionStream:
        def __init__(self) -> None:
            self.current_q_by_step = {}

        def decide(self, *, current_q, task_point, sample_id, task_point_id):
            del task_point, sample_id
            self.current_q_by_step[int(task_point_id)] = np.asarray(current_q, dtype=float).copy()
            if int(task_point_id) == 0:
                return DecisionResult(
                    chosen_q=None,
                    chosen_path_rank=-1,
                    decision_time_sec=0.5,
                    edge_collision_status=-1,
                    num_collision_rejected=0,
                    step_status="failed_ik_generation",
                    failure_reason="no ik",
                )
            return DecisionResult(
                chosen_q=np.full(7, float(task_point_id)),
                chosen_path_rank=1,
                decision_time_sec=0.1 * float(task_point_id),
                edge_collision_status=0,
                num_collision_rejected=0,
                step_status="success",
            )

    class FakeExecutionStream:
        def __init__(self) -> None:
            self.calls = []

        def execute(self, *, start_q, goal_q, planning_result):
            del planning_result
            self.calls.append(
                (
                    np.asarray(start_q, dtype=float).copy(),
                    np.asarray(goal_q, dtype=float).copy(),
                )
            )
            if np.allclose(goal_q, np.full(7, 2.0)):
                return ExecutionResult(
                    -1.0,
                    "failed_planning",
                    0.01,
                    np.asarray(start_q),
                    "plan failed",
                )
            return ExecutionResult(0.2, "success", 0.01, np.asarray(goal_q), "")

    class Logger:
        def info(self, _message):
            pass

    decision_stream = FakeDecisionStream()
    execution_stream = FakeExecutionStream()

    step_rows, summary_rows = _run_pipeline(
        task_stream=FakeTaskStream(),
        decision_stream=decision_stream,
        execution_stream=execution_stream,
        method="mcc",
        mcc_mode="simple",
        window_size=1,
        logger=Logger(),
    )

    assert [row.step_status for row in step_rows] == [
        "failed_ik_generation",
        "success",
        "failed_planning",
        "success",
    ]
    assert step_rows[0].decision_time_sec == 0.5
    assert step_rows[0].execution_time_sec == -1.0
    assert step_rows[0].step_overlap_time_sec == 0.5
    assert [row.execution_time_sec for row in step_rows] == [-1.0, 0.2, -1.0, 0.2]
    assert len(execution_stream.calls) == 3
    assert np.allclose(decision_stream.current_q_by_step[0], np.zeros(7))
    assert np.allclose(decision_stream.current_q_by_step[1], np.zeros(7))
    assert np.allclose(decision_stream.current_q_by_step[2], np.ones(7))
    assert np.allclose(decision_stream.current_q_by_step[3], np.ones(7))

    summary = summary_rows[0]
    assert summary.sample_status == "failed"
    assert summary.failed_task_point_id == 0
    assert summary.failure_reason == "no ik"
    assert summary.num_success_steps == 2
    assert np.isclose(summary.total_decision_time_sec, 1.1)
    assert np.isclose(summary.total_execution_time_sec, 0.4)
    assert np.isclose(summary.total_pipeline_time_sec, 1.2)


def test_run_pipeline_records_relaxedik_planning_failure_contract() -> None:
    class FakeTaskStream:
        sample = TaskSample(
            sample_id=1,
            sample_index=0,
            initial_q=np.zeros(7),
            task_points=tuple(
                TaskPoint(point_id=index, pose_xyzw=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
                for index in range(2)
            ),
        )

        def iter_samples(self):
            yield self.sample

        def get_task_point(self, sample, step_id):
            return sample.task_points[int(step_id)]

    class FakeDecisionStream:
        def decide(self, *, current_q, task_point, sample_id, task_point_id):
            del current_q, task_point, sample_id
            return DecisionResult(
                chosen_q=np.full(7, float(task_point_id + 1)),
                chosen_path_rank=0,
                decision_time_sec=0.125,
                edge_collision_status=0,
                num_collision_rejected=0,
                step_status="success",
            )

    class FakeExecutionStream:
        def execute(self, *, start_q, goal_q, planning_result):
            del start_q, goal_q, planning_result
            return ExecutionResult(-1.0, "failed_planning", 0.01, np.zeros(7), "plan failed")

    class Logger:
        def info(self, _message):
            pass

    step_rows, summary_rows = _run_pipeline(
        task_stream=FakeTaskStream(),
        decision_stream=FakeDecisionStream(),
        execution_stream=FakeExecutionStream(),
        method="relaxedik",
        mcc_mode="none",
        window_size=1,
        logger=Logger(),
    )

    assert len(step_rows) == 1
    assert step_rows[0].chosen_path_rank == 0
    assert step_rows[0].decision_time_sec == 0.125
    assert step_rows[0].execution_time_sec == -1.0
    assert step_rows[0].step_overlap_time_sec == 0.125
    assert step_rows[0].edge_collision_status == 1
    assert step_rows[0].num_collision_rejected == 0
    assert step_rows[0].step_status == "failed_planning"
    assert summary_rows[0].method == "relaxedik"
    assert summary_rows[0].mcc_mode == "none"


def test_fwik_decision_stream_uses_resident_edge_predictor() -> None:
    class Predictor:
        def __init__(self) -> None:
            self.calls = 0

        def predict_path(self, _path_nodes):
            self.calls += 1
            return PathCollisionPrediction(
                has_collision=self.calls == 1,
                max_probability=0.9 if self.calls == 1 else 0.1,
                pred_label=1 if self.calls == 1 else 0,
                pred_meaning="collision" if self.calls == 1 else "free",
            )

    predictor = Predictor()
    stream = FWIKDecisionStream(
        config=FutureWindowIKConfig(),
        ik_solver=object(),
        edge_collision_predictor=predictor,
    )
    stream._rank_runtime_paths = lambda _current_q, _window_points: [  # noqa: SLF001
        RankedCandidatePath(1.0, (0,), (np.ones(7),), ()),
        RankedCandidatePath(2.0, (1,), (np.full(7, 2.0),), ()),
    ]

    result = stream.decide(
        current_q=np.zeros(7),
        window_points=(),
        sample_id=1,
        task_point_id=0,
    )

    assert result.step_status == "success"
    assert result.chosen_path_rank == 2
    assert result.edge_collision_status == 0
    assert result.num_collision_rejected == 1
    assert np.allclose(result.chosen_q, np.full(7, 2.0))
    assert predictor.calls == 2


def test_fwik_decision_stream_model_filter_falls_back_when_all_paths_collide() -> None:
    class Predictor:
        def __init__(self) -> None:
            self.calls = 0

        def predict_path(self, _path_nodes):
            self.calls += 1
            return PathCollisionPrediction(True, 0.9, 1, "collision")

    class Logger:
        def __init__(self) -> None:
            self.messages = []

        def warning(self, message):
            self.messages.append(str(message))

    predictor = Predictor()
    logger = Logger()
    stream = FWIKDecisionStream(
        config=FutureWindowIKConfig(),
        ik_solver=object(),
        edge_collision_predictor=predictor,
        logger=logger,
    )
    stream._rank_runtime_paths = lambda _current_q, _window_points: [  # noqa: SLF001
        RankedCandidatePath(1.0, (0,), (np.ones(7),), ()),
        RankedCandidatePath(2.0, (1,), (np.full(7, 2.0),), ()),
    ]

    result = stream.decide(
        current_q=np.zeros(7),
        window_points=(),
        sample_id=1,
        task_point_id=0,
    )

    assert result.step_status == "success"
    assert result.chosen_path_rank == 1
    assert result.edge_collision_status == 1
    assert result.num_collision_rejected == 2
    assert np.allclose(result.chosen_q, np.ones(7))
    assert predictor.calls == 2
    assert logger.messages


def test_fwik_runtime_ranking_keeps_top_future_paths_per_first_candidate() -> None:
    def solution(point_id, index, value):
        return IKSolution(
            index=int(index),
            point_id=int(point_id),
            joint_names=[f"j{i}" for i in range(7)],
            joint_positions=np.full(7, float(value)).tolist(),
            sampled_seed=0,
            condition_ratio=1.0,
        )

    points = [
        TaskPoint(point_id=10, pose_xyzw=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]),
        TaskPoint(point_id=11, pose_xyzw=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]),
        TaskPoint(point_id=12, pose_xyzw=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]),
    ]
    layers = {
        10: CandidateLayer(points[0], [solution(10, i, i) for i in range(2)]),
        11: CandidateLayer(points[1], [solution(11, i, 10 + i) for i in range(5)]),
        12: CandidateLayer(points[2], [solution(12, 0, 20)]),
    }
    edges = {
        (10, 11): np.asarray(
            [
                [1.0, 2.0, 3.0, 4.0, 5.0],
                [10.0, 11.0, 12.0, 13.0, 14.0],
            ],
            dtype=float,
        ),
        (11, 12): np.zeros((5, 1), dtype=float),
    }

    class Solver:
        def _validate_current_q(self, q):
            return np.asarray(q, dtype=float)

        def sample_ik_solutions(self, point):
            return layers[int(point.point_id)]

        def _edge_cost_matrix(self, prev_layer, next_layer):
            return edges[(int(prev_layer.point.point_id), int(next_layer.point.point_id))]

        def _edge_cost(self, _current, _q):
            return 0.0

    stream = FWIKDecisionStream(
        config=FutureWindowIKConfig(window_size=3, candidate_count=5, future_paths_per_candidate=3),
        ik_solver=Solver(),
    )

    ranked = stream._rank_runtime_paths(np.zeros(7), points)  # noqa: SLF001

    assert [path.total_cost_sec for path in ranked] == [1.0, 2.0, 3.0, 10.0, 11.0, 12.0]
    assert [path.layer_indices for path in ranked] == [
        (0, 0, 0),
        (0, 1, 0),
        (0, 2, 0),
        (1, 0, 0),
        (1, 1, 0),
        (1, 2, 0),
    ]


def test_fwik_runtime_ranking_reuses_window_cost_pool_for_overlapping_windows() -> None:
    points = [
        TaskPoint(point_id=10, pose_xyzw=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]),
        TaskPoint(point_id=11, pose_xyzw=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]),
        TaskPoint(point_id=12, pose_xyzw=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]),
        TaskPoint(point_id=13, pose_xyzw=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]),
    ]

    def solution(point: TaskPoint) -> IKSolution:
        return IKSolution(
            index=0,
            point_id=int(point.point_id),
            joint_names=[f"j{i}" for i in range(7)],
            joint_positions=np.full(7, float(point.point_id)).tolist(),
            sampled_seed=0,
            condition_ratio=1.0,
        )

    class Solver:
        def __init__(self) -> None:
            self.pool = WindowCostPool()
            self.sample_calls: list[int] = []
            self.edge_calls: list[tuple[int, int]] = []

        def _validate_current_q(self, q):
            return np.asarray(q, dtype=float)

        def sample_ik_solutions(self, point):
            self.sample_calls.append(int(point.point_id))
            return CandidateLayer(point, [solution(point)])

        def _edge_cost_matrix(self, prev_layer, next_layer):
            edge_key = (int(prev_layer.point.point_id), int(next_layer.point.point_id))
            self.edge_calls.append(edge_key)
            return np.asarray([[1.0]], dtype=float)

        def _edge_cost(self, _current, _q):
            return 0.0

    solver = Solver()
    stream = FWIKDecisionStream(
        config=FutureWindowIKConfig(window_size=3, candidate_count=1),
        ik_solver=solver,
    )

    stream._rank_runtime_paths(np.zeros(7), points[:3])  # noqa: SLF001
    stream._rank_runtime_paths(np.zeros(7), points[1:])  # noqa: SLF001

    assert solver.sample_calls == [10, 11, 12, 13]
    assert solver.edge_calls == [(10, 11), (11, 12), (12, 13)]
    assert solver.pool.stats.as_dict() == {
        "layer_hits": 2,
        "layer_misses": 1,
        "edge_hits": 1,
        "edge_misses": 1,
        "pruned_layers": 1,
        "pruned_edges": 1,
    }


def test_fwik_edge_cost_matrix_matches_scalar_time_model() -> None:
    class Ctx:
        dof = 7
        joint_names = [f"j{i}" for i in range(7)]
        velocity_limits = np.asarray([1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2], dtype=float)
        acceleration_limits = np.asarray([2.0, 2.2, 2.4, 2.6, 2.8, 3.0, 3.2], dtype=float)
        lower_bounds = np.full(7, -10.0, dtype=float)
        upper_bounds = np.full(7, 10.0, dtype=float)
        collision_checker = None
        collision_checker_reason = ""

    def solution(point_id: int, index: int, values: list[float]) -> IKSolution:
        return IKSolution(
            index=int(index),
            point_id=int(point_id),
            joint_names=Ctx.joint_names,
            joint_positions=values,
            sampled_seed=0,
            condition_ratio=1.0,
        )

    prev_layer = CandidateLayer(
        TaskPoint(point_id=1, pose_xyzw=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]),
        [
            solution(1, 0, [0.0, 0.1, 0.2, 0.0, -0.1, -0.2, 0.3]),
            solution(1, 1, [0.4, 0.2, -0.2, 0.1, 0.0, 0.2, -0.3]),
        ],
    )
    next_layer = CandidateLayer(
        TaskPoint(point_id=2, pose_xyzw=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]),
        [
            solution(2, 0, [0.2, 0.0, 0.1, 0.5, -0.4, 0.2, 0.1]),
            solution(2, 1, [-0.3, 0.5, 0.0, -0.2, 0.3, -0.1, 0.4]),
            solution(2, 2, [0.6, -0.2, 0.4, 0.0, -0.5, 0.3, -0.4]),
        ],
    )

    solver = FutureWindowIK(Ctx(), FutureWindowIKConfig())

    matrix = solver._edge_cost_matrix(prev_layer, next_layer)  # noqa: SLF001
    expected = np.asarray(
        [
            [
                trapezoid_segment_time_s(
                    prev_solution.joint_positions,
                    next_solution.joint_positions,
                    Ctx.velocity_limits,
                    Ctx.acceleration_limits,
                )
                for next_solution in next_layer.candidates
            ]
            for prev_solution in prev_layer.candidates
        ],
        dtype=float,
    )

    assert matrix.shape == (2, 3)
    assert np.allclose(matrix, expected)


def test_fwik_sample_layer_reuses_robot_state_across_attempts() -> None:
    module_names = [
        "moveit",
        "moveit.core",
        "moveit.core.robot_state",
        "geometry_msgs",
        "geometry_msgs.msg",
    ]
    previous_modules = {name: sys.modules.get(name) for name in module_names}

    class FakePose:
        def __init__(self) -> None:
            self.position = SimpleNamespace(x=0.0, y=0.0, z=0.0)
            self.orientation = SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0)

    class FakeRobotState:
        created = 0
        instances = []

        def __init__(self, _robot_model) -> None:
            type(self).created += 1
            type(self).instances.append(self)
            self.reset_calls = 0
            self.seed_calls = 0
            self.positions = np.zeros(7, dtype=float)

        def set_to_default_values(self) -> None:
            self.reset_calls += 1
            self.positions = np.zeros(7, dtype=float)

        def set_joint_group_positions(self, _group, values) -> None:
            self.seed_calls += 1
            self.positions = np.asarray(values, dtype=float)

        def set_from_ik(self, _group, _pose_msg, _tip_link, _timeout_s) -> bool:
            self.positions = np.full(7, float(self.seed_calls), dtype=float)
            return True

        def update(self) -> None:
            return None

        def get_joint_group_positions(self, _group):
            return self.positions

    class Ctx:
        dof = 7
        robot_model = object()
        group = "arm"
        tip_link = "tool"
        joint_names = [f"j{i}" for i in range(7)]
        lower_bounds = np.full(7, -10.0, dtype=float)
        upper_bounds = np.full(7, 10.0, dtype=float)
        velocity_limits = np.ones(7, dtype=float)
        acceleration_limits = np.ones(7, dtype=float)
        collision_checker = None
        collision_checker_reason = ""

    moveit_module = ModuleType("moveit")
    moveit_core_module = ModuleType("moveit.core")
    robot_state_module = ModuleType("moveit.core.robot_state")
    robot_state_module.RobotState = FakeRobotState
    geometry_module = ModuleType("geometry_msgs")
    geometry_msg_module = ModuleType("geometry_msgs.msg")
    geometry_msg_module.Pose = FakePose

    try:
        sys.modules["moveit"] = moveit_module
        sys.modules["moveit.core"] = moveit_core_module
        sys.modules["moveit.core.robot_state"] = robot_state_module
        sys.modules["geometry_msgs"] = geometry_module
        sys.modules["geometry_msgs.msg"] = geometry_msg_module

        solver = FutureWindowIK(
            Ctx(),
            FutureWindowIKConfig(
                candidate_count=3,
                max_attempts_per_point=3,
                require_singularity_check=False,
            ),
        )
        layer = solver._sample_layer(  # noqa: SLF001
            TaskPoint(point_id=1, pose_xyzw=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
        )

        assert len(layer.candidates) == 3
        assert [candidate.sampled_seed for candidate in layer.candidates] == [0, 1, 2]
        assert FakeRobotState.created == 1
        assert FakeRobotState.instances[0].reset_calls == 3
        assert FakeRobotState.instances[0].seed_calls == 3
    finally:
        for name, module in previous_modules.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


def test_fwik_edge_screening_reuses_checked_edges() -> None:
    class Predictor:
        def __init__(self) -> None:
            self.calls = []

        def predict_edge(self, q_from, q_to):
            edge = (float(np.asarray(q_from)[0]), float(np.asarray(q_to)[0]))
            self.calls.append(edge)
            return (0.9, 1) if edge == (3.0, 4.0) else (0.1, 0)

    predictor = Predictor()
    stream = FWIKDecisionStream(
        config=FutureWindowIKConfig(),
        ik_solver=object(),
        edge_collision_predictor=predictor,
        col_win_size=3,
    )
    ranked_paths = [
        RankedCandidatePath(1.0, (0, 0, 0), (np.full(7, 1.0), np.full(7, 3.0), np.full(7, 4.0)), ()),
        RankedCandidatePath(2.0, (1, 1, 0), (np.full(7, 2.0), np.full(7, 3.0), np.full(7, 4.0)), ()),
        RankedCandidatePath(3.0, (2, 2, 0), (np.full(7, 5.0), np.full(7, 6.0), np.full(7, 7.0)), ()),
    ]

    accepted, status, rejected = stream._edge_collision_screened_paths(  # noqa: SLF001
        current_q=np.zeros(7),
        ranked_paths=ranked_paths,
        sample_id=1,
        task_point_id=0,
    )

    assert [path_rank for path_rank, _path in accepted] == [3]
    assert status == 0
    assert rejected == 2
    assert predictor.calls.count((3.0, 4.0)) == 1


def test_fwik_edge_screening_batches_unique_edges_progressively() -> None:
    class Predictor:
        def __init__(self) -> None:
            self.batches = []

        def predict_edges(self, edges):
            batch_edges = [
                (float(edge[0, 0]), float(edge[1, 0]))
                for edge in np.asarray(edges, dtype=float)
            ]
            self.batches.append(batch_edges)
            labels = np.asarray([edge == (3.0, 4.0) for edge in batch_edges], dtype=int)
            probabilities = np.where(labels > 0, 0.9, 0.1)
            return probabilities, labels

        def predict_edge(self, _q_from, _q_to):
            raise AssertionError("single-edge prediction should not be used")

    predictor = Predictor()
    stream = FWIKDecisionStream(
        config=FutureWindowIKConfig(),
        ik_solver=object(),
        edge_collision_predictor=predictor,
        col_win_size=3,
    )
    ranked_paths = [
        RankedCandidatePath(1.0, (0, 0, 0), (np.full(7, 1.0), np.full(7, 3.0), np.full(7, 4.0)), ()),
        RankedCandidatePath(2.0, (1, 1, 0), (np.full(7, 2.0), np.full(7, 3.0), np.full(7, 4.0)), ()),
        RankedCandidatePath(3.0, (2, 2, 0), (np.full(7, 5.0), np.full(7, 6.0), np.full(7, 7.0)), ()),
    ]

    accepted, status, rejected = stream._edge_collision_screened_paths(  # noqa: SLF001
        current_q=np.zeros(7),
        ranked_paths=ranked_paths,
        sample_id=1,
        task_point_id=0,
    )

    assert [path_rank for path_rank, _path in accepted] == [3]
    assert status == 0
    assert rejected == 2
    assert len(predictor.batches) == 2
    assert predictor.batches[0] == [(0.0, 1.0), (1.0, 3.0), (3.0, 4.0)]
    assert predictor.batches[1].count((3.0, 4.0)) == 0


def test_fwik_edge_collision_window_limits_detection_and_prefill() -> None:
    class Predictor:
        def __init__(self) -> None:
            self.batches = []

        def predict_edges(self, edges):
            batch_edges = [
                (float(edge[0, 0]), float(edge[1, 0]))
                for edge in np.asarray(edges, dtype=float)
            ]
            self.batches.append(batch_edges)
            labels = np.asarray([edge == (2.0, 3.0) for edge in batch_edges], dtype=int)
            probabilities = np.where(labels > 0, 0.9, 0.1)
            return probabilities, labels

        def predict_path(self, _path_nodes):
            raise AssertionError("edges outside col_win_size should not be checked")

    predictor = Predictor()
    stream = FWIKDecisionStream(
        config=FutureWindowIKConfig(window_size=3),
        ik_solver=object(),
        edge_collision_predictor=predictor,
    )
    ranked_paths = [
        RankedCandidatePath(
            1.0,
            (0, 0, 0),
            (np.full(7, 1.0), np.full(7, 2.0), np.full(7, 3.0)),
            (),
        )
    ]

    accepted, status, rejected = stream._edge_collision_screened_paths(  # noqa: SLF001
        current_q=np.zeros(7),
        ranked_paths=ranked_paths,
        sample_id=1,
        task_point_id=0,
    )

    assert [path_rank for path_rank, _path in accepted] == [1]
    assert status == 0
    assert rejected == 0
    assert predictor.batches == [[(0.0, 1.0), (1.0, 2.0)]]


def test_fwik_edge_collision_window_rejects_invalid_bounds() -> None:
    with pytest.raises(ValueError, match="col_win_size must be >= 1"):
        FWIKDecisionStream(
            config=FutureWindowIKConfig(window_size=3),
            ik_solver=object(),
            col_win_size=0,
        )

    with pytest.raises(ValueError, match="col_win_size must be <= window_size"):
        FWIKDecisionStream(
            config=FutureWindowIKConfig(window_size=3),
            ik_solver=object(),
            col_win_size=4,
        )


def test_fwik_edge_screening_stops_after_top_path_passes() -> None:
    class Predictor:
        def __init__(self) -> None:
            self.batches = []

        def predict_edges(self, edges):
            batch_edges = [
                (float(edge[0, 0]), float(edge[1, 0]))
                for edge in np.asarray(edges, dtype=float)
            ]
            self.batches.append(batch_edges)
            return np.full(len(batch_edges), 0.1), np.zeros(len(batch_edges), dtype=int)

    predictor = Predictor()
    stream = FWIKDecisionStream(
        config=FutureWindowIKConfig(),
        ik_solver=object(),
        edge_collision_predictor=predictor,
    )
    ranked_paths = [
        RankedCandidatePath(1.0, (0, 0), (np.full(7, 1.0), np.full(7, 2.0)), ()),
        RankedCandidatePath(2.0, (1, 0), (np.full(7, 3.0), np.full(7, 4.0)), ()),
    ]

    accepted, status, rejected = stream._edge_collision_screened_paths(  # noqa: SLF001
        current_q=np.zeros(7),
        ranked_paths=ranked_paths,
        sample_id=1,
        task_point_id=0,
    )

    assert [path_rank for path_rank, _path in accepted] == [1]
    assert status == 0
    assert rejected == 0
    assert predictor.batches == [[(0.0, 1.0), (1.0, 2.0)]]


def test_fwik_edge_cache_reuses_predictions_within_sample() -> None:
    class Predictor:
        def __init__(self) -> None:
            self.batches = []

        def predict_edges(self, edges):
            batch_edges = [
                (float(edge[0, 0]), float(edge[1, 0]))
                for edge in np.asarray(edges, dtype=float)
            ]
            self.batches.append(batch_edges)
            return np.full(len(batch_edges), 0.1), np.zeros(len(batch_edges), dtype=int)

    predictor = Predictor()
    stream = FWIKDecisionStream(
        config=FutureWindowIKConfig(),
        ik_solver=object(),
        edge_collision_predictor=predictor,
    )
    stream._rank_runtime_paths = lambda _current_q, _window_points: [  # noqa: SLF001
        RankedCandidatePath(1.0, (0,), (np.full(7, 1.0),), ())
    ]

    first = stream.decide(
        current_q=np.zeros(7),
        window_points=(),
        sample_id=1,
        task_point_id=0,
    )
    second = stream.decide(
        current_q=np.zeros(7),
        window_points=(),
        sample_id=1,
        task_point_id=1,
    )

    assert first.step_status == "success"
    assert second.step_status == "success"
    assert predictor.batches == [[(0.0, 1.0)]]


def test_fwik_edge_cache_clears_when_sample_changes() -> None:
    class Predictor:
        def __init__(self) -> None:
            self.batches = []

        def predict_edges(self, edges):
            batch_edges = [
                (float(edge[0, 0]), float(edge[1, 0]))
                for edge in np.asarray(edges, dtype=float)
            ]
            self.batches.append(batch_edges)
            return np.full(len(batch_edges), 0.1), np.zeros(len(batch_edges), dtype=int)

    predictor = Predictor()
    stream = FWIKDecisionStream(
        config=FutureWindowIKConfig(),
        ik_solver=object(),
        edge_collision_predictor=predictor,
    )
    stream._rank_runtime_paths = lambda _current_q, _window_points: [  # noqa: SLF001
        RankedCandidatePath(1.0, (0,), (np.full(7, 1.0),), ())
    ]

    stream.decide(current_q=np.zeros(7), window_points=(), sample_id=1, task_point_id=0)
    stream.decide(current_q=np.zeros(7), window_points=(), sample_id=2, task_point_id=0)

    assert predictor.batches == [[(0.0, 1.0)], [(0.0, 1.0)]]


def test_fwik_edge_cache_evicts_old_predictions_when_full() -> None:
    class Predictor:
        def __init__(self) -> None:
            self.batches = []

        def predict_edges(self, edges):
            batch_edges = [
                (float(edge[0, 0]), float(edge[1, 0]))
                for edge in np.asarray(edges, dtype=float)
            ]
            self.batches.append(batch_edges)
            return np.full(len(batch_edges), 0.1), np.zeros(len(batch_edges), dtype=int)

    next_goal = [1.0]
    predictor = Predictor()
    stream = FWIKDecisionStream(
        config=FutureWindowIKConfig(),
        ik_solver=object(),
        edge_collision_predictor=predictor,
        edge_collision_cache_max_edges=1,
    )
    stream._rank_runtime_paths = lambda _current_q, _window_points: [  # noqa: SLF001
        RankedCandidatePath(1.0, (0,), (np.full(7, next_goal[0]),), ())
    ]

    stream.decide(current_q=np.zeros(7), window_points=(), sample_id=1, task_point_id=0)
    next_goal[0] = 2.0
    stream.decide(current_q=np.zeros(7), window_points=(), sample_id=1, task_point_id=1)
    next_goal[0] = 1.0
    stream.decide(current_q=np.zeros(7), window_points=(), sample_id=1, task_point_id=2)

    assert predictor.batches == [[(0.0, 1.0)], [(0.0, 2.0)], [(0.0, 1.0)]]


def test_fwik_planning_requests_later_edge_batches_only_after_plan_failure() -> None:
    events = []

    class Predictor:
        def predict_edges(self, edges):
            batch_edges = [
                (float(edge[0, 0]), float(edge[1, 0]))
                for edge in np.asarray(edges, dtype=float)
            ]
            events.append(("edges", batch_edges))
            return np.full(len(batch_edges), 0.1), np.zeros(len(batch_edges), dtype=int)

    class Plan:
        def __init__(self, status, trajectory_time_s, note=""):
            self.status = status
            self.trajectory_time_s = trajectory_time_s
            self.planning_elapsed_s = 0.01
            self.note = note

    class Planner:
        def plan(self, _start_q, goal_q):
            goal = float(np.asarray(goal_q, dtype=float)[0])
            events.append(("plan", goal))
            if goal == 2.0:
                return Plan("ok", 0.5)
            return Plan("failed", float("nan"), "blocked")

    stream = FWIKDecisionStream(
        config=FutureWindowIKConfig(),
        ik_solver=object(),
        edge_collision_predictor=Predictor(),
        pilz_planner=Planner(),
    )
    stream._rank_runtime_paths = lambda _current_q, _window_points: [  # noqa: SLF001
        RankedCandidatePath(1.0, (0,), (np.full(7, 1.0),), ()),
        RankedCandidatePath(2.0, (1,), (np.full(7, 2.0),), ()),
        RankedCandidatePath(3.0, (2,), (np.full(7, 3.0),), ()),
    ]

    result = stream.decide(
        current_q=np.zeros(7),
        window_points=(),
        sample_id=1,
        task_point_id=0,
    )

    assert result.step_status == "success"
    assert result.chosen_path_rank == 2
    assert result.num_collision_rejected == 1
    assert events == [
        ("edges", [(0.0, 1.0)]),
        ("plan", 1.0),
        ("edges", [(0.0, 2.0), (0.0, 3.0)]),
        ("plan", 2.0),
    ]


def test_fwik_edge_screening_skips_branches_when_current_edge_collides() -> None:
    class Predictor:
        def __init__(self) -> None:
            self.calls = []

        def predict_edge(self, q_from, q_to):
            edge = (float(np.asarray(q_from)[0]), float(np.asarray(q_to)[0]))
            self.calls.append(edge)
            return (0.9, 1) if edge == (0.0, 1.0) else (0.1, 0)

    predictor = Predictor()
    stream = FWIKDecisionStream(
        config=FutureWindowIKConfig(),
        ik_solver=object(),
        edge_collision_predictor=predictor,
    )
    ranked_paths = [
        RankedCandidatePath(1.0, (0, 0), (np.full(7, 1.0), np.full(7, 3.0)), ()),
        RankedCandidatePath(2.0, (0, 1), (np.full(7, 1.0), np.full(7, 4.0)), ()),
        RankedCandidatePath(3.0, (1, 0), (np.full(7, 2.0), np.full(7, 5.0)), ()),
    ]

    accepted, status, rejected = stream._edge_collision_screened_paths(  # noqa: SLF001
        current_q=np.zeros(7),
        ranked_paths=ranked_paths,
        sample_id=1,
        task_point_id=0,
    )

    assert [path_rank for path_rank, _path in accepted] == [3]
    assert status == 0
    assert rejected == 2
    assert predictor.calls.count((0.0, 1.0)) == 1
    assert (1.0, 3.0) not in predictor.calls
    assert (1.0, 4.0) not in predictor.calls


def test_fwik_decision_stream_retries_next_distinct_ik_when_pilz_fails() -> None:
    class Plan:
        def __init__(self, status, trajectory_time_s, note):
            self.status = status
            self.trajectory_time_s = trajectory_time_s
            self.planning_elapsed_s = 0.01
            self.note = note

    class Planner:
        def __init__(self) -> None:
            self.calls = []

        def plan(self, _start_q, goal_q):
            goal = np.asarray(goal_q, dtype=float).copy()
            self.calls.append(goal)
            if len(self.calls) == 1:
                return Plan("failed", float("nan"), "self collision")
            return Plan("ok", 0.75, "")

    planner = Planner()
    stream = FWIKDecisionStream(
        config=FutureWindowIKConfig(),
        ik_solver=object(),
        pilz_planner=planner,
    )
    stream._rank_runtime_paths = lambda _current_q, _window_points: [  # noqa: SLF001
        RankedCandidatePath(1.0, (0,), (np.ones(7),), ()),
        RankedCandidatePath(1.5, (1,), (np.ones(7),), ()),
        RankedCandidatePath(2.0, (2,), (np.full(7, 2.0),), ()),
    ]

    result = stream.decide(
        current_q=np.zeros(7),
        window_points=(),
        sample_id=1,
        task_point_id=0,
    )

    assert result.step_status == "success"
    assert result.chosen_path_rank == 3
    assert result.edge_collision_status == 0
    assert result.num_collision_rejected == 1
    assert result.trajectory_duration_sec == 0.75
    assert np.allclose(result.chosen_q, np.full(7, 2.0))
    assert len(planner.calls) == 2
    assert np.allclose(planner.calls[0], np.ones(7))
    assert np.allclose(planner.calls[1], np.full(7, 2.0))


def test_mcc_nearest_tries_sorted_candidates_until_plan_succeeds() -> None:
    class Plan:
        def __init__(self, status, trajectory_time_s, note=""):
            self.status = status
            self.trajectory_time_s = trajectory_time_s
            self.planning_elapsed_s = 0.01
            self.note = note

    class Ctx:
        pass

    class Solver:
        ctx = Ctx()

        def _validate_current_q(self, q):
            return np.asarray(q, dtype=float)

    class Planner:
        def __init__(self) -> None:
            self.calls = []

        def plan(self, _start_q, goal_q):
            goal = np.asarray(goal_q, dtype=float).copy()
            self.calls.append(goal)
            if np.allclose(goal, np.full(7, 3.0)):
                return Plan("ok", 0.75)
            return Plan("failed", float("nan"), "blocked")

    def candidate(value, source_rank, nearest_time):
        return _MCCCandidate(
            q=np.full(7, float(value)),
            solution=object(),
            source_rank=int(source_rank),
            nearest_time_sec=float(nearest_time),
        )

    planner = Planner()
    stream = MCCDecisionStream(
        config=FutureWindowIKConfig(candidate_count=3),
        ik_solver=Solver(),
        pilz_planner=planner,
        mode="nearest",
    )
    stream._generate_candidates = lambda **_kwargs: [  # noqa: SLF001
        candidate(3, 0, 3.0),
        candidate(1, 1, 1.0),
        candidate(2, 2, 2.0),
    ]

    result = stream.decide(
        current_q=np.zeros(7),
        task_point=TaskPoint(point_id=1, pose_xyzw=[0.4, 0.0, 0.5, 0.0, 0.0, 0.0, 1.0]),
        sample_id=1,
        task_point_id=0,
    )

    assert result.step_status == "success"
    assert result.chosen_path_rank == 2
    assert result.num_collision_rejected == 2
    assert result.trajectory_duration_sec == 0.75
    assert [float(call[0]) for call in planner.calls] == [1.0, 2.0, 3.0]
    assert np.allclose(result.chosen_q, np.full(7, 3.0))


def test_mcc_retry_generates_next_ik_only_after_plan_failure() -> None:
    class Plan:
        def __init__(self, status, trajectory_time_s, note=""):
            self.status = status
            self.trajectory_time_s = trajectory_time_s
            self.planning_elapsed_s = 0.01
            self.note = note

    class Ctx:
        pass

    class Solver:
        ctx = Ctx()

        def _validate_current_q(self, q):
            return np.asarray(q, dtype=float)

    events = []

    class Planner:
        def plan(self, _start_q, goal_q):
            goal = float(np.asarray(goal_q, dtype=float)[0])
            events.append(f"plan{int(goal)}")
            if goal == 3.0:
                return Plan("ok", 0.5)
            return Plan("failed", float("nan"), "blocked")

    def iter_retry_candidates(**_kwargs):
        for index, value in enumerate((1, 2, 3)):
            events.append(f"ik{value}")
            yield _MCCCandidate(
                q=np.full(7, float(value)),
                solution=object(),
                source_rank=int(index),
                nearest_time_sec=float(value),
            )

    stream = MCCDecisionStream(
        config=FutureWindowIKConfig(candidate_count=3),
        ik_solver=Solver(),
        pilz_planner=Planner(),
        mode="retry",
    )
    stream._iter_retry_candidates = iter_retry_candidates  # noqa: SLF001

    result = stream.decide(
        current_q=np.zeros(7),
        task_point=TaskPoint(point_id=1, pose_xyzw=[0.4, 0.0, 0.5, 0.0, 0.0, 0.0, 1.0]),
        sample_id=1,
        task_point_id=0,
    )

    assert result.step_status == "success"
    assert result.chosen_path_rank == 2
    assert result.num_collision_rejected == 2
    assert result.trajectory_duration_sec == 0.5
    assert events == ["ik1", "plan1", "ik2", "plan2", "ik3", "plan3"]


def test_execution_stream_reuses_supplied_planning_result() -> None:
    class Planner:
        def plan(self, *_args):
            raise AssertionError("planner should not be called when planning_result is supplied")

    class Plan:
        status = "ok"
        trajectory_time_s = 1.25
        planning_elapsed_s = 0.5
        note = ""

    stream = ExecutionStream(FutureWindowIKConfig(), Planner())
    result = stream.execute(
        start_q=np.zeros(7),
        goal_q=np.ones(7),
        planning_result=Plan(),
    )

    assert result.execution_status == "success"
    assert result.trajectory_duration_sec == 1.25


def test_relaxedik_decision_stream_calls_resident_solver_once() -> None:
    class Ctx:
        dof = 7
        lower_bounds = np.full(7, -3.0)
        upper_bounds = np.full(7, 3.0)

    class Solver:
        def __init__(self) -> None:
            self.reset_calls = []
            self.solve_calls = []

        def reset(self, q):
            self.reset_calls.append(list(q))

        def solve_position(self, positions, orientations, tolerances):
            self.solve_calls.append((list(positions), list(orientations), list(tolerances)))
            return [0.1] * 7

    solver = Solver()
    stream = RelaxedIKDecisionStream(
        config=FutureWindowIKConfig(),
        relaxedik_solver_or_node=solver,
        robot_model=Ctx(),
    )
    result = stream.decide(
        current_q=np.zeros(7),
        task_point=TaskPoint(point_id=1, pose_xyzw=[0.4, 0.0, 0.5, 0.0, 0.0, 0.0, 1.0]),
        sample_id=1,
        task_point_id=0,
    )

    assert result.step_status == "success"
    assert result.chosen_path_rank == 0
    assert result.edge_collision_status == 0
    assert result.num_collision_rejected == 0
    assert np.allclose(result.chosen_q, np.full(7, 0.1))
    assert solver.reset_calls == [[0.0] * 7]
    assert solver.solve_calls == [([0.4, 0.0, 0.5], [0.0, 0.0, 0.0, 1.0], [0.0] * 6)]


def test_relaxedik_decision_stream_reports_solve_failure_contract() -> None:
    class Solver:
        def reset(self, _q):
            pass

        def solve_position(self, *_args):
            raise RuntimeError("solver failed")

    stream = RelaxedIKDecisionStream(
        config=FutureWindowIKConfig(),
        relaxedik_solver_or_node=Solver(),
    )
    result = stream.decide(
        current_q=np.zeros(7),
        task_point=TaskPoint(point_id=1, pose_xyzw=[0.4, 0.0, 0.5, 0.0, 0.0, 0.0, 1.0]),
        sample_id=1,
        task_point_id=0,
    )

    assert result.chosen_q is None
    assert result.chosen_path_rank == -1
    assert result.edge_collision_status == -1
    assert result.num_collision_rejected == 0
    assert result.step_status == "failed_relaxedik_solve"
    assert "solver failed" in result.failure_reason


def test_relaxedik_direct_solver_initializes_with_core_as_cwd() -> None:
    start_cwd = Path.cwd().resolve()
    with tempfile.TemporaryDirectory() as tmp:
        core = Path(tmp) / "core"
        wrapper_dir = core / "wrappers"
        wrapper_dir.mkdir(parents=True)
        record_path = Path(tmp) / "cwd.txt"
        (wrapper_dir / "python_wrapper.py").write_text(
            "\n".join(
                [
                    "from pathlib import Path",
                    f"RECORD_PATH = Path({str(record_path)!r})",
                    "class RelaxedIKRust:",
                    "    def __init__(self, setting_file):",
                    "        RECORD_PATH.write_text(str(Path.cwd()), encoding='utf-8')",
                    "    def solve_position(self, positions, orientations, tolerances):",
                    "        return [0.0] * 7",
                    "",
                ]
            ),
            encoding="utf-8",
        )
        setting_file = core / "settings.yaml"
        setting_file.write_text("urdf: fake.urdf\n", encoding="utf-8")

        stream = object.__new__(RelaxedIKDecisionStream)
        solver = RelaxedIKDecisionStream._make_direct_solver(stream, core, setting_file)

        assert solver is not None
        assert record_path.read_text(encoding="utf-8") == str(core.resolve())
        assert Path.cwd().resolve() == start_cwd
