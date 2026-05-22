from __future__ import annotations

import csv
import math
from types import SimpleNamespace

import numpy as np
import pytest

import mcc_performance.pilz_summary_performance_node as pilz_node
from mcc_performance.pilz_summary_performance_node import (
    IKCandidate,
    SegmentRow,
    _normalize_mode,
    _path_has_self_collision,
    _sort_candidates_by_nearest,
    _trapezoidal_joint_time_s,
    _write_detail_csv,
)
from mcc_performance.types import IKSolution, TaskPoint


def test_trapezoidal_joint_time_uses_slowest_joint() -> None:
    duration = _trapezoidal_joint_time_s(
        [0.0, 0.0],
        [1.0, 10.0],
        [2.0, 2.0],
        [1.0, 1.0],
    )

    assert duration == pytest.approx(7.0)


def test_nearest_candidates_are_sorted_by_trapezoidal_time() -> None:
    candidates = [
        _candidate([2.0], attempt_index=1),
        _candidate([0.5], attempt_index=2),
        _candidate([1.0], attempt_index=3),
    ]

    ranked = _sort_candidates_by_nearest(
        candidates=candidates,
        current_q=[0.0],
        velocity_limits=[1.0],
        acceleration_limits=[1.0],
    )

    assert [candidate.attempt_index for _rank, _score, candidate in ranked] == [2, 3, 1]
    assert [rank for rank, _score, _candidate_value in ranked] == [1, 2, 3]


def test_mode_validation_rejects_unknown_mode() -> None:
    assert _normalize_mode("Retry") == "retry"
    with pytest.raises(ValueError):
        _normalize_mode("other")


def test_detail_csv_records_mode_timing_and_replan_fields(tmp_path) -> None:
    output_csv = tmp_path / "segments.csv"
    _write_detail_csv(
        output_csv,
        [
            SegmentRow(
                sample_id=1,
                sample_index=0,
                task_point_index=1,
                mode="retry",
                ik_status="ok",
                ik_time_s=0.01,
                calculation_time_s=0.04,
                ik_attempts=3,
                ik_solution_count=2,
                execution_status="ok",
                execution_time_s=1.2,
                planning_elapsed_s=0.03,
                planning_attempts=2,
                replan_count=1,
                candidate_rank=2,
                nearest_time_s=0.5,
                no_solution_count=1,
                bound_rejections=0,
                ik_col=0,
                path_col=0,
                segment_collision=0,
            )
        ],
    )

    with output_csv.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    assert rows[0]["mode"] == "retry"
    assert rows[0]["calculation_time_s"] == "0.04"
    assert rows[0]["planning_attempts"] == "2"
    assert rows[0]["replan_count"] == "1"


def test_retry_mode_replans_after_failed_pilz(monkeypatch) -> None:
    q_values = iter([np.asarray([1.0]), np.asarray([0.25])])
    monkeypatch.setattr(pilz_node, "_pose_msg_from_xyzw", lambda _pose: object())
    monkeypatch.setattr(
        pilz_node,
        "_solve_trac_ik_once",
        lambda **_kwargs: ("ok", next(q_values), ""),
    )

    result = pilz_node._plan_segment(
        mode="retry",
        ctx=_ctx(),
        planner=_FakePlanner(["failed", "ok"]),
        current_q=[0.0],
        point=TaskPoint(1, [0, 0, 0, 0, 0, 0, 1]),
        ik_timeout_s=0.01,
        max_ik_attempts=2,
        rng=np.random.default_rng(1),
    )

    assert result.plan is not None
    assert result.plan.status == "ok"
    assert result.planning_attempts == 2
    assert result.replan_count == 1


def test_nearest_mode_plans_candidates_in_sorted_order(monkeypatch) -> None:
    q_values = iter([np.asarray([2.0]), np.asarray([0.5])])
    monkeypatch.setattr(pilz_node, "_pose_msg_from_xyzw", lambda _pose: object())
    monkeypatch.setattr(
        pilz_node,
        "_solve_trac_ik_once",
        lambda **_kwargs: ("ok", next(q_values), ""),
    )
    planner = _FakePlanner(["ok"])

    result = pilz_node._plan_segment(
        mode="nearest",
        ctx=_ctx(),
        planner=planner,
        current_q=[0.0],
        point=TaskPoint(1, [0, 0, 0, 0, 0, 0, 1]),
        ik_timeout_s=0.01,
        max_ik_attempts=2,
        rng=np.random.default_rng(1),
    )

    assert result.plan is not None
    assert result.plan.status == "ok"
    assert result.candidate_rank == 1
    assert planner.goals == [0.5]


def test_path_collision_uses_planning_scene_path_validity() -> None:
    trajectory = object()
    plan = pilz_node.JointPlanResult(
        status="ok",
        trajectory_time_s=1.0,
        planning_elapsed_s=0.1,
        final_joint_positions=[1.0],
        trajectory=trajectory,
    )
    calls = []
    ctx = _ctx(
        path_validity_checker=lambda raw_trajectory, group: calls.append((raw_trajectory, group))
        or False,
    )

    colliding = _path_has_self_collision(
        ctx=ctx,
        plan=plan,
        start_q=[0.0],
        goal_q=[1.0],
        interpolation_steps=2,
    )

    assert colliding is True
    assert calls == [(trajectory, "g")]


def _candidate(joint_positions: list[float], *, attempt_index: int) -> IKCandidate:
    return IKCandidate(
        solution=IKSolution(
            point_id=1,
            joint_names=["joint1"],
            joint_positions=joint_positions,
            calculation_time_s=0.0,
        ),
        attempt_index=attempt_index,
    )


def _ctx(path_validity_checker=None) -> SimpleNamespace:
    return SimpleNamespace(
        dof=1,
        lower_bounds=np.asarray([-10.0]),
        upper_bounds=np.asarray([10.0]),
        velocity_limits=np.asarray([1.0]),
        acceleration_limits=np.asarray([1.0]),
        group="g",
        tip_link="tip",
        joint_names=["joint1"],
        path_validity_checker=path_validity_checker,
    )


class _FakePlanner:
    def __init__(self, statuses: list[str]) -> None:
        self.statuses = list(statuses)
        self.goals: list[float] = []

    def plan(self, _start_q, goal_q):
        self.goals.append(float(np.asarray(goal_q, dtype=float)[0]))
        status = self.statuses.pop(0) if self.statuses else "ok"
        return pilz_node.JointPlanResult(
            status=status,
            trajectory_time_s=1.0 if status == "ok" else math.nan,
            planning_elapsed_s=0.01,
            final_joint_positions=np.asarray(goal_q, dtype=float).tolist(),
            note="" if status == "ok" else "failed",
        )
