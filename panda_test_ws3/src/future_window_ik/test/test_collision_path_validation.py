from __future__ import annotations

from types import SimpleNamespace

from future_window_ik import collision_result_recorder as recorder
from future_window_ik.planning import JointPlanResult
from future_window_ik.robot_context import _query_path_validity_with_monitor


def test_execution_path_col_uses_planning_scene_path_validity(monkeypatch) -> None:
    trajectory = object()
    calls = []

    monkeypatch.setattr(recorder, "make_robot_state", lambda _ctx, q: tuple(q))
    ctx = SimpleNamespace(
        group="panda_arm",
        joint_names=["panda_joint1"],
        collision_checker=lambda _state: False,
        path_validity_checker=lambda raw_trajectory, group: calls.append(
            (raw_trajectory, group)
        )
        or False,
    )
    plan = JointPlanResult(
        status="ok",
        trajectory_time_s=1.0,
        planning_elapsed_s=0.1,
        final_joint_positions=[1.0],
        trajectory=trajectory,
    )

    ik_col, path_col = recorder.evaluate_execution_self_collision(
        ctx=ctx,
        start_q=[0.0],
        goal_q=[1.0],
        plan=plan,
        interpolation_steps=2,
    )

    assert ik_col == 0
    assert path_col == 1
    assert calls == [(trajectory, "panda_arm")]


def test_path_validity_checker_uses_locked_planning_scene() -> None:
    trajectory = object()

    class Scene:
        def is_path_valid(self, raw_trajectory, group_name):
            assert raw_trajectory is trajectory
            assert group_name == "panda_arm"
            return False

    class Lock:
        def __enter__(self):
            return Scene()

        def __exit__(self, exc_type, exc, tb):
            return False

    class PlanningSceneMonitor:
        def read_only(self):
            return Lock()

    assert (
        _query_path_validity_with_monitor(
            PlanningSceneMonitor(),
            trajectory=trajectory,
            group="panda_arm",
        )
        is False
    )
