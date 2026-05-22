from __future__ import annotations

from mcc_performance.robot_context import _query_path_validity_with_monitor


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
