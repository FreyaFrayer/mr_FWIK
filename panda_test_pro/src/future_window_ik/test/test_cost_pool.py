from __future__ import annotations

import importlib

import numpy as np

from future_window_ik.cost_pool import WindowCostPool
from future_window_ik.future_window_ik import FutureWindowIK
from future_window_ik.time_model import trapezoid_segment_time_s
from future_window_ik.types import CandidateLayer, FutureWindowIKConfig, IKSolution, TaskPoint


def test_cost_pool_reuses_overlap_after_slide() -> None:
    pool = WindowCostPool()

    pool.begin_window([1, 2, 3])
    assert pool.get_or_build_layer(1, lambda: "p1") == "p1"
    assert pool.get_or_build_layer(2, lambda: "p2") == "p2"
    assert pool.get_or_build_layer(3, lambda: "p3") == "p3"
    pool.get_or_build_edge(1, 2, lambda: np.ones((2, 2)))
    edge_23 = pool.get_or_build_edge(2, 3, lambda: np.full((2, 2), 2.0))

    pool.reset_stats()
    pool.begin_window([2, 3, 4])
    assert pool.get_or_build_layer(2, lambda: "new-p2") == "p2"
    assert pool.get_or_build_layer(3, lambda: "new-p3") == "p3"
    assert pool.get_or_build_layer(4, lambda: "p4") == "p4"
    assert pool.get_or_build_edge(2, 3, lambda: np.zeros((2, 2))) is edge_23
    pool.get_or_build_edge(3, 4, lambda: np.full((2, 2), 4.0))

    stats = pool.stats.as_dict()
    assert stats["layer_hits"] == 2
    assert stats["layer_misses"] == 1
    assert stats["edge_hits"] == 1
    assert stats["edge_misses"] == 1
    assert 1 not in pool.layers
    assert (1, 2) not in pool.edges


def test_selector_reuses_selected_outbound_edge_row_for_next_window() -> None:
    selector = FutureWindowIK.__new__(FutureWindowIK)
    selector.config = FutureWindowIKConfig(current_state_reuse_tolerance_rad=1e-6)
    selector._selected_outbound_costs = None

    p2_layer = _layer(2, [[1.0, 0.0], [2.0, 0.0]])
    p3_layer = _layer(3, [[3.0, 0.0], [3.0, 1.0], [3.0, 2.0]])
    selected_path = [p2_layer.candidates[1], p3_layer.candidates[2]]
    edge_23 = np.asarray(
        [
            [10.0, 11.0, 12.0],
            [20.0, 21.0, 22.0],
        ],
        dtype=float,
    )

    selector._remember_selected_outbound_costs(
        selected_indices=[1, 2],
        selected_path=selected_path,
        layers=[p2_layer, p3_layer],
        edge_matrices=[edge_23],
    )

    reused = selector._initial_edge_costs(
        current_q=np.asarray([2.0 + 5e-7, 0.0], dtype=float),
        first_layer=p3_layer,
    )

    assert np.array_equal(reused, np.asarray([20.0, 21.0, 22.0], dtype=float))
    reused[0] = -1.0
    assert float(edge_23[1, 0]) == 20.0


def test_selector_does_not_reuse_selected_outbound_edge_row_when_current_q_differs() -> None:
    selector = FutureWindowIK.__new__(FutureWindowIK)
    selector.config = FutureWindowIKConfig(current_state_reuse_tolerance_rad=1e-6)

    p2_layer = _layer(2, [[1.0, 0.0]])
    p3_layer = _layer(3, [[3.0, 0.0]])
    selector._remember_selected_outbound_costs(
        selected_indices=[0, 0],
        selected_path=[p2_layer.candidates[0], p3_layer.candidates[0]],
        layers=[p2_layer, p3_layer],
        edge_matrices=[np.asarray([[10.0]], dtype=float)],
    )

    reused = selector._initial_edge_costs(
        current_q=np.asarray([1.1, 0.0], dtype=float),
        first_layer=p3_layer,
    )

    assert reused is None


def test_candidate_validity_does_not_run_self_collision(monkeypatch) -> None:
    fw_module = importlib.import_module("future_window_ik.future_window_ik")

    selector = FutureWindowIK.__new__(FutureWindowIK)
    selector.config = FutureWindowIKConfig(require_collision_checker=True)
    selector.ctx = _edge_ctx(collision_checker=lambda state: (_raise_collision_call()))

    monkeypatch.setattr(fw_module, "compute_condition_ratio", lambda state, ctx: 1.0)

    valid, condition_ratio = selector._candidate_validity(np.asarray([0.5, 0.5], dtype=float))

    assert valid is True
    assert condition_ratio == 1.0


def test_branch_expansion_filters_only_top_num_after_self_collision(monkeypatch) -> None:
    fw_module = importlib.import_module("future_window_ik.future_window_ik")

    selector = FutureWindowIK.__new__(FutureWindowIK)
    selector.config = FutureWindowIKConfig(top_num=2, intermediate_collision_checks=0)
    selector.ctx = _edge_ctx(collision_checker=lambda state: bool(np.isclose(state[0], 0.1)))
    selector.pool = WindowCostPool()

    monkeypatch.setattr(fw_module, "make_robot_state", lambda ctx, q: np.asarray(q, dtype=float))

    expansion = selector._build_branch_expansion(
        from_point_id=-1,
        from_candidate_index=-1,
        q_from=np.asarray([0.0, 0.0], dtype=float),
        next_layer=_layer(1, [[0.1, 0.0], [0.2, 0.0], [0.3, 0.0]]),
    )

    assert list(expansion.candidate_indices) == [1]


def test_branch_expansion_prunes_intermediate_self_collision(monkeypatch) -> None:
    fw_module = importlib.import_module("future_window_ik.future_window_ik")

    selector = FutureWindowIK.__new__(FutureWindowIK)
    selector.config = FutureWindowIKConfig(top_num=2, intermediate_collision_checks=3)
    selector.ctx = _edge_ctx(collision_checker=lambda state: bool(np.isclose(state[0], 0.3)))
    selector.pool = WindowCostPool()

    monkeypatch.setattr(fw_module, "make_robot_state", lambda ctx, q: np.asarray(q, dtype=float))

    expansion = selector._build_branch_expansion(
        from_point_id=-1,
        from_candidate_index=-1,
        q_from=np.asarray([0.0, 0.0], dtype=float),
        next_layer=_layer(1, [[0.4, 0.0], [0.8, 0.0]]),
    )

    assert list(expansion.candidate_indices) == [1]


def test_edge_penalties_are_disabled_by_default(monkeypatch) -> None:
    fw_module = importlib.import_module("future_window_ik.future_window_ik")

    selector = FutureWindowIK.__new__(FutureWindowIK)
    selector.config = FutureWindowIKConfig(w_col=10.0, w_sin=10.0, w_lim=10.0)
    selector.ctx = _edge_ctx(collision_checker=lambda state: True)

    def fail_make_robot_state(ctx, q):
        raise AssertionError("disabled interpolation penalties should not build RobotState")

    monkeypatch.setattr(fw_module, "make_robot_state", fail_make_robot_state)

    q_from = np.asarray([0.98, 0.50], dtype=float)
    q_to = np.asarray([0.70, 0.50], dtype=float)
    cost = selector._edge_cost(q_from, q_to)
    expected = trapezoid_segment_time_s(
        q_from,
        q_to,
        selector.ctx.velocity_limits,
        selector.ctx.acceleration_limits,
    )

    assert np.isclose(cost, expected)


def test_edge_penalty_switches_are_independent(monkeypatch) -> None:
    fw_module = importlib.import_module("future_window_ik.future_window_ik")

    monkeypatch.setattr(fw_module, "make_robot_state", lambda ctx, q: np.asarray(q, dtype=float))
    monkeypatch.setattr(fw_module, "compute_condition_ratio", lambda state, ctx: 0.0)

    q_neutral_from = np.asarray([0.50, 0.50], dtype=float)
    q_neutral_to = np.asarray([0.70, 0.50], dtype=float)
    q_limit_from = np.asarray([0.98, 0.50], dtype=float)
    q_limit_to = np.asarray([0.70, 0.50], dtype=float)

    cases = [
        (
            FutureWindowIKConfig(enable_self_collision_penalty=True, w_col=0.2),
            _edge_ctx(collision_checker=lambda state: True),
            q_neutral_from,
            q_neutral_to,
            1.2,
        ),
        (
            FutureWindowIKConfig(enable_singularity_penalty=True, w_sin=0.05),
            _edge_ctx(collision_checker=lambda state: False),
            q_neutral_from,
            q_neutral_to,
            1.05,
        ),
        (
            FutureWindowIKConfig(enable_near_joint_limit_penalty=True, w_lim=0.05),
            _edge_ctx(collision_checker=lambda state: True),
            q_limit_from,
            q_limit_to,
            1.05,
        ),
    ]

    for config, ctx, q_from, q_to, multiplier in cases:
        selector = FutureWindowIK.__new__(FutureWindowIK)
        selector.config = config
        selector.ctx = ctx
        expected = trapezoid_segment_time_s(
            q_from,
            q_to,
            selector.ctx.velocity_limits,
            selector.ctx.acceleration_limits,
        )
        assert np.isclose(selector._edge_cost(q_from, q_to), expected * multiplier)


def _layer(point_id: int, joint_positions: list[list[float]]) -> CandidateLayer:
    return CandidateLayer(
        point=TaskPoint(point_id=point_id, pose_xyzw=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]),
        candidates=[
            IKSolution(
                index=index,
                point_id=point_id,
                joint_names=[f"j{i}" for i in range(len(q))],
                joint_positions=q,
                sampled_seed=index,
                condition_ratio=1.0,
            )
            for index, q in enumerate(joint_positions)
        ],
    )


class _EdgeContext:
    def __init__(self, collision_checker=None) -> None:
        self.collision_checker = collision_checker

    @property
    def dof(self) -> int:
        return 2

    @property
    def lower_bounds(self) -> np.ndarray:
        return np.asarray([0.0, 0.0], dtype=float)

    @property
    def upper_bounds(self) -> np.ndarray:
        return np.asarray([1.0, 1.0], dtype=float)

    @property
    def velocity_limits(self) -> np.ndarray:
        return np.asarray([1.0, 1.0], dtype=float)

    @property
    def acceleration_limits(self) -> np.ndarray:
        return np.asarray([1.0, 1.0], dtype=float)


def _edge_ctx(collision_checker=None) -> _EdgeContext:
    return _EdgeContext(collision_checker=collision_checker)


def _raise_collision_call() -> bool:
    raise AssertionError("IK sampling validity should not call self-collision")
