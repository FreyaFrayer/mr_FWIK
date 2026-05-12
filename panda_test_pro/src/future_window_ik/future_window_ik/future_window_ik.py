from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from .cost_pool import WindowCostPool
from .robot_context import RobotContext, clamp_joint_positions, compute_condition_ratio, make_robot_state
from .time_model import trapezoid_segment_time_s
from .types import CandidateLayer, FutureWindowIKConfig, IKSolution, SelectedIKResult, TaskPoint


@dataclass(frozen=True)
class _SelectedOutboundCosts:
    from_point_id: int
    to_point_id: int
    from_candidate_index: int
    from_q: np.ndarray
    costs: np.ndarray


@dataclass(frozen=True)
class _BranchExpansion:
    from_point_id: int
    to_point_id: int
    from_candidate_index: int
    candidate_indices: np.ndarray
    costs: np.ndarray


@dataclass(frozen=True)
class _SelectedOutboundBranch:
    from_point_id: int
    to_point_id: int
    from_candidate_index: int
    from_q: np.ndarray
    candidate_indices: np.ndarray
    costs: np.ndarray


@dataclass(frozen=True)
class _BranchNode:
    layer_index: int
    candidate_index: int
    solution: IKSolution
    q: np.ndarray
    total_cost: float
    parent: "_BranchNode | None" = None


class FutureWindowIK:
    """Future-window IK selector for Panda-like 7-DoF MoveIt groups.

    Each call receives the current joint state and the next w task points. The
    selector samples IK candidates for every point, grows a bounded top-k branch
    tree over the window, prunes self-colliding candidate and interpolation
    states, then returns the first IK solution on the lowest-cost path. The
    internal WindowCostPool reuses candidate layers and branch expansions across
    consecutive calls.
    """

    def __init__(self, ctx: RobotContext, config: FutureWindowIKConfig | None = None) -> None:
        self.ctx = ctx
        self.config = config if config is not None else FutureWindowIKConfig()
        self.pool = WindowCostPool()
        self._selected_outbound_costs: _SelectedOutboundCosts | None = None
        self._selected_outbound_branch: _SelectedOutboundBranch | None = None
        if int(ctx.dof) != 7:
            raise ValueError(f"FutureWindowIK is configured for panda7dof, got dof={ctx.dof}")
        if self.config.require_collision_checker and ctx.collision_checker is None:
            raise RuntimeError(
                "Collision checker is required but unavailable: " + str(ctx.collision_checker_reason)
            )

    def select(self, current_q: Sequence[float], window_points: Sequence[TaskPoint]) -> SelectedIKResult:
        current_q_arr = self._validate_current_q(current_q)
        points = list(window_points)[: int(self.config.window_size)]
        if not points:
            raise ValueError("window_points is empty")

        point_ids = [int(point.point_id) for point in points]
        self.pool.reset_stats()
        self.pool.begin_window(point_ids)

        layers = [
            self.pool.get_or_build_layer(
                point.point_id,
                lambda point=point: self._sample_layer(point),
            )
            for point in points
        ]
        empty_layers = [layer.point.point_id for layer in layers if len(layer.candidates) == 0]
        if empty_layers:
            raise RuntimeError(f"IK sampling produced no candidates for point ids {empty_layers}")

        selected_path, selected_indices, total_cost = self._solve_window_branches(
            current_q=current_q_arr,
            layers=layers,
        )
        self._remember_selected_outbound_branch(
            selected_indices=selected_indices,
            selected_path=selected_path,
            layers=layers,
        )
        return SelectedIKResult(
            solution=selected_path[0],
            selected_path=selected_path,
            selected_indices=selected_indices,
            total_cost=float(total_cost),
            point_id=int(selected_path[0].point_id),
            window_point_ids=point_ids,
            cache_stats=self.pool.stats.as_dict(),
        )

    def select_from_poses(
        self,
        current_q: Sequence[float],
        poses_xyzw: Sequence[Sequence[float]],
        *,
        first_point_id: int = 0,
    ) -> SelectedIKResult:
        points = [
            TaskPoint(point_id=int(first_point_id) + i, pose_xyzw=pose, name=f"p{int(first_point_id) + i}")
            for i, pose in enumerate(poses_xyzw)
        ]
        return self.select(current_q, points)

    def _sample_layer(self, point: TaskPoint) -> CandidateLayer:
        from moveit.core.robot_state import RobotState

        rng = np.random.default_rng(int(self.config.random_seed) + int(point.point_id) * 1009)
        lower = self.ctx.lower_bounds
        upper = self.ctx.upper_bounds
        pose_msg = _pose_msg_from_xyzw(point.pose_xyzw)
        seen: set[tuple[int, ...]] = set()
        candidates: list[IKSolution] = []
        enable_uniqueness_filter = bool(self.config.enable_uniqueness_filter)

        max_attempts = max(1, int(self.config.max_attempts_per_point))
        requested = max(1, int(self.config.candidate_count))

        for attempt in range(max_attempts):
            if len(candidates) >= requested:
                break

            state = RobotState(self.ctx.robot_model)
            state.set_to_default_values()
            seed_q = rng.uniform(lower, upper).astype(float)
            state.set_joint_group_positions(self.ctx.group, seed_q.tolist())

            if not _call_set_from_ik(
                state,
                self.ctx.group,
                pose_msg,
                self.ctx.tip_link,
                float(self.config.ik_timeout_s),
            ):
                continue

            state.update()
            q = np.asarray(state.get_joint_group_positions(self.ctx.group), dtype=float)
            if not self._within_bounds(q):
                continue
            q = clamp_joint_positions(self.ctx, q)
            state.set_joint_group_positions(self.ctx.group, q.tolist())
            state.update()
            if enable_uniqueness_filter:
                key = _hash_joint_vector(q, float(self.config.uniqueness_resolution_rad))
                if key in seen:
                    continue

            valid, condition_ratio = self._candidate_validity(state)
            if not valid:
                continue

            if enable_uniqueness_filter:
                seen.add(key)
            index = len(candidates)
            candidates.append(
                IKSolution(
                    index=index,
                    point_id=int(point.point_id),
                    joint_names=list(self.ctx.joint_names),
                    joint_positions=q.tolist(),
                    sampled_seed=int(attempt),
                    condition_ratio=float(condition_ratio),
                    metadata={"point_name": str(point.name)},
                )
            )

        return CandidateLayer(point=point, candidates=candidates)

    def _candidate_validity(self, state: Any) -> tuple[bool, float]:
        try:
            condition_ratio = compute_condition_ratio(state, self.ctx)
        except Exception:
            if self.config.require_singularity_check:
                return False, 0.0
            condition_ratio = 1.0

        if condition_ratio <= float(self.config.condition_ratio_min):
            return False, float(condition_ratio)
        return True, float(condition_ratio)

    def _edge_cost_matrix(self, prev_layer: CandidateLayer, next_layer: CandidateLayer) -> np.ndarray:
        prev = list(prev_layer.candidates)
        curr = list(next_layer.candidates)
        out = np.full((len(prev), len(curr)), np.inf, dtype=float)
        for i, prev_sol in enumerate(prev):
            q_from = np.asarray(prev_sol.joint_positions, dtype=float)
            for j, curr_sol in enumerate(curr):
                q_to = np.asarray(curr_sol.joint_positions, dtype=float)
                out[i, j] = self._edge_cost(q_from, q_to)
        return out

    def _solve_window_branches(
        self,
        *,
        current_q: np.ndarray,
        layers: Sequence[CandidateLayer],
    ) -> tuple[list[IKSolution], list[int], float]:
        first_expansion = self._initial_branch_expansion(
            current_q=current_q,
            first_layer=layers[0],
        )
        if first_expansion is None:
            first_expansion = self._build_branch_expansion(
                from_point_id=-1,
                from_candidate_index=-1,
                q_from=current_q,
                next_layer=layers[0],
            )

        if first_expansion.candidate_indices.size == 0:
            raise RuntimeError(
                f"No collision-free top-{int(self.config.top_num)} IK candidates "
                f"for first point id {int(layers[0].point.point_id)}."
            )

        frontier: dict[int, _BranchNode] = {}
        for candidate_index, cost in zip(
            first_expansion.candidate_indices,
            first_expansion.costs,
        ):
            candidate_index_int = int(candidate_index)
            existing = frontier.get(candidate_index_int)
            if existing is not None and float(existing.total_cost) <= float(cost):
                continue
            frontier[candidate_index_int] = _BranchNode(
                layer_index=0,
                candidate_index=candidate_index_int,
                solution=layers[0].candidates[candidate_index_int],
                q=np.asarray(
                    layers[0].candidates[candidate_index_int].joint_positions,
                    dtype=float,
                ),
                total_cost=float(cost),
            )

        for layer_idx in range(1, len(layers)):
            next_layer = layers[layer_idx]
            next_frontier: dict[int, _BranchNode] = {}
            for parent in frontier.values():
                expansion = self.pool.get_or_build_branch(
                    parent.solution.point_id,
                    parent.candidate_index,
                    next_layer.point.point_id,
                    lambda parent=parent, next_layer=next_layer: self._build_branch_expansion(
                        from_point_id=parent.solution.point_id,
                        from_candidate_index=parent.candidate_index,
                        q_from=parent.q,
                        next_layer=next_layer,
                    ),
                )
                for candidate_index, cost in zip(expansion.candidate_indices, expansion.costs):
                    candidate_index_int = int(candidate_index)
                    total_cost = float(parent.total_cost + float(cost))
                    existing = next_frontier.get(candidate_index_int)
                    if existing is not None and float(existing.total_cost) <= total_cost:
                        continue
                    solution = next_layer.candidates[int(candidate_index)]
                    next_frontier[candidate_index_int] = _BranchNode(
                        layer_index=layer_idx,
                        candidate_index=candidate_index_int,
                        solution=solution,
                        q=np.asarray(solution.joint_positions, dtype=float),
                        total_cost=total_cost,
                        parent=parent,
                    )

            if not next_frontier:
                raise RuntimeError(
                    "No collision-free IK branch reaches "
                    f"point id {int(next_layer.point.point_id)}."
                )
            frontier = next_frontier

        best = min(frontier.values(), key=lambda node: node.total_cost)
        if not math.isfinite(float(best.total_cost)):
            raise RuntimeError("No finite IK path through the future window.")

        reversed_nodes: list[_BranchNode] = []
        node: _BranchNode | None = best
        while node is not None:
            reversed_nodes.append(node)
            node = node.parent
        nodes = list(reversed(reversed_nodes))
        return (
            [node.solution for node in nodes],
            [int(node.candidate_index) for node in nodes],
            float(best.total_cost),
        )

    def _build_branch_expansion(
        self,
        *,
        from_point_id: int,
        from_candidate_index: int,
        q_from: np.ndarray,
        next_layer: CandidateLayer,
    ) -> _BranchExpansion:
        q_from = np.asarray(q_from, dtype=float)
        candidate_qs = np.asarray(
            [solution.joint_positions for solution in next_layer.candidates],
            dtype=float,
        )
        if candidate_qs.size == 0:
            return _BranchExpansion(
                from_point_id=int(from_point_id),
                to_point_id=int(next_layer.point.point_id),
                from_candidate_index=int(from_candidate_index),
                candidate_indices=np.asarray([], dtype=int),
                costs=np.asarray([], dtype=float),
            )

        ranked_times = np.asarray(
            [
                trapezoid_segment_time_s(
                    q_from,
                    q_to,
                    self.ctx.velocity_limits,
                    self.ctx.acceleration_limits,
                )
                for q_to in candidate_qs
            ],
            dtype=float,
        )
        top_count = min(max(1, int(self.config.top_num)), int(ranked_times.shape[0]))
        ranked_indices = np.argsort(ranked_times, kind="stable")[:top_count]

        valid_indices: list[int] = []
        costs: list[float] = []
        for candidate_index in ranked_indices:
            candidate_index_int = int(candidate_index)
            q_to = candidate_qs[candidate_index_int]
            solution = next_layer.candidates[candidate_index_int]
            if not self._candidate_self_collision_free(
                point_id=solution.point_id,
                candidate_index=candidate_index_int,
                q=q_to,
            ):
                continue
            if not self._intermediate_self_collision_free(q_from, q_to):
                continue
            cost = self._edge_cost(q_from, q_to, include_self_collision_penalty=False)
            if not math.isfinite(float(cost)):
                continue
            valid_indices.append(candidate_index_int)
            costs.append(float(cost))

        return _BranchExpansion(
            from_point_id=int(from_point_id),
            to_point_id=int(next_layer.point.point_id),
            from_candidate_index=int(from_candidate_index),
            candidate_indices=np.asarray(valid_indices, dtype=int),
            costs=np.asarray(costs, dtype=float),
        )

    def _candidate_self_collision_free(
        self,
        *,
        point_id: int,
        candidate_index: int,
        q: np.ndarray,
    ) -> bool:
        return self.pool.get_or_build_candidate_collision_free(
            point_id,
            candidate_index,
            lambda q=q: self._self_collision_free_q(q),
        )

    def _intermediate_self_collision_free(self, q_from: np.ndarray, q_to: np.ndarray) -> bool:
        if self.ctx.collision_checker is None:
            return not bool(self.config.require_collision_checker)

        checks = max(0, int(self.config.intermediate_collision_checks))
        if checks == 0:
            return True

        for alpha in np.linspace(0.0, 1.0, checks + 2)[1:-1]:
            q = (1.0 - float(alpha)) * q_from + float(alpha) * q_to
            if not self._self_collision_free_q(q):
                return False
        return True

    def _self_collision_free_q(self, q: np.ndarray) -> bool:
        if self.ctx.collision_checker is None:
            return not bool(self.config.require_collision_checker)
        state = make_robot_state(self.ctx, q)
        colliding = self.ctx.collision_checker(state)
        if colliding is None:
            return not bool(self.config.require_collision_checker)
        return not bool(colliding)

    def _edge_cost(
        self,
        q_from: np.ndarray,
        q_to: np.ndarray,
        *,
        include_self_collision_penalty: bool = True,
    ) -> float:
        predicted_time = trapezoid_segment_time_s(
            q_from,
            q_to,
            self.ctx.velocity_limits,
            self.ctx.acceleration_limits,
        )

        check_collision = bool(include_self_collision_penalty) and bool(
            self.config.enable_self_collision_penalty
        )
        check_singularity = bool(self.config.enable_singularity_penalty)
        check_limit = bool(self.config.enable_near_joint_limit_penalty)
        if not (check_collision or check_singularity or check_limit):
            return float(predicted_time)

        has_collision = False
        has_singularity = False
        has_limit = False
        steps = max(2, int(self.config.interpolation_steps))
        for alpha in np.linspace(0.0, 1.0, steps):
            q = (1.0 - float(alpha)) * q_from + float(alpha) * q_to
            if check_limit and not has_limit and not self._within_bounds(q):
                has_limit = True

            needs_state = (
                (check_collision and not has_collision and self.ctx.collision_checker is not None)
                or (check_singularity and not has_singularity)
            )
            state = make_robot_state(self.ctx, q) if needs_state else None
            if check_collision and state is not None and not has_collision:
                colliding = self.ctx.collision_checker(state)
                if bool(colliding):
                    has_collision = True

            if (
                check_singularity
                and state is not None
                and not has_singularity
                and self._is_singular_state(state)
            ):
                has_singularity = True

            if check_limit and not has_limit and self._is_near_joint_limit(q):
                has_limit = True

            if (
                (not check_collision or has_collision or self.ctx.collision_checker is None)
                and (not check_singularity or has_singularity)
                and (not check_limit or has_limit)
            ):
                break

        penalty_factor = 1.0
        if check_collision and has_collision:
            penalty_factor += float(self.config.w_col)
        if check_singularity and has_singularity:
            penalty_factor += float(self.config.w_sin)
        if check_limit and has_limit:
            penalty_factor += float(self.config.w_lim)
        return float(predicted_time * penalty_factor)

    def _is_singular_state(self, state: Any) -> bool:
        try:
            ratio = compute_condition_ratio(state, self.ctx)
        except Exception:
            return bool(self.config.require_singularity_check)
        return bool(ratio <= float(self.config.condition_ratio_min))

    def _is_near_joint_limit(self, q: np.ndarray) -> bool:
        lower = self.ctx.lower_bounds
        upper = self.ctx.upper_bounds
        span = np.maximum(upper - lower, 1e-9)
        margin = np.minimum(q - lower, upper - q) / span
        threshold = max(float(self.config.near_joint_limit_margin), 0.0)
        return bool(np.any(margin <= threshold))

    def _within_bounds(self, q: Sequence[float]) -> bool:
        q_arr = np.asarray(q, dtype=float)
        if q_arr.shape[0] != self.ctx.dof:
            return False
        eps = 1e-9
        return bool(np.all(q_arr >= self.ctx.lower_bounds - eps) and np.all(q_arr <= self.ctx.upper_bounds + eps))

    def _validate_current_q(self, current_q: Sequence[float]) -> np.ndarray:
        q = np.asarray(current_q, dtype=float)
        if q.ndim != 1:
            raise ValueError(f"current_q must be a 1D joint vector, got shape={q.shape}")
        if q.shape[0] != self.ctx.dof:
            raise ValueError(f"current_q length {q.shape[0]} does not match robot dof {self.ctx.dof}")
        if not np.all(np.isfinite(q)):
            raise ValueError("current_q contains non-finite values")
        if not self._within_bounds(q):
            raise ValueError("current_q is outside robot joint limits")
        return q

    def _solve_window_dp(
        self,
        *,
        current_q: np.ndarray,
        layers: Sequence[CandidateLayer],
        edge_matrices: Sequence[np.ndarray],
    ) -> tuple[list[int], float]:
        dp = self._initial_edge_costs(current_q=current_q, first_layer=layers[0])
        if dp is None:
            first_q = np.asarray([sol.joint_positions for sol in layers[0].candidates], dtype=float)
            dp = np.asarray([self._edge_cost(current_q, q) for q in first_q], dtype=float)
        parents: list[np.ndarray] = [np.full((dp.shape[0],), -1, dtype=int)]

        for layer_idx, edge in enumerate(edge_matrices, start=1):
            if edge.shape[0] != dp.shape[0]:
                raise RuntimeError(
                    f"edge matrix row mismatch before layer {layer_idx}: edge={edge.shape}, dp={dp.shape}"
                )
            totals = dp.reshape((-1, 1)) + edge
            parent = np.argmin(totals, axis=0).astype(int)
            cols = np.arange(totals.shape[1], dtype=int)
            dp = totals[parent, cols]
            parents.append(parent)

        best_last = int(np.argmin(dp))
        best_cost = float(dp[best_last])
        if not math.isfinite(best_cost):
            raise RuntimeError("No finite IK path through the future window.")

        indices = [0] * len(layers)
        indices[-1] = best_last
        for k in range(len(layers) - 1, 0, -1):
            indices[k - 1] = int(parents[k][indices[k]])
        return indices, best_cost

    def _initial_branch_expansion(
        self,
        *,
        current_q: np.ndarray,
        first_layer: CandidateLayer,
    ) -> _BranchExpansion | None:
        cached = self._selected_outbound_branch
        if cached is None:
            return None
        if int(first_layer.point.point_id) != int(cached.to_point_id):
            return None
        if cached.candidate_indices.size and int(np.max(cached.candidate_indices)) >= len(
            first_layer.candidates
        ):
            return None
        if not np.allclose(
            np.asarray(current_q, dtype=float),
            np.asarray(cached.from_q, dtype=float),
            atol=float(self.config.current_state_reuse_tolerance_rad),
            rtol=0.0,
        ):
            return None
        return _BranchExpansion(
            from_point_id=int(cached.from_point_id),
            to_point_id=int(cached.to_point_id),
            from_candidate_index=int(cached.from_candidate_index),
            candidate_indices=np.asarray(cached.candidate_indices, dtype=int).copy(),
            costs=np.asarray(cached.costs, dtype=float).copy(),
        )

    def _initial_edge_costs(
        self,
        *,
        current_q: np.ndarray,
        first_layer: CandidateLayer,
    ) -> np.ndarray | None:
        cached = self._selected_outbound_costs
        if cached is None:
            return None
        if int(first_layer.point.point_id) != int(cached.to_point_id):
            return None
        if len(first_layer.candidates) != int(cached.costs.shape[0]):
            return None
        if not np.allclose(
            np.asarray(current_q, dtype=float),
            np.asarray(cached.from_q, dtype=float),
            atol=float(self.config.current_state_reuse_tolerance_rad),
            rtol=0.0,
        ):
            return None
        return np.asarray(cached.costs, dtype=float).copy()

    def _remember_selected_outbound_branch(
        self,
        *,
        selected_indices: Sequence[int],
        selected_path: Sequence[IKSolution],
        layers: Sequence[CandidateLayer],
    ) -> None:
        if len(layers) < 2 or len(selected_path) < 2:
            self._selected_outbound_branch = None
            return

        from_index = int(selected_indices[0])
        key = (
            int(layers[0].point.point_id),
            from_index,
            int(layers[1].point.point_id),
        )
        expansion = self.pool.branches.get(key)
        if expansion is None:
            self._selected_outbound_branch = None
            return

        self._selected_outbound_branch = _SelectedOutboundBranch(
            from_point_id=int(layers[0].point.point_id),
            to_point_id=int(layers[1].point.point_id),
            from_candidate_index=from_index,
            from_q=np.asarray(selected_path[0].joint_positions, dtype=float).copy(),
            candidate_indices=np.asarray(expansion.candidate_indices, dtype=int).copy(),
            costs=np.asarray(expansion.costs, dtype=float).copy(),
        )

    def _remember_selected_outbound_costs(
        self,
        *,
        selected_indices: Sequence[int],
        selected_path: Sequence[IKSolution],
        layers: Sequence[CandidateLayer],
        edge_matrices: Sequence[np.ndarray],
    ) -> None:
        if len(layers) < 2 or not edge_matrices or not selected_path:
            self._selected_outbound_costs = None
            return

        from_index = int(selected_indices[0])
        first_edge = np.asarray(edge_matrices[0], dtype=float)
        if from_index < 0 or from_index >= int(first_edge.shape[0]):
            self._selected_outbound_costs = None
            return

        self._selected_outbound_costs = _SelectedOutboundCosts(
            from_point_id=int(layers[0].point.point_id),
            to_point_id=int(layers[1].point.point_id),
            from_candidate_index=from_index,
            from_q=np.asarray(selected_path[0].joint_positions, dtype=float).copy(),
            costs=np.asarray(first_edge[from_index, :], dtype=float).copy(),
        )


def _pose_msg_from_xyzw(pose_xyzw: Sequence[float]):
    from geometry_msgs.msg import Pose

    values = [float(v) for v in pose_xyzw]
    if len(values) != 7:
        raise ValueError(f"pose must contain 7 values [x,y,z,qx,qy,qz,qw], got {len(values)}")
    qx, qy, qz, qw = _normalize_quat_xyzw(values[3:7])
    pose = Pose()
    pose.position.x = values[0]
    pose.position.y = values[1]
    pose.position.z = values[2]
    pose.orientation.x = qx
    pose.orientation.y = qy
    pose.orientation.z = qz
    pose.orientation.w = qw
    return pose


def _normalize_quat_xyzw(raw: Sequence[float]) -> tuple[float, float, float, float]:
    x, y, z, w = [float(v) for v in raw]
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n <= 1e-12 or not math.isfinite(n):
        return (0.0, 0.0, 0.0, 1.0)
    return (x / n, y / n, z / n, w / n)


def _hash_joint_vector(q: Sequence[float], resolution: float) -> tuple[int, ...]:
    res = float(resolution)
    if res <= 0.0:
        res = 1e-3
    return tuple(int(round(float(value) / res)) for value in q)


def _call_set_from_ik(state: Any, group: str, pose_msg: Any, tip_link: str, timeout_s: float) -> bool:
    for method_name in ("set_from_ik", "setFromIK"):
        fn = getattr(state, method_name, None)
        if fn is None:
            continue
        candidates = [
            ((group, pose_msg, tip_link, timeout_s), {}),
            ((group, pose_msg, tip_link), {"timeout": timeout_s}),
            ((group, pose_msg), {"tip_link": tip_link, "timeout": timeout_s}),
        ]
        for args, kwargs in candidates:
            try:
                return bool(fn(*args, **kwargs))
            except TypeError:
                continue
    raise RuntimeError("RobotState does not expose set_from_ik/setFromIK")
