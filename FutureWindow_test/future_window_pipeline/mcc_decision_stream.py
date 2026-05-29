from __future__ import annotations

import math
from dataclasses import dataclass
from time import perf_counter
from typing import Any, Sequence

import numpy as np

from future_window_ik.future_window_ik import (
    _call_set_from_ik,
    _hash_joint_vector,
    _pose_msg_from_xyzw,
)
from future_window_ik.planning import JointTargetPlanner
from future_window_ik.robot_context import make_robot_state
from future_window_ik.time_model import trapezoid_segment_time_s
from future_window_ik.types import FutureWindowIKConfig, IKSolution, TaskPoint

from .streams import DecisionResult, IKGenerationError


VALID_MCC_MODES = {"simple", "nearest", "retry"}


@dataclass(frozen=True)
class _MCCCandidate:
    q: np.ndarray
    solution: IKSolution
    source_rank: int
    nearest_time_sec: float


def normalize_mcc_mode(value: object) -> str:
    mode = str(value or "simple").strip().lower()
    if mode not in VALID_MCC_MODES:
        raise ValueError(f"mcc_mode must be one of {sorted(VALID_MCC_MODES)}, got {value!r}")
    return mode


class MCCDecisionStream:
    """Resident MCC decision stream sharing the FWIK pipeline infrastructure.

    MCC only chooses the current task point.  It samples IK candidates at the
    current step, ranks them according to the configured MCC mode, and uses the
    resident Pilz/PTP planner as the sole edge feasibility test.
    """

    def __init__(
        self,
        config: FutureWindowIKConfig,
        ik_solver: Any,
        pilz_planner: JointTargetPlanner,
        robot_model: Any | None = None,
        planning_scene: Any | None = None,
        *,
        mode: str = "simple",
        logger: Any | None = None,
    ) -> None:
        self.config = config
        self.ik_solver = ik_solver
        self.pilz_planner = pilz_planner
        self.robot_model = robot_model
        self.planning_scene = planning_scene
        self.mode = normalize_mcc_mode(mode)
        self.logger = logger
        self.ctx = getattr(ik_solver, "ctx", None)
        if self.ctx is None:
            raise ValueError("MCCDecisionStream requires an IK solver with a RobotContext at .ctx")

    def decide(
        self,
        current_q: Sequence[float],
        task_point: TaskPoint,
        sample_id: int,
        task_point_id: int,
    ) -> DecisionResult:
        start_time = perf_counter()
        num_collision_rejected = 0
        try:
            current = self._validate_current_q(current_q)
            if self.mode == "retry":
                return self._choose_retry_candidate(
                    current=current,
                    task_point=task_point,
                    start_time=start_time,
                )

            candidates = self._generate_candidates(
                current_q=current,
                task_point=task_point,
                target_count=self._target_candidate_count(),
            )
            if not candidates:
                raise IKGenerationError("IK solver produced no candidates")

            ordered_candidates = self._order_candidates(candidates)
            if self.mode == "simple":
                return self._choose_plannable_candidate(
                    current=current,
                    candidates=ordered_candidates[:1],
                    start_time=start_time,
                    failure_reason="Pilz PTP planning failed in simple mode",
                )

            if self.mode == "nearest":
                return self._choose_plannable_candidate(
                    current=current,
                    candidates=ordered_candidates,
                    start_time=start_time,
                    failure_reason="Pilz PTP planning failed for all MCC nearest candidates",
                )

            raise ValueError(f"unsupported MCC mode={self.mode!r}")
        except IKGenerationError as exc:
            return DecisionResult(
                chosen_q=None,
                chosen_path_rank=-1,
                decision_time_sec=float(perf_counter() - start_time),
                edge_collision_status=-1,
                num_collision_rejected=int(num_collision_rejected),
                step_status="failed_ik_generation",
                planning_result=None,
                trajectory_duration_sec=-1.0,
                failure_reason=str(exc),
            )
        except Exception as exc:
            return DecisionResult(
                chosen_q=None,
                chosen_path_rank=-1,
                decision_time_sec=float(perf_counter() - start_time),
                edge_collision_status=-1,
                num_collision_rejected=int(num_collision_rejected),
                step_status="failed_unknown",
                planning_result=None,
                trajectory_duration_sec=-1.0,
                failure_reason=str(exc),
            )

    def _success_result(
        self,
        *,
        start_time: float,
        candidate: _MCCCandidate,
        chosen_path_rank: int,
        plan: Any,
        num_collision_rejected: int,
        trajectory_duration_sec: float,
    ) -> DecisionResult:
        return DecisionResult(
            chosen_q=np.asarray(candidate.q, dtype=float),
            chosen_path_rank=int(chosen_path_rank),
            decision_time_sec=float(perf_counter() - start_time),
            edge_collision_status=0,
            num_collision_rejected=int(num_collision_rejected),
            step_status="success",
            planning_result=plan,
            trajectory_duration_sec=float(trajectory_duration_sec),
        )

    def _planning_failure_result(
        self,
        *,
        start_time: float,
        chosen_path_rank: int,
        planning_result: Any | None,
        num_collision_rejected: int,
        reason: str,
    ) -> DecisionResult:
        return DecisionResult(
            chosen_q=None,
            chosen_path_rank=int(chosen_path_rank),
            decision_time_sec=float(perf_counter() - start_time),
            edge_collision_status=1,
            num_collision_rejected=int(num_collision_rejected),
            step_status="failed_planning",
            planning_result=planning_result,
            trajectory_duration_sec=-1.0,
            failure_reason=str(reason),
        )

    def _choose_plannable_candidate(
        self,
        *,
        current: np.ndarray,
        candidates: Sequence[_MCCCandidate],
        start_time: float,
        failure_reason: str,
    ) -> DecisionResult:
        last_plan = None
        last_note = ""
        num_collision_rejected = 0
        attempted = 0
        for rank, candidate in enumerate(candidates):
            plan = self.pilz_planner.plan(current, candidate.q)
            last_plan = plan
            attempted += 1
            trajectory_duration_sec = self._valid_plan_duration_sec(plan)
            if trajectory_duration_sec is not None:
                return self._success_result(
                    start_time=start_time,
                    candidate=candidate,
                    chosen_path_rank=int(rank),
                    plan=plan,
                    num_collision_rejected=int(num_collision_rejected),
                    trajectory_duration_sec=float(trajectory_duration_sec),
                )
            num_collision_rejected += 1
            last_note = self._plan_failure_note(plan)

        if attempted <= 0:
            raise IKGenerationError("MCC produced no candidate to plan")

        reason = str(failure_reason)
        if last_note:
            reason = f"{reason}: {last_note}"
        return self._planning_failure_result(
            start_time=start_time,
            chosen_path_rank=-1,
            planning_result=last_plan,
            num_collision_rejected=int(num_collision_rejected),
            reason=reason,
        )

    def _choose_retry_candidate(
        self,
        *,
        current: np.ndarray,
        task_point: TaskPoint,
        start_time: float,
    ) -> DecisionResult:
        last_plan = None
        last_note = ""
        num_collision_rejected = 0
        attempted = 0
        for rank, candidate in enumerate(
            self._iter_retry_candidates(current_q=current, task_point=task_point)
        ):
            plan = self.pilz_planner.plan(current, candidate.q)
            last_plan = plan
            attempted += 1
            trajectory_duration_sec = self._valid_plan_duration_sec(plan)
            if trajectory_duration_sec is not None:
                return self._success_result(
                    start_time=start_time,
                    candidate=candidate,
                    chosen_path_rank=int(rank),
                    plan=plan,
                    num_collision_rejected=int(num_collision_rejected),
                    trajectory_duration_sec=float(trajectory_duration_sec),
                )
            num_collision_rejected += 1
            last_note = self._plan_failure_note(plan)

        if attempted <= 0:
            raise IKGenerationError(
                "IK solver produced no finite in-bounds retry candidates "
                f"after {self._target_candidate_count()} attempts"
            )

        reason = "Pilz PTP planning failed for all MCC retry candidates"
        if last_note:
            reason = f"{reason}: {last_note}"
        return self._planning_failure_result(
            start_time=start_time,
            chosen_path_rank=-1,
            planning_result=last_plan,
            num_collision_rejected=int(num_collision_rejected),
            reason=reason,
        )

    def _target_candidate_count(self) -> int:
        if self.mode == "simple":
            return 1
        return max(1, int(self.config.candidate_count))

    def _order_candidates(
        self,
        candidates: Sequence[_MCCCandidate],
    ) -> list[_MCCCandidate]:
        ordered = list(candidates)
        if self.mode == "nearest":
            ordered.sort(key=lambda item: (float(item.nearest_time_sec), int(item.source_rank)))
        elif self.mode == "retry":
            ordered.sort(key=lambda item: int(item.source_rank))
        return ordered

    def _iter_retry_candidates(
        self,
        *,
        current_q: np.ndarray,
        task_point: TaskPoint,
    ):
        limit = self._target_candidate_count()
        yield from self._iter_candidate_attempts(
            current_q=current_q,
            task_point=task_point,
            max_ik_attempts=int(limit),
            max_candidates=int(limit),
        )

    def _generate_candidates(
        self,
        *,
        current_q: np.ndarray,
        task_point: TaskPoint,
        target_count: int,
    ) -> list[_MCCCandidate]:
        max_attempts = max(1, int(self.config.max_attempts_per_point))
        requested = max(1, int(target_count))
        stats = {
            "no_solution_count": 0,
            "bound_rejections": 0,
        }
        candidates = list(
            self._iter_candidate_attempts(
                current_q=current_q,
                task_point=task_point,
                max_ik_attempts=int(max_attempts),
                max_candidates=int(requested),
                stats=stats,
            )
        )
        if candidates:
            return candidates
        raise IKGenerationError(
            "IK solver produced no finite in-bounds candidates "
            f"after {max_attempts} attempts "
            f"(no_solution={stats['no_solution_count']}, "
            f"bound_rejections={stats['bound_rejections']})"
        )

    def _iter_candidate_attempts(
        self,
        *,
        current_q: np.ndarray,
        task_point: TaskPoint,
        max_ik_attempts: int,
        max_candidates: int,
        stats: dict[str, int] | None = None,
    ):
        pose_msg = _pose_msg_from_xyzw(task_point.pose_xyzw)
        rng = np.random.default_rng(int(self.config.random_seed) + int(task_point.point_id) * 1009)
        max_attempts = max(1, int(max_ik_attempts))
        requested = max(1, int(max_candidates))
        enable_uniqueness_filter = bool(self.config.enable_uniqueness_filter)
        seen: set[tuple[int, ...]] = set()
        yielded = 0
        no_solution_count = 0
        bound_rejections = 0
        if stats is not None:
            stats["no_solution_count"] = 0
            stats["bound_rejections"] = 0

        for attempt in range(max_attempts):
            if yielded >= requested:
                break
            seed_q = current_q if attempt == 0 else self._sample_seed(rng)
            state = make_robot_state(self.ctx, seed_q)
            try:
                ok = _call_set_from_ik(
                    state,
                    self.ctx.group,
                    pose_msg,
                    self.ctx.tip_link,
                    float(self.config.ik_timeout_s),
                )
            except Exception as exc:
                raise IKGenerationError(f"IK call failed on attempt {attempt + 1}: {exc}") from exc

            if not ok:
                no_solution_count += 1
                if stats is not None:
                    stats["no_solution_count"] = int(no_solution_count)
                continue

            state.update()
            q = np.asarray(state.get_joint_group_positions(self.ctx.group), dtype=float)
            if q.shape != current_q.shape:
                raise IKGenerationError(
                    f"IK solution shape {q.shape} does not match current_q shape {current_q.shape}"
                )
            if not self._within_bounds(q):
                bound_rejections += 1
                if stats is not None:
                    stats["bound_rejections"] = int(bound_rejections)
                continue
            if enable_uniqueness_filter:
                key = _hash_joint_vector(q, float(self.config.uniqueness_resolution_rad))
                if key in seen:
                    continue

            if enable_uniqueness_filter:
                seen.add(key)

            source_rank = int(yielded)
            nearest_time_sec = trapezoid_segment_time_s(
                current_q,
                q,
                self.ctx.velocity_limits,
                self.ctx.acceleration_limits,
            )
            yielded += 1
            yield _MCCCandidate(
                q=np.asarray(q, dtype=float),
                solution=IKSolution(
                    index=int(source_rank),
                    point_id=int(task_point.point_id),
                    joint_names=list(self.ctx.joint_names),
                    joint_positions=q.tolist(),
                    sampled_seed=int(attempt),
                    condition_ratio=1.0,
                    metadata={
                        "point_name": str(task_point.name),
                        "ik_attempts": int(attempt + 1),
                        "no_solution_count": int(no_solution_count),
                        "bound_rejections": int(bound_rejections),
                    },
                ),
                source_rank=int(source_rank),
                nearest_time_sec=float(nearest_time_sec),
            )

    @staticmethod
    def _valid_plan_duration_sec(plan: Any) -> float | None:
        if getattr(plan, "status", None) != "ok":
            return None
        try:
            duration = float(getattr(plan, "trajectory_time_s"))
        except Exception:
            return None
        if not math.isfinite(duration) or duration < 0.0:
            return None
        return float(duration)

    @staticmethod
    def _plan_failure_note(plan: Any) -> str:
        note = str(getattr(plan, "note", ""))
        if note:
            return note
        if getattr(plan, "status", None) == "ok":
            return "trajectory duration is invalid"
        return "Pilz PTP planning failed"

    def _validate_current_q(self, current_q: Sequence[float]) -> np.ndarray:
        fn = getattr(self.ik_solver, "_validate_current_q", None)
        if fn is not None:
            return np.asarray(fn(current_q), dtype=float)

        q = np.asarray(current_q, dtype=float)
        if q.ndim != 1:
            raise ValueError(f"current_q must be a 1D joint vector, got shape={q.shape}")
        if q.shape[0] != int(self.ctx.dof):
            raise ValueError(f"current_q length {q.shape[0]} does not match robot dof {self.ctx.dof}")
        if not np.all(np.isfinite(q)):
            raise ValueError("current_q contains non-finite values")
        if not self._within_bounds(q):
            limit_mode = str(getattr(self.ctx, "limit_mode", "soft"))
            raise ValueError(f"current_q is outside robot {limit_mode} joint limits")
        return q

    def _within_bounds(self, q: Sequence[float]) -> bool:
        q_arr = np.asarray(q, dtype=float)
        if q_arr.shape[0] != int(self.ctx.dof):
            return False
        eps = 1e-9
        return bool(
            np.all(q_arr >= self.ctx.lower_bounds - eps)
            and np.all(q_arr <= self.ctx.upper_bounds + eps)
        )

    def _sample_seed(self, rng: np.random.Generator) -> np.ndarray:
        return rng.uniform(self.ctx.lower_bounds, self.ctx.upper_bounds).astype(float)
