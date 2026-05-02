#!/usr/bin/env python3

"""Generate HDF5 samples with an initial arm configuration and task poses."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from moveit.core.robot_state import RobotState

from .generate_one_point import (
    RobotContext,
    build_state_collision_checker,
    load_robot_context,
    make_robot_state_from_joints,
    parse_float_list,
    pose_payload_from_state,
    singularity_metrics,
)


CollisionChecker = Callable[[RobotState], Optional[bool]]


def _import_h5py():
    try:
        import h5py  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "generate_h5_dataset requires h5py. Install it with "
            "`sudo apt install python3-h5py` or `pip install h5py`."
        ) from exc
    return h5py


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--count",
        "--sample-count",
        dest="count",
        type=int,
        default=200,
        help="Number of samples to generate.",
    )
    parser.add_argument(
        "--points-per-sample",
        type=int,
        default=50,
        help="Number of task-point poses to store after each initial joint configuration.",
    )
    parser.add_argument(
        "--output",
        default="data/task_point_dataset.h5",
        help="Output HDF5 file path.",
    )
    parser.add_argument("--seed", type=int, default=7, help="Random seed.")
    parser.add_argument("--group", required=True, help="MoveIt joint group.")
    parser.add_argument("--tip-link", default="", help="End-effector link; empty means infer from group.")
    parser.add_argument("--expected-dof", type=int, default=0, help="Expected active joint count; 0 disables the check.")
    parser.add_argument("--joint-lower", default="", help="Optional fallback lower bounds, comma/space separated.")
    parser.add_argument("--joint-upper", default="", help="Optional fallback upper bounds, comma/space separated.")
    parser.add_argument("--max-attempts", type=int, default=10000, help="Attempts per sampled state.")
    parser.add_argument(
        "--joint-limit-margin",
        type=float,
        default=0.05,
        help="Reject configurations closer than this many radians to any joint limit.",
    )
    parser.add_argument(
        "--near-self-collision-margin",
        type=float,
        default=0.03,
        help=(
            "Reject configurations whose nearby joint-space perturbations collide. "
            "The value is the perturbation radius in radians; 0 disables this check."
        ),
    )
    parser.add_argument(
        "--near-self-collision-checks",
        type=int,
        default=14,
        help="Number of nearby perturbations used for the near-self-collision check.",
    )
    parser.add_argument("--min-singular-value", type=float, default=5e-4)
    parser.add_argument("--max-condition-number", type=float, default=5000.0)
    parser.add_argument(
        "--allow-missing-collision-check",
        action="store_true",
        help="Allow sampling to continue if MoveItPy cannot expose a collision checker.",
    )
    args, _unknown = parser.parse_known_args()
    return args


def generate_pose_with_checker(
    ctx: RobotContext,
    *,
    rng: np.random.Generator,
    collision_checker: Optional[CollisionChecker],
    max_attempts: int,
    joint_limit_margin: float,
    near_self_collision_margin: float,
    near_self_collision_checks: int,
    min_singular_value: float,
    max_condition_number: float,
    require_collision_checker: bool,
) -> np.ndarray:
    """Sample one valid state and return [x, y, z, qx, qy, qz, qw]."""

    state = generate_state_with_checker(
        ctx,
        rng=rng,
        collision_checker=collision_checker,
        max_attempts=int(max_attempts),
        joint_limit_margin=float(joint_limit_margin),
        near_self_collision_margin=float(near_self_collision_margin),
        near_self_collision_checks=int(near_self_collision_checks),
        min_singular_value=float(min_singular_value),
        max_condition_number=float(max_condition_number),
        require_collision_checker=bool(require_collision_checker),
    )
    return np.asarray(pose_payload_from_state(state, ctx)["pose_vector"], dtype=np.float64)


def _state_joint_positions(ctx: RobotContext, state: RobotState) -> np.ndarray:
    return np.asarray(state.get_joint_group_positions(ctx.group), dtype=np.float64).reshape(-1)


def _within_joint_limits(
    ctx: RobotContext,
    joint_positions: np.ndarray,
    *,
    joint_limit_margin: float = 0.0,
) -> bool:
    q = np.asarray(joint_positions, dtype=float).reshape(-1)
    if q.shape != (ctx.dof,) or not np.all(np.isfinite(q)):
        return False
    tolerance = 1e-9
    margin = max(0.0, float(joint_limit_margin))
    return bool(
        np.all(q >= ctx.lower_bounds + margin - tolerance)
        and np.all(q <= ctx.upper_bounds - margin + tolerance)
    )


def _joint_sampling_bounds(ctx: RobotContext, *, joint_limit_margin: float) -> tuple[np.ndarray, np.ndarray]:
    margin = max(0.0, float(joint_limit_margin))
    lower = ctx.lower_bounds + margin
    upper = ctx.upper_bounds - margin
    invalid = np.where(lower >= upper)[0]
    if invalid.size:
        names = ", ".join(str(ctx.joint_names[int(i)]) for i in invalid.tolist())
        raise RuntimeError(
            "joint_limit_margin is too large for joint limit range(s): "
            f"{names}. margin={margin}"
        )
    return lower, upper


def _collision_check(
    collision_checker: Optional[CollisionChecker],
    state: RobotState,
    *,
    require_collision_checker: bool,
) -> bool:
    if collision_checker is None:
        if require_collision_checker:
            raise RuntimeError("Self-collision checking is required but unavailable.")
        return False

    colliding = collision_checker(state)
    if colliding is None:
        if require_collision_checker:
            raise RuntimeError("Self-collision checker became unavailable at runtime.")
        return False
    return bool(colliding)


def _near_self_collision(
    ctx: RobotContext,
    *,
    rng: np.random.Generator,
    collision_checker: Optional[CollisionChecker],
    joint_positions: np.ndarray,
    proximity_margin: float,
    proximity_checks: int,
    require_collision_checker: bool,
) -> bool:
    """Approximate near self-collision by testing nearby joint-space perturbations."""

    margin = max(0.0, float(proximity_margin))
    checks = max(0, int(proximity_checks))
    if margin <= 0.0 or checks <= 0 or collision_checker is None:
        return False

    q = np.asarray(joint_positions, dtype=float).reshape(-1)
    directions = []
    for joint_idx in range(ctx.dof):
        for sign in (-1.0, 1.0):
            direction = np.zeros(ctx.dof, dtype=float)
            direction[joint_idx] = sign
            directions.append(direction)
            if len(directions) >= checks:
                break
        if len(directions) >= checks:
            break

    while len(directions) < checks:
        direction = rng.normal(size=ctx.dof).astype(float)
        norm = float(np.linalg.norm(direction))
        if norm <= 1e-12:
            continue
        directions.append(direction / norm)

    for direction in directions:
        q_probe = q + np.asarray(direction, dtype=float) * margin
        if not _within_joint_limits(ctx, q_probe):
            continue
        probe_state = make_robot_state_from_joints(ctx, q_probe)
        if _collision_check(
            collision_checker,
            probe_state,
            require_collision_checker=bool(require_collision_checker),
        ):
            return True
    return False


def generate_state_with_checker(
    ctx: RobotContext,
    *,
    rng: np.random.Generator,
    collision_checker: Optional[CollisionChecker],
    max_attempts: int,
    joint_limit_margin: float,
    near_self_collision_margin: float,
    near_self_collision_checks: int,
    min_singular_value: float,
    max_condition_number: float,
    require_collision_checker: bool,
) -> RobotState:
    """Sample one state away from joint limits, self-collision, and singularity."""

    if collision_checker is None and require_collision_checker:
        raise RuntimeError("Self-collision checking is required but unavailable.")

    lower, upper = _joint_sampling_bounds(ctx, joint_limit_margin=float(joint_limit_margin))

    for _attempt in range(1, int(max_attempts) + 1):
        q = rng.uniform(lower, upper).astype(float)
        if not _within_joint_limits(ctx, q, joint_limit_margin=float(joint_limit_margin)):
            continue

        state = make_robot_state_from_joints(ctx, q)
        q_final = _state_joint_positions(ctx, state)
        if not _within_joint_limits(
            ctx,
            q_final,
            joint_limit_margin=float(joint_limit_margin),
        ):
            continue

        if _collision_check(
            collision_checker,
            state,
            require_collision_checker=bool(require_collision_checker),
        ):
            continue
        if _near_self_collision(
            ctx,
            rng=rng,
            collision_checker=collision_checker,
            joint_positions=q_final,
            proximity_margin=float(near_self_collision_margin),
            proximity_checks=int(near_self_collision_checks),
            require_collision_checker=bool(require_collision_checker),
        ):
            continue

        metrics = singularity_metrics(
            state,
            ctx,
            min_singular_value=float(min_singular_value),
            max_condition_number=float(max_condition_number),
        )
        if bool(metrics["is_singular"]):
            continue

        return state

    raise RuntimeError(
        "Failed to sample a robot configuration away from joint limits, "
        "self-collision, near self-collision, and singularity "
        f"after {int(max_attempts)} attempts."
    )


def write_h5_samples(
    *,
    ctx: RobotContext,
    output_path: Path,
    count: int,
    points_per_sample: int,
    seed: int,
    max_attempts: int,
    joint_limit_margin: float,
    near_self_collision_margin: float,
    near_self_collision_checks: int,
    min_singular_value: float,
    max_condition_number: float,
    require_collision_checker: bool,
) -> None:
    h5py = _import_h5py()

    count = max(1, int(count))
    points_per_sample = max(1, int(points_per_sample))
    if ctx.dof != 7:
        raise RuntimeError(
            "HDF5 samples prepend one 7-axis arm configuration, but "
            f"group '{ctx.group}' has {ctx.dof} active joint(s)."
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    collision_checker, collision_reason = build_state_collision_checker(ctx)
    if collision_checker is None and require_collision_checker:
        raise RuntimeError(
            "Self-collision checking is required but unavailable: " + str(collision_reason)
        )

    rng = np.random.default_rng(int(seed))
    initial_joint_positions = np.empty((count, 7), dtype=np.float64)
    task_poses = np.empty((count, points_per_sample, 7), dtype=np.float64)
    samples = np.empty((count, points_per_sample + 1, 7), dtype=np.float64)

    for sample_idx in range(count):
        initial_state = generate_state_with_checker(
            ctx,
            rng=rng,
            collision_checker=collision_checker,
            max_attempts=int(max_attempts),
            joint_limit_margin=float(joint_limit_margin),
            near_self_collision_margin=float(near_self_collision_margin),
            near_self_collision_checks=int(near_self_collision_checks),
            min_singular_value=float(min_singular_value),
            max_condition_number=float(max_condition_number),
            require_collision_checker=bool(require_collision_checker),
        )
        initial_joint_positions[sample_idx, :] = _state_joint_positions(ctx, initial_state)
        samples[sample_idx, 0, :] = initial_joint_positions[sample_idx, :]

        for point_idx in range(points_per_sample):
            task_poses[sample_idx, point_idx, :] = generate_pose_with_checker(
                ctx,
                rng=rng,
                collision_checker=collision_checker,
                max_attempts=int(max_attempts),
                joint_limit_margin=float(joint_limit_margin),
                near_self_collision_margin=float(near_self_collision_margin),
                near_self_collision_checks=int(near_self_collision_checks),
                min_singular_value=float(min_singular_value),
                max_condition_number=float(max_condition_number),
                require_collision_checker=bool(require_collision_checker),
            )
        samples[sample_idx, 1:, :] = task_poses[sample_idx, :, :]

        print(
            f"[generate_h5_dataset] generated sample {sample_idx + 1:03d}/{count:03d} "
            f"with initial joints + {points_per_sample:03d} task pose(s)"
        )

    with h5py.File(output_path, "w") as h5:
        h5.create_dataset("samples", data=samples)
        h5.create_dataset("initial_joint_positions", data=initial_joint_positions)
        h5.create_dataset("task_poses", data=task_poses)
        h5.attrs["format"] = (
            "/samples shape=(sample_count, points_per_sample + 1, 7); "
            "samples[:, 0, :] are initial 7-axis joint positions; "
            "samples[:, 1:, :] are task poses [x, y, z, qx, qy, qz, qw]."
        )
        h5.attrs["sample_count"] = int(count)
        h5.attrs["points_per_sample"] = int(points_per_sample)
        h5.attrs["joint_limit_margin"] = float(joint_limit_margin)
        h5.attrs["near_self_collision_margin"] = float(near_self_collision_margin)
        h5.attrs["near_self_collision_checks"] = int(near_self_collision_checks)
        h5.attrs["min_singular_value"] = float(min_singular_value)
        h5.attrs["max_condition_number"] = float(max_condition_number)

    print(
        f"[generate_h5_dataset] wrote {output_path} "
        f"with /samples shape={samples.shape}, /task_poses shape={task_poses.shape}"
    )


def main() -> None:
    args = _parse_args()
    ctx: Optional[RobotContext] = None
    try:
        ctx = load_robot_context(
            node_name="task_generate_h5_dataset",
            group=str(args.group),
            tip_link=str(args.tip_link),
            expected_dof=int(args.expected_dof),
            fallback_lower=parse_float_list(str(args.joint_lower)),
            fallback_upper=parse_float_list(str(args.joint_upper)),
        )
        write_h5_samples(
            ctx=ctx,
            output_path=Path(str(args.output)).expanduser(),
            count=int(args.count),
            points_per_sample=int(args.points_per_sample),
            seed=int(args.seed),
            max_attempts=int(args.max_attempts),
            joint_limit_margin=float(args.joint_limit_margin),
            near_self_collision_margin=float(args.near_self_collision_margin),
            near_self_collision_checks=int(args.near_self_collision_checks),
            min_singular_value=float(args.min_singular_value),
            max_condition_number=float(args.max_condition_number),
            require_collision_checker=not bool(args.allow_missing_collision_check),
        )
    finally:
        if ctx is not None:
            try:
                ctx.moveit_py.shutdown()
            except Exception:
                pass


if __name__ == "__main__":
    main()
