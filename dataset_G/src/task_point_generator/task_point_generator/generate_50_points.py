#!/usr/bin/env python3

"""Generate p01..p50 by repeatedly calling the one-point generator."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np

from .generate_one_point import (
    RobotContext,
    generate_random_task_point,
    load_robot_context,
    parse_float_list,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=50, help="Number of points to generate.")
    parser.add_argument(
        "--output-dir",
        default="data/task_points",
        help="Directory for p01.json... and points.json.",
    )
    parser.add_argument("--seed", type=int, default=7, help="Random seed.")
    parser.add_argument("--group", required=True, help="MoveIt joint group.")
    parser.add_argument("--tip-link", default="", help="End-effector link; empty means infer from group.")
    parser.add_argument("--expected-dof", type=int, default=0, help="Expected active joint count; 0 disables the check.")
    parser.add_argument("--joint-lower", default="", help="Optional fallback lower bounds, comma/space separated.")
    parser.add_argument("--joint-upper", default="", help="Optional fallback upper bounds, comma/space separated.")
    parser.add_argument("--max-attempts", type=int, default=10000, help="Attempts per point.")
    parser.add_argument("--min-singular-value", type=float, default=1e-4)
    parser.add_argument("--max-condition-number", type=float, default=10000.0)
    parser.add_argument(
        "--allow-missing-collision-check",
        action="store_true",
        help="Allow sampling to continue if MoveItPy cannot expose a collision checker.",
    )
    args, _unknown = parser.parse_known_args()
    return args


def main() -> None:
    args = _parse_args()
    count = max(1, int(args.count))
    output_dir = Path(str(args.output_dir)).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)

    ctx: Optional[RobotContext] = None
    try:
        ctx = load_robot_context(
            node_name="task_generate_points",
            group=str(args.group),
            tip_link=str(args.tip_link),
            expected_dof=int(args.expected_dof),
            fallback_lower=parse_float_list(str(args.joint_lower)),
            fallback_upper=parse_float_list(str(args.joint_upper)),
        )
        rng = np.random.default_rng(int(args.seed))
        samples = []

        for i in range(1, count + 1):
            name = f"p{i:02d}"
            sample = generate_random_task_point(
                ctx,
                rng=rng,
                name=name,
                max_attempts=int(args.max_attempts),
                min_singular_value=float(args.min_singular_value),
                max_condition_number=float(args.max_condition_number),
                require_collision_checker=not bool(args.allow_missing_collision_check),
            )
            samples.append(sample)

            point_path = output_dir / f"{name}.json"
            point_path.write_text(
                json.dumps(sample, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            pose_vec = sample["pose"]["pose_vector"]
            print(
                f"[generate_50_points] {name}: "
                f"xyz=({pose_vec[0]:.4f}, {pose_vec[1]:.4f}, {pose_vec[2]:.4f}) "
                f"attempts={sample['checks']['attempts']}"
            )

        dataset = {
            "meta": {
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "count": int(count),
                "seed": int(args.seed),
                "group": str(ctx.group),
                "tip_link": str(ctx.tip_link),
                "frame_id": str(ctx.frame_id),
                "joint_names": [str(v) for v in ctx.joint_names],
                "min_singular_value": float(args.min_singular_value),
                "max_condition_number": float(args.max_condition_number),
            },
            "samples": samples,
        }

        points_path = output_dir / "points.json"
        points_path.write_text(
            json.dumps(dataset, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(f"[generate_50_points] wrote {points_path}")
    finally:
        if ctx is not None:
            try:
                ctx.moveit_py.shutdown()
            except Exception:
                pass


if __name__ == "__main__":
    main()
