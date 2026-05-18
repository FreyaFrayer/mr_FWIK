from __future__ import annotations

import runpy
from pathlib import Path


def main() -> None:
    """ROS console entry point for the angle-to-joint-points converter script."""

    candidates = [
        Path.cwd() / "scripts" / "convert_edge_angles_to_joint_points.py",
        Path(__file__).resolve().parents[3]
        / "scripts"
        / "convert_edge_angles_to_joint_points.py",
    ]
    for script in candidates:
        if script.exists():
            runpy.run_path(str(script), run_name="__main__")
            return
    searched = ", ".join(str(path) for path in candidates)
    raise FileNotFoundError(
        "Could not find convert_edge_angles_to_joint_points.py. Searched: "
        + searched
    )
