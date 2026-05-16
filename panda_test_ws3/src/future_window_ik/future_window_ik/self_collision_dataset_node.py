from __future__ import annotations

import runpy
from pathlib import Path


def main() -> None:
    """ROS console entry point for the self-collision dataset generator script."""

    candidates = [
        Path.cwd() / "scripts" / "generate_self_collision_ws3_dataset.py",
        Path(__file__).resolve().parents[3]
        / "scripts"
        / "generate_self_collision_ws3_dataset.py",
    ]
    for script in candidates:
        if script.exists():
            runpy.run_path(str(script), run_name="__main__")
            return
    searched = ", ".join(str(path) for path in candidates)
    raise FileNotFoundError(
        "Could not find generate_self_collision_ws3_dataset.py. Searched: "
        + searched
    )
