from __future__ import annotations

import runpy
from pathlib import Path


def main() -> None:
    """ROS console entry point for the offline IK database selector script."""

    candidates = [
        Path.cwd() / "scripts" / "select_future_window_ik_ws3_from_database.py",
        Path(__file__).resolve().parents[3]
        / "scripts"
        / "select_future_window_ik_ws3_from_database.py",
    ]
    for script in candidates:
        if script.exists():
            runpy.run_path(str(script), run_name="__main__")
            return
    searched = ", ".join(str(path) for path in candidates)
    raise FileNotFoundError(
        "Could not find select_future_window_ik_ws3_from_database.py. Searched: "
        + searched
    )
