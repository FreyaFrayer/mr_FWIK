#!/usr/bin/env python3
"""Plot mean execution time versus window size."""

from __future__ import annotations

import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator


HERE = Path(__file__).resolve().parent
CSV_PATH = HERE / "execution_time_summary.csv"
OUT_PATH = HERE / "execution_time_trend.png"


def _sample_std(values: list[float], mean_value: float) -> float:
    if len(values) <= 1:
        return 0.0
    variance = sum((value - mean_value) ** 2 for value in values) / (len(values) - 1)
    return math.sqrt(variance)


def _load_with_pandas(csv_path: Path) -> dict[str, np.ndarray]:
    import pandas as pd

    df = pd.read_csv(csv_path)

    if {"window_size", "execution_time"}.issubset(df.columns):
        data = df[["window_size", "execution_time"]].copy()
        data["window_size"] = pd.to_numeric(data["window_size"], errors="coerce")
        data["execution_time"] = pd.to_numeric(data["execution_time"], errors="coerce")
        data = data.dropna(subset=["window_size", "execution_time"])
        stats = (
            data.groupby("window_size", as_index=False)["execution_time"]
            .agg(mean_execution_time="mean", std_execution_time="std")
            .fillna({"std_execution_time": 0.0})
        )
    else:
        if "window_size" in df.columns:
            window_col = "window_size"
        elif "ws" in df.columns:
            window_col = "ws"
        else:
            window_col = df.columns[0]

        value_cols = [col for col in df.columns if col != window_col]
        if not value_cols:
            raise ValueError("No task execution-time columns were found.")

        window_size = pd.to_numeric(df[window_col], errors="coerce")
        values = df[value_cols].apply(pd.to_numeric, errors="coerce")
        stats = pd.DataFrame(
            {
                "window_size": window_size,
                "mean_execution_time": values.mean(axis=1, skipna=True),
                "std_execution_time": values.std(axis=1, skipna=True),
            }
        ).dropna(subset=["window_size", "mean_execution_time"])
        stats["std_execution_time"] = stats["std_execution_time"].fillna(0.0)

    stats = stats.sort_values("window_size")
    return {
        "window_size": stats["window_size"].to_numpy(dtype=float),
        "mean": stats["mean_execution_time"].to_numpy(dtype=float),
        "std": stats["std_execution_time"].to_numpy(dtype=float),
    }


def _load_with_csv(csv_path: Path) -> dict[str, np.ndarray]:
    with csv_path.open(newline="") as fh:
        reader = csv.DictReader(fh)
        fieldnames = reader.fieldnames or []
        if not fieldnames:
            raise ValueError(f"{csv_path} has no header.")

        if {"window_size", "execution_time"}.issubset(fieldnames):
            grouped: dict[float, list[float]] = {}
            for row in reader:
                try:
                    window_size = float(row["window_size"])
                    execution_time = float(row["execution_time"])
                except (TypeError, ValueError):
                    continue
                grouped.setdefault(window_size, []).append(execution_time)

            records = []
            for window_size, values in grouped.items():
                mean_value = sum(values) / len(values)
                records.append((window_size, mean_value, _sample_std(values, mean_value)))
        else:
            if "window_size" in fieldnames:
                window_col = "window_size"
            elif "ws" in fieldnames:
                window_col = "ws"
            else:
                window_col = fieldnames[0]

            value_cols = [col for col in fieldnames if col != window_col]
            records = []
            for row in reader:
                try:
                    window_size = float(row[window_col])
                except (TypeError, ValueError):
                    continue

                values = []
                for col in value_cols:
                    try:
                        value = float(row[col])
                    except (TypeError, ValueError):
                        continue
                    if math.isfinite(value):
                        values.append(value)

                if values:
                    mean_value = sum(values) / len(values)
                    records.append((window_size, mean_value, _sample_std(values, mean_value)))

    if not records:
        raise ValueError("No numeric execution-time data were found.")

    records.sort(key=lambda item: item[0])
    return {
        "window_size": np.array([item[0] for item in records], dtype=float),
        "mean": np.array([item[1] for item in records], dtype=float),
        "std": np.array([item[2] for item in records], dtype=float),
    }


def load_data(csv_path: Path) -> dict[str, np.ndarray]:
    try:
        return _load_with_pandas(csv_path)
    except ModuleNotFoundError as exc:
        if exc.name != "pandas":
            raise
        print("pandas is not installed; falling back to the Python csv module.")
        return _load_with_csv(csv_path)


def plot_execution_time(data: dict[str, np.ndarray], output_path: Path) -> None:
    window_size = data["window_size"]
    mean_time = data["mean"]
    std_time = data["std"]

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.labelsize": 11,
            "axes.titlesize": 12,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "figure.dpi": 150,
            "savefig.dpi": 600,
        }
    )

    line_color = "#2A9D8F"
    fill_color = "#2A9D8F"
    axis_color = "#2F3A45"
    grid_color = "#DDE7EE"
    figure_bg = "#F7FAFC"
    axes_bg = "#FFFFFF"

    fig, ax = plt.subplots(figsize=(6.5, 4.2), constrained_layout=True)
    fig.patch.set_facecolor(figure_bg)
    ax.set_facecolor(axes_bg)

    ax.fill_between(
        window_size,
        mean_time - std_time,
        mean_time + std_time,
        color=fill_color,
        alpha=0.18,
        linewidth=0,
        label="Mean +/- SD",
    )
    ax.plot(
        window_size,
        mean_time,
        color=line_color,
        linewidth=2.2,
        linestyle="-",
        marker="o",
        markersize=4.2,
        markerfacecolor="#FFFFFF",
        markeredgecolor=line_color,
        markeredgewidth=1.3,
        label="Mean execution time",
    )

    ax.set_xlabel("Window size")
    ax.set_ylabel("Execution time (s)")
    ax.set_title("Execution Time Across Window Sizes", pad=10)

    ax.grid(True, which="major", axis="both", color=grid_color, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))

    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(axis_color)
        ax.spines[side].set_linewidth(1.0)

    ax.tick_params(axis="both", colors=axis_color, length=4, width=0.9)
    ax.xaxis.label.set_color(axis_color)
    ax.yaxis.label.set_color(axis_color)
    ax.title.set_color(axis_color)
    ax.margins(x=0.02)

    legend = ax.legend(frameon=True, loc="best")
    legend.get_frame().set_facecolor("#FFFFFF")
    legend.get_frame().set_edgecolor("#E3EAF0")
    legend.get_frame().set_linewidth(0.8)
    legend.get_frame().set_alpha(0.95)

    fig.savefig(output_path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    data = load_data(CSV_PATH)
    plot_execution_time(data, OUT_PATH)
    print(f"Saved: {OUT_PATH}")


if __name__ == "__main__":
    main()
