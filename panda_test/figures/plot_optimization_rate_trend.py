#!/usr/bin/env python3
"""Plot optimization rate versus window size."""

from __future__ import annotations

import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator


HERE = Path(__file__).resolve().parent
CSV_PATH = HERE / "execution_time_summary.csv"
OUT_PATH = HERE / "optimization_rate_trend.png"


def _sample_std(values: list[float], mean_value: float) -> float:
    if len(values) <= 1:
        return 0.0
    variance = sum((value - mean_value) ** 2 for value in values) / (len(values) - 1)
    return math.sqrt(variance)


def _load_with_pandas(csv_path: Path) -> dict[str, np.ndarray]:
    import pandas as pd

    df = pd.read_csv(csv_path)

    if "window_size" in df.columns:
        window_col = "window_size"
    elif "ws" in df.columns:
        window_col = "ws"
    else:
        window_col = df.columns[0]

    value_cols = [col for col in df.columns if col != window_col]
    if not value_cols:
        raise ValueError("No task execution-time columns were found.")

    df[window_col] = pd.to_numeric(df[window_col], errors="coerce")
    values = df[value_cols].apply(pd.to_numeric, errors="coerce")
    data = pd.concat([df[[window_col]], values], axis=1).dropna(subset=[window_col])

    baseline_rows = data.loc[data[window_col] == 1, value_cols]
    if baseline_rows.empty:
        raise ValueError("No baseline row with window size 1 was found.")

    baseline = baseline_rows.iloc[0].replace(0, np.nan)
    opt_rates = (baseline - data[value_cols]) / baseline * 100.0

    stats = pd.DataFrame(
        {
            "window_size": data[window_col],
            "mean_opt_rate": opt_rates.mean(axis=1, skipna=True),
            "std_opt_rate": opt_rates.std(axis=1, skipna=True),
        }
    ).dropna(subset=["window_size", "mean_opt_rate"])
    stats["std_opt_rate"] = stats["std_opt_rate"].fillna(0.0)
    stats = stats.sort_values("window_size")

    return {
        "window_size": stats["window_size"].to_numpy(dtype=float),
        "mean": stats["mean_opt_rate"].to_numpy(dtype=float),
        "std": stats["std_opt_rate"].to_numpy(dtype=float),
    }


def _load_with_csv(csv_path: Path) -> dict[str, np.ndarray]:
    with csv_path.open(newline="") as fh:
        reader = csv.DictReader(fh)
        fieldnames = reader.fieldnames or []
        if not fieldnames:
            raise ValueError(f"{csv_path} has no header.")

        if "window_size" in fieldnames:
            window_col = "window_size"
        elif "ws" in fieldnames:
            window_col = "ws"
        else:
            window_col = fieldnames[0]

        task_cols = [col for col in fieldnames if col != window_col]
        if not task_cols:
            raise ValueError("No task execution-time columns were found.")

        rows: list[tuple[float, dict[str, float]]] = []
        baseline: dict[str, float] | None = None

        for row in reader:
            try:
                window_size = float(row[window_col])
            except (TypeError, ValueError):
                continue

            values: dict[str, float] = {}
            for col in task_cols:
                try:
                    value = float(row[col])
                except (TypeError, ValueError):
                    continue
                if math.isfinite(value):
                    values[col] = value

            rows.append((window_size, values))
            if window_size == 1 and baseline is None:
                baseline = values

    if baseline is None:
        raise ValueError("No baseline row with window size 1 was found.")

    records = []
    for window_size, values in rows:
        opt_rates = []
        for task, current_value in values.items():
            baseline_value = baseline.get(task)
            if baseline_value is None or baseline_value == 0:
                continue
            opt_rate = (baseline_value - current_value) / baseline_value * 100.0
            if math.isfinite(opt_rate):
                opt_rates.append(opt_rate)

        if opt_rates:
            mean_value = sum(opt_rates) / len(opt_rates)
            records.append((window_size, mean_value, _sample_std(opt_rates, mean_value)))

    if not records:
        raise ValueError("No numeric optimization-rate data were found.")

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


def plot_optimization_rate(data: dict[str, np.ndarray], output_path: Path) -> None:
    window_size = data["window_size"]
    mean_rate = data["mean"]
    std_rate = data["std"]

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

    line_color = "#4C78A8"
    fill_color = "#4C78A8"
    zero_color = "#8B95A1"
    axis_color = "#2F3A45"
    grid_color = "#DDE7EE"
    figure_bg = "#F7FAFC"
    axes_bg = "#FFFFFF"

    fig, ax = plt.subplots(figsize=(6.5, 4.2), constrained_layout=True)
    fig.patch.set_facecolor(figure_bg)
    ax.set_facecolor(axes_bg)

    ax.fill_between(
        window_size,
        mean_rate - std_rate,
        mean_rate + std_rate,
        color=fill_color,
        alpha=0.18,
        linewidth=0,
        label="Mean +/- SD",
    )
    ax.plot(
        window_size,
        mean_rate,
        color=line_color,
        linewidth=2.2,
        linestyle="-",
        marker="o",
        markersize=4.2,
        markerfacecolor="#FFFFFF",
        markeredgecolor=line_color,
        markeredgewidth=1.3,
        label="Mean opt_rate",
    )
    ax.axhline(0, color=zero_color, linewidth=1.0, linestyle="--", alpha=0.75)

    ax.set_xlabel("Window size")
    ax.set_ylabel("opt_rate (%)")
    ax.set_title("Optimization Rate Across Window Sizes", pad=10)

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
    plot_optimization_rate(data, OUT_PATH)
    print(f"Saved: {OUT_PATH}")


if __name__ == "__main__":
    main()
