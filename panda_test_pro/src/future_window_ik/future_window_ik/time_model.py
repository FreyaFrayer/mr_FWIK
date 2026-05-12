from __future__ import annotations

from typing import Sequence

import numpy as np


def trapezoid_segment_time_s(
    q_from: Sequence[float],
    q_to: Sequence[float],
    max_vel_rad_s: Sequence[float],
    max_acc_rad_s2: Sequence[float],
    eps: float = 1e-9,
) -> float:
    """Rest-to-rest joint-space segment time under per-joint v/a limits."""

    q_from_arr = np.asarray(q_from, dtype=float)
    q_to_arr = np.asarray(q_to, dtype=float)
    vmax = np.maximum(np.asarray(max_vel_rad_s, dtype=float), float(eps))
    amax = np.maximum(np.asarray(max_acc_rad_s2, dtype=float), float(eps))

    if q_from_arr.shape != q_to_arr.shape:
        raise ValueError(f"q_from shape {q_from_arr.shape} != q_to shape {q_to_arr.shape}")
    if vmax.shape[0] != q_from_arr.shape[0] or amax.shape[0] != q_from_arr.shape[0]:
        raise ValueError("velocity/acceleration limits must match joint dimension")

    dq = np.abs(q_to_arr - q_from_arr)
    dcrit = (vmax * vmax) / amax
    t_tri = 2.0 * np.sqrt(dq / amax)
    t_trap = (dq / vmax) + (vmax / amax)
    return float(np.max(np.where(dq <= dcrit, t_tri, t_trap)))


def trapezoid_segment_time_matrix_s(
    prev: np.ndarray,
    curr: np.ndarray,
    max_vel_rad_s: Sequence[float],
    max_acc_rad_s2: Sequence[float],
    eps: float = 1e-9,
) -> np.ndarray:
    """Vectorized pairwise segment time matrix, shape (len(prev), len(curr))."""

    prev = np.asarray(prev, dtype=float)
    curr = np.asarray(curr, dtype=float)
    if prev.ndim != 2 or curr.ndim != 2:
        raise ValueError("prev and curr must be 2D joint arrays")
    if prev.shape[1] != curr.shape[1]:
        raise ValueError(f"dof mismatch: prev={prev.shape}, curr={curr.shape}")

    dof = int(prev.shape[1])
    vmax = np.maximum(np.asarray(max_vel_rad_s, dtype=float).reshape((1, 1, dof)), float(eps))
    amax = np.maximum(np.asarray(max_acc_rad_s2, dtype=float).reshape((1, 1, dof)), float(eps))

    dq = np.abs(prev[:, None, :] - curr[None, :, :])
    dcrit = (vmax * vmax) / amax
    t_tri = 2.0 * np.sqrt(dq / amax)
    t_trap = (dq / vmax) + (vmax / amax)
    return np.max(np.where(dq <= dcrit, t_tri, t_trap), axis=2)
