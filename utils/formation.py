"""Helpers for arranging agents in simple formations."""

import numbers

import numpy as np
from scipy.optimize import linear_sum_assignment


def assign_offsets_to_positions(
    initial_xyzs: np.ndarray, offsets: np.ndarray, center: np.ndarray
) -> np.ndarray:
    """Assign offsets to drone IDs by minimizing total squared distance."""
    initial_xyzs = np.asarray(initial_xyzs)
    offsets = np.asarray(offsets)
    center = np.asarray(center)
    if initial_xyzs.ndim != 2 or initial_xyzs.shape[1:] != (3,):
        raise ValueError("initial_xyzs must have shape (N, 3)")
    if offsets.shape != initial_xyzs.shape:
        raise ValueError("offsets must have the same shape as initial_xyzs")
    if center.shape != (3,):
        raise ValueError("center must have shape (3,)")

    costs = np.sum(
        (initial_xyzs[:, None, :] - (center + offsets)[None, :, :]) ** 2,
        axis=2,
    )
    drone_ids, offset_ids = linear_sum_assignment(costs)
    assigned_offsets = np.empty_like(offsets)
    assigned_offsets[drone_ids] = offsets[offset_ids]
    return assigned_offsets


def smoothstep_formation_offsets(
    initial_offsets: np.ndarray,
    target_offsets: np.ndarray,
    times: np.ndarray,
    finish_time: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate formation offsets with zero velocity at both endpoints."""
    initial_offsets = np.asarray(initial_offsets, dtype=float)
    target_offsets = np.asarray(target_offsets, dtype=float)
    times = np.asarray(times, dtype=float).reshape(-1)
    if initial_offsets.ndim != 2 or initial_offsets.shape[1] != 3:
        raise ValueError("initial_offsets must have shape (N, 3)")
    if target_offsets.shape != initial_offsets.shape:
        raise ValueError("target_offsets must match initial_offsets")
    if not np.isfinite(finish_time) or finish_time <= 0.0:
        raise ValueError("finish_time must be finite and positive")

    u = np.clip(times / finish_time, 0.0, 1.0)
    scale = u**2 * (3.0 - 2.0 * u)
    scale_rate = np.where(
        (times > 0.0) & (times < finish_time),
        6.0 * u * (1.0 - u) / finish_time,
        0.0,
    )
    delta = target_offsets - initial_offsets
    return (
        initial_offsets[None, :, :] + scale[:, None, None] * delta,
        scale_rate[:, None, None] * delta,
    )


def minimum_interpolated_pair_distance(
    initial_offsets: np.ndarray,
    target_offsets: np.ndarray,
) -> float:
    """Exact minimum pair distance along straight-line offset interpolation."""
    initial_offsets = np.asarray(initial_offsets, dtype=float)
    target_offsets = np.asarray(target_offsets, dtype=float)
    minimum = np.inf
    for i in range(len(initial_offsets)):
        for j in range(i + 1, len(initial_offsets)):
            relative = initial_offsets[i] - initial_offsets[j]
            change = (target_offsets[i] - target_offsets[j]) - relative
            change_squared = change @ change
            fraction = (
                np.clip(-(relative @ change) / change_squared, 0.0, 1.0)
                if change_squared > 0.0
                else 0.0
            )
            minimum = min(minimum, np.linalg.norm(relative + fraction * change))
    return float(minimum)


def generate_circle_offsets(num_points: int, radius: float) -> np.ndarray:
    """Return ``num_points`` evenly spaced XY offsets on a circle.

    The first offset points along +X and all offsets lie in the XY plane.
    """
    if (
        isinstance(num_points, bool)
        or not isinstance(num_points, numbers.Integral)
        or num_points < 1
    ):
        raise ValueError("num_points must be a positive integer")
    if (
        isinstance(radius, bool)
        or not isinstance(radius, numbers.Real)
        or not np.isfinite(radius)
        or radius < 0
    ):
        raise ValueError("radius must be a finite non-negative number")

    angles = 2 * np.pi * np.arange(num_points, dtype=float) / num_points
    offsets = np.zeros((num_points, 3), dtype=float)
    offsets[:, 0] = radius * np.cos(angles)
    offsets[:, 1] = radius * np.sin(angles)
    return offsets


# Short name for callers that already know the offsets describe a circle.
circle_offsets = generate_circle_offsets
