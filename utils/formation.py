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
