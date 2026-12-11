"""Helpers for arranging agents in simple formations."""

import numbers

import numpy as np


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
