"""Helpers for checking whether a formation has settled."""

import numpy as np

POSITION_TOLERANCE = 0.2
SPEED_TOLERANCE = 0.1


def update_settle_count(
    count: int, positions: np.ndarray, targets: np.ndarray, velocities: np.ndarray
) -> int:
    """Increase a consecutive settled-step count, or reset it after a miss."""
    in_position = np.linalg.norm(positions - targets, axis=1) < POSITION_TOLERANCE
    moving_slowly = np.linalg.norm(velocities, axis=1) < SPEED_TOLERANCE
    return count + 1 if np.all(in_position) and np.all(moving_slowly) else 0
