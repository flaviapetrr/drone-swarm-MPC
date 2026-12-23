import numpy as np

from utils.settle import update_settle_count


def test_settle_count_requires_consecutive_position_and_speed_hits() -> None:
    targets = np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])
    positions = targets + np.array([[0.199, 0.0, 0.0], [0.0, 0.0, 0.0]])
    slow = np.zeros((2, 3))

    count = 0
    for _ in range(24):
        count = update_settle_count(count, positions, targets, slow)
    assert count == 24

    out_of_position = positions.copy()
    out_of_position[1, 0] += 0.21
    too_fast = np.array([[0.1, 0.0, 0.0], [0.0, 0.0, 0.0]])
    assert update_settle_count(count, out_of_position, targets, slow) == 0
    assert update_settle_count(count, positions, targets, too_fast) == 0
    assert update_settle_count(0, positions, targets, slow) == 1


def test_settle_count_resets_at_position_tolerance_boundary() -> None:
    target = np.zeros((1, 3))
    slow = np.zeros((1, 3))
    exactly_at_tolerance = np.array([[0.2, 0.0, 0.0]])
    just_below_tolerance = np.array([[0.2 - 1e-6, 0.0, 0.0]])

    assert update_settle_count(23, exactly_at_tolerance, target, slow) == 0
    assert update_settle_count(23, just_below_tolerance, target, slow) == 24
