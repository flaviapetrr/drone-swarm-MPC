from settling import update_settle_count


def test_settle_count_requires_consecutive_successes():
    count = 0
    for _ in range(24):
        count = update_settle_count(count, 0.2, 0.05, 0.3, 0.1)
    assert count == 24


def test_distance_outside_capture_radius_resets_count():
    count = update_settle_count(7, 0.3, 0.05, 0.3, 0.1)
    assert count == 0


def test_speed_at_threshold_resets_count():
    count = update_settle_count(7, 0.2, 0.1, 0.3, 0.1)
    assert count == 0
