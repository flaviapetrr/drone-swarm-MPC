def update_settle_count(count, distance, speed, capture_radius, speed_threshold):
    return count + 1 if distance < capture_radius and speed < speed_threshold else 0
