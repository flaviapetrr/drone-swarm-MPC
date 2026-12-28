import numpy as np


def place_drones(
    n_balls: int,
    safety: float = 0.1,
    box_size: tuple[float, ...] = (1.0, 1.0, 1.0),
    max_attempts: int = 100_000,
    seed: int | None = None,
) -> np.ndarray:
    """Places N non-overlapping balls inside an N-dimensional box using RSA.

    Args:
        n_balls: Target number of balls to place.
        safety: safety of each ball.
        box_size: Dimensions of the container (len 2 for 2D disks, len 3 for 3D
          spheres).
        max_attempts: Safety cap on total placement attempts to prevent infinite
          loops.
        seed: Optional random seed for reproducibility.

    Returns:
        Array of shape (M, dim) containing the center coordinates of the placed
        balls,
        where M <= n_balls.
    """
    rng = np.random.default_rng(seed)
    box = np.asarray(box_size, dtype=float)
    dim = len(box)

    if np.any(box < 2 * safety):
        raise ValueError("Box dimensions must be at least 2 * safety.")

    # Restrict center coordinates to [safety, box_size - safety] so balls stay inside walls
    low = np.full(dim, safety)
    high = box - safety
    min_dist_sq = (2 * safety) ** 2

    centers = []
    attempts = 0

    while len(centers) < n_balls and attempts < max_attempts:
        attempts += 1
        candidate = rng.uniform(low, high)

        if not centers:
            centers.append(candidate)
            continue

        # Vectorized squared-distance check against all existing centers
        existing = np.asarray(centers)
        dist_sq = np.sum((existing - candidate) ** 2, axis=1)

        if np.all(dist_sq >= min_dist_sq):
            centers.append(candidate)

    if len(centers) < n_balls:
        print(
            f"Warning: Placed {len(centers)}/{n_balls} drones before hitting"
            f" {max_attempts} attempts."
        )

    return np.asarray(centers)


def radius_graph_dict(points: np.ndarray, E: float) -> dict[int, list[int]]:
    # Compute pairwise Euclidean distances: shape (N, N)
    diff = points[:, None, :] - points[None, :, :]
    dist = np.linalg.norm(diff, axis=-1)

    # Find pairs within distance E (excluding self-loops)
    adj_matrix = (dist <= E) & (np.eye(len(points)) == 0)

    return {i: np.where(adj_matrix[i])[0].tolist() for i in range(len(points))}
