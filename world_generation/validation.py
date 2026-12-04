"""World validation and solvability oracle (spec §6).

Units: metres. Frame: world frame (x forward, y left, z up).

All free-space tests use the conservative distance d_lb of geometry.py and its Lipschitz
rules, so "valid" and "solvable" answers are proofs; a rejection may be a false alarm.
"""

import numpy as np
from scipy import ndimage

from world_generation import world_config as cfg
from world_generation.geometry import in_bounds, is_point_free, is_segment_free

_TOL = 1e-9   # [m] tolerance for floating-point comparisons on exact geometry


def _axis_samples(center, z_min, z_max, step):
    """Points on the vertical axis through center, from z_min to z_max with spacing <= step.

    Returns (samples (n, 3), actual spacing delta).
    """
    n = max(int(np.ceil((z_max - z_min) / step)) + 1, 2)
    z = np.linspace(z_min, z_max, n)
    samples = np.column_stack([np.full(n, center[0]), np.full(n, center[1]), z])
    return samples, (z_max - z_min) / (n - 1)


def validate_world(world, step=cfg.CHECK_STEP):
    """Check a world against the spec invariants. Returns a list of problems (empty = valid).

    1. every obstacle AABB lies inside the arena (x, y) and between floor and ceiling;
    2. every via point is free (d_lb >= inflation) and inside the arena shrunk by inflation;
    3. clearings are empty: d_lb >= clear_radius + delta/2 on the vertical axis of every via
       point (Lipschitz), so no obstacle comes within clear_radius of the axis;
    4. clearings do not overlap: xy distance between via points >= r_i + r_j;
    5. drone_starts are in the arena, pairwise >= D_MIN apart, each drone sphere (R_DRONE)
       free of obstacles, all inside the start clearing.
    """
    problems = []
    lo, hi = world.bounds
    obs = world.obstacle_set()
    clearings = world.clearings()
    labels = ["start"] + [f"waypoint {i + 1}" for i in range(len(world.waypoints))] + ["goal"]

    # 1. obstacles inside the arena
    for i, obstacle in enumerate(world.obstacles):
        o_lo, o_hi = obstacle.aabb()
        if np.any(o_lo < lo - _TOL) or np.any(o_hi > hi + _TOL):
            problems.append(f"obstacle {i} ({type(obstacle).__name__}) AABB {o_lo} -> {o_hi} "
                            f"is outside the arena {lo} -> {hi}")

    # 2. via points free
    for label, wp in zip(labels, clearings):
        if not is_point_free(obs, world.bounds, world.inflation, wp.center):
            problems.append(f"{label} at {wp.center} is not free (inflation = {world.inflation:.3f} m)")

    # 3. clearings empty
    for label, wp in zip(labels, clearings):
        samples, delta = _axis_samples(wp.center, lo[2], hi[2], step)
        d_min = obs.distance_lb(samples).min()
        if d_min < wp.clear_radius + delta / 2:
            problems.append(f"{label} clearing (r = {wp.clear_radius:.2f} m) is not empty: "
                            f"an obstacle is {d_min:.3f} m from its axis")

    # 4. clearings do not overlap
    for i in range(len(clearings)):
        for j in range(i + 1, len(clearings)):
            a, b = clearings[i], clearings[j]
            dist = np.linalg.norm(a.center[:2] - b.center[:2])
            if dist < a.clear_radius + b.clear_radius - _TOL:
                problems.append(f"clearings of {labels[i]} and {labels[j]} overlap "
                                f"(xy distance {dist:.3f} m < {a.clear_radius + b.clear_radius:.3f} m)")

    # 5. drone starts
    starts = world.drone_starts
    if not np.all(in_bounds(starts, world.bounds, 0.0)):
        problems.append("some drone_starts are outside the arena")
    if len(starts) > 1:
        diff = starts[:, None, :] - starts[None, :, :]
        dist = np.linalg.norm(diff, axis=2)[np.triu_indices(len(starts), k=1)]
        if dist.min() < cfg.D_MIN - _TOL:
            problems.append(f"two drones start {dist.min():.3f} m apart (< D_MIN = {cfg.D_MIN} m)")
    if len(starts) and obs.distance_lb(starts).min() < cfg.R_DRONE:
        problems.append("a drone starts inside or too close to an obstacle")
    xy_off = np.linalg.norm(starts[:, :2] - world.start.center[:2], axis=1)
    if np.any(xy_off + cfg.R_DRONE > world.start.clear_radius + _TOL):
        problems.append("some drone_starts are outside the start clearing")

    return problems


def check_solvable(world, voxel=cfg.SOLVABILITY_VOXEL, fill_clearings=True):
    """Solvability oracle: is every leg connected in a conservative 3D occupancy grid?

    A voxel is free if d_lb(center) >= inflation + (sqrt(3)/2) * voxel (Lipschitz: the whole voxel
    is then at d_lb >= inflation) and the whole voxel lies in the arena shrunk by inflation. A path
    through 26-connected free voxels moves between voxel centres along segments contained
    in the two (closed) voxels, so it is a collision-free centroid path.

    With fill_clearings=True, for each leg the clearings of all OTHER via points count as
    solid cylinders: a voxel is also blocked if its xy distance to another via point is
    < r + inflation + (sqrt(3)/2) * voxel. This proves the leg stays solvable whatever object is
    later placed in those clearings.

    Each leg endpoint is connected with is_segment_free to any free voxel within 2 voxels;
    the leg is solvable if both endpoints reach the same 26-connected component.

    No 2.5D shortcut: the grid is fully 3D, so it stays valid with partial-height obstacles.

    Returns {"legs": [bool, ...], "solvable": bool}. True proves the leg is solvable;
    False means "not proven".
    """
    lo, hi = world.bounds
    inflation = world.inflation
    obs = world.obstacle_set()
    margin = np.sqrt(3) / 2 * voxel

    # Voxel centres
    shape = tuple(int(n) for n in np.floor((hi - lo) / voxel + _TOL))
    axes = [lo[k] + (np.arange(shape[k]) + 0.5) * voxel for k in range(3)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)   # (nx, ny, nz, 3)
    centers = grid.reshape(-1, 3)

    # Obstacles and arena (common to all legs)
    free = _grid_far_from_parts(obs, axes, inflation + margin)
    free &= in_bounds(centers, world.bounds, inflation + voxel / 2).reshape(shape)

    clearings = world.clearings()
    structure = np.ones((3, 3, 3), dtype=bool)
    results = []
    for leg in range(len(clearings) - 1):
        leg_free = free.copy()
        if fill_clearings:
            for k, wp in enumerate(clearings):
                if k in (leg, leg + 1):
                    continue
                d_xy = np.linalg.norm(grid[..., :2] - wp.center[:2], axis=-1)
                leg_free &= d_xy >= wp.clear_radius + inflation + margin

        labels, _ = ndimage.label(leg_free, structure=structure)
        comps = [_reachable_components(clearings[k].center, labels, axes, voxel, lo, obs,
                                       world.bounds, inflation)
                 for k in (leg, leg + 1)]
        results.append(bool(comps[0] & comps[1]))

    return {"legs": results, "solvable": all(results)}


def _grid_far_from_parts(obs, axes, threshold):
    """Bool grid (nx, ny, nz): True where every part is at distance >= threshold.

    AABB prefilter: a part is evaluated only on the voxel centres inside its AABB grown by
    threshold. Outside that region the true distance to the part already exceeds threshold,
    so skipping it never accepts a colliding voxel (and the true distance is 1-Lipschitz,
    so the voxel rule of check_solvable still holds).
    """
    free = np.ones(tuple(len(a) for a in axes), dtype=bool)
    for part in obs.parts:
        lo = part.aabb_min - threshold
        hi = part.aabb_max + threshold
        idx = [np.flatnonzero((a >= lo[k]) & (a <= hi[k])) for k, a in enumerate(axes)]
        if any(len(i) == 0 for i in idx):
            continue
        sl = tuple(slice(i[0], i[-1] + 1) for i in idx)
        sub = np.stack(np.meshgrid(*(a[s] for a, s in zip(axes, sl)), indexing="ij"), axis=-1)
        d = part.distance_lb(sub.reshape(-1, 3)).reshape(sub.shape[:3])
        free[sl] &= d >= threshold
    return free


def _reachable_components(point, labels, axes, voxel, lo, obs, bounds, inflation):
    """Labels of the free-voxel components reachable from point by a free segment.

    Candidates are the free voxels within 2 voxels (index distance) of the voxel that
    contains point. The connecting segments are shorter than 2.5 sqrt(3) voxels; since
    clearings do not overlap, they cannot enter another (filled) clearing as long as
    clear_radius > 2.5 sqrt(3) voxel + inflation + (sqrt(3)/2) voxel (1.85 m with the defaults,
    WP_CLEAR = 2 m).
    """
    idx = np.floor((np.asarray(point) - lo) / voxel).astype(int)
    found = set()
    ranges = [range(max(idx[k] - 2, 0), min(idx[k] + 3, labels.shape[k])) for k in range(3)]
    for i in ranges[0]:
        for j in ranges[1]:
            for k in ranges[2]:
                lab = labels[i, j, k]
                if lab == 0 or lab in found:
                    continue
                center = np.array([axes[0][i], axes[1][j], axes[2][k]])
                if is_segment_free(obs, bounds, inflation, point, center):
                    found.add(lab)
    return found
