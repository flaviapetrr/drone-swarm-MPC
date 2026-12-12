"""Placement of the hidden corridor obstacles along the reference trajectory.

Hidden obstacles (WindowWall, Serpentine, VerticalS in obstacles.py) are unknown to the global
planner: they are placed AFTER the reference trajectory is planned, inside the corridors, on the
trajectory, so the MPC has to deviate locally. At most one obstacle per leg.

Step 1 (this file so far): where along the trajectory may an obstacle go?
Everything is measured on the trajectory and on the KNOWN walls; the generator graph is not
used (the corridors of the generated worlds are made of short edges with many junctions, so
graph-straight stretches are too short), and the same code works on hand-made scenes.

The trajectory is resampled by arc length s. At each sample the corridor cross-section is
measured on the horizontal normal of the trajectory, at the sample altitude: d_left, d_right are
the distances from the trajectory to the first known wall on the left and on the right
(corridor_cross_section). A sample is ok if:
- it is not within WP_CLEAR + HIDDEN_WP_MARGIN (xy) of a via point;
- both sides end on a physical wall (a ray that reaches only the virtual arena boundary fails);
- the width d_left + d_right is at most the width of a straight corridor
  2 (HALF_W + CARVE_RES sqrt(2)/2) plus HIDDEN_WIDTH_TOL. Junctions, clearings and wide rooms
  fail: a wall across them would also cut other corridors. A slightly curved corridor, or a
  trajectory crossing it at a small angle, still passes (crossing at angle a widens the section
  by 1/cos a: the tolerance allows about 25 degrees).
For an obstacle of footprint length L, centred at sample s, the anchor is valid if:
- every sample in [s - L/2, s + L/2] is ok;
- the trajectory heading changes by at most HIDDEN_MAX_TURN over that footprint (the obstacle
  is straight, built in the frame of the heading at s);
- at least HIDDEN_APPROACH metres of trajectory lie between the previous via point and s - L/2
  (time to detect and react; the clearing is free space where the drone already sees ahead,
  so it counts; this stretch need not be straight).

Units: metres and radians. Frame: world frame (x forward, y left, z up).
"""

import numpy as np

from world_generation import world_config as cfg
from world_generation.geometry import in_bounds

_TRACE_ITERS = 64     # max sphere-tracing steps per ray
_TRACE_EPS = 1e-4     # [m] a ray has hit a surface when the distance falls below this


def arc_length_resample(points, ds):
    """Resample a densely sampled curve (n, 3) every ds [m] of arc length.

    Returns s (m,) and positions (m, 3). Repeated points (the trajectory is at rest at start
    and goal) are dropped first.
    """
    points = np.asarray(points, dtype=float)
    seg = np.linalg.norm(np.diff(points, axis=0), axis=1)
    keep = np.concatenate([[True], seg > 1e-12])
    points = points[keep]
    s_raw = np.concatenate([[0.0], np.cumsum(seg[seg > 1e-12])])
    s = np.append(np.arange(0.0, s_raw[-1], ds), s_raw[-1])
    return s, np.column_stack([np.interp(s, s_raw, points[:, k]) for k in range(3)])


def corridor_cross_section(obs, bounds, points, normals, max_range):
    """Distance from each point to the first obstacle surface along +normal and -normal.

    points (M, 3), normals (M, 3) unit (horizontal for a corridor). Sphere tracing on
    obs.distance_lb: each step advances by the distance to the closest obstacle, so it never
    jumps over one; for boxes the distance is exact and a ray that hits a face head-on
    converges in one step. A ray that leaves the arena or goes beyond max_range [m] before
    hitting anything returns +inf (no physical wall on that side). A point inside an obstacle
    returns 0.

    Returns (d_plus, d_minus), two (M,) arrays [m].
    """
    points = np.atleast_2d(np.asarray(points, dtype=float))
    normals = np.atleast_2d(np.asarray(normals, dtype=float))

    def trace(dirs):
        t = np.zeros(len(points))
        hit = np.zeros(len(points), dtype=bool)
        done = np.zeros(len(points), dtype=bool)
        for _ in range(_TRACE_ITERS):
            idx = np.flatnonzero(~done)
            if len(idx) == 0:
                break
            q = points[idx] + t[idx, None] * dirs[idx]
            d = obs.distance_lb(q)
            h = d < _TRACE_EPS
            out = ~in_bounds(q, bounds) | (t[idx] > max_range)
            hit[idx[h & ~out]] = True
            done[idx[h | out]] = True
            go = ~(h | out)
            t[idx[go]] += d[go]
        return np.where(hit, t, np.inf)

    return trace(normals), trace(-normals)


def max_section_width(p):
    """Widest accepted cross-section [m]: a straight corridor plus HIDDEN_WIDTH_TOL.

    The carved wall faces of a straight corridor are at most HALF_W + CARVE_RES sqrt(2)/2 from
    its axis (a free cell has its centre within HALF_W, and the cell boundary is at most
    CARVE_RES sqrt(2)/2 farther along any horizontal direction).
    """
    return 2 * (p["HALF_W"] + p["CARVE_RES"] * np.sqrt(2) / 2) + p["HIDDEN_WIDTH_TOL"]


def sample_candidates(world, s, points, p=None):
    """Per-sample verdicts along the trajectory (see the module docstring).

    world : World (generated or hand-made).
    s, points : arc length (M,) and positions (M, 3), from arc_length_resample.
    p : parameters from make_params() (default: the world's params, else the config).

    Returns a dict of (M,) arrays:
      s, points (M, 3), leg (index of the leg the sample belongs to),
      s_via (arc length of each via point, shape (m + 2,)),
      heading (unwrapped horizontal direction of flight [rad]), normal (M, 3) (left of it),
      d_left, d_right (distances from the trajectory to the known walls [m], inf if none),
      near_clearing, walled (a wall on both sides), narrow (width <= max_section_width), ok.
    """
    p = p if p is not None else (world.params or cfg.make_params())
    points = np.asarray(points, dtype=float)
    xy = points[:, :2]
    m = len(points)

    # flight direction (horizontal) and its left normal
    tangent = np.gradient(xy, axis=0)
    heading = np.unwrap(np.arctan2(tangent[:, 1], tangent[:, 0]))
    normal = np.column_stack([-np.sin(heading), np.cos(heading), np.zeros(m)])

    # leg of each sample: the via points split the trajectory (closest sample, in order)
    s_via, start = [], 0
    for c in world.via_points():
        k = start + int(np.argmin(np.linalg.norm(points[start:] - c, axis=1)))
        s_via.append(s[k])
        start = k
    leg = np.clip(np.searchsorted(s_via, s, side="right") - 1, 0, len(s_via) - 2)

    # clearings
    d_clear = np.min([np.linalg.norm(xy - wp.center[:2], axis=1) - wp.clear_radius
                      for wp in world.clearings()], axis=0)
    near_clearing = d_clear < p["HIDDEN_WP_MARGIN"]

    # cross-section on the known walls, along the normal of the trajectory
    w_max = max_section_width(p)
    d_left, d_right = corridor_cross_section(world.obstacle_set(), world.bounds, points, normal,
                                             max_range=w_max)
    walled = np.isfinite(d_left) & np.isfinite(d_right)
    narrow = walled & (d_left + d_right <= w_max)

    ok = ~near_clearing & walled & narrow
    return {"s": s, "points": points, "leg": leg, "s_via": np.array(s_via),
            "heading": heading, "normal": normal,
            "d_left": d_left, "d_right": d_right, "near_clearing": near_clearing,
            "walled": walled, "narrow": narrow, "ok": ok}


def footprint_length(kind, p):
    """Length [m] of a hidden obstacle along the corridor, from the config parameters."""
    t = p["HIDDEN_THICKNESS"]
    if kind == "window":
        return t
    if kind == "serpentine":
        return (p["SERPENTINE_COUNT"] - 1) * p["SERPENTINE_SPACING"] + t
    if kind == "vertical_s":
        return (p["VERTICAL_S_COUNT"] - 1) * p["VERTICAL_S_SPACING"] + t
    raise ValueError(f"Unknown hidden obstacle kind '{kind}'.")


def valid_anchors(cand, length, p):
    """(M,) bool: an obstacle of footprint `length` [m] can be centred at sample i.

    Conditions (module docstring): every sample in [s_i - length/2, s_i + length/2] is ok, the
    heading changes by at most HIDDEN_MAX_TURN over it, and at least HIDDEN_APPROACH [m] of
    trajectory lie between the previous via point and s_i - length/2.
    """
    s, ok, heading = cand["s"], cand["ok"], cand["heading"]
    m = len(s)
    half = length / 2

    # footprint inside one run of ok samples
    new_run = np.concatenate([[True], ok[1:] != ok[:-1]])
    run = np.cumsum(new_run) - 1
    first = np.flatnonzero(new_run)
    last = np.append(first[1:] - 1, m - 1)
    inside = ok & (s - half >= s[first][run]) & (s + half <= s[last][run])

    # approach: trajectory length since the previous via point (start of the sample's leg)
    s_leg_start = cand["s_via"][cand["leg"]]
    approach = s - half - s_leg_start >= p["HIDDEN_APPROACH"]

    # heading change over the footprint
    lo = np.searchsorted(s, s - half, side="left")
    hi = np.searchsorted(s, s + half, side="right")
    straight = np.array([np.max(np.abs(heading[a:b] - heading[i])) <= p["HIDDEN_MAX_TURN"]
                         for i, (a, b) in enumerate(zip(lo, hi))])

    return inside & approach & straight


if __name__ == "__main__":
    import argparse
    import os

    import matplotlib.pyplot as plt

    from planning.trajectory import Trajectory
    from world_generation.generators import generate_corridor_world
    from world_generation.plot_world import plot_topdown

    parser = argparse.ArgumentParser(description="Plot where hidden obstacles may go (step 1).")
    parser.add_argument("--seed", type=int, default=0, help="world seed")
    parser.add_argument("--traj", default=None,
                        help="trajectory .npz (default planning/trajectories/seed_<seed>.npz)")
    parser.add_argument("--out", default=None, help="save the figure here instead of showing it")
    args = parser.parse_args()

    traj_path = args.traj or os.path.join("planning", "trajectories", f"seed_{args.seed}.npz")
    world = generate_corridor_world(args.seed)
    traj = Trajectory.load(traj_path)
    p = world.params
    _, dense, _, _ = traj.sample()
    s, pts = arc_length_resample(dense, p["HIDDEN_DS"])
    cand = sample_candidates(world, s, pts, p)

    ax = plot_topdown(world)
    ax.plot(pts[:, 0], pts[:, 1], "-", color="0.3", lw=1)
    rest = ~cand["near_clearing"]
    groups = [("near a clearing", cand["near_clearing"], "tab:orange"),
              ("no wall on a side", rest & ~cand["walled"], "tab:purple"),
              ("section too wide (junction / room)", rest & cand["walled"] & ~cand["narrow"],
               "tab:blue"),
              ("ok (corridor)", cand["ok"], "yellowgreen")]
    for label, mask, color in groups:
        ax.plot(pts[mask, 0], pts[mask, 1], ".", color=color, ms=3, label=label, zorder=5)
    for kind, color, size in (("window", "tab:green", 5), ("serpentine", "darkgreen", 8)):
        length = footprint_length(kind, p)
        mask = valid_anchors(cand, length, p)
        name = "window" if kind == "window" else "serpentine / vertical S"
        ax.plot(pts[mask, 0], pts[mask, 1], "o", color=color, ms=size, mfc="none",
                label=f"valid anchors: {name} (L = {length:.1f} m)", zorder=6)
        per_leg = [float(np.sum(mask & (cand["leg"] == k)) * p["HIDDEN_DS"])
                   for k in range(len(world.legs()))]
        print(f"{name:24s} valid anchor length per leg [m]: "
              + ", ".join(f"{x:.1f}" for x in per_leg))
    ax.legend(loc="upper left", fontsize=7, framealpha=0.9)
    ax.set_title(f"seed {args.seed}: where hidden obstacles may go "
                 f"(approach {p['HIDDEN_APPROACH']:.0f} m)", fontsize=9)
    if args.out:
        ax.figure.savefig(args.out, dpi=150, bbox_inches="tight")
        print("saved", args.out)
    else:
        plt.show()
