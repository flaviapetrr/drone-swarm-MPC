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

Step 2: placement (place_hidden_obstacles). For each leg, the obstacle type is drawn at random
among those with a valid anchor (serpentine and vertical S with 3 parts if they fit, else with
SHORT_S_COUNT parts); the anchor is drawn at random among the valid ones. The obstacle is built
in the frame of the trajectory at the anchor (u = heading, v = left, origin on the reference),
with left/right measured on the known walls at the u of each part, and its free parameters are
fitted to the reference:
- window: hole on the side of the corridor with more room, at an altitude at least
  hole_height/2 - PASS_RADIUS + HIDDEN_BLOCK_MARGIN away from the reference (random above/below);
- serpentine: first baffle attached to the wall nearer to the reference. It always blocks it:
  the reference keeps OBSTACLE_INFLATION from the walls, so the far end of that baffle
  (SERPENTINE_GAP from the other wall) is past the reference;
- vertical S: first bar low if the reference is below the middle of [high_bottom, low_top].
Then three checks, all with PASS_RADIUS; a failure tries another anchor:
1. blocks: the reference trajectory comes closer than PASS_RADIUS to the obstacle, and it goes
   through the obstacle only once (a route that comes back along the same corridor would cross it
   a second time, backwards and possibly before its leg);
2. passage: an explicit path is collision-free with the known and hidden obstacles together
   (is_segment_free, so this is a proof, not an estimate): it leaves the reference
   HIDDEN_PASS_LEAD before the footprint, goes through the centre of every opening (hole or gap)
   crossing each part perpendicularly, and rejoins the reference HIDDEN_PASS_LEAD after it;
3. anchored: the end of every part that is attached to a wall lies inside a known wall, and no
   part enters a clearing.
A leg where nothing passes gets no obstacle (the world is accepted anyway).

Units: metres and radians. Frame: world frame (x forward, y left, z up).
"""

from collections import Counter
from dataclasses import dataclass

import numpy as np

from world_generation import world_config as cfg
from world_generation.geometry import ObstacleSet, in_bounds, is_segment_free
from world_generation.obstacles import Serpentine, VerticalS, WindowWall, obstacle_from_dict

_TRACE_ITERS = 64     # max sphere-tracing steps per ray
_TRACE_EPS = 1e-4     # [m] a ray has hit a surface when the distance falls below this


def arc_length_resample(points, ds, times=None):
    """Resample a densely sampled curve (n, 3) every ds [m] of arc length.

    Returns s (m,) and positions (m, 3), plus the times (m,) if `times` (n,) is given.
    Repeated points (the trajectory is at rest at start and goal) are dropped first.
    """
    points = np.asarray(points, dtype=float)
    seg = np.linalg.norm(np.diff(points, axis=0), axis=1)
    keep = np.concatenate([[True], seg > 1e-12])
    points = points[keep]
    s_raw = np.concatenate([[0.0], np.cumsum(seg[seg > 1e-12])])
    s = np.append(np.arange(0.0, s_raw[-1], ds), s_raw[-1])
    pos = np.column_stack([np.interp(s, s_raw, points[:, k]) for k in range(3)])
    if times is None:
        return s, pos
    return s, pos, np.interp(s, s_raw, np.asarray(times, dtype=float)[keep])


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


KINDS = ("window", "serpentine", "vertical_s")


def variants(kind, p):
    """(count, spacing) options of a hidden obstacle type, in order of preference.

    The window has one part. Serpentine and vertical S use their full configuration if it fits,
    else the short one (SHORT_S_COUNT parts, SHORT_S_SPACING apart).
    """
    if kind == "window":
        return [(1, 0.0)]
    if kind == "serpentine":
        full = (p["SERPENTINE_COUNT"], p["SERPENTINE_SPACING"])
    elif kind == "vertical_s":
        full = (p["VERTICAL_S_COUNT"], p["VERTICAL_S_SPACING"])
    else:
        raise ValueError(f"Unknown hidden obstacle kind '{kind}'.")
    return [full, (p["SHORT_S_COUNT"], p["SHORT_S_SPACING"])]


def footprint_length(kind, p, count=None, spacing=None):
    """Length [m] of a hidden obstacle along the corridor (default: its full configuration)."""
    if count is None:
        count, spacing = variants(kind, p)[0]
    return (count - 1) * spacing + p["HIDDEN_THICKNESS"]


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


# ---------------------------------------------------------------- step 2: placement

@dataclass
class HiddenObstacle:
    """A placed hidden obstacle and where it blocks the reference.

    kind : "window", "serpentine" or "vertical_s"
    obstacle : WindowWall, Serpentine or VerticalS (convex_parts(), aabb(), to_dict())
    leg : index of the leg it is on (0 = start -> first waypoint)
    s : arc length of its anchor along the reference [m]
    t_in, t_out : time interval [s] during which the reference is closer than PASS_RADIUS to it
    """

    kind: str
    obstacle: object
    leg: int
    s: float
    t_in: float
    t_out: float

    def to_dict(self):
        return {"kind": self.kind, "obstacle": self.obstacle.to_dict(), "leg": int(self.leg),
                "s": float(self.s), "t_in": float(self.t_in), "t_out": float(self.t_out)}

    @classmethod
    def from_dict(cls, data):
        return cls(kind=data["kind"], obstacle=obstacle_from_dict(data["obstacle"]),
                   leg=data["leg"], s=data["s"], t_in=data["t_in"], t_out=data["t_out"])


def _frame(heading):
    """Unit vectors (3,) along the flight direction (u) and to its left (v)."""
    c, s = np.cos(heading), np.sin(heading)
    return np.array([c, s, 0.0]), np.array([-s, c, 0.0])


def _measure_parts(obs, bounds, origin, heading, u_parts, p):
    """left, right (count,) [m] at each part, measured on the known walls from the u axis
    through origin; None if a point is not free, a side has no wall or the section is too wide."""
    u_hat, v_hat = _frame(heading)
    pts = origin + np.outer(u_parts, u_hat)
    if np.any(obs.distance_lb(pts) <= 0):
        return None
    w_max = max_section_width(p)
    left, right = corridor_cross_section(obs, bounds, pts, np.tile(v_hat, (len(pts), 1)), w_max)
    if not (np.all(np.isfinite(left) & np.isfinite(right)) and np.all(left + right <= w_max)):
        return None
    return left, right


def _build(kind, count, spacing, origin, heading, left, right, ceiling, p, rng):
    """The obstacle with its free parameters fitted to the reference (module docstring), or
    None if the window hole does not fit."""
    common = dict(x=float(origin[0]), y=float(origin[1]),
                  yaw=float(np.arctan2(np.sin(heading), np.cos(heading))),
                  anchor=p["HIDDEN_ANCHOR"], height=float(ceiling),
                  thickness=p["HIDDEN_THICKNESS"])
    z_ref = origin[2]
    if kind == "window":
        w, h = p["WINDOW_HOLE_SIZE"]
        frame = p["WINDOW_FRAME"]
        l, r = float(left[0]), float(right[0])
        v_lo, v_hi = -r + frame + w / 2, l - frame - w / 2
        if v_lo > v_hi:
            return None
        v = v_hi if l >= r else v_lo                     # side with more room
        # hole altitude: the reference must not fit through it vertically
        dz = h / 2 - p["PASS_RADIUS"] + p["HIDDEN_BLOCK_MARGIN"]
        z_lo, z_hi = frame + h / 2, ceiling - frame - h / 2
        ranges = [(a, b) for a, b in ((z_lo, min(z_hi, z_ref - dz)), (max(z_lo, z_ref + dz), z_hi))
                  if a <= b]
        if not ranges:
            return None
        a, b = ranges[rng.integers(len(ranges))]
        return WindowWall(left=l, right=r, hole_width=w, hole_height=h, hole_offset=float(v),
                          hole_z=float(rng.uniform(a, b)), **common)
    if kind == "serpentine":
        # first baffle on the wall nearer to the reference: it always blocks it
        return Serpentine(left=left, right=right, gap=p["SERPENTINE_GAP"], spacing=spacing,
                          count=count, first_left=bool(left[0] <= right[0]), **common)
    low, high = p["VERTICAL_S_LOW_TOP"], p["VERTICAL_S_HIGH_BOTTOM"]
    return VerticalS(left=left, right=right, low_top=low, high_bottom=high, spacing=spacing,
                     count=count, first_low=bool(z_ref < (low + high) / 2), **common)


def _openings(ob):
    """(u, v, z) of the centre of every opening, one per part, in the obstacle frame [m]."""
    if isinstance(ob, WindowWall):
        return [(0.0, ob.hole_offset, ob.hole_z)]
    z_ref = None
    if isinstance(ob, Serpentine):
        return [(u, v, z_ref) for u, v in zip(ob.u_centers(), ob.gap_centers_v())]
    return [(u, 0.0, z) for u, z in zip(ob.u_centers(), ob.gap_centers_z())]


def _wall_ends(ob):
    """(u, v, z) points [m] in the obstacle frame, halfway into the penetration of every part
    end that is attached to a wall: they must lie inside a known wall."""
    a = ob.anchor / 2
    if isinstance(ob, WindowWall):
        return [(0.0, ob.left + a, ob.height / 2), (0.0, -(ob.right + a), ob.height / 2)]
    if isinstance(ob, Serpentine):
        return [(u, (l + a) if on_left else -(r + a), ob.height / 2)
                for u, l, r, on_left in zip(ob.u_centers(), ob.left, ob.right, ob.attached_left())]
    out = []
    for u, l, r, low in zip(ob.u_centers(), ob.left, ob.right, ob.is_low()):
        z = ob.low_top / 2 if low else (ob.high_bottom + ob.height) / 2
        out += [(u, l + a, z), (u, -(r + a), z)]
    return out


def _to_world(origin, heading, uvz):
    """Obstacle-frame points (k, 3) = (u, v, z) -> world points (k, 3)."""
    u_hat, v_hat = _frame(heading)
    uvz = np.atleast_2d(np.asarray(uvz, dtype=float))
    xy = origin[:2] + uvz[:, :1] * u_hat[:2] + uvz[:, 1:2] * v_hat[:2]
    return np.column_stack([xy, uvz[:, 2]])


def _local_parts(obs, lo, hi):
    """Known ConvexParts whose AABB intersects the box [lo, hi]."""
    return [part for part in obs.parts
            if np.all(part.aabb_max >= lo) and np.all(part.aabb_min <= hi)]


def _crosses(origin, heading, left, right, length, points):
    """(n,) bool: which points lie in the footprint of the obstacle, openings included."""
    u_hat, v_hat = _frame(heading)
    d = np.asarray(points, dtype=float)[:, :2] - origin[:2]
    u, v = d @ u_hat[:2], d @ v_hat[:2]
    return (np.abs(u) <= length / 2) & (v <= np.max(left)) & (v >= -np.max(right))


def _try_anchor(world, cand, tt, i, kind, count, spacing, placed, p, rng):
    """Build and check one obstacle at sample i. Returns a HiddenObstacle or a failure reason."""
    s, pts = cand["s"], cand["points"]
    origin, heading = pts[i], cand["heading"][i]
    obs = world.obstacle_set()
    ceiling = world.bounds[1, 2]
    rad = p["PASS_RADIUS"]
    length = footprint_length(kind, p, count, spacing)
    u_parts = (np.arange(count) - (count - 1) / 2) * spacing

    measured = _measure_parts(obs, world.bounds, origin, heading, u_parts, p)
    if measured is None:
        return "section"
    ob = _build(kind, count, spacing, origin, heading, *measured, ceiling, p, rng)
    if ob is None:
        return "hole_does_not_fit"
    parts = ob.convex_parts()

    # 1. blocks the reference, and only around the anchor
    d = ObstacleSet(parts).distance_lb(pts)
    hit = d < rad
    if not hit.any():
        return "not_blocking"
    near = np.abs(s - s[i]) <= length / 2 + p["HIDDEN_PASS_LEAD"]
    if np.any((hit | _crosses(origin, heading, *measured, length, pts)) & ~near):
        return "hits_reference_elsewhere"

    # 3. anchored in the known walls, outside every clearing
    if np.any(obs.distance_lb(_to_world(origin, heading, _wall_ends(ob))) >= 0):
        return "not_anchored"
    verts = np.vstack(parts)[:, :2]
    for wp in world.clearings():
        if np.min(np.linalg.norm(verts - wp.center[:2], axis=1)) < wp.clear_radius + p["CHECK_STEP"] / 2:
            return "in_clearing"

    # 2. passage: reference -> through every opening, crossing each part perpendicularly -> reference
    lead = length / 2 + p["HIDDEN_PASS_LEAD"]
    before = np.array([np.interp(s[i] - lead, s, pts[:, k]) for k in range(3)])
    after = np.array([np.interp(s[i] + lead, s, pts[:, k]) for k in range(3)])
    d_cross = p["HIDDEN_THICKNESS"] / 2 + rad + p["HIDDEN_BLOCK_MARGIN"]
    path_uvz = []
    for u, v, z in _openings(ob):
        z = origin[2] if z is None else z
        path_uvz += [(u - d_cross, v, z), (u + d_cross, v, z)]
    path = np.vstack([before, _to_world(origin, heading, path_uvz), after])
    lo, hi = path.min(axis=0) - rad - 1.0, path.max(axis=0) + rad + 1.0
    local = _local_parts(obs, lo, hi) + ObstacleSet(parts).parts
    for other in placed:
        local += ObstacleSet(other.obstacle.convex_parts()).parts
    local_set = ObstacleSet(local)
    if not all(is_segment_free(local_set, world.bounds, rad, a, b, p["CHECK_STEP"])
               for a, b in zip(path[:-1], path[1:])):
        return "no_passage"

    return HiddenObstacle(kind=kind, obstacle=ob, leg=int(cand["leg"][i]), s=float(s[i]),
                          t_in=float(tt[hit].min()), t_out=float(tt[hit].max()))


def place_hidden_obstacles(world, times, points, seed=None, p=None):
    """At most one hidden obstacle per leg along the reference (module docstring).

    world : the known World (its obstacle_set() is only read, never changed).
    times, points : the reference sampled densely, (n,) [s] and (n, 3) [m], e.g. from
        Trajectory.sample(); passed as arrays so this module does not import planning.
    seed : seed of the placement RNG, independent of the world RNG (default world.seed);
        the stream is default_rng([seed, 1]).
    p : parameters (default: the world's params, else the config).

    Returns (hidden, info): hidden is a list of HiddenObstacle (in leg order), info has
    "n_legs", "n_placed" and "failures" (counts per reason, over all tried anchors).
    """
    p = p if p is not None else (world.params or cfg.make_params())
    seed = world.seed if seed is None else seed
    rng = np.random.default_rng([0 if seed is None else int(seed), 1])
    s, pts, tt = arc_length_resample(points, p["HIDDEN_DS"], times)
    cand = sample_candidates(world, s, pts, p)
    n_legs = len(world.legs())

    anchors = {(kind, c, sp): valid_anchors(cand, footprint_length(kind, p, c, sp), p)
               for kind in KINDS for c, sp in variants(kind, p)}
    placed, failures = [], Counter()
    for leg in range(n_legs):
        in_leg = cand["leg"] == leg
        fits = [k for k in KINDS if any(np.any(anchors[(k, c, sp)] & in_leg)
                                        for c, sp in variants(k, p))]
        if not fits:
            failures["leg_without_room"] += 1
            continue
        result = None
        for kind in rng.permutation(fits):
            kind = str(kind)
            for c, sp in variants(kind, p):
                idx = np.flatnonzero(anchors[(kind, c, sp)] & in_leg)
                for i in rng.permutation(idx)[:p["HIDDEN_MAX_ATTEMPTS"]]:
                    out = _try_anchor(world, cand, tt, i, kind, c, sp, placed, p, rng)
                    if isinstance(out, str):
                        failures[out] += 1
                    else:
                        result = out
                        break
                if result is not None:
                    break
            if result is not None:
                break
        if result is None:
            failures["leg_all_failed"] += 1
        else:
            placed.append(result)
    return placed, {"n_legs": n_legs, "n_placed": len(placed), "failures": dict(failures)}


def reference_for_seed(world, seed, traj_path=None):
    """Reference Trajectory of a generated world, for the command-line tools.

    Loads traj_path, else planning/trajectories/seed_<seed>.npz if it exists, else plans the
    route with random.seed(0) (plan_route uses Python's global RNG). planning is imported here,
    not at module level, so the placement itself never depends on it.
    """
    import os
    import random

    from planning.rrt_star import plan_route
    from planning.trajectory import Trajectory, fit_trajectory

    path = traj_path or os.path.join("planning", "trajectories", f"seed_{seed}.npz")
    if os.path.exists(path):
        return Trajectory.load(path)
    if traj_path:
        raise FileNotFoundError(traj_path)
    random.seed(0)
    return fit_trajectory(world, plan_route(world)[0])[0]


def describe_hidden(hidden):
    """One text line per hidden obstacle: leg, type, parts, anchor and blocked time interval."""
    lines = []
    for h in hidden:
        extra = f", {h.obstacle.count} parts" if h.kind != "window" else ""
        lines.append(f"leg {h.leg}: {h.kind}{extra} at s = {h.s:.1f} m, blocks the reference "
                     f"for t in [{h.t_in:.1f}, {h.t_out:.1f}] s")
    return lines


def plot_hidden(ax, hidden, reference=None):
    """Draw hidden obstacles (red, labelled) and optionally the reference (n, 3) on a top view."""
    from matplotlib.patches import Polygon

    from world_generation.plot_world import footprint

    if reference is not None:
        ax.plot(reference[:, 0], reference[:, 1], "-", color="tab:green", lw=1.5,
                label="reference", zorder=4)
    for h in hidden:
        for part in h.obstacle.convex_parts():
            ax.add_patch(Polygon(footprint(part), closed=True, fc="tab:red", ec="darkred",
                                 alpha=0.85, zorder=6))
        ax.annotate(f"{h.kind} (leg {h.leg})", (h.obstacle.x, h.obstacle.y),
                    textcoords="offset points", xytext=(6, -12), fontsize=8, color="darkred",
                    weight="bold", zorder=7)
    ax.plot([], [], "s", color="tab:red", label="hidden obstacles")
    ax.legend(loc="upper left", fontsize=7, framealpha=0.9)
    return ax


if __name__ == "__main__":
    import argparse

    import matplotlib.pyplot as plt

    from world_generation.generators import generate_corridor_world
    from world_generation.plot_world import plot_topdown

    parser = argparse.ArgumentParser(description="Place the hidden obstacles of a world and plot them.")
    parser.add_argument("--seed", type=int, default=0, help="world seed")
    parser.add_argument("--traj", default=None,
                        help="trajectory .npz (default planning/trajectories/seed_<seed>.npz if it "
                             "exists, else the route is planned with random.seed(0))")
    parser.add_argument("--candidates", action="store_true",
                        help="also draw the step-1 verdicts along the trajectory")
    parser.add_argument("--out", default=None, help="save the figure here instead of showing it")
    args = parser.parse_args()

    world = generate_corridor_world(args.seed)
    traj = reference_for_seed(world, args.seed, args.traj)
    p = world.params
    t_dense, dense, _, _ = traj.sample()
    hidden, info = place_hidden_obstacles(world, t_dense, dense)

    print("\n".join(describe_hidden(hidden)))
    print(f"{info['n_placed']}/{info['n_legs']} legs with an obstacle; failures {info['failures']}")

    ax = plot_topdown(world)
    if args.candidates:
        s, pts = arc_length_resample(dense, p["HIDDEN_DS"])
        cand = sample_candidates(world, s, pts, p)
        ax.plot(pts[cand["ok"], 0], pts[cand["ok"], 1], ".", color="yellowgreen", ms=3,
                label="corridor sections (ok)", zorder=5)
    plot_hidden(ax, hidden, reference=dense)
    ax.set_title(f"seed {args.seed}: {info['n_placed']}/{info['n_legs']} hidden obstacles",
                 fontsize=9)
    if args.out:
        ax.figure.savefig(args.out, dpi=150, bbox_inches="tight")
        print("saved", args.out)
    else:
        plt.show()
