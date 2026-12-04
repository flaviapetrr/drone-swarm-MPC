"""Random corridor world generator (spec §7.1).

A random planar graph is drawn in the arena xy plane: its nodes are the via points
(start, waypoints, goal) plus a few auxiliary junctions. Corridors of half-width HALF_W
are carved around its edges and circular clearings around the via points; everything
else becomes full-height wall boxes.

This generator is 2.5D: all walls are full height, so all graph work and carving happen in
xy, and z only enters through the via point altitudes.

Guarantees (before trusses):
(a) every graph edge is at distance >= KAPPA_CORR * OBSTACLE_INFLATION from every wall, so the
    graph itself is a feasible centroid path;
(b) any object contained in a clearing stays >= KAPPA_CORR * OBSTACLE_INFLATION from the
    corridors of the other legs (edges keep WP_CLEAR + HALF_W from non-endpoint via nodes);
(c) every leg has >= MIN_ROUTES edge-disjoint routes avoiding the other via points, and the
    Euler check makes every graph loop enclose a wall island, so the routes lie in different
    homotopy classes. (c) relies on T_WALL preventing corridor merges; check_solvable remains
    the actual verification.

Units: metres. Frame: world frame (x forward, y left, z up).
"""

from collections import Counter

import numpy as np
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra, maximum_flow
from scipy.spatial import Delaunay

from world_generation import world_config as cfg
from world_generation.geometry import (is_segment_free, segment_point_distance_2d,
                                       segment_segment_distance_2d)
from world_generation.obstacles import Box
from world_generation.validation import check_solvable, validate_world
from world_generation.world import Waypoint, World, drone_starts_from_centroid

_EIGHT = np.ones((3, 3), dtype=bool)   # 8-connectivity structure for 2D labelling


class _Reject(Exception):
    """A try failed; `reason` is used for the statistics of RuntimeError."""

    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


# ---------------------------------------------------------------- 1. nodes

def sample_nodes(rng, p, n_waypoints):
    """Sample graph nodes in xy. Returns (nodes (V, 2), via_nodes).

    Node order: 0 = start, 1..m = waypoints (in visiting order), m + 1 = goal, then the
    auxiliary nodes. via_nodes = [0, 1, ..., m + 1]. Raises _Reject("sampling").
    """
    lo, hi = np.array(p["ARENA_MIN"][:2]), np.array(p["ARENA_MAX"][:2])
    margin = p["WP_CLEAR"] + p["REGION_MARGIN"]
    (x_lo, y_lo), (x_hi, y_hi) = lo + margin, hi - margin
    dx = p["START_REGION_DX"]

    start = np.array([rng.uniform(x_lo, x_lo + dx), rng.uniform(y_lo, y_hi)])
    goal = np.array([rng.uniform(x_hi - dx, x_hi), rng.uniform(y_lo, y_hi)])
    nodes = [start, goal]   # goal moved to the end of the via nodes below

    # Waypoints: one per x-band, in order; not aligned with the previous via point
    wp_min_dist = max(p["NODE_MIN_DIST"], 2 * p["WP_CLEAR"] + p["T_WALL"])
    bands = np.linspace(x_lo + p["WP_BAND_INSET"], x_hi - p["WP_BAND_INSET"], n_waypoints + 1)
    waypoints = []
    for i in range(n_waypoints):
        prev = waypoints[-1] if waypoints else start
        for _ in range(p["WP_SAMPLE_ATTEMPTS"]):
            q = np.array([rng.uniform(bands[i], bands[i + 1]), rng.uniform(y_lo, y_hi)])
            if abs(q[1] - prev[1]) < p["WP_MIN_DY"]:
                continue
            if min(np.linalg.norm(q - r) for r in nodes + waypoints) >= wp_min_dist:
                waypoints.append(q)
                break
        else:
            raise _Reject("sampling")
    via = [start, *waypoints, goal]

    # Auxiliary junctions: Poisson-disk sampling
    aux_lo = lo + p["HALF_W"] + p["REGION_MARGIN"]
    aux_hi = hi - p["HALF_W"] - p["REGION_MARGIN"]
    aux = []
    for _ in range(p["AUX_SAMPLE_ATTEMPTS"]):
        if len(aux) >= p["N_AUX"]:
            break
        q = rng.uniform(aux_lo, aux_hi)
        if min(np.linalg.norm(q - r) for r in via + aux) >= p["NODE_MIN_DIST"]:
            aux.append(q)

    return np.array(via + aux), list(range(len(via)))


# ---------------------------------------------------------------- 2. candidate edges

def candidate_edges(nodes, via_nodes, rng, p):
    """Delaunay edges filtered by node clearance, small triangles and non-adjacent clashes.

    Returns a sorted list of (a, b) with a < b.
    """
    tri = Delaunay(nodes)
    edges = {tuple(sorted((int(s[i]), int(s[(i + 1) % 3])))) for s in tri.simplices for i in range(3)}
    is_via = np.isin(np.arange(len(nodes)), via_nodes)

    # 2.1 node clearance
    keep = set()
    for a, b in edges:
        others = np.setdiff1d(np.arange(len(nodes)), [a, b])
        need = np.where(is_via[others], p["WP_CLEAR"] + p["HALF_W"], p["EDGE_NODE_CLEAR"])
        if np.all(segment_point_distance_2d(nodes[others], nodes[a], nodes[b]) >= need):
            keep.add((a, b))

    # 2.2 small triangles would be carved solid (a loop with no wall island): drop longest edge
    for s in tri.simplices:
        pts = nodes[s]
        lengths = [np.linalg.norm(pts[(i + 1) % 3] - pts[(i + 2) % 3]) for i in range(3)]
        u, v = pts[1] - pts[0], pts[2] - pts[0]
        area = 0.5 * abs(u[0] * v[1] - u[1] * v[0])
        if 2 * area / sum(lengths) < p["HALF_W"] + p["T_WALL"] / 2:
            i = int(np.argmax(lengths))
            keep.discard(tuple(sorted((int(s[(i + 1) % 3]), int(s[(i + 2) % 3])))))

    # 2.3 non-adjacent edges must leave a wall of T_WALL between their corridors
    keep = sorted(keep)
    min_gap = 2 * p["HALF_W"] + p["T_WALL"]
    chosen = []
    for k in rng.permutation(len(keep)):
        a, b = keep[k]
        if all(len({a, b, c, d}) < 4 or
               segment_segment_distance_2d(nodes[a], nodes[b], nodes[c], nodes[d]) >= min_gap
               for c, d in chosen):
            chosen.append((a, b))
    return sorted(chosen)


# ---------------------------------------------------------------- 3. routes and pruning

def leg_routes(n_nodes, edges, a, b, blocked):
    """Number of edge-disjoint a-b paths that avoid the `blocked` nodes (unit-capacity max flow)."""
    cap = np.zeros((n_nodes, n_nodes), dtype=np.int32)
    for u, v in edges:
        if u not in blocked and v not in blocked:
            cap[u, v] = cap[v, u] = 1
    return int(maximum_flow(csr_matrix(cap), a, b).flow_value)


def routes_per_leg(n_nodes, edges, via_nodes):
    """leg_routes for every leg, with all the other via nodes blocked."""
    via = set(via_nodes)
    return [leg_routes(n_nodes, edges, a, b, via - {a, b})
            for a, b in zip(via_nodes[:-1], via_nodes[1:])]


def prune_edges(n_nodes, edges, via_nodes, rng, p):
    """Remove edges in random order while every leg keeps >= MIN_ROUTES routes.

    A removable edge is kept with probability KEEP_PROB (extra loops). Dead ends and
    disconnected leftovers are kept on purpose (distractors for the planner).
    Raises _Reject("routes") if the unpruned graph already lacks routes.
    """
    def ok(es):
        return min(routes_per_leg(n_nodes, es, via_nodes)) >= p["MIN_ROUTES"]

    if not ok(edges):
        raise _Reject("routes")
    kept = list(edges)
    for k in rng.permutation(len(edges)):
        if rng.random() < p["KEEP_PROB"]:
            continue
        trial = [e for e in kept if e != edges[k]]
        if ok(trial):
            kept = trial
    return kept


# ---------------------------------------------------------------- 4-6. carving, Euler, boxes

def carve(nodes, edges, via_nodes, p):
    """Occupancy grid in xy (True = wall), shape (nx, ny), cell size CARVE_RES.

    A cell is free if its centre is within HALF_W of an edge or within
    WP_CLEAR + CARVE_RES * sqrt(2)/2 + CHECK_STEP/2 of a via node. The last term is the
    Lipschitz margin used by validate_world on the clearing axis (d >= r + step/2): without
    it, walls carved exactly at distance WP_CLEAR would fail the check. Wall components (8-connected) smaller
    than MIN_WALL_AREA are removed (made free).
    """
    res = p["CARVE_RES"]
    lo, hi = np.array(p["ARENA_MIN"][:2]), np.array(p["ARENA_MAX"][:2])
    nx, ny = np.round((hi - lo) / res).astype(int)
    xs = lo[0] + (np.arange(nx) + 0.5) * res
    ys = lo[1] + (np.arange(ny) + 0.5) * res
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    cells = np.column_stack([X.ravel(), Y.ravel()])

    free = np.zeros(len(cells), dtype=bool)
    for a, b in edges:
        free |= segment_point_distance_2d(cells, nodes[a], nodes[b]) <= p["HALF_W"]
    r_clear = p["WP_CLEAR"] + res * np.sqrt(2) / 2 + p["CHECK_STEP"] / 2
    for i in via_nodes:
        free |= np.linalg.norm(cells - nodes[i], axis=1) <= r_clear
    occ = ~free.reshape(nx, ny)

    labels, n = ndimage.label(occ, structure=_EIGHT)
    if n:
        areas = ndimage.sum(occ, labels, np.arange(1, n + 1)) * res * res
        small = np.flatnonzero(areas < p["MIN_WALL_AREA"]) + 1
        occ[np.isin(labels, small)] = False
    return occ


def count_islands(occ):
    """Wall components (8-connected) that do not touch the arena border."""
    labels, n = ndimage.label(occ, structure=_EIGHT)
    border = np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])
    return n - len(set(border.tolist()) - {0})


def cycle_rank(n_nodes, edges):
    """|E| - |V_used| + number of components, on the nodes with at least one edge."""
    used = sorted({u for e in edges for u in e})
    if not used:
        return 0
    index = {u: i for i, u in enumerate(used)}
    adj = np.zeros((len(used), len(used)))
    for a, b in edges:
        adj[index[a], index[b]] = 1
    n_comp = connected_components(csr_matrix(adj), directed=False)[0]
    return len(edges) - len(used) + n_comp


def greedy_rectangles(occ):
    """Greedy maximal-rectangle cover of the True cells: list of (i0, j0, i1, j1), exclusive.

    Rows are scanned in order; each run of wall cells is extended downwards as far as possible.
    """
    occ = occ.copy()
    rects = []
    ni, nj = occ.shape
    for i in range(ni):
        j = 0
        while j < nj:
            if not occ[i, j]:
                j += 1
                continue
            j1 = j
            while j1 < nj and occ[i, j1]:
                j1 += 1
            i1 = i + 1
            while i1 < ni and occ[i1, j:j1].all():
                i1 += 1
            occ[i:i1, j:j1] = False
            rects.append((i, j, i1, j1))
            j = j1
    return rects


def rectangles_to_boxes(rects, p):
    """Full-height Boxes with the exact cell extent of each rectangle."""
    res = p["CARVE_RES"]
    x0, y0, z0 = p["ARENA_MIN"]
    z1 = p["ARENA_MAX"][2]
    boxes = []
    for i0, j0, i1, j1 in rects:
        boxes.append(Box(center=(x0 + (i0 + i1) / 2 * res, y0 + (j0 + j1) / 2 * res, (z0 + z1) / 2),
                         size=((i1 - i0) * res, (j1 - j0) * res, z1 - z0)))
    return boxes


# ---------------------------------------------------------------- 7. metadata

def graph_leg_lengths(nodes, edges, via_nodes):
    """Shortest xy path length on the graph for each leg, other via nodes removed [m]."""
    n = len(nodes)
    via = set(via_nodes)
    lengths = []
    for a, b in zip(via_nodes[:-1], via_nodes[1:]):
        w = np.zeros((n, n))
        for u, v in edges:
            if (u in via - {a, b}) or (v in via - {a, b}):
                continue
            w[u, v] = w[v, u] = np.linalg.norm(nodes[u] - nodes[v])
        lengths.append(float(dijkstra(csr_matrix(w), directed=False, indices=a)[b]))
    return lengths


# ---------------------------------------------------------------- generator

def generate_corridor_world(seed, n_waypoints=None, require_blocked_leg=True, max_tries=None,
                            n_trusses=0, **overrides):
    """Random corridor world (deterministic in seed). See the module docstring for guarantees.

    Parameters
    ----------
    seed : int
        Seed of the single numpy Generator that drives everything, retries included.
    n_waypoints : int, optional
        Intermediate waypoints (default N_WAYPOINTS).
    require_blocked_leg : bool
        Reject worlds where every straight leg is already free (the global planner
        would not be needed).
    max_tries : int, optional
        Default MAX_TRIES.
    n_trusses : int
        Partial-height obstacles inside corridors: not implemented yet.
    **overrides
        Any UPPER_CASE parameter of world_config (derived ones are recomputed).

    Raises RuntimeError with the reason counts of the failed tries after max_tries.
    """
    if n_trusses > 0:
        raise NotImplementedError("Trusses are not implemented yet.")
    p = cfg.make_params(**overrides)
    if n_waypoints is not None:
        p["N_WAYPOINTS"] = n_waypoints
    if max_tries is not None:
        p["MAX_TRIES"] = max_tries
    cfg.check_config(p)

    rng = np.random.default_rng(seed)
    failures = Counter()
    for attempt in range(1, p["MAX_TRIES"] + 1):
        try:
            world = _try_once(rng, p, require_blocked_leg)
        except _Reject as reject:
            failures[reject.reason] += 1
            continue
        world.seed = seed
        world.meta["tries"] = attempt
        world.meta["failures"] = dict(failures)
        return world
    raise RuntimeError(f"No valid corridor world for seed {seed} after {p['MAX_TRIES']} tries: "
                       f"{dict(failures)}")


def _try_once(rng, p, require_blocked_leg):
    """One generation attempt: a World, or _Reject with the reason."""
    n_wp = p["N_WAYPOINTS"]

    # 1-3. graph
    nodes, via_nodes = sample_nodes(rng, p, n_wp)
    edges = candidate_edges(nodes, via_nodes, rng, p)
    edges = prune_edges(len(nodes), edges, via_nodes, rng, p)

    # 4-5. carving and Euler check
    occ = carve(nodes, edges, via_nodes, p)
    rank, islands = cycle_rank(len(nodes), edges), count_islands(occ)
    if rank != islands:
        raise _Reject("euler")

    # 6-7. boxes and world
    boxes = rectangles_to_boxes(greedy_rectangles(occ), p)
    z_wp = rng.uniform(*p["WP_Z_RANGE"], size=n_wp)
    z_via = np.concatenate([[p["Z_START_GOAL"]], z_wp, [p["Z_START_GOAL"]]])
    centers = np.column_stack([nodes[via_nodes], z_via])
    clear = p["WP_CLEAR"]
    world = World(
        bounds=np.array([p["ARENA_MIN"], p["ARENA_MAX"]], dtype=float),
        obstacles=boxes,
        waypoints=[Waypoint(c, clear) for c in centers[1:-1]],
        start=Waypoint(centers[0], clear),
        goal=Waypoint(centers[-1], clear),
        drone_starts=drone_starts_from_centroid(centers[0], p["N_DRONES"], p["R_F"],
                                                p["DRONE_START_Z"]),
        inflation=p["OBSTACLE_INFLATION"],
        name="corridor",
        params={k: v for k, v in p.items()},
    )

    obs = world.obstacle_set()
    blocked = [not is_segment_free(obs, world.bounds, world.inflation, a, b, p["CHECK_STEP"])
               for a, b in world.legs()]
    world.meta = {
        "graph": {"nodes": nodes, "edges": list(edges), "via_nodes": list(via_nodes)},
        "routes_per_leg": routes_per_leg(len(nodes), edges, via_nodes),
        "cycle_rank": rank,
        "n_islands": islands,
        "n_boxes": len(boxes),
        "blocked_legs": blocked,
        "graph_leg_length_xy": graph_leg_lengths(nodes, edges, via_nodes),
    }

    # 8. acceptance (cheapest checks first)
    if require_blocked_leg and not any(blocked):
        raise _Reject("no_blocked_leg")
    if validate_world(world, step=p["CHECK_STEP"]):
        raise _Reject("validation")
    if not check_solvable(world, voxel=p["SOLVABILITY_VOXEL"], fill_clearings=True)["solvable"]:
        raise _Reject("oracle")
    return world
