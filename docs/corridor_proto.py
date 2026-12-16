"""Quick prototype of the free-graph corridor generator (option B).

Not production code: it measures box count, checks the clearance guarantee
and plots a few seeds. Units: metres, world frame (x forward, y left, z up).
"""
import sys
import numpy as np
from scipy.spatial import Delaunay
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import minimum_spanning_tree, maximum_flow, connected_components
from scipy import ndimage
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle

# ---- parameters (placeholders) ----
RHO = 0.6 + 0.065 + 0.15          # formation bounding sphere [m]
ARENA = np.array([[0.0, -7.0], [24.0, 7.0]])  # xy bounds [m]
H = 0.1                           # carving grid resolution [m]
KAPPA_CORR = 1.5                  # corridor clearance ratio
HALF_W = KAPPA_CORR * RHO + H * np.sqrt(2) / 2   # carved half-width, includes discretisation margin
WP_CLEAR = 2.0                    # reserved free radius around each waypoint [m]
WP_MIN_DY = 2.0                   # min |dy| between consecutive via points [m]
N_WP = 3                          # intermediate waypoints (start/goal excluded)
N_AUX = 7                         # auxiliary junction nodes
NODE_MIN_DIST = 2 * HALF_W + 1.0  # Poisson-disk distance between nodes [m]
EDGE_NODE_CLEAR = HALF_W + 0.5    # an edge must stay this far from non-endpoint nodes
KEEP_PROB = 0.25                  # chance of keeping a removable edge (extra loops / dead ends)
T_WALL = 0.6                      # min wall thickness between non-adjacent corridors [m]
MIN_WALL_AREA = 0.5              # wall blobs smaller than this [m^2] are removed (made free)


def seg_dist(p, a, b):
    """Distance from points p (P,2) to segment ab."""
    ab = b - a
    t = np.clip(((p - a) @ ab) / (ab @ ab), 0.0, 1.0)
    return np.linalg.norm(p - (a + t[:, None] * ab), axis=1)


def sample_nodes(rng):
    lo, hi = ARENA[0] + WP_CLEAR + 0.3, ARENA[1] - WP_CLEAR - 0.3
    start = np.array([rng.uniform(lo[0], lo[0] + 2.0), rng.uniform(lo[1], hi[1])])
    goal = np.array([rng.uniform(hi[0] - 2.0, hi[0]), rng.uniform(lo[1], hi[1])])
    nodes = [start, goal]
    # waypoints in x-bands so that the ordered sequence progresses along x
    bands = np.linspace(lo[0] + 4, hi[0] - 4, N_WP + 1)
    for i in range(N_WP):
        for _ in range(500):
            p = np.array([rng.uniform(bands[i], bands[i + 1]), rng.uniform(lo[1], hi[1])])
            prev = nodes[0] if i == 0 else nodes[-1]
            if abs(p[1] - prev[1]) < WP_MIN_DY:
                continue
            if min(np.linalg.norm(p - q) for q in nodes) >= max(NODE_MIN_DIST, 2 * WP_CLEAR + T_WALL):
                nodes.append(p)
                break
        else:
            return None
    lo_a, hi_a = ARENA[0] + HALF_W + 0.3, ARENA[1] - HALF_W - 0.3
    tries = 0
    while len(nodes) < 2 + N_WP + N_AUX and tries < 5000:
        tries += 1
        p = rng.uniform(lo_a, hi_a)
        if min(np.linalg.norm(p - q) for q in nodes) >= NODE_MIN_DIST:
            nodes.append(p)
    order = [0] + list(range(2, 2 + N_WP)) + [1]   # via-point sequence: start, wp1..wpm, goal
    return np.array(nodes), order


def build_graph(nodes, rng, wp_idx=()):
    tri = Delaunay(nodes)
    cand = set()
    for s in tri.simplices:
        for i in range(3):
            a, b = sorted((s[i], s[(i + 1) % 3]))
            cand.add((a, b))
    keep = set()
    for a, b in cand:
        others = np.delete(np.arange(len(nodes)), [a, b])
        need = np.where(np.isin(others, list(wp_idx)), WP_CLEAR + HALF_W, EDGE_NODE_CLEAR)
        if np.all(seg_dist(nodes[others], nodes[a], nodes[b]) >= need):
            keep.add((a, b))
    # a triangle whose inradius is too small would be carved solid: no wall island, fake loop.
    # Drop its longest edge.
    for s in tri.simplices:
        P = nodes[s]
        L = [np.linalg.norm(P[(i + 1) % 3] - P[(i + 2) % 3]) for i in range(3)]
        u, v = P[1] - P[0], P[2] - P[0]; area = 0.5 * abs(u[0] * v[1] - u[1] * v[0])
        if 2 * area / sum(L) < HALF_W + T_WALL / 2:
            i = int(np.argmax(L))
            keep.discard(tuple(sorted((s[(i + 1) % 3], s[(i + 2) % 3]))))
    # non-adjacent edges must leave a wall of at least T_WALL between their corridors
    keep = sorted(keep)
    order = rng.permutation(len(keep))
    chosen = []
    for k in order:
        a, b = keep[k]
        clash = False
        for c, d in chosen:
            if len({a, b, c, d}) < 4:
                continue
            dmin = min(seg_dist(nodes[[a, b]], nodes[c], nodes[d]).min(),
                       seg_dist(nodes[[c, d]], nodes[a], nodes[b]).min())
            if dmin < 2 * HALF_W + T_WALL:
                clash = True
                break
        if not clash:
            chosen.append((a, b))
    return sorted(chosen)


def count_islands(occ):
    """Wall components that do not touch the arena border (8-connected)."""
    lab, n = ndimage.label(occ, structure=np.ones((3, 3)))
    border = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))) - {0}
    return n - len(border)


def prune_graph(nodes, edges, order, rng, min_routes=2, keep_prob=0.0):
    """Remove edges in random order while every leg keeps >= min_routes edge-disjoint routes
    that avoid the other waypoints. keep_prob > 0 keeps extra loops (denser maze)."""
    wp = set(order)
    legs = list(zip(order[:-1], order[1:]))
    ok = lambda E: all(leg_flow(len(nodes), E, a, b, wp - {a, b}) >= min_routes for a, b in legs)
    if not ok(edges):
        return None
    E = list(edges)
    for e in [edges[i] for i in rng.permutation(len(edges))]:
        if rng.random() < keep_prob:
            continue
        trial = [f for f in E if f != e]
        if ok(trial):
            E = trial
    # drop isolated dead ends that no leg uses? keep them: dead ends are good RRT* distractors
    return E


def leg_flow(n, edges, a, b, blocked):
    """Number of edge-disjoint paths a->b avoiding the 'blocked' nodes (other waypoints)."""
    cap = np.zeros((n, n), dtype=np.int32)
    for u, v in edges:
        if u in blocked or v in blocked:
            continue
        cap[u, v] = cap[v, u] = 1
    return maximum_flow(csr_matrix(cap), a, b).flow_value


def carve(nodes, edges, wp_idx):
    xs = np.arange(ARENA[0, 0] + H / 2, ARENA[1, 0], H)
    ys = np.arange(ARENA[0, 1] + H / 2, ARENA[1, 1], H)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    P = np.stack([X.ravel(), Y.ravel()], axis=1)
    free = np.zeros(len(P), bool)
    for a, b in edges:
        free |= seg_dist(P, nodes[a], nodes[b]) <= HALF_W
    for i in wp_idx:
        free |= np.linalg.norm(P - nodes[i], axis=1) <= WP_CLEAR + H * np.sqrt(2) / 2
    occ = ~free.reshape(X.shape)
    # remove tiny wall blobs (they only add free space, so solvability is preserved)
    lab, nlab = ndimage.label(occ)
    sizes = ndimage.sum(occ, lab, range(1, nlab + 1)) * H * H
    for k, s in enumerate(sizes, start=1):
        if s < MIN_WALL_AREA:
            occ[lab == k] = False
    return occ, xs, ys


def greedy_rectangles(occ):
    """Greedy maximal-rectangle cover of an occupancy grid -> list of (i0, j0, i1, j1) (exclusive)."""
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


def check_cspace(occ, nodes, order):
    """2D C-space check (walls are full height): erode free space by RHO, test each leg."""
    dist = ndimage.distance_transform_edt(~occ) * H      # distance to nearest wall cell centre
    cfree = dist >= RHO + H * np.sqrt(2) / 2            # conservative w.r.t. cell extent
    # arena boundary inflation
    ni, nj = occ.shape
    ii, jj = np.meshgrid(np.arange(ni), np.arange(nj), indexing="ij")
    x = ARENA[0, 0] + (ii + 0.5) * H
    y = ARENA[0, 1] + (jj + 0.5) * H
    cfree &= (x >= ARENA[0, 0] + RHO) & (x <= ARENA[1, 0] - RHO)
    cfree &= (y >= ARENA[0, 1] + RHO) & (y <= ARENA[1, 1] - RHO)
    lab, _ = ndimage.label(cfree, structure=np.ones((3, 3)))
    idx = lambda p: (int((p[0] - ARENA[0, 0]) / H), int((p[1] - ARENA[0, 1]) / H))
    ok = []
    for a, b in zip(order[:-1], order[1:]):
        la, lb = lab[idx(nodes[a])], lab[idx(nodes[b])]
        ok.append(bool(la and la == lb))
    return ok, cfree


def generate(seed, max_tries=300):
    rng = np.random.default_rng(seed)
    for t in range(max_tries):
        s = sample_nodes(rng)
        if s is None:
            continue
        nodes, order = s
        edges = prune_graph(nodes, build_graph(nodes, rng, order), order, rng, keep_prob=KEEP_PROB)
        if edges is None:      # full triangulation already lacks 2 routes for some leg
            continue
        wp = set(order)
        flows = [int(leg_flow(len(nodes), edges, a, b, wp - {a, b})) for a, b in zip(order[:-1], order[1:])]
        occ, xs, ys = carve(nodes, edges, order)
        # Euler: cycle rank of the graph must equal the number of wall islands, otherwise some loop is fake
        used = sorted({u for e in edges for u in e})
        adj = np.zeros((len(nodes), len(nodes)))
        for a, b in edges:
            adj[a, b] = 1
        n_comp = connected_components(csr_matrix(adj[np.ix_(used, used)]), directed=False)[0]
        cycle_rank = len(edges) - len(used) + n_comp
        if count_islands(occ) != cycle_rank:
            continue
        return dict(nodes=nodes, order=order, edges=edges, occ=occ, flows=flows, tries=t + 1)
    raise RuntimeError("no world")


def plot(world, ax, cfree=None):
    occ = world["occ"]
    rects = greedy_rectangles(occ)
    if cfree is not None:
        ax.imshow(cfree.T, origin="lower", extent=[*ARENA[:, 0], *ARENA[:, 1]], cmap="Greens", alpha=0.25)
    for i0, j0, i1, j1 in rects:
        ax.add_patch(Rectangle((ARENA[0, 0] + i0 * H, ARENA[0, 1] + j0 * H), (i1 - i0) * H, (j1 - j0) * H,
                               fc="0.35", ec="0.15", lw=0.2))
    n = world["nodes"]
    for a, b in world["edges"]:
        ax.plot(*n[[a, b]].T, "--", c="tab:blue", lw=0.8)
    labels = ["S"] + [f"W{j}" for j in range(1, N_WP + 1)] + ["G"]
    for k, i in enumerate(world["order"]):
        ax.add_patch(Circle(n[i], WP_CLEAR, fill=False, ec="tab:orange", ls=":"))
        ax.text(*n[i], labels[k], ha="center", va="center", fontsize=8, weight="bold", color="tab:red")
    ax.set_xlim(*ARENA[:, 0]); ax.set_ylim(*ARENA[:, 1]); ax.set_aspect("equal")
    ax.set_title(f"boxes={len(rects)}  flows={world['flows']}  tries={world['tries']}", fontsize=8)
    return len(rects)


if __name__ == "__main__":
    seeds = range(int(sys.argv[1]) if len(sys.argv) > 1 else 50)
    counts, legs_ok = [], []
    for s in seeds:
        w = generate(s)
        ok, _ = check_cspace(w["occ"], w["nodes"], w["order"])
        legs_ok.append(all(ok))
        counts.append(len(greedy_rectangles(w["occ"])))
    print(f"seeds={len(counts)}  boxes: min={min(counts)} median={int(np.median(counts))} max={max(counts)}")
    print(f"all legs connected in 2D C-space: {sum(legs_ok)}/{len(legs_ok)}")
    fig, axs = plt.subplots(2, 2, figsize=(14, 9))
    for ax, s in zip(axs.ravel(), range(4)):
        w = generate(s)
        _, cfree = check_cspace(w["occ"], w["nodes"], w["order"])
        plot(w, ax, cfree)
    fig.tight_layout()
    fig.savefig("gallery.png", dpi=110)
