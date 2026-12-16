# World generation: implementation spec (v2, corridor generator)

Spec for Claude Code. Repo `drone_swarm_MPC`, branch `Ale`. Owner: Alessandro (world generation + global planner).

v2 replaces the layered generator of v1 with a corridor generator built from a random graph. Reference
prototype: `claude/corridor_proto.py` in the project docs (validated on 100 seeds). Reuse its logic, not its
structure: it is a single script with globals.

## 0. Context and scope

RO47005 (TU Delft) group project. 8 Crazyflie drones (CF2X) in `gym-pybullet-drones` fly as a rigid circular
formation (no rotation) from a start to a goal, visiting an ordered list of mandatory waypoints, then hover.

Pipeline (only step 1 is in scope here):

1. **World** (this task): arena, static obstacles (corridor walls), ordered waypoints, start/goal, initial drone positions.
2. Collision checker (next task, reuses `geometry.py` from this task).
3. RRT* for the formation centroid, one tree per leg between consecutive via points (next task).
4. Smoothing + time parametrization (later).
5. Per-drone references `c(t) + d_i`, tracked by a per-drone linear MPC (teammates, other branches).

Existing code to keep and extend:
- `world_generation/obstacles.py`: `Wall`, `Hoop`, both exposing `convex_parts()` (lists of world-frame vertices).
- `world_generation/obstacle_spawning.py`: `spawn_obstacle()` (convex hulls as static PyBullet bodies) and `ObstacleAviary`.

Do not touch: `gym-pybullet-drones/` (third party, gitignored), `tries/`, `mesh/`, other branches.

## 1. Frozen design decisions (ask before changing any of these)

1. **Planning for the centroid.** The global planner plans the formation centroid `c ∈ R^3`. Drone `i` follows
   `c + d_i` with `d_i = R_F [cos(2πi/N), sin(2πi/N), 0]`, fixed in the world frame.
2. **Sphere inflation.** The formation is enclosed in a sphere of radius `RHO = R_F + R_DRONE + DELTA` centered at `c`.
   `c` is free iff its distance to every obstacle convex part is `>= RHO` and `c` lies in the arena shrunk by `RHO`.
3. **Static world.** The other drones are handled by the MPC; they are not part of the world.
4. **Mandatory ordered waypoints with a reserved clearing.** A waypoint has a 3D center `w` and a clearing radius
   `r = WP_CLEAR`: the vertical cylinder of radius `r` around `w` (full arena height) is kept free of obstacles.
   The object that will later occupy the clearing (hoop, gate, landing pad, ...) is **not defined yet**; nothing in
   this task may depend on its shape. Start and goal have a clearing too (room for take-off and landing).
   Via points for the planner: `[start, w1, ..., wm, goal]`; legs are consecutive pairs.
   Waypoints progress along x (one per x-band) but are not aligned: consecutive via points differ in y by at least
   `WP_MIN_DY`.
5. **Corridor sizing.** Corridors are carved around the edges of a random planar graph with half-width
   `HALF_W = KAPPA_CORR * RHO + CARVE_RES * sqrt(2)/2`. The second term absorbs the carving discretization, so every
   wall box is at distance `>= KAPPA_CORR * RHO` from every graph edge.
6. **Distance to a convex part.** Use the conservative lower bound `d_lb(c) = max_k (a_k · c + b_k)` over the facet
   planes of the part's convex hull (unit normals, e.g. `scipy.spatial.ConvexHull(...).equations`).
   Properties: `d_lb <= true distance` outside, `= 0` on the boundary, `< 0` inside, and it is **1-Lipschitz**.
   All free-space checks use `d_lb`, so they are conservative (may reject free points, never accept colliding ones).
7. **Lipschitz rules.**
   - Segment: sample with step `Δ`; the segment is free if every sample has `d_lb >= RHO + Δ/2`.
   - Voxel: the voxel is free if `d_lb(center) >= RHO + (sqrt(3)/2) * voxel_size`.
8. **Arena:** `x ∈ [0, 24]`, `y ∈ [-7, 7]`, `z ∈ [0, 4]` m. The ceiling is virtual (planner/MPC only); PyBullet has
   only the floor. Corridor walls are full height (0 to 4 m).
9. **2.5D world in this task.** All walls are full height, so the free space is a vertical extrusion of a 2D map; the
   third dimension enters only through the waypoint altitudes. Trusses (obstacles that occupy part of the height)
   come later and will break this; code that exploits 2.5D must say so in its docstring.
10. **The generator graph is privileged information.** It is stored in `World.meta["graph"]` for plotting and for the
    evaluation baseline only. The planner must never read it.
11. **All parameters live in the config file** and are placeholders until the team decides (see §2).

## 2. Config: `world_generation/world_config.py`

All numbers live here (no magic numbers elsewhere). Mark the formation block with
`# TODO: move to the shared repo config once the team agrees on these values`.

```python
import numpy as np

# --- formation (placeholders) ---
N_DRONES = 8
R_F = 0.6            # [m] formation radius
R_DRONE = 0.065      # [m] cf2x.urdf collision cylinder r=0.06, h=0.025 -> enclosing sphere ~0.061
DELTA = 0.15         # [m] safety margin
D_MIN = 0.30         # [m] min inter-drone distance
TRACK_MARGIN = 0.10  # [m] allowance for tracking error between neighbours
RHO = R_F + R_DRONE + DELTA

# --- arena ---
ARENA_MIN = (0.0, -7.0, 0.0)
ARENA_MAX = (24.0, 7.0, 4.0)
DRONE_START_Z = 0.1           # [m] drones start on the ground, on their slots around the start centroid
Z_START_GOAL = 1.0            # [m] centroid altitude at start (after take-off) and goal

# --- via points ---
N_WAYPOINTS = 3               # intermediate waypoints (start and goal excluded)
WP_CLEAR = 2.0                # [m] reserved clearing radius around every via point
WP_MIN_DY = 2.0               # [m] min |dy| between consecutive via points (start -> w1 -> ... -> wm)
WP_Z_RANGE = (1.0, 3.0)       # [m] waypoint centroid altitude, uniform
REGION_MARGIN = 0.3           # [m] extra margin between a clearing and the arena bounds
START_REGION_DX = 2.0         # [m] start x in [x_min + WP_CLEAR + margin, + START_REGION_DX]; goal mirrored
WP_BAND_INSET = 4.0           # [m] waypoint x-bands span [x_lo + inset, x_hi - inset]
WP_SAMPLE_ATTEMPTS = 500

# --- graph and corridors ---
N_AUX = 7                     # auxiliary junction nodes (target; Poisson-disk may place fewer)
AUX_SAMPLE_ATTEMPTS = 5000
KAPPA_CORR = 1.5              # corridor clearance ratio
CARVE_RES = 0.1               # [m] carving grid resolution
HALF_W = KAPPA_CORR * RHO + CARVE_RES * np.sqrt(2) / 2   # [m] carved half-width
NODE_MIN_DIST = 2 * HALF_W + 1.0                          # [m] min distance between graph nodes
EDGE_NODE_CLEAR = HALF_W + 0.5                            # [m] edge clearance from non-endpoint aux nodes
T_WALL = 0.6                  # [m] min wall thickness between non-adjacent corridors
MIN_WALL_AREA = 0.5           # [m^2] wall blobs smaller than this are removed (made free)
MIN_ROUTES = 2                # edge-disjoint routes required per leg
KEEP_PROB = 0.25              # chance of keeping a removable edge during pruning (extra loops, dead ends)
MAX_TRIES = 300

# --- primitives ---
WALL_THICKNESS = 0.2          # [m] used by hand-made scenes
HOOP_THICKNESS = 0.10         # kept for the future waypoint objects
HOOP_DEPTH = 0.10

# --- checks ---
CHECK_STEP = 0.05             # [m] segment sampling step
SOLVABILITY_VOXEL = 0.2       # [m]
```

Add `check_config()` that raises `ValueError` with a clear message if:
- `2 R_F sin(pi/N_DRONES) < D_MIN + TRACK_MARGIN` (neighbouring slots too close);
- `WP_CLEAR < RHO` (a clearing must contain the formation at take-off/landing);
- `KAPPA_CORR <= 1`;
- `WP_Z_RANGE` or `Z_START_GOAL` is outside `[RHO, ceiling - RHO]`;
- the start/goal regions or the waypoint x-bands are empty (zero or negative width).

Call it from the generators and scenes, not at import time.

## 3. Primitives: extend `world_generation/obstacles.py`

- Add `Box(center, size, yaw=0.0)`: `center = (x, y, z)`, `size = (lx, ly, lz)`, any z range (needed later for
  trusses). `convex_parts()` returns one `(8, 3)` array.
- Rebuild `Wall` on top of `Box`. **Keep the constructor signature and the output of `vertices()` identical** to the
  current implementation (the `__main__` example must print the same array).
- `Hoop` (not used by the generator in this task, kept for the future waypoint objects): add
  - `@classmethod for_clearance(cls, x, y, z, rho, kappa, thickness, depth, yaw=0.0)` with
    `inner_radius = kappa * rho / cos(pi / N_SEGMENTS)`;
  - properties `usable_radius` (`inner_radius * cos(pi / N_SEGMENTS)`) and `outer_radius`;
  - `center()` → `(x, y, z)` and `normal()` → world unit vector of the crossing direction (local x rotated by yaw).
  Keep the existing local-frame convention (columns: crossing, lateral, height).
- Every obstacle exposes `aabb()` → `(min_xyz, max_xyz)` computed from its convex parts.
- Every obstacle exposes `to_dict()` / a `from_dict()` factory with its **constructor parameters** (not vertices),
  for serialization.

## 4. Geometry: `world_generation/geometry.py`

Pure functions and small classes, no PyBullet, so the RRT* collision checker can reuse them.

- `ConvexPart(vertices)`: stores vertices, hull facet equations (normalized `A`, `b`) and its AABB.
  Raise on degenerate (flat) hulls.
- `ObstacleSet(parts)`: stacks all parts; `distance_lb(points)` is vectorized: `(P, 3) -> (P,)`, min over parts of
  max over facets. Evaluate in chunks of points to bound memory (≈300 parts in a typical world). Leave a comment
  that an AABB prefilter / KD-tree will be added in the collision-checker task.
- `in_bounds(points, bounds, margin)`.
- `is_point_free(obstacle_set, bounds, rho, c)`.
- `is_segment_free(obstacle_set, bounds, rho, a, b, step=CHECK_STEP)` using the Lipschitz rule of §1.7.
- `segment_point_distance_2d(points, a, b)` and `segment_segment_distance_2d(a, b, c, d)` (non-crossing segments:
  min of the four endpoint-to-segment distances), used by the generator.

## 5. World: `world_generation/world.py`

```python
@dataclass
class Waypoint:
    center: np.ndarray          # (3,) centroid position [m], world frame
    clear_radius: float         # [m] radius of the reserved vertical cylinder

@dataclass
class World:
    bounds: np.ndarray          # (2, 3): [ARENA_MIN, ARENA_MAX]
    obstacles: list             # Box / Wall / ...
    waypoints: list[Waypoint]   # ordered, intermediate only
    start: Waypoint
    goal: Waypoint
    drone_starts: np.ndarray    # (N, 3)
    rho: float
    name: str                   # generator or scene name
    seed: int | None
    params: dict                # generator parameters actually used
    meta: dict                  # see §7.1 step 7
```

Methods and helpers:
- `all_convex_parts()`, `obstacle_set()` (cached `ObstacleSet`).
- `via_points()` → `(m + 2, 3)` array `[start, w1, ..., wm, goal]` (centers).
- `legs()` → list of `(a, b)` pairs of consecutive via points.
- `clearings()` → list of `Waypoint` in via-point order (start, waypoints, goal).
- `formation_offsets(n, r_f)` and `drone_starts_from_centroid(start, n, r_f, z)` (module-level functions).
- `to_dict()` / `from_dict()`, `save_json(path)` / `load_json(path)`. The JSON must rebuild the world exactly,
  `meta["graph"]` included.

## 6. Validation: `world_generation/validation.py`

`validate_world(world) -> list[str]` (empty list = valid). Checks:
1. Every obstacle AABB lies within the arena in x and y, with `z_min >= 0` and `z_max <= ceiling`.
2. Every via point is free (`d_lb >= RHO`) and inside the arena shrunk by `RHO`.
3. Clearings are empty: for each via point, sample its vertical axis from `z = 0` to the ceiling with step `Δ`;
   every sample must have `d_lb >= clear_radius + Δ/2` (Lipschitz, so no obstacle part comes within
   `clear_radius` of the axis).
4. Clearings do not overlap: xy distance between any two via points `>= r_i + r_j`.
5. `drone_starts`: inside the arena, pairwise distance `>= D_MIN`, each drone sphere (`R_DRONE`) free of obstacles,
   all inside the start clearing.

`check_solvable(world, voxel=SOLVABILITY_VOXEL, fill_clearings=True) -> dict` (solvability oracle):
- 3D occupancy grid over the arena; a voxel is free by the Lipschitz rule (§1.7).
- With `fill_clearings=True`, for each leg the clearings of all **other** via points count as solid cylinders: a voxel
  is also blocked if its xy distance to another via point is `< r + RHO + (sqrt(3)/2) * voxel`. This proves the leg
  stays solvable whatever object is later placed in those clearings.
- For each leg: connect each endpoint to any free voxel within 2 voxels using `is_segment_free`, then BFS
  (26-connected) between the two.
- Return a per-leg result (`True` = path found). The grid is conservative, so `True` proves the leg is solvable;
  `False` means "not proven". Generators reject worlds with any `False` leg.
- Performance: the grid has ~170k voxels; evaluate `d_lb` vectorized in chunks. No 2.5D shortcut here, the oracle
  must stay valid when trusses arrive.

## 7. Generators

### 7.1 `world_generation/generators.py`: `generate_corridor_world(seed, n_waypoints=N_WAYPOINTS, require_blocked_leg=True, max_tries=MAX_TRIES, n_trusses=0, **overrides) -> World`

Deterministic: one `rng = np.random.default_rng(seed)` drives everything, including retries. All graph work is 2D (xy);
z is added at the end. `x_lo, x_hi, y_lo, y_hi` = arena xy bounds shrunk by `WP_CLEAR + REGION_MARGIN`.

For each try:

1. **Nodes.**
   - start: x uniform in `[x_lo, x_lo + START_REGION_DX]`, y uniform in `[y_lo, y_hi]`;
     goal: x uniform in `[x_hi - START_REGION_DX, x_hi]`, y uniform in `[y_lo, y_hi]`.
   - waypoints: split `[x_lo + WP_BAND_INSET, x_hi - WP_BAND_INSET]` into `n_waypoints` equal x-bands, one waypoint
     per band in order; y uniform in `[y_lo, y_hi]`. Rejection (up to `WP_SAMPLE_ATTEMPTS`, else new try):
     `|y - y_prev| >= WP_MIN_DY` (`y_prev` = start for the first waypoint) and distance to every node placed so far
     `>= max(NODE_MIN_DIST, 2 * WP_CLEAR + T_WALL)`.
   - aux nodes: uniform in the arena xy shrunk by `HALF_W + REGION_MARGIN`, Poisson-disk with `NODE_MIN_DIST`, until
     `N_AUX` nodes or `AUX_SAMPLE_ATTEMPTS` attempts (fewer nodes are fine).
   - via nodes = start, waypoints, goal.
2. **Candidate edges** from `scipy.spatial.Delaunay` (planar, so corridors only meet at nodes), then filter:
   1. node clearance: the edge must stay `>= WP_CLEAR + HALF_W` from every non-endpoint via node and
      `>= EDGE_NODE_CLEAR` from every non-endpoint aux node. The first rule is what guarantees that an object placed
      in a clearing cannot touch the corridors of other legs;
   2. small triangles: for every Delaunay triangle with inradius `< HALF_W + T_WALL / 2`, drop its longest edge
      (such a triangle would be carved solid: a loop without a wall island inside);
   3. non-adjacent clash: visit the remaining edges in random order and keep an edge only if its distance to every
      already kept edge with no shared endpoint is `>= 2 * HALF_W + T_WALL`.
3. **Pruning.** `routes(E, leg)` = number of edge-disjoint paths between the leg endpoints in the graph with all
   other via nodes removed (unit-capacity max flow with `scipy.sparse.csgraph.maximum_flow`, both directions
   capacity 1). If any leg has `routes < MIN_ROUTES` on the filtered graph, new try. Otherwise visit the edges in
   random order; with probability `KEEP_PROB` keep the edge; else remove it if every leg still has
   `routes >= MIN_ROUTES`. Dead ends and disconnected leftovers are kept on purpose (distractors).
4. **Carving** on a 2D grid with resolution `CARVE_RES` over the arena xy: a cell is free if its center is within
   `HALF_W` of any edge or within `WP_CLEAR + CARVE_RES * sqrt(2)/2` of any via node; otherwise it is wall. Remove
   8-connected wall components with area `< MIN_WALL_AREA` (this only adds free space).
5. **Loop check (Euler).** `cycle_rank = |E| - |V_used| + n_components` (graph restricted to nodes with at least one
   edge). `n_islands` = 8-connected wall components that do not touch the arena border. If
   `n_islands != cycle_rank`, some loop has no wall inside (the two routes would be the same corridor): new try.
6. **Walls.** Greedy maximal-rectangle cover of the wall cells (scan rows, extend each run downwards as far as
   possible). Each rectangle becomes `Box(center, size=(lx, ly, ceiling), yaw=0)` with its exact cell extent, so the
   guarantee of §1.5 holds. Expect 170–340 boxes.
7. **World.** Via point altitudes: start and goal at `Z_START_GOAL`, waypoints uniform in `WP_Z_RANGE`.
   `drone_starts` on the slots around the start at `DRONE_START_Z`. `meta`:
   - `graph`: `{"nodes": (V, 2), "edges": [(a, b), ...], "via_nodes": [...]}` (privileged, §1.10);
   - `routes_per_leg`, `cycle_rank`, `n_islands`, `n_boxes`, `tries`;
   - `blocked_legs`: per leg, `True` if the straight segment between the two via points is NOT free. This is what
     makes the global planner necessary compared to an MPC that chases the via points in a straight line (baseline);
   - `graph_leg_length_xy`: per leg, shortest path length on the graph (other via nodes removed,
     `scipy.sparse.csgraph.dijkstra`). The optimal path cuts corners, so this is an upper bound on its xy length:
     the evaluation can report `cost_RRT* / graph_leg_length`.
8. **Accept** if `validate_world` is empty, `check_solvable(fill_clearings=True)` is all `True` and (if
   `require_blocked_leg`) at least one leg is blocked. Otherwise new try. After `max_tries`, raise `RuntimeError`
   with the reason counts of the failed tries (sampling, routes, Euler, validation, oracle, no blocked leg).

`n_trusses > 0` raises `NotImplementedError` (stub for later: boxes that occupy part of the height inside corridors,
never inside clearings, rejected if `check_solvable` fails).

Prototype reference numbers (100 seeds, this config, 2D C-space check instead of the 3D oracle): all seeds succeed,
tries median 31 / p95 129 / max 175, boxes 168–337 (median 269).

Guarantees to state in docstrings (and later in the report): (a) every graph edge is at distance `>= KAPPA_CORR * RHO`
from every wall, so the graph itself is a feasible centroid path before trusses; (b) any object contained in a
clearing stays `>= KAPPA_CORR * RHO` from the corridors of the other legs; (c) every leg has `>= MIN_ROUTES`
edge-disjoint routes, and the Euler check makes every graph loop enclose a wall island, so the routes lie in
different homotopy classes. (c) relies on `T_WALL` preventing corridor merges; `check_solvable` remains the actual
verification.

### 7.2 `world_generation/scenes.py`: `make_scene(name) -> World`

Hand-made scenes for report figures and baselines, in the v2 arena. All must pass `validate_world`.
Start `(3, 0, Z_START_GOAL)`, goal `(21, 0, Z_START_GOAL)` unless stated.
- `"open"`: no obstacles, no waypoints (MPC sanity check).
- `"single_waypoint"`: one waypoint at `(12, 0, 2.0)`, no obstacles.
- `"u_trap"`: full-height U of walls around the straight line, open towards the start (back wall at `x = 14`,
  `y ∈ [-3, 3]`; side walls at `y = ±3` from `x = 10` to `x = 14`). No waypoints. Local-minimum trap for the
  MPC-only baseline.
- `"slalom"`: 4 full-height walls alternating from the left and right arena edges, each covering ~60 % of the width,
  at `x = 6, 10, 14, 18`. No waypoints.

## 8. Spawning: update `world_generation/obstacle_spawning.py`

- `ObstacleAviary(world, **kwargs)`: **set `self.world` before calling `super().__init__`**, because
  `BaseAviary.__init__` calls `_housekeeping()`, which calls `_addObstacles()`. Pass
  `initial_xyzs=world.drone_starts`, `num_drones=len(world.drone_starts)`, `obstacles=True`.
- `_addObstacles()`: spawn every obstacle with the existing `spawn_obstacle()` (one static body per box is fine for
  ~300 boxes; if loading is slow, batch them into one multi-body, but measure first). With GUI on, draw debug lines
  for the clearings (circle at the via point altitude plus the vertical axis) and number the via points
  (`p.addUserDebugLine`, `p.addUserDebugText`). Do not draw the generator graph.
- Make `world_generation` a package (`__init__.py`), switch to package imports and remove the `sys.path` hack;
  run as `python -m world_generation.obstacle_spawning --scene u_trap` or `--seed 0`. The demo shows the drones on the
  ground for ~20 s.

## 9. Plotting: `world_generation/plot_world.py`

- `plot_topdown(world, ax, show_inflation=True, show_graph=False, show_cfree=False)`: arena bounds, walls,
  clearings (dotted circles), numbered via points, start/goal with the formation circle (`R_F`) and the `RHO`
  circle (dashed). `show_graph` overlays `meta["graph"]` (debug only); `show_cfree` shades the 2D free space of the
  centroid (2.5D shortcut, say so in the docstring). Equal aspect.
- `plot_3d(world, ax)`: convex parts as `Poly3DCollection` (hull faces), via points, clearings as wire cylinders.
- CLI: `python -m world_generation.plot_world --seed 0 --out results/world_seed0.png`, `--scene u_trap`,
  `--gallery 9` (grid of 9 seeds, top view).

## 10. Tests: `tests/test_world_generation.py` (pytest)

- Geometry: exact distance from a box along a face normal; for a point near an edge, `d_lb <= true distance`;
  Lipschitz check on random point pairs; 2D segment distances against brute force.
- `Hoop.for_clearance(...).usable_radius == kappa * rho`.
- `Wall` refactor: the `__main__` example returns exactly the previous vertices (hardcode the expected array).
- Determinism: same seed → identical `to_dict()`; different seeds → different worlds.
- Seeds 0–49:
  - generation succeeds, `validate_world` is empty, `check_solvable(fill_clearings=True)` is all `True`,
    at least one leg is blocked;
  - corridor guarantee: points sampled every 5 cm on every graph edge have `d_lb >= KAPPA_CORR * RHO - 1e-9`;
  - clearing guarantee: every edge not incident to via node `j` has xy distance `>= WP_CLEAR + HALF_W` from it;
  - `routes_per_leg >= MIN_ROUTES` for every leg and `n_islands == cycle_rank`;
  - waypoint x strictly increasing along the via-point order, `|dy| >= WP_MIN_DY` between consecutive via points
    from start to the last waypoint.
- Every scene validates.
- JSON round trip: `load_json(save_json(w)).to_dict() == w.to_dict()`.

## 11. Working agreement

- Implement in this order. **Stop after each step**, summarise what changed, show the test output, and wait for confirmation:
  1. config + primitives + geometry + their tests;
  2. world + validation + solvability oracle;
  3. corridor generator + scenes;
  4. spawning + plotting.
- Python >= 3.12; only numpy, scipy, matplotlib, pybullet (already dependencies of gym-pybullet-drones). No new
  dependencies (no networkx, no shapely).
- Code, comments and docstrings in English; docstrings state units and frames.
- Do not commit or push. Do not modify `gym-pybullet-drones/`, `tries/`, `mesh/`.
- If something in §1 looks inconsistent with the code, ask instead of changing it.

## 12. Out of scope (next tasks)

RRT* per leg (with explicit connection attempts to the exact leg endpoint, no goal tolerance), collision checker with
AABB prefilter, smoothing and time parametrization, reference interface `reference(t) -> (pos, vel)` for the MPC,
waypoint objects (hoops or other, placed inside the clearings), trusses.
