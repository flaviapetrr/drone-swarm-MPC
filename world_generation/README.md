# world_generation

Builds the static world the drone swarm flies through: arena, obstacles, ordered waypoints,
start/goal. It also provides the geometry used to decide whether a position of the formation is
free. Full design: [`docs/SPEC_world_generation.md`](../docs/SPEC_world_generation.md).

Units are metres and radians. The frame is the gym-pybullet-drones world frame
(x forward, y left, z up, ground at z = 0).

## Status

| Step (spec §11) | Content | State |
|---|---|---|
| 1 | config, primitives, geometry, tests | done |
| 2 | world, validation, solvability oracle | done |
| 3 | corridor generator, hand-made scenes | done |
| 4 | PyBullet spawning, plotting | done |
| hidden obstacles | obstacles in the corridors, unknown to the planner (branch `hidden-obstacles`) | in progress: shapes and candidate positions done, placement next |

`world_generation` is a package. Run everything from the repo root, with the venv python:

```
python -m world_generation.plot_world --seed 0                 # top view in a window
python -m world_generation.plot_world --seed 0 --out results/world_seed0.png
python -m world_generation.plot_world --seed 0 --graph --cfree # debug overlays
python -m world_generation.plot_world --seed 0 --3d
python -m world_generation.plot_world --scene u_trap
python -m world_generation.plot_world --gallery 9 --out results/gallery.png
python -m world_generation.obstacle_spawning --seed 0          # PyBullet GUI, 20 s
python -m world_generation.obstacle_spawning --scene slalom
```

In Python:

```python
from world_generation.generators import generate_corridor_world
from world_generation.scenes import make_scene
world = generate_corridor_world(seed=0)      # or make_scene("u_trap")
world.legs()                                 # [(a, b), ...] for the planner
world.obstacle_set().distance_lb(points)     # distances for the collision checker
```

## Files

| File | Purpose |
|---|---|
| `world_config.py` | Every number used by the world generation, plus `check_config()` |
| `obstacles.py` | Parametric obstacles (`Box`, `Wall`, `Hoop`, and the hidden `WindowWall`, `Serpentine`, `VerticalS`) described as lists of convex parts |
| `geometry.py` | Distance to obstacles and free-space checks for the formation centroid |
| `world.py` | `World` and `Waypoint` dataclasses, formation slot helpers, JSON save/load |
| `validation.py` | `validate_world()` (invariants) and `check_solvable()` (3D solvability oracle) |
| `generators.py` | `generate_corridor_world(seed)`: random corridor world |
| `scenes.py` | `make_scene(name)`: hand-made scenes for figures and baselines |
| `plot_world.py` | `plot_topdown()`, `plot_3d()`, `plot_gallery()` and the CLI |
| `obstacle_spawning.py` | `ObstacleAviary(world, ...)`: a gym-pybullet-drones env with the world's obstacles and drone starts |
| `hidden_obstacles.py` | Where hidden obstacles may go along the reference trajectory (placement: in progress) |

## The key idea: plan for one sphere

The planner does not plan 8 drones. It plans the **formation centroid** `c`. Drone `i` flies at
`c + d_i`, where `d_i` is a fixed slot on a circle of radius `R_F`. The whole formation fits in a
sphere of radius

```
OBSTACLE_INFLATION = R_F + R_DRONE + DELTA   (0.6 + 0.065 + 0.15 = 0.815 m with the placeholders)
```

Equivalently, **every obstacle is inflated by `OBSTACLE_INFLATION`** (this is what accounts for
the size of the drones) and `c` is treated as a point. To change the inflation, change
`DELTA` (safety margin), `R_DRONE` or `R_F` in the config.

So `c` is **free** iff it is at least `OBSTACLE_INFLATION` from every obstacle and from the arena walls, floor and
ceiling. Every check in `geometry.py` answers this one question.

## `world_config.py`

Holds the formation, arena, via-point, corridor-graph and check parameters. All values are
placeholders until the team agrees (the formation block is marked with a TODO).

`check_config()` raises `ValueError` if:
- neighbouring formation slots are closer than `D_MIN + TRACK_MARGIN`;
- the waypoint clearing `WP_CLEAR` cannot contain the formation (`< OBSTACLE_INFLATION`);
- `KAPPA_CORR <= 1` (corridors would be no wider than the formation);
- a centroid altitude is outside `[OBSTACLE_INFLATION, ceiling - OBSTACLE_INFLATION]`;
- the start/goal regions or the waypoint x-bands are empty.

Generators and scenes call it. It does not run at import time.

`make_params(**overrides)` returns every parameter as a dict, with overrides applied and the
derived values (`OBSTACLE_INFLATION`, `HALF_W`, `NODE_MIN_DIST`, `EDGE_NODE_CLEAR`) recomputed.
`check_config(params)` checks such a dict. The generator uses both, so
`generate_corridor_world(0, KAPPA_CORR=2.0)` works.

## `obstacles.py`

Every obstacle exposes:
- `convex_parts()`: a list of `(k, 3)` world-frame vertex arrays. This single representation feeds
  PyBullet collision shapes, the planner and the MPC;
- `aabb()`: an axis-aligned bounding box `(min_xyz, max_xyz)`;
- `to_dict()` / `from_dict()`: constructor parameters, not vertices, for JSON. `obstacle_from_dict()`
  rebuilds an obstacle of any type.

| Class | Description |
|---|---|
| `Box(center, size, yaw)` | Box anywhere in space, rotated about z only. One convex part |
| `Wall(x, y, length, thickness, height, yaw)` | `Box` standing on the ground |
| `Hoop(x, y, z, inner_radius, thickness, depth, yaw)` | Octagonal ring on a pole (8 ring segments + pole). Not used by the generator yet; kept for future waypoint objects |
| `WindowWall`, `Serpentine`, `VerticalS` | Hidden corridor obstacles, made of `Box`es: see [Hidden corridor obstacles](#hidden-corridor-obstacles-in-progress) |

`Hoop.for_clearance(x, y, z, inflation, kappa, ...)` sizes the hoop so that its usable opening radius
(the circle inscribed in the octagon) is exactly `kappa * inflation`.

## `geometry.py`

Pure numpy/scipy, with no PyBullet, so the RRT* collision checker can reuse it.

### Conservative distance `d_lb`

The distance `d_lb(c)` from a point to a convex part depends on the kind of part:
- **Box** (any yaw): the **exact** signed distance. In the box frame, with
  `g = |c_local| - half_size`, it is `‖max(g, 0)‖` outside and `max(g)` (negative) inside.
  `ConvexPart` recognises boxes automatically (6 faces in 3 orthogonal, antiparallel pairs).
- **Any other convex part** (for example the hoop segments): the plane bound
  `max_k (a_k · c + b_k)` over the facet planes (unit outward normals).

| Property (both kinds) | Consequence |
|---|---|
| `d_lb <= true distance` outside | It never overestimates free space. A check may reject a free point but never accepts a colliding one |
| `= 0` on the boundary, `< 0` inside | The sign tells inside from outside |
| 1-Lipschitz: `\|d_lb(p) - d_lb(q)\| <= \|p - q\|` | A segment can be checked from finitely many samples (see below) |

The plane bound is exact along a face normal but underestimates near edges and corners, by up to
√2. For example, a point 0.5 m off a box edge in both directions has true distance 0.707 m, while
the plane bound gives 0.5 m. Corridor worlds have hundreds of boxes whose corners form staircases
around the clearings and along the corridors. With the plane bound no generated world could be
validated: on seed 0 the true distance to the nearest wall was 2.004 m, but the bound was
1.446 m. Boxes therefore use the exact formula. This deviates from spec §1.6 and was agreed on
2026-12-04.

### API

| Function / class | What it does |
|---|---|
| `ConvexPart(vertices)` | Convex hull of the vertices: unit facet planes `A`, `b`, the AABB and, for boxes, the box frame (`box`). Raises `ValueError` on flat (zero-volume) parts. Coplanar triangulated facets are merged, so a box has 6 planes |
| `ObstacleSet(parts)` | All parts of a world stacked together, with boxes and general parts kept separate. `distance_lb(points)` maps `(P, 3)` to `(P,)`, the distance to the closest part. It is vectorized and evaluates points in chunks to bound memory. Returns `+inf` for an empty set |
| `in_bounds(points, bounds, margin)` | Whether each point lies inside the arena shrunk by `margin` |
| `is_point_free(obs, bounds, inflation, c)` | `d_lb(c) >= inflation` and `c` inside the arena shrunk by `inflation` |
| `is_segment_free(obs, bounds, inflation, a, b, step)` | Whether the sphere can move from `a` to `b` (Lipschitz rule below) |
| `segment_point_distance_2d(points, a, b)` | 2D distance from points to a segment (used by the generator) |
| `segment_segment_distance_2d(a, b, c, d)` | 2D distance between two **non-crossing** segments (planar graph edges) |

### Why sampling a segment is enough (Lipschitz rule)

Sample the segment with spacing `Δ <= step` (`CHECK_STEP = 5 cm`). Every point of the segment is
within `Δ/2` of a sample. Because `d_lb` is 1-Lipschitz, requiring

```
d_lb(sample) >= OBSTACLE_INFLATION + Δ/2   at every sample
```

guarantees `d_lb >= OBSTACLE_INFLATION` along the **whole** segment, not just at the samples. The arena shrunk by
`OBSTACLE_INFLATION` is convex, so the bounds only need checking at the two endpoints. `Δ` is the actual sample
spacing, which is always `<= step`.

### Performance note

`ObstacleSet.distance_lb` evaluates every part (about 550 in a corridor world). The solvability
oracle already uses an AABB prefilter (see below). A general prefilter / KD-tree for
`distance_lb` will be added in the collision-checker task.

## `world.py`

`Waypoint(center, clear_radius)` is a via point plus its **clearing**: a vertical cylinder of
radius `clear_radius` (full arena height) that is kept free of obstacles. The object that will later
occupy it (hoop, gate, pad, ...) is not defined yet.

`World` holds `bounds`, `obstacles`, `waypoints` (intermediate only, in order), `start`, `goal`,
`drone_starts (N, 3)`, `inflation`, `name`, `seed`, `params` and `meta`.

| Method / function | What it gives |
|---|---|
| `clearings()` | `[start, w1, ..., wm, goal]` as `Waypoint`s |
| `via_points()` | Their centres, `(m + 2, 3)` |
| `legs()` | Consecutive pairs `(a, b)`, one per leg the planner must fly |
| `all_convex_parts()`, `obstacle_set()` | All parts, and a cached `ObstacleSet` (obstacles are immutable after the first call) |
| `to_dict()` / `from_dict()`, `save_json()` / `load_json()` | Exact round trip, `meta["graph"]` included |
| `formation_offsets(n, r_f)` | Slot offsets `d_i` (fixed in the world frame) |
| `drone_starts_from_centroid(start, n, r_f, z)` | Drones on their slots around the start, on the ground |

`meta["graph"]` (written by the generator in step 3) is **privileged**: it is for plotting and
evaluation only, and the planner must never read it.

## `validation.py`

`validate_world(world)` returns a list of problems (empty means valid):
1. every obstacle lies inside the arena, between the floor and the ceiling;
2. every via point is free and at least `inflation` from the arena bounds;
3. clearings are empty: `d_lb >= r + Δ/2` along each via point's vertical axis (Lipschitz rule);
4. clearings do not overlap (xy distance `>= r_i + r_j`);
5. drone starts are inside the arena, at least `D_MIN` apart, not touching obstacles, and inside the
   start clearing.

`check_solvable(world, voxel=0.2, fill_clearings=True)` is the **solvability oracle**:
- It builds a 3D voxel grid (about 360k voxels with the 36 × 20 × 4 m arena). A voxel is free if
  `d_lb(centre) >= inflation + (√3/2)·voxel`, which makes the whole voxel safe by the Lipschitz rule.
- With `fill_clearings=True`, for each leg the clearings of the *other* via points count as solid
  cylinders. A leg that passes the check stays solvable whatever object is later placed there.
- Each leg endpoint connects to nearby free voxels with `is_segment_free`. The leg is solvable if
  both endpoints reach the same 26-connected component.
- It returns `{"legs": [bool, ...], "solvable": bool}`. `True` is a proof; `False` means "not proven".
- It is fully 3D (no 2.5D shortcut), so it stays valid once partial-height obstacles (trusses)
  arrive. A test checks that the formation can fly over a 1.5 m wall.
- AABB prefilter: each part is evaluated only on the voxels inside its AABB grown by the
  threshold. Further away the true distance already exceeds the threshold, so the answer stays
  safe. The mask is identical to the full evaluation, and the oracle runs in about 0.1 s instead of
  about 3 s.

## `generators.py`: corridor world

`generate_corridor_world(seed, n_waypoints=3, require_blocked_leg=True, max_tries=300, n_trusses=0, **overrides)`

A single `rng = default_rng(seed)` drives everything, retries included, so the same seed always
gives the same world. All graph work is 2D (2.5D world). Each try runs these steps:

1. **Nodes**:
   - start in a strip on the left, goal in a strip on the right;
   - one waypoint per x-band, in order, with `|dy| >= WP_MIN_DY` from the previous via point;
   - up to `N_AUX` auxiliary junctions (Poisson-disk).
2. **Edges**: Delaunay triangulation, then three filters:
   - edges must keep clear of the nodes they don't connect (`WP_CLEAR + HALF_W` from via nodes);
   - the longest edge of every triangle too small to leave a wall inside is dropped;
   - non-adjacent corridors must keep a wall of at least `T_WALL` between them.
3. **Pruning**: random edge removal while every leg keeps `>= MIN_ROUTES` edge-disjoint routes
   that avoid the other via points (unit max flow). Each removable edge is kept with probability
   `KEEP_PROB`.
3b. **Completion** (`complete_graph`): every corridor must lead somewhere and no space is
   wasted.
   - Isolated pieces are connected to the main graph, or removed.
   - Each dead end is connected to the nearest node with a valid edge, or removed.
   - Aux nodes left without edges are dropped.
   - **Fill nodes** are added at the point where the wall is thickest, inside the aux region
     (not on the arena border). A fill node is kept only if it gets at least 2 edges.
     This repeats until no wall is thicker than `MAX_WALL_THICKNESS`, or `MAX_FILL_ATTEMPTS`
     runs out.

   Every new edge passes the same filters as the Delaunay edges, plus a no-crossing test, and
   must keep the Euler check. Carving is incremental: a candidate edge only re-carves the cells
   around it.
4. **Carving** on a 10 cm grid. A cell is free if it lies within `HALF_W` of an edge, or within
   `WP_CLEAR + CARVE_RES·√2/2 + CHECK_STEP/2` of a via point. The last term is the validation's
   Lipschitz margin, an addition to the spec. Tiny wall blobs are removed.
5. **Euler check**: the number of wall islands must equal the cycle rank of the graph, so every
   loop encloses a wall. **Wasted wall check**: the share of the arena covered by wall farther
   than `MAX_WALL_THICKNESS` from any free cell must be at most `MAX_WASTED_FRACTION` (10%).
6. **Walls**: a greedy rectangle cover becomes full-height `Box`es (400–650 per world).
7. **World**:
   - waypoint altitudes are uniform in `WP_Z_RANGE`;
   - drones start on the ground around the start;
   - `meta` holds `graph` (privileged), `routes_per_leg`, `cycle_rank`, `n_islands`, `n_boxes`,
     `blocked_legs` (the straight leg is not free), `graph_leg_length_xy` (shortest graph path per
     leg, an upper bound for evaluating RRT*), `tries` and `failures`.
8. **Accept** only if:
   - `validate_world` is empty;
   - `check_solvable(fill_clearings=True)` is all `True`;
   - at least one leg is blocked.

   Otherwise retry. After `max_tries` it raises `RuntimeError` with the failure counts.

Guarantees, before trusses:
- **(a)** every graph edge is `>= KAPPA_CORR · inflation` from every wall;
- **(b)** an object inside a clearing stays `>= KAPPA_CORR · inflation` from the other legs'
  corridors;
- **(c)** every leg has `>= MIN_ROUTES` routes in different homotopy classes;
- **(d)** there are no dead ends and no isolated corridors, and wasted wall is at most 10% of the
  arena.

Seeds 0–49 all succeed (arena 36 × 20 m, 3 waypoints, 15 auxiliary nodes):

| Metric | Min | Median | p95 | Max |
|---|---|---|---|---|
| Tries | 1 | 1 | 3.5 | 4 |
| Boxes | 524 | 601 | 667 | 716 |
| Wasted wall (% of the arena) | 0 | 4.5 | 8 | 9 |
| Fill nodes | 2 | 4 | 6 | 8 |
| Graph path length start → goal [m] | 38 | 56 | 68 | 81 |
| Blocked legs (out of 4) | 1 | 3 | 4 | 4 |

A world takes 0.8 s to generate (median), and at most 1.7 s.

The default went from 4 to 3 waypoints on 2026-12-12, for the hidden obstacles: with 4 waypoints
the clearings covered about 45% of the reference trajectory, and the short legs left no room
for an obstacle plus the approach before it. Branch `planning` keeps the 4-waypoint worlds. With
4 waypoints the same seeds gave: tries median 2 (max 16), 494–684 boxes, graph path 44–86 m,
2–5 blocked legs out of 5, 1.5 s per world.

Before the completion step, wasted
wall averaged 17% of the arena (up to 26%), with solid blocks up to 10 m thick; seeds that had
dead ends kept them as distractors. With the earlier 24 × 14 m arena
(3 waypoints, 7 auxiliary nodes) a world needed a median of 31 tries and had about 270 boxes; the
maze was much simpler, with essentially two routes per leg.

Trusses (`n_trusses > 0`) raise `NotImplementedError` for now.

## `scenes.py`: hand-made scenes

`make_scene(name)` places everything relative to the config arena: start and goal on the mid-line,
3 m from the x ends, at `Z_START_GOAL` (currently `(3, 0, 1)` and `(33, 0, 1)`). Every scene passes validation and
the oracle.

| Name | Content |
|---|---|
| `open` | No obstacles, no waypoints (MPC sanity check) |
| `single_waypoint` | One waypoint at the arena centre, z = 2 m |
| `u_trap` | U of walls open towards the start (back wall at the arena centre, sides at y = ±3, 4 m deep). Local-minimum trap for the MPC-only baseline |
| `slalom` | 4 walls evenly spaced between start and goal, alternating from the left and right edges, each covering 60 % of the width |

`corridor_window()` (not in `make_scene`, it returns `(world, hidden)`): a 20 m straight corridor
carved like the generated ones, start and goal at its ends, and a hidden `WindowWall` in the
middle with a 1 × 1 m hole to the left of and above the straight reference. Test scene for the
MPC; view it with `python tries/show_corridor_window.py [--3d | --pybullet]`.

## `plot_world.py`

`plot_topdown(world, ax=None, show_inflation=True, show_graph=False, show_cfree=False)` draws:
- the arena, with one polygon per convex part (grey on the ground, translucent blue if floating);
- the clearings (dotted orange circles);
- the via points, numbered `S, 1..m, G`, with their altitude;
- at start and goal, the formation circle (`R_F`, solid) and the inflation circle (dashed), plus
  the drone start positions.

`show_graph` overlays the generator graph (debug only, privileged). `show_cfree` shades in green
where the centroid is free. This is a 2.5D shortcut: it uses one horizontal slice at mid-height, so
it is exact only with full-height obstacles.

`plot_3d(world)` draws the convex parts (tops dark, sides light), the via points and the clearings
as wire cylinders. `plot_gallery(seeds)` puts the top views of several seeds in a grid.

## `obstacle_spawning.py`

`ObstacleAviary(world, **kwargs)` is a `CtrlAviary` with these settings:
- `initial_xyzs = world.drone_starts`, `num_drones = len(world.drone_starts)`, `obstacles=True`;
- `self.world` is set before `super().__init__`, because the parent calls `_addObstacles()` from
  its constructor;
- every obstacle is spawned with `spawn_obstacle()`, one static body per convex part;
- with the GUI on, each clearing is drawn as a circle at the via point altitude plus its vertical
  axis, and the via points are labelled. The generator graph is not drawn.

PyBullet has only the floor: the arena walls and ceiling are virtual. Spawning a corridor world
(about 550–650 boxes) takes under 1 s and stepping stays fast, so batching into a single multi-body is not
needed.

## Hidden corridor obstacles (in progress)

Obstacles placed inside the corridors, **on the reference trajectory**, and **unknown to the
global planner**: they are added after the trajectory is planned, so the MPC must deviate locally.
`World.obstacle_set()` keeps containing only the known obstacles. They are physical in PyBullet
from t = 0. Sizes are in the hidden-obstacle block of `world_config.py` (placeholders, openings of
1 m for one drone).

| Class | Shape |
|---|---|
| `WindowWall` | wall closing the corridor with one rectangular hole (default 1 × 1 m) |
| `Serpentine` | baffles attached alternately to the left and right walls, each leaving a 1 m gap: a horizontal S |
| `VerticalS` | full-width bars alternating low (0 → 2.2 m) and high (1.6 m → ceiling): a vertical S. The ceiling is virtual, so the gap above a low bar exists only if the MPC respects it |

All three share the frame of `CorridorObstacle`: anchor `(x, y)` on the corridor at floor level,
`yaw` along the corridor, `u` along it, `v` across it (+ = left), `z` up. `left`/`right` are the
distances to the wall faces and `anchor` (5 cm) is how far the parts go into the walls, so no slit
is left.

Placement rules agreed so far: at most one obstacle per leg; the type is random among those that
fit; at least `HIDDEN_APPROACH` = 3 m of trajectory from the previous waypoint to the obstacle;
serpentine and vertical S with 3 parts if they fit, otherwise 2; a world is accepted even if some
legs get no obstacle.

`hidden_obstacles.py` (step 1, done) finds where an obstacle may go. It measures the corridor
cross-section on the known walls, perpendicular to the trajectory (ray marching on `distance_lb`).
A point is a candidate if it is outside the clearings, has a physical wall on both sides, and the
width is that of a normal corridor (junctions and open areas are rejected). The generator graph
is not used: the corridors are made of short edges with many junctions, so graph-straight stretches
were too short. On seeds 0–4 the window fits in 95% of the legs, a 3-part serpentine / vertical S
in 35% and a 2-part one in 85%.

```
python -m world_generation.hidden_obstacles --seed 0     # plot of the candidate positions
```

Next: choose the obstacle per leg, fit its parameters to the trajectory (hole away from it,
first baffle on its side, first bar at its altitude), check that it blocks the reference and
leaves a passage, then save world + trajectory + hidden obstacles together.

## Tests

```
.\gym-pybullet-drones\.venv\Scripts\python.exe -m pytest
```

Run from the repo root. `pytest.ini` puts the root on the path. `tests/test_world_generation.py`
covers:
- `check_config` failures;
- `Wall` vertices unchanged after the `Box` refactor;
- `Hoop.for_clearance` usable radius;
- obstacle dict round trips;
- exact distances for axis-aligned and rotated boxes;
- `d_lb <=` true distance for general parts;
- the Lipschitz property;
- chunked evaluation;
- point and segment checks, including conservativeness on fine sampling;
- 2D segment distances against brute force;
- formation slots, via points and legs, JSON round trip including `meta["graph"]`;
- each `validate_world` failure;
- the oracle on an open world, a wall with no gap, a wall with a narrow gap and a wall with a wide
  gap, a partial-height wall, and the `fill_clearings` effect (a leg whose only passage is another
  waypoint's clearing);
- generator determinism, JSON round trip and bad arguments;
- **seeds 0–49** (marked `slow`): valid, solvable, a blocked leg, guarantees (a), (b), (c) and (d),
  waypoints ordered in x and not aligned;
- every scene is valid and solvable, and `u_trap` blocks the straight line;
- smoke tests: plots run, and `ObstacleAviary` (PyBullet DIRECT) spawns one body per part with the
  drones at their slots.

The full suite takes about 2 minutes. The step 1–2 tests use a fixed 24 × 14 × 4 m test arena,
so they do not depend on the config arena. To skip the 50 seeds, run `pytest -m "not slow"`.
