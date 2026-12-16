# World generation: implementation spec

Spec for Claude Code. Repo `drone_swarm_MPC`, branch `Ale`. Owner: Alessandro (world generation + global planner).

## 0. Context and scope

RO47005 (TU Delft) group project. 8 Crazyflie drones (CF2X) in `gym-pybullet-drones` fly as a rigid circular
formation (no rotation) from a start to a goal, passing through mandatory hoop gates, then hover.

Pipeline (only step 1 is in scope here):

1. **World** (this task): arena, static obstacles, ordered gates, start/goal, initial drone positions.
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
4. **Mandatory ordered gates.** A gate is a hoop with a center `h` and a unit crossing normal `n`. The centroid must
   follow the straight segment from `p_in = h - L n` to `p_out = h + L n`, with `L = GATE_STANDOFF = depth/2 + RHO`.
   Via points for the planner: `[start, g1_in, g1_out, ..., gm_in, gm_out, goal]`.
5. **Openings sized from RHO** through a clearance ratio `kappa`: usable radius (or half-width) = `kappa * RHO`.
   The hoop is an octagon whose `inner_radius` is measured at the corners, so
   `inner_radius = kappa * RHO / cos(pi/8)` (usable radius = `inner_radius * cos(pi/8)`).
6. **Distance to a convex part.** Use the conservative lower bound `d_lb(c) = max_k (a_k · c + b_k)` over the facet
   planes of the part's convex hull (unit normals, e.g. `scipy.spatial.ConvexHull(...).equations`).
   Properties: `d_lb <= true distance` outside, `= 0` on the boundary, `< 0` inside, and it is **1-Lipschitz**.
   All free-space checks use `d_lb`, so they are conservative (may reject free points, never accept colliding ones).
7. **Lipschitz rules.**
   - Segment: sample with step `Δ`; the segment is free if every sample has `d_lb >= RHO + Δ/2`.
   - Voxel: the voxel is free if `d_lb(center) >= RHO + (sqrt(3)/2) * voxel_size`.
8. **Arena:** `x ∈ [0, 14]`, `y ∈ [-4, 4]`, `z ∈ [0, 3]` m. The ceiling is virtual (planner/MPC only); PyBullet has only the floor.
9. **Formation parameters are placeholders** until the team decides (see §2).

## 2. Config: `world_generation/world_config.py`

All numbers live here (no magic numbers elsewhere). Mark the formation block with
`# TODO: move to the shared repo config once the team agrees on these values`.

```python
N_DRONES = 8
R_F = 0.6            # [m] formation radius (placeholder)
R_DRONE = 0.065      # [m] cf2x.urdf collision cylinder r=0.06, h=0.025 -> enclosing sphere ~0.061
DELTA = 0.15         # [m] safety margin
D_MIN = 0.30         # [m] min inter-drone distance (placeholder)
TRACK_MARGIN = 0.10  # [m] allowance for tracking error between neighbours
RHO = R_F + R_DRONE + DELTA

ARENA_MIN = (0.0, -4.0, 0.0)
ARENA_MAX = (14.0, 4.0, 3.0)
START = (1.0, 0.0, 1.0)      # formation centroid after takeoff
GOAL = (13.0, 0.0, 1.0)
DRONE_START_Z = 0.1          # [m] drones start on the ground, on their slots around START

WALL_THICKNESS = 0.2
MIN_WALL_SEGMENT = 0.3
LAYER_X = (3.0, 7.0, 11.0)   # see note below
HOOP_THICKNESS = 0.10
HOOP_DEPTH = 0.10
GATE_STANDOFF = HOOP_DEPTH / 2 + RHO

KAPPA_GAP_RANGE = (1.1, 1.6)
KAPPA_SAFE = 1.3
KAPPA_GATE_RANGE = (1.15, 1.5)
GATE_YAW_JITTER = 0.0        # [rad], increase later

CHECK_STEP = 0.05            # [m] segment sampling step
SOLVABILITY_VOXEL = 0.2      # [m]
```

Note on `LAYER_X`: a zone that contains a gate needs about `2 L + 2 RHO + WALL_THICKNESS ≈ 3.5 m` along x
(entry/exit standoff plus clearance from both walls). With 14 m of arena, three evenly spaced layers leave only 3 m,
so the layers are at 3, 7 and 11 m: the two inner zones (4 m) host the gates, the first and last zones are short.

Add `check_config()` that raises `ValueError` with a clear message if:
- `2 R_F sin(pi/N_DRONES) < D_MIN + TRACK_MARGIN` (neighbouring slots too close);
- `START` or `GOAL` is closer than `RHO` to the arena bounds;
- `KAPPA_SAFE` is outside `KAPPA_GAP_RANGE`, or `KAPPA_GATE_RANGE` has min `<= 1`.

Call it from the generators and scenes, not at import time.

## 3. Primitives: extend `world_generation/obstacles.py`

- Add `Box(center, size, yaw=0.0)`: `center = (x, y, z)`, `size = (lx, ly, lz)`, any z range (needed later for corridor
  ceilings and overhangs). `convex_parts()` returns one `(8, 3)` array.
- Rebuild `Wall` on top of `Box`. **Keep the constructor signature and the output of `vertices()` identical** to the
  current implementation (the `__main__` example must print the same array).
- `Hoop`: add
  - `@classmethod for_clearance(cls, x, y, z, rho, kappa, thickness, depth, yaw=0.0)`;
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
  max over facets. Leave a comment that an AABB prefilter / KD-tree will be added in the collision-checker task.
- `in_bounds(points, bounds, margin)`.
- `is_point_free(obstacle_set, bounds, rho, c)`.
- `is_segment_free(obstacle_set, bounds, rho, a, b, step=CHECK_STEP)` using the Lipschitz rule of §1.7.

## 5. World: `world_generation/world.py`

```python
@dataclass
class Gate:
    hoop: Hoop
    # properties: center, normal, entry(standoff), exit(standoff)

@dataclass
class World:
    bounds: np.ndarray          # (2, 3): [ARENA_MIN, ARENA_MAX]
    obstacles: list             # non-gate obstacles (Wall, Box, ...)
    gates: list[Gate]           # ordered
    start: np.ndarray           # (3,) centroid
    goal: np.ndarray            # (3,) centroid
    drone_starts: np.ndarray    # (N, 3)
    rho: float
    name: str                   # generator or scene name
    seed: int | None
    params: dict                # generator parameters actually used
    meta: dict                  # e.g. blocked legs, number of tries
```

Methods and helpers:
- `all_obstacles()` (obstacles + gate hoops), `all_convex_parts()`, `obstacle_set()` (cached `ObstacleSet`).
- `via_points()` → `(2m + 2, 3)` array `[start, g1_in, g1_out, ..., goal]`.
- `legs()` → list of `(a, b)` pairs the planner must solve: `start→g1_in`, `g1_out→g2_in`, …, `gm_out→goal`
  (the `in→out` gate segments are fixed and not part of the legs).
- `formation_offsets(n, r_f)` and `drone_starts_from_centroid(start, n, r_f, z)` (module-level functions).
- `to_dict()` / `from_dict()`, `save_json(path)` / `load_json(path)`. The JSON must rebuild the world exactly.

## 6. Validation: `world_generation/validation.py`

`validate_world(world) -> list[str]` (empty list = valid). Checks:
1. Every obstacle AABB lies within the arena in x and y, with `z_min >= 0`.
2. `start`, `goal` and every via point are free (`d_lb >= RHO`, inside the arena shrunk by `RHO`).
3. Each gate: `usable_radius > RHO`; segment `entry → exit` free (§1.7); `z - outer_radius >= 0` (the pole has
   positive length) and `z + outer_radius <= ceiling`.
4. Each gate hoop AABB, inflated by `RHO`, does not overlap the AABB of any other obstacle (conservative).
5. `drone_starts`: inside the arena, pairwise distance `>= D_MIN`, each drone sphere (`R_DRONE`) free of obstacles.

`check_solvable(world, voxel=SOLVABILITY_VOXEL) -> dict` (solvability oracle):
- 3D occupancy grid over the arena; a voxel is free by the Lipschitz rule (§1.7).
- For each leg: connect each endpoint to any free voxel within 2 voxels using `is_segment_free`, then BFS
  (26-connected) between the two.
- Return a per-leg result (`True` = path found). The grid is conservative, so `True` proves the leg is solvable;
  `False` means "not proven". Generators reject worlds with any `False` leg.

## 7. Generators

### 7.1 `world_generation/generators.py`: `generate_layered_world(seed, n_layers=3, require_blocked_leg=True, max_tries=200, **overrides) -> World`

Deterministic: one `rng = np.random.default_rng(seed)` drives everything, including retries.

For each try:
1. **Layers** at `LAYER_X` (or overrides). Each layer is a full-height wall line across the arena (along y) with gaps:
   - number of gaps: uniform in {1, 2, 3};
   - `kappa` per gap: uniform in `KAPPA_GAP_RANGE`; one random gap per layer is forced to `>= KAPPA_SAFE`;
   - gap width `= 2 * kappa * RHO`; gap centers sampled by rejection so that gaps do not overlap and the gap centre
     satisfies `|y| <= y_max - RHO`;
   - wall segments = complement of the gaps over `[y_min, y_max]`, built as `Wall(..., height=ceiling, yaw=pi/2)`;
     segments shorter than `MIN_WALL_SEGMENT` are dropped (the gap just gets wider).
2. **Gates**: one per inner zone (between consecutive layers), so `n_layers - 1` gates:
   - `kappa` uniform in `KAPPA_GATE_RANGE`, hoop from `Hoop.for_clearance(...)`;
   - `x` = zone midpoint ± 0.2 m; `y` uniform such that the hoop stays inside the arena and the centre satisfies
     `|y| <= y_max - RHO`;
   - `z` uniform in `[max(outer_radius, RHO), ceiling - outer_radius]`; if the interval is empty, resample `kappa`;
   - normal `+x`, yaw jitter uniform in `±GATE_YAW_JITTER`.
3. `drone_starts` on the slots around `START` at `DRONE_START_Z`.
4. `meta["blocked_legs"]`: for each leg, `True` if the straight segment is NOT free. This is what makes the global
   planner necessary compared to an MPC that chases the via points in a straight line (the baseline).
5. Accept the world if `validate_world` is empty, `check_solvable` is all `True` and (if `require_blocked_leg`)
   at least one leg is blocked. Otherwise retry. Store `meta["tries"]`. After `max_tries`, raise `RuntimeError`
   with the last errors.

Leave a `n_pillars=0` parameter (random box "distractors" between layers, rejected if they block a gap or a gate)
as a stub with `NotImplementedError` for values > 0. It is for later.

### 7.2 `world_generation/scenes.py`: `make_scene(name) -> World`

Hand-made scenes for report figures and baselines. All must pass `validate_world`.
- `"open"`: no obstacles, no gates (MPC sanity check).
- `"single_gate"`: one hoop at `(7, 0, 1.5)`, normal `+x`, `kappa = 1.3`.
- `"u_trap"`: full-height U of walls around the straight line, open towards the start (back wall at `x = 8`,
  `y ∈ [-2, 2]`; side walls at `y = ±2` from `x = 5.5` to `x = 8`). No gates. Local-minimum trap for the
  MPC-only baseline.
- `"slalom"`: 4 full-height walls alternating from the left and right arena edges, each covering ~60 % of the width,
  at `x = 3, 5.5, 8, 10.5`. No gates.

## 8. Spawning: update `world_generation/obstacle_spawning.py`

- `ObstacleAviary(world, **kwargs)`: **set `self.world` before calling `super().__init__`**, because
  `BaseAviary.__init__` calls `_housekeeping()`, which calls `_addObstacles()`. Pass
  `initial_xyzs=world.drone_starts`, `num_drones=len(world.drone_starts)`, `obstacles=True`.
- `_addObstacles()`: spawn every obstacle with the existing `spawn_obstacle()`; gate hoops in a different colour
  (e.g. orange). With GUI on, draw debug lines for gate normals and via points (`p.addUserDebugLine`).
- Make `world_generation` a package (`__init__.py`), switch to package imports and remove the `sys.path` hack;
  run as `python -m world_generation.obstacle_spawning --scene u_trap` or `--seed 0`. The demo shows the drones on the
  ground for ~20 s.

## 9. Plotting: `world_generation/plot_world.py`

- `plot_topdown(world, ax, show_inflation=True)`: arena bounds, walls, hoops (projection) with normal arrows,
  numbered via points, start/goal with the formation circle (`R_F`) and the `RHO` circle (dashed). Equal aspect.
- `plot_3d(world, ax)`: convex parts as `Poly3DCollection` (hull faces), via points.
- CLI: `python -m world_generation.plot_world --seed 0 --out results/world_seed0.png`, `--scene u_trap`,
  `--gallery 9` (grid of 9 seeds, top view).

## 10. Tests: `tests/test_world_generation.py` (pytest)

- Geometry: exact distance from a box along a face normal; for a point near an edge, `d_lb <= true distance`;
  at a hoop centre, `d_lb` to the ring equals `usable_radius` (1e-9); Lipschitz check on random point pairs.
- `Hoop.for_clearance(...).usable_radius == kappa * rho`.
- `Wall` refactor: the `__main__` example returns exactly the previous vertices (hardcode the expected array).
- Determinism: same seed → identical `to_dict()`; different seeds → different worlds.
- Seeds 0–49: generation succeeds, `validate_world` is empty, `check_solvable` is all `True`, at least one leg is
  blocked.
- Every scene validates.
- JSON round trip: `load_json(save_json(w)).to_dict() == w.to_dict()`.

## 11. Working agreement

- Implement in this order. **Stop after each step**, summarise what changed, show the test output, and wait for confirmation:
  1. config + primitives + geometry + their tests;
  2. world + validation + solvability oracle;
  3. generators + scenes;
  4. spawning + plotting.
- Python >= 3.12; only numpy, scipy, matplotlib, pybullet (already dependencies of gym-pybullet-drones). No new dependencies.
- Code, comments and docstrings in English; docstrings state units and frames.
- Do not commit or push. Do not modify `gym-pybullet-drones/`, `tries/`, `mesh/`.
- If something in §1 looks inconsistent with the code, ask instead of changing it.

## 12. Out of scope (next tasks)

RRT* per leg (with explicit connection attempts to the exact leg endpoint, no goal tolerance), collision checker with
AABB prefilter, smoothing and time parametrization, reference interface `reference(t) -> (pos, vel)` for the MPC,
corridor generator, distractor pillars.
