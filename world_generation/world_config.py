"""All numbers used by the world generation, in one place (no magic numbers elsewhere).

Units: metres and radians. Frame: world frame of gym-pybullet-drones
(x forward, y left, z up, ground at z = 0).

The global planner plans the formation centroid c. The formation (drones and their
size included) is enclosed in a sphere of radius
    OBSTACLE_INFLATION = R_F + R_DRONE + DELTA
centred at c. Equivalently, every obstacle (and the arena boundary) is inflated by
OBSTACLE_INFLATION and c is treated as a point: c is free iff it is at least
OBSTACLE_INFLATION from every obstacle and from the arena bounds.

All values are placeholders until the team decides. check_config() verifies that
they are consistent with each other; it is called by the generators and scenes,
not at import time.
"""

import numpy as np

# --- formation (placeholders) ---
# TODO: move to the shared repo config once the team agrees on these values
N_DRONES = 8
R_F = 0.6            # [m] formation radius
R_DRONE = 0.065      # [m] cf2x.urdf collision cylinder r=0.06, h=0.025 -> enclosing sphere ~0.061
DELTA = 0.15         # [m] safety margin
D_MIN = 0.30         # [m] min inter-drone distance
TRACK_MARGIN = 0.10  # [m] allowance for tracking error between neighbours
# [m] how much every obstacle is inflated for the centroid planner
#     (= radius of the sphere enclosing the formation, drone size and margin included)
OBSTACLE_INFLATION = R_F + R_DRONE + DELTA

# --- arena ---
ARENA_MIN = (0.0, -10.0, 0.0)
ARENA_MAX = (36.0, 10.0, 4.0)  # the ceiling z = 4 is virtual (planner/MPC only)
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
N_AUX = 15                    # auxiliary junction nodes (target; Poisson-disk may place fewer)
AUX_SAMPLE_ATTEMPTS = 5000
KAPPA_CORR = 1.5              # corridor clearance ratio
CARVE_RES = 0.1               # [m] carving grid resolution
HALF_W = KAPPA_CORR * OBSTACLE_INFLATION + CARVE_RES * np.sqrt(2) / 2   # [m] carved half-width
NODE_MIN_DIST = 2 * HALF_W + 1.0                          # [m] min distance between graph nodes
EDGE_NODE_CLEAR = HALF_W + 0.5                            # [m] edge clearance from non-endpoint aux nodes
T_WALL = 0.6                  # [m] min wall thickness between non-adjacent corridors
MIN_WALL_AREA = 0.5           # [m^2] wall blobs smaller than this are removed (made free)
MIN_ROUTES = 2                # edge-disjoint routes required per leg
KEEP_PROB = 0.25              # chance of keeping a removable edge during pruning (extra loops, dead ends)
MAX_TRIES = 300

# --- graph completion after pruning: no dead ends, no wasted wall ---
NEW_EDGE_MAX_LEN = 12.0       # [m] max length of an edge added after pruning
MAX_WALL_THICKNESS = 2.0      # [m] fill target: wall farther than this from a free cell is wasted
MAX_FILL_ATTEMPTS = 40        # fill nodes tried per world
FILL_BAN_RADIUS = 3.0         # [m] a tried fill point excludes this disk from later attempts
MAX_WASTED_FRACTION = 0.10    # reject worlds whose wasted wall exceeds this fraction of the arena

# --- primitives ---
WALL_THICKNESS = 0.2          # [m] used by hand-made scenes
HOOP_THICKNESS = 0.10         # kept for the future waypoint objects
HOOP_DEPTH = 0.10

# --- hidden corridor obstacles (unknown to the global planner) ---
# Defaults are for ONE drone (R_DRONE + DELTA = 0.215 m); the DPC runner overrides
# the window opening for its configured formation.
# Frame of every hidden obstacle: u along the corridor, v across it (+v = left), z up.
# [m] radius used by hidden-obstacle placement checks. Runtime DPC constraints are per drone.
PASS_RADIUS = R_DRONE + DELTA
HIDDEN_THICKNESS = 0.10       # [m] along u: window wall, baffles, bars
HIDDEN_ANCHOR = 0.05          # [m] penetration beyond the corridor wall face (no slit at the junction)
WINDOW_HOLE_SIZE = (1.0, 1.0) # [m] (width along v, height along z)
SWARM_WINDOW_HOLE_SIZE = (1.8, 1.8)  # [m] clear the configured formation in both aperture axes
SWARM_WINDOW_HOLE_DY = 0.3     # [m] keep the wider hole inside the generated corridor sides
WINDOW_FRAME = 0.2            # [m] min wall left between the hole and the floor, ceiling and side faces
SERPENTINE_COUNT = 3          # baffles, alternating left / right
SERPENTINE_GAP = 1.0          # [m] free gap left by each baffle at the opposite wall
SWARM_SERPENTINE_GAP = 1.5    # [m] leave room for the 3-drone formation
SERPENTINE_SPACING = 1.5      # [m] between consecutive baffles along u
VERTICAL_S_COUNT = 3          # full-width bars, alternating low / high
VERTICAL_S_LOW_TOP = 2.2      # [m] low bars: z in [0, LOW_TOP]   (pass above, up to the virtual ceiling)
VERTICAL_S_HIGH_BOTTOM = 1.6  # [m] high bars: z in [HIGH_BOTTOM, ceiling]   (pass below)
SWARM_VERTICAL_S_HIGH_BOTTOM = 1.85  # [m] leave room below high bars for the 3-drone formation
VERTICAL_S_SPACING = 1.5      # [m] between consecutive bars along u
SHORT_S_COUNT = 2             # serpentine / vertical S fallback when the 3-part one does not fit
SHORT_S_SPACING = 1.2         # [m] spacing of the fallback
# placement along the reference trajectory (at most one hidden obstacle per leg)
HIDDEN_DS = 0.05              # [m] arc-length sampling step of the trajectory
HIDDEN_APPROACH = 3.0         # [m] trajectory length from the previous via point to the obstacle (room to react)
HIDDEN_WP_MARGIN = 0.5        # [m] extra xy distance from every clearing (beyond WP_CLEAR)
HIDDEN_WIDTH_TOL = 0.3        # [m] accepted cross-section width: up to a straight corridor's + this
HIDDEN_MAX_TURN = np.radians(25.0)  # [rad] max heading change of the trajectory over an obstacle footprint
HIDDEN_BLOCK_MARGIN = 0.1     # [m] the hole / gaps stay at least this much farther from the reference than needed
HIDDEN_PASS_LEAD = 1.0        # [m] the passage check starts / ends this far (arc length) before / after the footprint
HIDDEN_MAX_ATTEMPTS = 30      # anchors tried per obstacle type and leg

# --- checks ---
CHECK_STEP = 0.05             # [m] segment sampling step
SOLVABILITY_VOXEL = 0.2       # [m]


# Parameters computed from others: recomputed by make_params() unless overridden
_DERIVED = {
    "OBSTACLE_INFLATION": lambda p: p["R_F"] + p["R_DRONE"] + p["DELTA"],
    "HALF_W": lambda p: p["KAPPA_CORR"] * p["OBSTACLE_INFLATION"] + p["CARVE_RES"] * np.sqrt(2) / 2,
    "NODE_MIN_DIST": lambda p: 2 * p["HALF_W"] + 1.0,
    "EDGE_NODE_CLEAR": lambda p: p["HALF_W"] + 0.5,
    "PASS_RADIUS": lambda p: p["R_DRONE"] + p["DELTA"],
}


def make_params(**overrides):
    """All UPPER_CASE parameters of this module as a dict, with optional overrides.

    Values are read at call time (so tests can monkeypatch the module). Derived
    parameters (OBSTACLE_INFLATION, HALF_W, NODE_MIN_DIST, EDGE_NODE_CLEAR, PASS_RADIUS) are
    recomputed from the overridden values unless they are overridden themselves.
    Raises TypeError on unknown names.
    """
    params = {k: v for k, v in globals().items() if k.isupper() and not k.startswith("_")}
    unknown = set(overrides) - set(params)
    if unknown:
        raise TypeError(f"Unknown world parameters: {sorted(unknown)}")
    params.update(overrides)
    for name, rule in _DERIVED.items():   # insertion order respects dependencies
        if name not in overrides:
            params[name] = rule(params)
    return params


def check_config(params=None):
    """Raise ValueError if the parameters are inconsistent.

    params: dict from make_params(); None checks the module values.
    """
    p = make_params() if params is None else params

    # Neighbouring slots on the formation circle must be far enough apart
    slot_dist = 2 * p["R_F"] * np.sin(np.pi / p["N_DRONES"])
    if slot_dist < p["D_MIN"] + p["TRACK_MARGIN"]:
        raise ValueError(
            f"Neighbouring formation slots are {slot_dist:.3f} m apart, need at least "
            f"D_MIN + TRACK_MARGIN = {p['D_MIN'] + p['TRACK_MARGIN']:.3f} m: "
            f"increase R_F or reduce N_DRONES."
        )

    # A clearing must contain the whole formation at take-off and landing
    inflation = p["OBSTACLE_INFLATION"]
    if p["WP_CLEAR"] < inflation:
        raise ValueError(f"WP_CLEAR = {p['WP_CLEAR']:.3f} m is smaller than "
                         f"OBSTACLE_INFLATION = {inflation:.3f} m.")

    if p["KAPPA_CORR"] <= 1:
        raise ValueError(f"KAPPA_CORR = {p['KAPPA_CORR']} must be > 1 "
                         f"(corridors wider than the formation).")

    # Centroid altitudes must leave OBSTACLE_INFLATION to the ground and to the ceiling
    arena_min, arena_max = p["ARENA_MIN"], p["ARENA_MAX"]
    z_lo, z_hi = arena_min[2] + inflation, arena_max[2] - inflation
    z_start = p["Z_START_GOAL"]
    for name, (a, b) in (("WP_Z_RANGE", p["WP_Z_RANGE"]), ("Z_START_GOAL", (z_start, z_start))):
        if not (z_lo <= a <= b <= z_hi):
            raise ValueError(
                f"{name} = {(a, b) if a != b else a} must lie in "
                f"[OBSTACLE_INFLATION, ceiling - OBSTACLE_INFLATION] = "
                f"[{z_lo:.3f}, {z_hi:.3f}] m."
            )

    # Start/goal regions and waypoint x-bands must have positive width
    margin = p["WP_CLEAR"] + p["REGION_MARGIN"]
    x_lo, x_hi = arena_min[0] + margin, arena_max[0] - margin
    y_lo, y_hi = arena_min[1] + margin, arena_max[1] - margin
    dx = p["START_REGION_DX"]
    if dx <= 0 or x_hi - x_lo < dx or y_hi <= y_lo:
        raise ValueError(
            f"Start/goal regions are empty: x range [{x_lo:.2f}, {x_hi:.2f}], "
            f"y range [{y_lo:.2f}, {y_hi:.2f}], START_REGION_DX = {dx}."
        )
    n_wp, inset = p["N_WAYPOINTS"], p["WP_BAND_INSET"]
    if n_wp > 0 and x_hi - x_lo - 2 * inset <= 0:
        raise ValueError(
            f"Waypoint x-bands are empty: [{x_lo + inset:.2f}, {x_hi - inset:.2f}] "
            f"split into {n_wp} bands: reduce WP_BAND_INSET or WP_CLEAR."
        )


if __name__ == "__main__":
    check_config()
    print(f"OBSTACLE_INFLATION = {OBSTACLE_INFLATION:.3f} m, HALF_W = {HALF_W:.3f} m, "
          f"NODE_MIN_DIST = {NODE_MIN_DIST:.3f} m")
    print("config OK")
