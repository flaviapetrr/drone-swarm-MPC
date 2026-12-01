"""All numbers used by the world generation, in one place.

Units: metres and radians. Frame: world frame of gym-pybullet-drones
(x forward, y left, z up, ground at z = 0).

The world knows nothing about the drones. The only link with whoever flies
through it are two clearance radii (radius of the sphere that encloses the
flying group):
- CLEARANCE_NOMINAL: the group at its normal size;
- CLEARANCE_MIN: the group as compact as it can get.
Openings (wall gaps, hoops) are sized as kappa * CLEARANCE_NOMINAL:
kappa >= 1 -> the group passes as it is; kappa < 1 -> it has to shrink first.
An opening is never smaller than CLEARANCE_MIN, so the world stays solvable.

check_config() verifies that the numbers are consistent with each other.
It is called by the generators and scenes, not at import time.
"""

import numpy as np

# ---- Clearance
# TODO: compute from the shared team config once the formation is decided
CLEARANCE_NOMINAL = 0.815  # [m] e.g. formation radius 0.6 + drone 0.065 + margin 0.15
CLEARANCE_MIN = 0.35       # [m] most compact configuration (placeholder)

# ---- Arena
ARENA_MIN = (0.0, -4.0, 0.0)
ARENA_MAX = (14.0, 4.0, 3.0)  # the ceiling z = 3 is virtual (planner/MPC only)
START = (1.0, 0.0, 1.0)       # centroid of the group after takeoff
GOAL = (13.0, 0.0, 1.0)

# ---- Obstacle dimensions
WALL_THICKNESS = 0.2
HOOP_THICKNESS = 0.10
HOOP_DEPTH = 0.10
GATE_STANDOFF = HOOP_DEPTH / 2 + CLEARANCE_NOMINAL  # [m] entry/exit points distance from the hoop centre

# ---- Wall layers: full-height walls across the arena (along y) with gaps
LAYER_X = (3.0, 7.0, 11.0)      # [m] x of each layer
N_GAPS_RANGE = (1, 3)           # number of gaps per layer (inclusive)
GAP_MIN_SEPARATION = 0.5       # [m] min wall length between two gaps of the same layer
MIN_WALL_SEGMENT = 0.3          # [m] shorter wall pieces at the arena edges are dropped

# ---- Gates: one hoop in each zone between two consecutive layers
GATE_X_JITTER = 0.2             # [m] hoop x = zone midpoint +- this
GATE_Z_RANGE = (0.8, 2.2)       # [m] allowed heights of the hoop centre
GATE_YAW_JITTER = 0.0           # [rad] hoop yaw = 0 +- this (crossing along +x)

# ---- Opening sizes: usable radius (or half-width) = kappa * CLEARANCE_NOMINAL
KAPPA_GAP_RANGE = (0.6, 1.4)    # wall gaps
KAPPA_GATE_RANGE = (0.6, 1.1)   # hoops
OPENING_MARGIN = 0.05           # [m] every opening is at least CLEARANCE_MIN + OPENING_MARGIN

# ---- Checks
CHECK_STEP = 0.05               # [m] segment sampling step
SOLVABILITY_VOXEL = 0.2         # [m] voxel size of the solvability grid


def min_opening():
    """Smallest usable opening radius allowed [m]."""
    return CLEARANCE_MIN + OPENING_MARGIN


def hoop_outer_radius(kappa):
    """Outer radius [m] of a hoop built by Hoop.for_clearance with this kappa."""
    usable = kappa * CLEARANCE_NOMINAL
    return usable / np.cos(np.pi / 8) + HOOP_THICKNESS


def check_config():
    """Raise ValueError if the parameters above are inconsistent."""
    if not 0.0 < CLEARANCE_MIN <= CLEARANCE_NOMINAL:
        raise ValueError(
            f"Need 0 < CLEARANCE_MIN ({CLEARANCE_MIN}) <= CLEARANCE_NOMINAL ({CLEARANCE_NOMINAL})."
        )

    # START and GOAL must leave room for the group at nominal size inside the arena
    lo, hi = np.array(ARENA_MIN), np.array(ARENA_MAX)
    for name, point in (("START", START), ("GOAL", GOAL)):
        point = np.array(point)
        margin = min(np.min(point - lo), np.min(hi - point))
        if margin < CLEARANCE_NOMINAL:
            raise ValueError(
                f"{name} = {tuple(point)} is {margin:.3f} m from the arena bounds, "
                f"need at least CLEARANCE_NOMINAL = {CLEARANCE_NOMINAL:.3f} m."
            )

    # The smallest opening must still let the compact group through
    for name, (k_lo, k_hi) in (("KAPPA_GAP_RANGE", KAPPA_GAP_RANGE),
                               ("KAPPA_GATE_RANGE", KAPPA_GATE_RANGE)):
        if not 0.0 < k_lo <= k_hi:
            raise ValueError(f"{name} = {(k_lo, k_hi)} must satisfy 0 < min <= max.")
        if k_lo * CLEARANCE_NOMINAL < min_opening():
            raise ValueError(
                f"{name} min gives an opening of {k_lo * CLEARANCE_NOMINAL:.3f} m, "
                f"smaller than CLEARANCE_MIN + OPENING_MARGIN = {min_opening():.3f} m: "
                f"the compact group would not fit."
            )

    # A layer must have room for its gaps even when they are all as wide as possible
    n_max = N_GAPS_RANGE[1]
    needed = n_max * 2.0 * KAPPA_GAP_RANGE[1] * CLEARANCE_NOMINAL + (n_max - 1) * GAP_MIN_SEPARATION
    width = ARENA_MAX[1] - ARENA_MIN[1]
    if not 1 <= N_GAPS_RANGE[0] <= N_GAPS_RANGE[1]:
        raise ValueError(f"N_GAPS_RANGE = {N_GAPS_RANGE} must satisfy 1 <= min <= max.")
    if needed > width:
        raise ValueError(
            f"{n_max} gaps of max width plus separations need {needed:.2f} m, "
            f"but the arena is only {width:.2f} m wide: reduce N_GAPS_RANGE max, "
            f"KAPPA_GAP_RANGE max or GAP_MIN_SEPARATION."
        )

    # The biggest hoop must fit between the ground and the ceiling inside GATE_Z_RANGE
    r_out = hoop_outer_radius(KAPPA_GATE_RANGE[1])
    z_lo = max(GATE_Z_RANGE[0], r_out)
    z_hi = min(GATE_Z_RANGE[1], ARENA_MAX[2] - r_out)
    if z_lo > z_hi:
        raise ValueError(
            f"The biggest hoop (outer radius {r_out:.2f} m) does not fit in GATE_Z_RANGE = "
            f"{GATE_Z_RANGE} between the ground and the ceiling."
        )

    # Gate entry/exit points must leave CLEARANCE_NOMINAL to the closest wall
    for x_a, x_b in zip(LAYER_X[:-1], LAYER_X[1:]):
        room = (x_b - x_a) / 2 - GATE_X_JITTER - GATE_STANDOFF - WALL_THICKNESS / 2
        if room < CLEARANCE_NOMINAL:
            raise ValueError(
                f"Zone between layers {x_a} and {x_b} is too short: gate entry/exit "
                f"points would be {room:.3f} m from a wall, need {CLEARANCE_NOMINAL:.3f} m."
            )


if __name__ == "__main__":
    check_config()
    print(f"nominal clearance = {CLEARANCE_NOMINAL:.3f} m, min opening = {min_opening():.3f} m")
    print(f"gap radius range  = {KAPPA_GAP_RANGE[0] * CLEARANCE_NOMINAL:.3f}"
          f" - {KAPPA_GAP_RANGE[1] * CLEARANCE_NOMINAL:.3f} m")
    print("config OK")
