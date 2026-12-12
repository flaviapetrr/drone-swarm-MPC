"""Hand-made scenes for report figures and baselines (spec §7.2).

All scenes use the config arena and are placed relative to it, so they follow arena changes:
start and goal on the arena mid-line (y = centre), SCENE_END_INSET from the x ends, at
Z_START_GOAL; obstacles around the arena centre. Walls are full height. Each scene must pass
validate_world.

Units: metres and radians. Frame: world frame (x forward, y left, z up).
"""

import numpy as np

from world_generation import world_config as cfg
from world_generation.generators import carve, greedy_rectangles, rectangles_to_boxes
from world_generation.obstacles import Box, Wall
from world_generation.world import Waypoint, World, drone_starts_from_centroid

SCENE_END_INSET = 3.0     # [m] start/goal distance from the arena x ends
U_DEPTH = 4.0             # [m] u_trap: length of the side walls along x
U_HALF_WIDTH = 3.0        # [m] u_trap: half the distance between the side walls
SLALOM_N_WALLS = 4
SLALOM_REACH = 0.6        # slalom: fraction of the arena width covered by each wall

# --- corridor_window: straight corridor + hidden wall with an off-axis hole ---
# TODO team: hole size is a placeholder (1 m x 1 m for now)
CORRIDOR_LENGTH = 20.0            # [m] start -> goal distance, along x, centred in the arena
WINDOW_THICKNESS = 0.10           # [m] along the corridor
WINDOW_HOLE_SIZE = (1.0, 1.0)     # [m] (width along y, height along z)
WINDOW_HOLE_DY = 0.7              # [m] hole centre offset from the corridor axis (+y = left)
WINDOW_HOLE_Z = 2.0               # [m] hole centre altitude (the reference flies at Z_START_GOAL)
# [m] how far the window reaches beyond the nominal corridor half-width HALF_W: carved wall
# faces lie within CARVE_RES*sqrt(2)/2 of HALF_W, the extra 5 cm makes the window overlap them
# (no slit). Everything outside the corridor is solid wall, so the overlap is harmless.
WINDOW_ANCHOR = cfg.CARVE_RES * np.sqrt(2) / 2 + 0.05


def _arena():
    """(x_min, x_max, y_min, y_max, y_mid, height) of the config arena [m]."""
    (x0, y0, z0), (x1, y1, z1) = cfg.ARENA_MIN, cfg.ARENA_MAX
    return x0, x1, y0, y1, (y0 + y1) / 2, z1 - z0


def _full_wall(x0, y0, x1, y1):
    """Full-height wall of thickness WALL_THICKNESS from (x0, y0) to (x1, y1) (centreline) [m]."""
    dx, dy = x1 - x0, y1 - y0
    return Wall(x=(x0 + x1) / 2, y=(y0 + y1) / 2, length=float(np.hypot(dx, dy)),
                thickness=cfg.WALL_THICKNESS, height=_arena()[5],
                yaw=float(np.arctan2(dy, dx)))


def _open():
    """No obstacles, no waypoints (MPC sanity check)."""
    return [], []


def _single_waypoint():
    """One waypoint at the arena centre, z = 2 m, no obstacles."""
    x0, x1, _, _, y_mid, _ = _arena()
    return [], [((x0 + x1) / 2, y_mid, 2.0)]


def _u_trap():
    """U of walls around the straight start-goal line, open towards the start.

    Back wall at the arena centre x_c, |y - y_mid| <= U_HALF_WIDTH; side walls at
    y_mid +- U_HALF_WIDTH from x_c - U_DEPTH to x_c. Local-minimum trap for the MPC-only
    baseline.
    """
    x0, x1, _, _, ym, _ = _arena()
    xc = (x0 + x1) / 2
    w = U_HALF_WIDTH
    t = cfg.WALL_THICKNESS / 2   # side walls reach the outer face of the back wall: closed corners
    walls = [_full_wall(xc, ym - w - t, xc, ym + w + t),
             _full_wall(xc - U_DEPTH, ym + w, xc + t, ym + w),
             _full_wall(xc - U_DEPTH, ym - w, xc + t, ym - w)]
    return walls, []


def _slalom():
    """SLALOM_N_WALLS walls evenly spaced between start and goal, alternating from the left (+y)
    and right (-y) arena edges, each covering SLALOM_REACH of the width."""
    x0, x1, y0, y1, _, _ = _arena()
    reach = SLALOM_REACH * (y1 - y0)
    xs = np.linspace(x0 + SCENE_END_INSET, x1 - SCENE_END_INSET, SLALOM_N_WALLS + 2)[1:-1]
    walls = []
    for k, x in enumerate(xs):
        if k % 2 == 0:
            walls.append(_full_wall(x, y1, x, y1 - reach))   # from the left edge
        else:
            walls.append(_full_wall(x, y0, x, y0 + reach))   # from the right edge
    return walls, []


SCENES = {"open": _open, "single_waypoint": _single_waypoint, "u_trap": _u_trap,
          "slalom": _slalom}


def make_scene(name):
    """Build the hand-made scene `name` (one of SCENES) as a World."""
    if name not in SCENES:
        raise ValueError(f"Unknown scene '{name}'. Available: {sorted(SCENES)}")
    cfg.check_config()
    obstacles, waypoints = SCENES[name]()
    x0, x1, _, _, y_mid, _ = _arena()
    start = (x0 + SCENE_END_INSET, y_mid, cfg.Z_START_GOAL)
    goal = (x1 - SCENE_END_INSET, y_mid, cfg.Z_START_GOAL)
    return World(bounds=np.array([cfg.ARENA_MIN, cfg.ARENA_MAX], dtype=float),
                 obstacles=obstacles,
                 waypoints=[Waypoint(w, cfg.WP_CLEAR) for w in waypoints],
                 start=Waypoint(start, cfg.WP_CLEAR),
                 goal=Waypoint(goal, cfg.WP_CLEAR),
                 drone_starts=drone_starts_from_centroid(start, cfg.N_DRONES, cfg.R_F,
                                                         cfg.DRONE_START_Z),
                 inflation=cfg.OBSTACLE_INFLATION,
                 name=name)


def window_wall(x, y_axis, half_width, height, thickness, hole_size, hole_dy, hole_z):
    """Wall across a corridor along x, from the floor to `height`, with one rectangular hole.

    Front view, looking along +x (so +y is on the left), hole drawn off-axis:

        z ^
   height |  +---------+-------+-------------+
          |  |         | above |             |
          |  |  left   +-------+    right    |
          |  |  box    | hole  |    box      |
          |  |         +-------+             |
          |  |         | below |             |
        0 +--+---------+-------+-------------+----> -y
          y_axis + half_width      y_axis - half_width

    The wall is `thickness` thick along x, centred at x.

    x : float          wall centre along the corridor [m]
    y_axis : float     corridor axis [m]
    half_width : float half the wall extent along y [m] (corridor half-width + anchor)
    hole_size : (w, h) hole width along y and height along z [m]
    hole_dy : float    hole centre offset from the axis along y [m]
    hole_z : float     hole centre altitude [m]

    Returns 4 Boxes: left and right of the hole (full height), below and above it.
    """
    w, h = hole_size
    y_lo, y_hi = y_axis - half_width, y_axis + half_width
    hy_lo, hy_hi = y_axis + hole_dy - w / 2, y_axis + hole_dy + w / 2
    hz_lo, hz_hi = hole_z - h / 2, hole_z + h / 2
    if not (y_lo < hy_lo and hy_hi < y_hi and 0.0 < hz_lo and hz_hi < height):
        raise ValueError("The hole must lie strictly inside the wall.")

    def box(y0, y1, z0, z1):
        return Box(center=(x, (y0 + y1) / 2, (z0 + z1) / 2), size=(thickness, y1 - y0, z1 - z0))

    return [box(hy_hi, y_hi, 0.0, height),      # left of the hole (+y side)
            box(y_lo, hy_lo, 0.0, height),      # right of the hole (-y side)
            box(hy_lo, hy_hi, 0.0, hz_lo),      # below
            box(hy_lo, hy_hi, hz_hi, height)]   # above


def corridor_window():
    """Straight corridor with a hidden wall that has an off-axis hole (test scene for the MPC).

    Returns (world, hidden):
    - world: the KNOWN map, built exactly like a generated corridor world (same carving and
      wall boxes, clearings of WP_CLEAR at start and goal, solid wall everywhere else), with a
      single straight corridor of half-width HALF_W from start to goal. Start and goal are
      CORRIDOR_LENGTH apart along x, centred in the arena, at Z_START_GOAL. The global planner
      only sees this map, so the straight line start -> goal is a valid reference:
          from planning.trajectory import fit_trajectory
          traj, _ = fit_trajectory(world, world.via_points())
    - hidden: the 4 Boxes of a window wall in the middle of the corridor (see window_wall),
      unknown to the planner. The hole (WINDOW_HOLE_SIZE, centre WINDOW_HOLE_DY to the left of
      the axis, at WINDOW_HOLE_Z) is off the reference, so the reference hits the wall and the
      MPC must deviate to fly through the hole.

    The hole is 1 m x 1 m against one drone of radius R_DRONE + DELTA = 0.215 m, so it is
    passable by construction (no oracle needed here).
    """
    cfg.check_config()
    p = cfg.make_params()
    x0, x1, _, _, y_mid, height = _arena()
    x_mid = (x0 + x1) / 2
    start = np.array([x_mid - CORRIDOR_LENGTH / 2, y_mid, p["Z_START_GOAL"]])
    goal = np.array([x_mid + CORRIDOR_LENGTH / 2, y_mid, p["Z_START_GOAL"]])

    # Known map: one graph edge start -> goal, carved like the generator does
    nodes = np.array([start[:2], goal[:2]])
    occ = carve(nodes, [(0, 1)], [0, 1], p)
    walls = rectangles_to_boxes(greedy_rectangles(occ), p)

    world = World(bounds=np.array([p["ARENA_MIN"], p["ARENA_MAX"]], dtype=float),
                  obstacles=walls,
                  waypoints=[],
                  start=Waypoint(start, p["WP_CLEAR"]),
                  goal=Waypoint(goal, p["WP_CLEAR"]),
                  drone_starts=drone_starts_from_centroid(start, p["N_DRONES"], p["R_F"],
                                                          p["DRONE_START_Z"]),
                  inflation=p["OBSTACLE_INFLATION"],
                  name="corridor_window")

    hidden = window_wall(x_mid, y_mid, p["HALF_W"] + WINDOW_ANCHOR, height, WINDOW_THICKNESS,
                         WINDOW_HOLE_SIZE, WINDOW_HOLE_DY, WINDOW_HOLE_Z)
    return world, hidden
