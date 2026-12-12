"""Parametric obstacle definitions for the drone-swarm world.

Each obstacle is described by a few parameters and exposes its geometry as
convex parts (lists of 3D vertices). The same geometry will later be used both
for PyBullet collision shapes and for the MPC collision-avoidance constraints.

Every obstacle inherits from Obstacle and only has to define:
- __init__ storing its parameters as attributes with the same names;
- PARAMS: the names of those constructor parameters;
- convex_parts().
It then gets aabb(), to_dict() and from_dict() for free; obstacle_from_dict()
rebuilds an obstacle of any type from its dictionary.
"""

import numpy as np


def parts_aabb(parts):
    """Axis-aligned bounding box of a list of (k, 3) vertex arrays.

    Returns (min_xyz, max_xyz), two (3,) arrays in world frame [m].
    """
    points = np.vstack(parts)
    return points.min(axis=0), points.max(axis=0)


def to_plain(value):
    """Convert numpy arrays/scalars to plain Python lists/floats (JSON-ready).

    Python bools, ints and strings are kept as they are (counts, flags).
    """
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (bool, int, str)):
        return value
    return float(value)


class Obstacle:
    """Base class: shared code for every obstacle type."""

    PARAMS = ()  # constructor parameter names, set by each subclass

    def convex_parts(self):
        """List of (k, 3) world-frame vertex arrays, one per convex part."""
        raise NotImplementedError

    def aabb(self):
        """Axis-aligned bounding box (min_xyz, max_xyz) in world frame [m]."""
        return parts_aabb(self.convex_parts())

    def to_dict(self):
        """Obstacle type and constructor parameters as plain Python types.

        self.<name> is read for every name in PARAMS, so obstacle_from_dict()
        can call the constructor again with exactly these arguments.
        """
        return {"type": type(self).__name__,
                "params": {name: to_plain(getattr(self, name)) for name in self.PARAMS}}

    @classmethod
    def from_dict(cls, data):
        """Rebuild an obstacle of this class from the output of to_dict()."""
        if data["type"] != cls.__name__:
            raise ValueError(f"Cannot build a {cls.__name__} from a '{data['type']}' dictionary.")
        return cls(**data["params"])


class Box(Obstacle):
    """Rectangular box anywhere in space, rotated only around the vertical axis.

    Useful for obstacles that do not touch the ground: beams, ceilings,
    overhangs, floating blocks.

    Parameters
    ----------
    center : (3,) array-like
        Box center (x, y, z) in world coordinates [m].
    size : (3,) array-like
        Full side lengths (lx, ly, lz) along the box's local axes [m].
    yaw : float
        Rotation around the world z axis [rad].
    """

    PARAMS = ("center", "size", "yaw")

    def __init__(self, center, size, yaw=0.0):
        self.center = np.asarray(center, dtype=float)
        self.size = np.asarray(size, dtype=float)
        self.yaw = yaw

    def vertices(self):
        """Return the 8 box corners in world coordinates, shape (8, 3).

        Order: the 4 bottom corners counter-clockwise, then the 4 top corners
        in the same order.
        """
        hx, hy, hz = self.size / 2.0

        # Footprint corners in the box's local frame (counter-clockwise)
        local_xy = np.array([[-hx, -hy],
                             [ hx, -hy],
                             [ hx,  hy],
                             [-hx,  hy]])

        # Rotate by yaw and translate to the box center
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        rot = np.array([[c, -s],
                        [s,  c]])
        world_xy = local_xy @ rot.T + self.center[:2]

        # Bottom face followed by top face
        z_bottom = self.center[2] - hz
        z_top = self.center[2] + hz
        bottom = np.column_stack([world_xy, np.full(4, z_bottom)])
        top = np.column_stack([world_xy, np.full(4, z_top)])
        return np.vstack([bottom, top])

    def convex_parts(self):
        """Return the obstacle geometry as a list of convex parts.

        Each part is an (k, 3) array of world-frame vertices. A box is a
        single convex part, so the list has one element.
        """
        return [self.vertices()]


class Wall(Box):
    """Vertical box standing on the ground, to be bypassed sideways.

    The wall is as tall as the arena ceiling, so drones cannot fly over it.
    It is a Box whose bottom face lies on the ground (z = 0).

    Parameters
    ----------
    x, y : float
        Center of the wall footprint in world coordinates [m].
    length : float
        Size along the wall's local x axis (before rotation) [m].
    thickness : float
        Size along the wall's local y axis (before rotation) [m].
    height : float
        Height of the wall, from z = 0 up to z = height [m].
    yaw : float
        Rotation around the world z axis [rad].
    """

    PARAMS = ("x", "y", "length", "thickness", "height", "yaw")

    def __init__(self, x, y, length, thickness, height, yaw=0.0):
        self.x = x
        self.y = y
        self.length = length
        self.thickness = thickness
        self.height = height
        super().__init__(center=(x, y, height / 2.0),
                         size=(length, thickness, height),
                         yaw=yaw)


class Hoop(Obstacle):
    """Vertical ring on a pole, to be flown through.

    The ring is approximated by N_SEGMENTS convex blocks (an octagonal ring).
    In the hoop's local frame the crossing direction is the x axis, the ring
    lies in the local y-z plane, and the pole goes from the ground up to the
    bottom of the ring.

    Parameters
    ----------
    x, y : float
        Position of the hoop center in the ground plane [m].
    z : float
        Height of the ring center [m].
    inner_radius : float
        Radius of the opening, measured at the octagon corners [m].
    thickness : float
        Radial size of the ring (outer radius = inner_radius + thickness) [m].
    depth : float
        Size of the ring and pole along the crossing direction [m].
    yaw : float
        Rotation around the world z axis [rad]; yaw = 0 means the drone
        crosses the hoop moving along the world x axis.
    """

    N_SEGMENTS = 8
    PARAMS = ("x", "y", "z", "inner_radius", "thickness", "depth", "yaw")

    def __init__(self, x, y, z, inner_radius, thickness, depth, yaw=0.0):
        self.x = x
        self.y = y
        self.z = z
        self.inner_radius = inner_radius
        self.thickness = thickness
        self.depth = depth
        self.yaw = yaw

    @classmethod
    def for_clearance(cls, x, y, z, inflation, kappa, thickness, depth, yaw=0.0):
        """Build a hoop whose usable opening radius is kappa * inflation [m].

        inflation is the radius of the sphere enclosing the formation [m].

        The octagon's inner_radius is measured at the corners, while the
        free circle inside it touches the middle of the sides, so
        inner_radius = usable_radius / cos(pi / N_SEGMENTS).
        """
        usable = kappa * inflation
        inner_radius = usable / np.cos(np.pi / cls.N_SEGMENTS)
        return cls(x, y, z, inner_radius, thickness, depth, yaw)

    @property
    def usable_radius(self):
        """Radius of the largest circle that fits in the octagonal opening [m]."""
        return self.inner_radius * np.cos(np.pi / self.N_SEGMENTS)

    @property
    def outer_radius(self):
        """Outer radius of the ring, at the octagon corners [m]."""
        return self.inner_radius + self.thickness

    def center(self):
        """Ring center (x, y, z) in world coordinates [m], shape (3,)."""
        return np.array([self.x, self.y, self.z], dtype=float)

    def normal(self):
        """Unit crossing direction in world coordinates, shape (3,).

        It is the hoop's local x axis rotated by yaw (horizontal).
        """
        return np.array([np.cos(self.yaw), np.sin(self.yaw), 0.0])

    def _to_world(self, local_points):
        """Rotate local points by yaw and translate them to the hoop position.

        local_points has columns (along crossing direction, lateral, height).
        """
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        rot = np.array([[c, -s, 0.0],
                        [s,  c, 0.0],
                        [0.0, 0.0, 1.0]])
        return np.asarray(local_points) @ rot.T + np.array([self.x, self.y, 0.0])

    def convex_parts(self):
        """Return the 8 ring segments plus the pole, each as an (8, 3) array."""
        r_in = self.inner_radius
        r_out = self.inner_radius + self.thickness
        half_depth = self.depth / 2.0
        parts = []

        # Ring: each segment spans the angle [a0, a1] in the local y-z plane
        angles = np.linspace(0.0, 2.0 * np.pi, self.N_SEGMENTS + 1)
        for a0, a1 in zip(angles[:-1], angles[1:]):
            local = []
            for d in (-half_depth, half_depth):
                for a in (a0, a1):
                    for r in (r_in, r_out):
                        local.append([d, r * np.cos(a), self.z + r * np.sin(a)])
            parts.append(self._to_world(local))

        # Pole: box from the ground to the lowest corner of the ring
        half_width = self.thickness / 2.0
        pole_top = self.z - r_out
        local = []
        for d in (-half_depth, half_depth):
            for w in (-half_width, half_width):
                for h in (0.0, pole_top):
                    local.append([d, w, h])
        parts.append(self._to_world(local))

        return parts


# ---------------------------------------------------------------- hidden corridor obstacles

class CorridorObstacle(Obstacle):
    """Base class of the obstacles placed across a corridor (window wall, serpentine, vertical S).

    Local frame, fixed by the anchor (x, y) on the corridor axis at floor level and yaw:
        u : along the corridor (direction of flight), u = 0 at the anchor
        v : across the corridor, +v = left (u, v, z right-handed)
        z : up, z = 0 on the floor

    Top view (yaw = 0, so u = x and v = y):

          v ^      left wall face  (v = +left)
            |  ===================================
            |
     (x, y) o-------------------------------------> u     corridor axis, flight direction
            |
            |  ===================================
                   right wall face (v = -right)

    left, right : distances [m] from the u axis to the corridor wall faces, measured along +v and
        -v. A part attached to a wall goes `anchor` [m] beyond its face, into the wall, so no slit
        is left at the junction. anchor must stay below half the wall thickness, so the part never
        comes out in the neighbouring corridor. Obstacles made of several parts along u
        (Serpentine, VerticalS) take one value per part, measured at that part's u, because the
        corridor width may change slightly between parts; a scalar is used for every part.
    Every part is a Box with the corridor's yaw. yaw is about z only, which is enough because
    the obstacles are aligned with the horizontal direction of the corridor.
    """

    def _box(self, u0, u1, v0, v1, z0, z1):
        """Box spanning [u0, u1] x [v0, v1] x [z0, z1] in the local frame [m]."""
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        uc, vc = (u0 + u1) / 2, (v0 + v1) / 2
        center = (self.x + c * uc - s * vc, self.y + s * uc + c * vc, (z0 + z1) / 2)
        return Box(center=center, size=(u1 - u0, v1 - v0, z1 - z0), yaw=self.yaw)

    def boxes(self):
        """The parts as Box objects."""
        raise NotImplementedError

    def convex_parts(self):
        return [part for box in self.boxes() for part in box.convex_parts()]

    def _check_side(self):
        if np.any(np.asarray(self.left) <= 0) or np.any(np.asarray(self.right) <= 0) \
                or self.anchor < 0:
            raise ValueError("left and right must be > 0 and anchor >= 0.")

    def _per_part(self, value):
        """value as a (count,) float array: one entry per part (a scalar is repeated)."""
        arr = np.asarray(value, dtype=float)
        if arr.ndim == 0:
            return np.full(self.count, float(arr))
        if arr.shape != (self.count,):
            raise ValueError(f"Expected a scalar or {self.count} values, got shape {arr.shape}.")
        return arr.copy()


class WindowWall(CorridorObstacle):
    """Wall closing the corridor (full width, floor to `height`) with one rectangular hole.

    Front view, looking along +u (so +v is on the left):

        z ^
   height |  +---------+-------+-------------+
          |  |         | above |             |
          |  |  left   +-------+    right    |
          |  |  box    | hole  |    box      |
          |  |         +-------+             |
          |  |         | below |             |
        0 +--+---------+-------+-------------+----> -v
          v = left + anchor               v = -(right + anchor)

    The wall is `thickness` thick along u, centred at u = 0.

    Parameters
    ----------
    x, y, yaw : anchor on the corridor axis at floor level [m] and corridor direction [rad]
    left, right, anchor : wall faces and penetration [m] (see CorridorObstacle)
    height : float      wall top [m] (the arena ceiling)
    thickness : float   along u [m]
    hole_width, hole_height : hole size along v and z [m]
    hole_offset : float hole centre along v [m] (+ = left of the axis)
    hole_z : float      hole centre altitude [m]
    """

    PARAMS = ("x", "y", "yaw", "left", "right", "anchor", "height", "thickness",
              "hole_width", "hole_height", "hole_offset", "hole_z")

    def __init__(self, x, y, yaw, left, right, anchor, height, thickness,
                 hole_width, hole_height, hole_offset, hole_z):
        self.x, self.y, self.yaw = x, y, yaw
        self.left, self.right, self.anchor = left, right, anchor
        self.height, self.thickness = height, thickness
        self.hole_width, self.hole_height = hole_width, hole_height
        self.hole_offset, self.hole_z = hole_offset, hole_z
        self._check_side()
        v_lo, v_hi = self.hole_offset - hole_width / 2, self.hole_offset + hole_width / 2
        z_lo, z_hi = hole_z - hole_height / 2, hole_z + hole_height / 2
        if not (-right < v_lo and v_hi < left and 0.0 < z_lo and z_hi < height):
            raise ValueError("The hole must lie strictly inside the corridor cross-section.")

    def boxes(self):
        t = self.thickness / 2
        v_min, v_max = -(self.right + self.anchor), self.left + self.anchor
        hv_lo = self.hole_offset - self.hole_width / 2
        hv_hi = self.hole_offset + self.hole_width / 2
        hz_lo, hz_hi = self.hole_z - self.hole_height / 2, self.hole_z + self.hole_height / 2
        return [self._box(-t, t, hv_hi, v_max, 0.0, self.height),        # left of the hole
                self._box(-t, t, v_min, hv_lo, 0.0, self.height),        # right of the hole
                self._box(-t, t, hv_lo, hv_hi, 0.0, hz_lo),              # below
                self._box(-t, t, hv_lo, hv_hi, hz_hi, self.height)]      # above


class Serpentine(CorridorObstacle):
    """`count` baffles attached alternately to the left and right corridor walls: a horizontal S.

    Top view (first_left = True, count = 3), flight along +u:

        +v ^   left wall  ====================================
           |                  ##                     ##
           |                  ##        (gap)        ##
           |                  ##          ##         ##
           |                  ##          ##         ##
           |                (gap)         ##       (gap)
           |   right wall ====================================
           +----------------------------------------------------> u
                             u_0         u_1        u_2

    Each baffle goes from its own wall (anchor beyond the face) to `gap` [m] from the opposite
    wall face, so the free gap is exactly `gap` wide (if the faces are where left/right say).
    Baffle k is centred at u_k = (k - (count - 1)/2) * spacing: the anchor is the middle of the
    serpentine. Baffles are full height (0 to `height`).

    Parameters
    ----------
    x, y, yaw, anchor : see CorridorObstacle
    left, right : float or (count,)  wall faces at each baffle [m] (see CorridorObstacle)
    height, thickness : baffle top [m] and size along u [m]
    gap : float        free gap at the opposite wall [m]
    spacing : float    distance between consecutive baffles along u [m]
    count : int        number of baffles
    first_left : bool  the first baffle (lowest u) is attached to the left wall
    """

    PARAMS = ("x", "y", "yaw", "left", "right", "anchor", "height", "thickness",
              "gap", "spacing", "count", "first_left")

    def __init__(self, x, y, yaw, left, right, anchor, height, thickness, gap, spacing,
                 count, first_left=True):
        self.x, self.y, self.yaw = x, y, yaw
        self.count, self.first_left = int(count), bool(first_left)
        self.left, self.right, self.anchor = self._per_part(left), self._per_part(right), anchor
        self.height, self.thickness = height, thickness
        self.gap, self.spacing = gap, spacing
        self._check_side()
        if not (gap > 0 and np.all(gap < self.left + self.right)):
            raise ValueError("gap must be > 0 and smaller than the corridor width.")
        if self.count < 1 or spacing <= thickness:
            raise ValueError("count must be >= 1 and spacing > thickness.")

    def u_centers(self):
        """u of each baffle centre [m], shape (count,)."""
        return (np.arange(self.count) - (self.count - 1) / 2) * self.spacing

    def attached_left(self):
        """(count,) bool: baffle k is attached to the left wall."""
        return (np.arange(self.count) % 2 == 0) == self.first_left

    def gap_centers_v(self):
        """v of the centre of each baffle's gap [m], shape (count,)."""
        return np.where(self.attached_left(), -self.right + self.gap / 2,
                        self.left - self.gap / 2)

    def boxes(self):
        t = self.thickness / 2
        out = []
        for k, (u, on_left) in enumerate(zip(self.u_centers(), self.attached_left())):
            left, right = self.left[k], self.right[k]
            if on_left:
                v0, v1 = -right + self.gap, left + self.anchor
            else:
                v0, v1 = -(right + self.anchor), left - self.gap
            out.append(self._box(u - t, u + t, v0, v1, 0.0, self.height))
        return out


class VerticalS(CorridorObstacle):
    """`count` full-width bars alternating low and high: a vertical S.

    Side view (first_low = True, count = 3), flight along +u:

        z ^  - - - - - - - - - - - - - - - - - - -  height (virtual ceiling: nothing above)
          |                    ##
          |                    ##
          |                    ##  <- high bar: z in [high_bottom, height], pass below
          |        ##          ##          ##
          |        ##                      ##   <- low bars: z in [0, low_top], pass above
          |        ##                      ##
        0 +--------+-----------+-----------+-----> u
                  u_0         u_1         u_2

    Bars span the whole corridor width (anchor beyond both faces). Bar k is centred at
    u_k = (k - (count - 1)/2) * spacing. Above a low bar there is nothing up to the ceiling:
    the ceiling is virtual (enforced only by the planner/MPC bounds), so the gap above a low bar
    exists only if the controller respects it.

    Parameters
    ----------
    x, y, yaw, anchor : see CorridorObstacle
    left, right : float or (count,)  wall faces at each bar [m] (see CorridorObstacle)
    height : float       arena ceiling [m] (top of the high bars)
    thickness : float    bar size along u [m]
    low_top : float      top of the low bars [m]
    high_bottom : float  bottom of the high bars [m]
    spacing : float      distance between consecutive bars along u [m]
    count : int          number of bars
    first_low : bool     the first bar (lowest u) is a low one
    """

    PARAMS = ("x", "y", "yaw", "left", "right", "anchor", "height", "thickness",
              "low_top", "high_bottom", "spacing", "count", "first_low")

    def __init__(self, x, y, yaw, left, right, anchor, height, thickness, low_top, high_bottom,
                 spacing, count, first_low=True):
        self.x, self.y, self.yaw = x, y, yaw
        self.spacing, self.count, self.first_low = spacing, int(count), bool(first_low)
        self.left, self.right, self.anchor = self._per_part(left), self._per_part(right), anchor
        self.height, self.thickness = height, thickness
        self.low_top, self.high_bottom = low_top, high_bottom
        self._check_side()
        if not (0 < low_top < height and 0 < high_bottom < height):
            raise ValueError("low_top and high_bottom must lie in (0, height).")
        if self.count < 1 or spacing <= thickness:
            raise ValueError("count must be >= 1 and spacing > thickness.")

    def u_centers(self):
        """u of each bar centre [m], shape (count,)."""
        return (np.arange(self.count) - (self.count - 1) / 2) * self.spacing

    def is_low(self):
        """(count,) bool: bar k is a low one."""
        return (np.arange(self.count) % 2 == 0) == self.first_low

    def gap_centers_z(self):
        """z of the centre of each bar's gap [m], shape (count,): above a low bar (up to the
        ceiling), below a high bar (down to the floor)."""
        return np.where(self.is_low(), (self.low_top + self.height) / 2, self.high_bottom / 2)

    def boxes(self):
        t = self.thickness / 2
        out = []
        for k, (u, low) in enumerate(zip(self.u_centers(), self.is_low())):
            v_min, v_max = -(self.right[k] + self.anchor), self.left[k] + self.anchor
            z0, z1 = (0.0, self.low_top) if low else (self.high_bottom, self.height)
            out.append(self._box(u - t, u + t, v_min, v_max, z0, z1))
        return out


# Class name -> class, used to rebuild obstacles from their dictionaries
OBSTACLE_TYPES = {"Box": Box, "Wall": Wall, "Hoop": Hoop, "WindowWall": WindowWall,
                  "Serpentine": Serpentine, "VerticalS": VerticalS}


def obstacle_from_dict(data):
    """Rebuild an obstacle from the output of its to_dict()."""
    return OBSTACLE_TYPES[data["type"]].from_dict(data)


if __name__ == "__main__":
    # Quick manual check: 4 m long, 0.2 m thick, 3 m tall wall at (1, 2),
    # rotated by 90 deg -> it should extend along the world y axis.
    wall = Wall(x=1.0, y=2.0, length=4.0, thickness=0.2, height=3.0, yaw=np.pi / 2)
    np.set_printoptions(precision=3, suppress=True)
    print(wall.vertices())

    # Floating beam: 4 m long along y, 0.2 m wide, 0.3 m tall, centered at z = 1.5
    beam = Box(center=(5.0, 0.0, 1.5), size=(0.2, 4.0, 0.3))
    print(beam.vertices())

    # Hoop sized for inflation = 0.815 m with kappa = 0.8 (the group must shrink)
    hoop = Hoop.for_clearance(x=7.0, y=0.0, z=1.5, inflation=0.815, kappa=0.8,
                              thickness=0.1, depth=0.1, yaw=np.pi / 4)
    print(f"inner {hoop.inner_radius:.3f}  usable {hoop.usable_radius:.3f}"
          f"  outer {hoop.outer_radius:.3f}")
    print("center", hoop.center(), " normal", hoop.normal())

    # Bounding boxes and dictionary round trip
    for obstacle in (wall, beam, hoop):
        lo, hi = obstacle.aabb()
        data = obstacle.to_dict()
        rebuilt = obstacle_from_dict(data)
        same = all(np.allclose(a, b) for a, b in
                   zip(obstacle.convex_parts(), rebuilt.convex_parts()))
        print(f"{data['type']:4s} aabb {lo} -> {hi}   round trip ok: {same}")
    print(hoop.to_dict())
