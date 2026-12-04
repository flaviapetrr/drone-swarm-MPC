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
    """Convert numpy arrays/scalars to plain Python lists/floats (JSON-ready)."""
    if isinstance(value, np.ndarray):
        return value.tolist()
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


# Class name -> class, used to rebuild obstacles from their dictionaries
OBSTACLE_TYPES = {"Box": Box, "Wall": Wall, "Hoop": Hoop}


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
