"""World description: arena, static obstacles, ordered waypoints, start/goal, drone starts.

The global planner plans the formation centroid c; every obstacle is inflated by
`inflation` (the radius of the sphere enclosing the formation, see OBSTACLE_INFLATION in
world_config.py) and c is treated as a point. Via points for the planner are
[start, w1, ..., wm, goal]; legs are consecutive pairs. Every via point has a reserved
clearing: a vertical cylinder of radius clear_radius around it (full arena height) kept
free of obstacles.

Units: metres and radians. Frame: world frame (x forward, y left, z up, ground at z = 0).
"""

import json
from dataclasses import dataclass, field

import numpy as np

from world_generation.geometry import ObstacleSet
from world_generation.obstacles import obstacle_from_dict


def to_plain(value):
    """Recursively convert numpy arrays/scalars and tuples to JSON-ready Python types."""
    if isinstance(value, dict):
        return {str(k): to_plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return to_plain(value.tolist())
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    return value


def formation_offsets(n, r_f):
    """Slot offsets d_i = r_f [cos(2 pi i/n), sin(2 pi i/n), 0], shape (n, 3) [m].

    The offsets are fixed in the world frame (the formation does not rotate).
    """
    angles = 2 * np.pi * np.arange(n) / n
    return r_f * np.column_stack([np.cos(angles), np.sin(angles), np.zeros(n)])


def drone_starts_from_centroid(start, n, r_f, z):
    """Initial drone positions (n, 3) [m]: slots around the start centroid, at altitude z."""
    positions = np.asarray(start, dtype=float)[:3] + formation_offsets(n, r_f)
    positions[:, 2] = z
    return positions


@dataclass
class Waypoint:
    """A via point with its reserved clearing.

    center : (3,) array
        Centroid position [m], world frame.
    clear_radius : float
        Radius of the reserved vertical cylinder around center [m].
    """

    center: np.ndarray
    clear_radius: float

    def __post_init__(self):
        self.center = np.asarray(self.center, dtype=float)
        self.clear_radius = float(self.clear_radius)

    def to_dict(self):
        return {"center": self.center.tolist(), "clear_radius": self.clear_radius}

    @classmethod
    def from_dict(cls, data):
        return cls(**data)


@dataclass
class World:
    """Everything the planner and the simulator need to know about a scene.

    bounds : (2, 3) array
        Arena limits [ARENA_MIN, ARENA_MAX] [m]. The ceiling is virtual (planner/MPC only).
    obstacles : list
        Static obstacles (Box, Wall, ...), each exposing convex_parts().
    waypoints : list of Waypoint
        Intermediate mandatory waypoints, in visiting order (start and goal excluded).
    start, goal : Waypoint
        Centroid at the start (after take-off) and at the goal, with their clearings.
    drone_starts : (N, 3) array
        Initial drone positions on the ground [m].
    inflation : float
        Obstacle inflation [m]: c is free iff it is at least this far from every obstacle
        and from the arena bounds (OBSTACLE_INFLATION in world_config.py).
    name : str
        Generator or scene name.
    seed : int or None
        Generator seed (None for hand-made scenes).
    params : dict
        Generator parameters actually used.
    meta : dict
        Generator output (e.g. meta["graph"], privileged: the planner must never read it).

    Obstacles are treated as immutable once obstacle_set() has been called (it is cached).
    """

    bounds: np.ndarray
    obstacles: list
    waypoints: list
    start: Waypoint
    goal: Waypoint
    drone_starts: np.ndarray
    inflation: float
    name: str = ""
    seed: int | None = None
    params: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)
    _obstacle_set: ObstacleSet | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self):
        self.bounds = np.asarray(self.bounds, dtype=float)
        self.drone_starts = np.asarray(self.drone_starts, dtype=float).reshape(-1, 3)
        self.inflation = float(self.inflation)

    # ---- geometry ---------------------------------------------------------

    def all_convex_parts(self):
        """Convex parts of every obstacle: list of (k, 3) world-frame vertex arrays."""
        return [part for obstacle in self.obstacles for part in obstacle.convex_parts()]

    def obstacle_set(self):
        """ObstacleSet of all convex parts (built once, then cached)."""
        if self._obstacle_set is None:
            self._obstacle_set = ObstacleSet(self.all_convex_parts())
        return self._obstacle_set

    # ---- via points -------------------------------------------------------

    def clearings(self):
        """Via points as Waypoint objects, in order: [start, w1, ..., wm, goal]."""
        return [self.start, *self.waypoints, self.goal]

    def via_points(self):
        """Via point centres [start, w1, ..., wm, goal], shape (m + 2, 3) [m]."""
        return np.array([wp.center for wp in self.clearings()])

    def legs(self):
        """Consecutive via point pairs [(a, b), ...], each a (3,) array [m]."""
        points = self.via_points()
        return list(zip(points[:-1], points[1:]))

    # ---- serialization ----------------------------------------------------

    def to_dict(self):
        """Plain Python dictionary (JSON-ready) that rebuilds the world exactly."""
        return {"name": self.name,
                "seed": self.seed,
                "bounds": self.bounds.tolist(),
                "obstacles": [o.to_dict() for o in self.obstacles],
                "waypoints": [w.to_dict() for w in self.waypoints],
                "start": self.start.to_dict(),
                "goal": self.goal.to_dict(),
                "drone_starts": self.drone_starts.tolist(),
                "inflation": self.inflation,
                "params": to_plain(self.params),
                "meta": to_plain(self.meta)}

    @classmethod
    def from_dict(cls, data):
        """Rebuild a world from the output of to_dict().

        meta["graph"] (if present) gets its nodes back as a (V, 2) array and its edges as
        a list of tuples, the format written by the generator.
        """
        meta = dict(data.get("meta", {}))
        if "graph" in meta:
            graph = dict(meta["graph"])
            graph["nodes"] = np.asarray(graph["nodes"], dtype=float).reshape(-1, 2)
            graph["edges"] = [tuple(e) for e in graph["edges"]]
            meta["graph"] = graph
        return cls(bounds=data["bounds"],
                   obstacles=[obstacle_from_dict(o) for o in data["obstacles"]],
                   waypoints=[Waypoint.from_dict(w) for w in data["waypoints"]],
                   start=Waypoint.from_dict(data["start"]),
                   goal=Waypoint.from_dict(data["goal"]),
                   drone_starts=data["drone_starts"],
                   inflation=data["inflation"],
                   name=data.get("name", ""),
                   seed=data.get("seed"),
                   params=dict(data.get("params", {})),
                   meta=meta)

    def save_json(self, path):
        """Write the world to a JSON file. Returns path."""
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)
        return path

    @classmethod
    def load_json(cls, path):
        """Read a world written by save_json()."""
        with open(path) as f:
            return cls.from_dict(json.load(f))
