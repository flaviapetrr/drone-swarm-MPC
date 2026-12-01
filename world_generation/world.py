"""World description: arena, obstacles, ordered gates, start and goal.

The world knows nothing about the drones. The only link with whoever flies
through it are the two clearance radii (see world_config.py).

Units: metres and radians, world frame (x forward, y left, z up).
"""

import json
from dataclasses import dataclass, field

import numpy as np

from obstacles import obstacle_from_dict


@dataclass
class World:
    """Everything the planner and the simulator need to know about a scene.

    Attributes
    ----------
    bounds : (2, 3) array
        Arena limits [ARENA_MIN, ARENA_MAX] [m].
    start, goal : (3,) arrays
        Centroid of the flying group at the start and at the end [m].
    clearance_nominal, clearance_min : float
        Radius of the sphere enclosing the group at nominal size and when
        it is as compact as possible [m].
    obstacles : list
        Non-gate obstacles (Wall, Box, ...).
    gates : list of Hoop
        Hoops to fly through, in the order they must be crossed.
    name : str
        Generator or scene that produced the world.
    seed : int or None
        Random seed used by the generator (None for hand-made scenes).
    params : dict
        Generator parameters actually used.
    meta : dict
        Extra information (e.g. number of tries).
    """

    bounds: np.ndarray
    start: np.ndarray
    goal: np.ndarray
    clearance_nominal: float
    clearance_min: float
    obstacles: list = field(default_factory=list)
    gates: list = field(default_factory=list)
    name: str = ""
    seed: int | None = None
    params: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        # Accept tuples or lists and store numpy arrays
        self.bounds = np.asarray(self.bounds, dtype=float)
        self.start = np.asarray(self.start, dtype=float)
        self.goal = np.asarray(self.goal, dtype=float)

    def all_obstacles(self):
        """Obstacles plus gate hoops: everything that must be spawned."""
        return self.obstacles + self.gates

    def gate_entry_exit(self, hoop):
        """Entry and exit points of a gate, each (3,) [m].

        They lie on the hoop axis, GATE_STANDOFF = depth/2 + clearance_nominal
        before and after the centre: there the group sphere just clears the ring.
        """
        standoff = hoop.depth / 2.0 + self.clearance_nominal
        return (hoop.center() - standoff * hoop.normal(),
                hoop.center() + standoff * hoop.normal())

    def via_points(self):
        """Ordered points to visit: [start, g1_in, g1_out, ..., goal], shape (2m+2, 3)."""
        points = [self.start]
        for hoop in self.gates:
            points.extend(self.gate_entry_exit(hoop))
        points.append(self.goal)
        return np.array(points)

    # ---- Serialization ----------------------------------------------------

    def to_dict(self):
        """Plain Python dictionary (JSON-ready) that rebuilds the world exactly."""
        return {"name": self.name,
                "seed": self.seed,
                "bounds": self.bounds.tolist(),
                "start": self.start.tolist(),
                "goal": self.goal.tolist(),
                "clearance_nominal": float(self.clearance_nominal),
                "clearance_min": float(self.clearance_min),
                "obstacles": [o.to_dict() for o in self.obstacles],
                "gates": [g.to_dict() for g in self.gates],
                "params": self.params,
                "meta": self.meta}

    @classmethod
    def from_dict(cls, data):
        """Rebuild a world from the output of to_dict()."""
        data = dict(data)
        data["obstacles"] = [obstacle_from_dict(o) for o in data["obstacles"]]
        data["gates"] = [obstacle_from_dict(g) for g in data["gates"]]
        return cls(**data)

    def save_json(self, path):
        """Write the world to a JSON file."""
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load_json(cls, path):
        """Read a world written by save_json()."""
        with open(path) as f:
            return cls.from_dict(json.load(f))


def demo_world():
    """Small hand-made world: a wall, a floating beam and two gates."""
    from obstacles import Box, Hoop, Wall

    return World(
        bounds=[(0.0, -4.0, 0.0), (14.0, 4.0, 3.0)],
        start=(1.0, 0.0, 1.0),
        goal=(13.0, 0.0, 1.0),
        clearance_nominal=0.815,
        clearance_min=0.35,
        obstacles=[Wall(x=3.0, y=-1.5, length=5.0, thickness=0.2, height=3.0, yaw=np.pi / 2),
                   Box(center=(10.0, 0.0, 2.0), size=(0.2, 8.0, 0.3))],
        gates=[Hoop.for_clearance(x=6.0, y=1.0, z=1.5, clearance=0.815, kappa=1.2,
                                  thickness=0.1, depth=0.1),
               Hoop.for_clearance(x=8.5, y=-1.0, z=1.2, clearance=0.815, kappa=0.8,
                                  thickness=0.1, depth=0.1, yaw=-np.pi / 6)],
        name="demo",
    )


if __name__ == "__main__":
    import os
    import tempfile

    world = demo_world()
    np.set_printoptions(precision=3, suppress=True)
    print("via points:\n", world.via_points())

    # JSON round trip
    path = os.path.join(tempfile.gettempdir(), "world_demo.json")
    world.save_json(path)
    loaded = World.load_json(path)
    print("JSON round trip ok:", loaded.to_dict() == world.to_dict())
    print("obstacles to spawn:", [type(o).__name__ for o in loaded.all_obstacles()])
