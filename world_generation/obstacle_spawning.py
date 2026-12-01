"""Spawn a World inside a gym-pybullet-drones environment.

Run from the repo root:
    python world_generation/obstacle_spawning.py              # demo world
    python world_generation/obstacle_spawning.py --json f.json
    python world_generation/obstacle_spawning.py --seed 0     # random world
"""
import argparse
import os
import sys
import time

import numpy as np
import pybullet as p
from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary
from gym_pybullet_drones.utils.enums import DroneModel, Physics
from gym_pybullet_drones.utils.utils import sync

# Allow "from obstacles import ..." when running this file as a script
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from generators import generate_world  # noqa: E402
from world import World, demo_world  # noqa: E402

OBSTACLE_COLOR = [0.6, 0.6, 0.6, 1.0]  # grey
GATE_COLOR = [1.0, 0.5, 0.0, 1.0]      # orange
VIA_COLOR = [0.0, 0.7, 0.0]            # green debug lines between via points
NORMAL_COLOR = [1.0, 0.0, 0.0]         # red debug lines along gate normals

DEMO_DURATION_SEC = 30.0


def spawn_obstacle(client, obstacle, color=OBSTACLE_COLOR):
    """Spawn any obstacle that exposes convex_parts() as static PyBullet bodies.

    Each convex part becomes its own static body with a convex-hull collision
    shape. The vertices are already in world coordinates, so every body is
    placed at the origin. Returns the list of body ids.
    """
    body_ids = []
    for part in obstacle.convex_parts():
        collision = p.createCollisionShape(
            p.GEOM_MESH, vertices=part.tolist(), physicsClientId=client
        )
        body = p.createMultiBody(
            baseMass=0,  # static obstacle: not affected by gravity or contacts
            baseCollisionShapeIndex=collision,
            baseVisualShapeIndex=-1,  # GUI draws the collision shape itself
            basePosition=[0, 0, 0],
            physicsClientId=client,
        )
        p.changeVisualShape(body, -1, rgbaColor=color, physicsClientId=client)
        body_ids.append(body)
    return body_ids


class ObstacleAviary(CtrlAviary):
    """CtrlAviary whose obstacles come from a World instead of the default URDFs.

    _addObstacles() is called by the parent at every reset() when the env is
    created with obstacles=True.
    """

    def __init__(self, world, **kwargs):
        # Must be set before super().__init__(), which already calls _addObstacles()
        self.world = world
        super().__init__(obstacles=True, **kwargs)

    def _addObstacles(self):
        for obstacle in self.world.obstacles:
            spawn_obstacle(self.CLIENT, obstacle, OBSTACLE_COLOR)
        for hoop in self.world.gates:
            spawn_obstacle(self.CLIENT, hoop, GATE_COLOR)

        if self.GUI:
            # Straight lines between consecutive via points
            via = self.world.via_points()
            for a, b in zip(via[:-1], via[1:]):
                p.addUserDebugLine(a, b, VIA_COLOR, lineWidth=2, physicsClientId=self.CLIENT)
            # Gate crossing directions
            for hoop in self.world.gates:
                c = hoop.center()
                p.addUserDebugLine(c, c + 0.6 * hoop.normal(), NORMAL_COLOR, lineWidth=4,
                                   physicsClientId=self.CLIENT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", help="world JSON file")
    parser.add_argument("--seed", type=int, help="generate a random world with this seed")
    args = parser.parse_args()
    if args.json:
        world = World.load_json(args.json)
    elif args.seed is not None:
        world = generate_world(args.seed)
    else:
        world = demo_world()

    # One drone on the ground below the start point, just as a size reference
    env = ObstacleAviary(
        world,
        drone_model=DroneModel.CF2X,
        num_drones=1,
        initial_xyzs=np.array([[world.start[0], world.start[1], 0.02]]),
        physics=Physics.PYB,
        gui=True,
    )
    env.reset()

    # Camera looking at the arena centre from the side, slightly above
    centre = world.bounds.mean(axis=0)
    p.resetDebugVisualizerCamera(cameraDistance=12.0, cameraYaw=-30.0, cameraPitch=-35.0,
                                 cameraTargetPosition=centre, physicsClientId=env.CLIENT)

    # The drone just sits on the ground (zero motor speeds)
    action = np.zeros((1, 4))
    start = time.time()
    for i in range(int(DEMO_DURATION_SEC * env.CTRL_FREQ)):
        env.step(action)
        sync(i, start, env.CTRL_TIMESTEP)
    env.close()
