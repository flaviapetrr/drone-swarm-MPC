"""Spawn our parametric obstacles inside a gym-pybullet-drones environment.

Run from the repo root:
    python world_generation/obstacle_spawning.py
"""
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
from obstacles import Hoop, Wall  # noqa: E402

OBSTACLE_COLOR = [0.6, 0.6, 0.6, 1.0]  # grey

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
    """CtrlAviary whose obstacles are our own instead of the default URDFs.

    _addObstacles() is called by the parent at every reset() when the env is
    created with obstacles=True.
    """

    def _addObstacles(self):
        # Test wall: 4 m long along y, 0.2 m thick, 3 m tall, 2 m in front of the drone
        wall = Wall(x=2.0, y=0.0, length=4.0, thickness=0.2, height=3.0, yaw=np.pi / 2)
        spawn_obstacle(self.CLIENT, wall)

        # Test hoop: opening of radius 0.5 m centered at 1 m height, 2 m behind
        # the drone, crossed along the world x axis
        hoop = Hoop(x=-2.0, y=0.0, z=1.0, inner_radius=0.5, thickness=0.1, depth=0.1)
        spawn_obstacle(self.CLIENT, hoop)


if __name__ == "__main__":
    env = ObstacleAviary(
        drone_model=DroneModel.CF2X,
        num_drones=1,
        initial_xyzs=np.array([[0.0, 0.0, 0.02]]),
        physics=Physics.PYB,
        gui=True,
        obstacles=True,
    )
    env.reset()

    # The drone just sits on the ground (zero motor speeds)
    action = np.zeros((1, 4))
    start = time.time()
    for i in range(int(DEMO_DURATION_SEC * env.CTRL_FREQ)):
        env.step(action)
        sync(i, start, env.CTRL_TIMESTEP)
    env.close()
