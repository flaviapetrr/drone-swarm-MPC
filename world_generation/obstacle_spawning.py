"""Spawn a World inside a gym-pybullet-drones environment.

Run from the repo root:
    python -m world_generation.obstacle_spawning --seed 0         # random corridor world
    python -m world_generation.obstacle_spawning --scene u_trap   # hand-made scene
    python -m world_generation.obstacle_spawning --json f.json    # saved world
    python -m world_generation.obstacle_spawning --seed 0 --hidden   # + hidden obstacles (red)
    python -m world_generation.obstacle_spawning --seed 0 --hidden --top   # view from above
    python -m world_generation.obstacle_spawning --seed 0 --hidden --follow   # chase camera
The demo shows the drones sitting on the ground at their start slots. With --hidden the
reference trajectory is drawn in green and the camera starts at the first hidden obstacle.

Only the floor exists in PyBullet: the arena walls and ceiling are virtual (planner/MPC only).
"""

import argparse
import time

import numpy as np
import pybullet as p
from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary
from gym_pybullet_drones.utils.enums import DroneModel, Physics
from gym_pybullet_drones.utils.utils import sync

from world_generation.generators import generate_corridor_world
from world_generation.scenes import SCENES, make_scene
from world_generation.world import World

OBSTACLE_COLOR = [0.6, 0.6, 0.6, 1.0]   # grey
HIDDEN_COLOR = [0.85, 0.1, 0.1, 1.0]    # red: hidden obstacles (unknown to the planner, but physical)
REFERENCE_COLOR = [0.0, 0.7, 0.0]       # green debug line: reference trajectory
REFERENCE_LINE_STEP = 5                 # draw one reference segment every this many samples
CLEARING_COLOR = [1.0, 0.5, 0.0]        # orange debug lines: clearing circle and axis
LABEL_COLOR = [0.8, 0.0, 0.0]           # red via point numbers
CLEARING_SEGMENTS = 48                  # polyline segments per clearing circle

DEMO_DURATION_SEC = 20.0
TOP_CAMERA_DISTANCE = 32.0              # [m] --top view: far enough to see the whole 36 x 20 m arena
TOP_CAMERA_PITCH = -60.0                # [deg] --top view: tilted, so the walls show their height
FOLLOW_CAMERA_DISTANCE = 5.0            # [m] --follow: camera distance behind the moving point
FOLLOW_CAMERA_PITCH = -40.0             # [deg] --follow: looking down, to see over the corridor walls
FOLLOW_LOOKAHEAD = 0.5                  # [s] --follow: heading from the point this far ahead
FOLLOW_YAW_GAIN = 0.05                  # --follow: camera yaw low-pass per update (0..1)
FOLLOW_UPDATE_STEPS = 4                 # --follow: move the camera every this many control steps
FOLLOW_MARKER_RADIUS = 0.15             # [m] --follow: yellow ball moving along the reference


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


def draw_clearings(client, world):
    """Debug drawing of the via points: clearing circle at the via point altitude, vertical
    axis over the full arena height, and the via point label (S, 1..m, G)."""
    z_lo, z_hi = world.bounds[0, 2], world.bounds[1, 2]
    labels = ["S"] + [str(i + 1) for i in range(len(world.waypoints))] + ["G"]
    angles = np.linspace(0, 2 * np.pi, CLEARING_SEGMENTS + 1)
    for label, wp in zip(labels, world.clearings()):
        c, r = wp.center, wp.clear_radius
        circle = np.column_stack([c[0] + r * np.cos(angles), c[1] + r * np.sin(angles),
                                  np.full_like(angles, c[2])])
        for a, b in zip(circle[:-1], circle[1:]):
            p.addUserDebugLine(a, b, CLEARING_COLOR, lineWidth=2, physicsClientId=client)
        p.addUserDebugLine([c[0], c[1], z_lo], [c[0], c[1], z_hi], CLEARING_COLOR,
                           lineWidth=1, physicsClientId=client)
        p.addUserDebugText(label, [c[0], c[1], c[2] + 0.3], LABEL_COLOR, textSize=2,
                           physicsClientId=client)


def draw_reference(client, points, color=REFERENCE_COLOR, step=REFERENCE_LINE_STEP):
    """Debug polyline through the reference positions (n, 3), one segment every `step` samples."""
    points = np.asarray(points, dtype=float)
    idx = np.append(np.arange(0, len(points) - 1, step), len(points) - 1)
    for a, b in zip(idx[:-1], idx[1:]):
        p.addUserDebugLine(points[a], points[b], color, lineWidth=3, physicsClientId=client)


def spawn_world(world, client, draw=True, hidden=None):
    """Spawn a whole world into an existing PyBullet simulation and return the World.

    world: an int seed (random corridor world, same seed -> same world) or a World.
    client: the PyBullet client id, e.g. env.CLIENT of any gym-pybullet-drones env.
    draw: also draw the clearings and via point labels (debug lines, visible in the GUI).
    hidden: optional hidden obstacles (HiddenObstacle from hidden_obstacles.py, or plain
        obstacles), spawned in red. They are physical from t = 0: only the planner ignores them.

    The returned World gives what the rest of the code needs: world.drone_starts (drone
    start positions), world.via_points(), world.legs(), world.inflation, ...

    BaseAviary.reset() wipes the simulation, so call this again after every reset: the
    simplest place is the env's _addObstacles() (see ObstacleAviary below), e.g.

        def _addObstacles(self):
            spawn_world(SEED, self.CLIENT)
    """
    if not isinstance(world, World):
        world = generate_corridor_world(int(world))
    for obstacle in world.obstacles:
        spawn_obstacle(client, obstacle, OBSTACLE_COLOR)
    for h in hidden or []:
        spawn_obstacle(client, getattr(h, "obstacle", h), HIDDEN_COLOR)
    if draw:
        draw_clearings(client, world)
    return world


class ObstacleAviary(CtrlAviary):
    """CtrlAviary whose obstacles and drone start positions come from a World.

    hidden: optional hidden obstacles, spawned in red (see spawn_world).
    The generator graph (world.meta["graph"]) is never drawn: it is privileged information.
    """

    def __init__(self, world, hidden=None, **kwargs):
        # Must be set before super().__init__(): BaseAviary.__init__ calls _housekeeping(),
        # which calls _addObstacles()
        self.world = world
        self.hidden = hidden
        super().__init__(initial_xyzs=world.drone_starts,
                         num_drones=len(world.drone_starts),
                         obstacles=True,
                         **kwargs)

    def _addObstacles(self):
        """Called by the parent at every reset (obstacles=True)."""
        spawn_world(self.world, self.CLIENT, draw=self.GUI, hidden=self.hidden)


def load_world(args):
    """World from the command line arguments (--json, --scene or --seed)."""
    if args.json:
        return World.load_json(args.json)
    if args.scene:
        return make_scene(args.scene)
    return generate_corridor_world(args.seed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--seed", type=int, default=0, help="random corridor world (default 0)")
    source.add_argument("--scene", choices=sorted(SCENES), help="hand-made scene")
    source.add_argument("--json", help="world JSON file")
    parser.add_argument("--hidden", action="store_true",
                        help="also place and spawn the hidden obstacles (generated worlds only)")
    parser.add_argument("--traj", default=None,
                        help="with --hidden: reference .npz (default planning/trajectories/"
                             "seed_<seed>.npz, else planned)")
    parser.add_argument("--top", action="store_true",
                        help="camera high above the arena, looking down at the whole world")
    parser.add_argument("--follow", action="store_true",
                        help="with --hidden: a camera follows the reference in real time (overrides --top)")
    parser.add_argument("--duration", type=float, default=DEMO_DURATION_SEC, help="[s]")
    args = parser.parse_args()

    if args.follow and not args.hidden:
        parser.error("--follow needs --hidden (the reference trajectory)")
    world = load_world(args)
    hidden, reference = None, None
    if args.hidden:
        from world_generation.hidden_obstacles import place_hidden_obstacles, reference_for_seed
        if world.seed is None:
            parser.error("--hidden needs a generated world (--seed or a generated --json)")
        t_ref, reference, _, _ = reference_for_seed(world, world.seed, args.traj).sample()
        hidden, info = place_hidden_obstacles(world, t_ref, reference)
        for h in hidden:
            parts = "" if h.kind == "window" else f", {h.obstacle.count} parts"
            print(f"leg {h.leg}: {h.kind}{parts}, blocks the reference for "
                  f"t in [{h.t_in:.1f}, {h.t_out:.1f}] s")
    t0 = time.perf_counter()
    env = ObstacleAviary(world, hidden=hidden, drone_model=DroneModel.CF2X, physics=Physics.PYB,
                         gui=True)
    print(f"{world.name}: {len(world.obstacles)} obstacles"
          f"{f' + {len(hidden)} hidden' if hidden else ''} spawned in "
          f"{time.perf_counter() - t0:.2f} s")

    if reference is not None:
        draw_reference(env.CLIENT, reference)
        for h in hidden:
            lo, hi = h.obstacle.aabb()
            p.addUserDebugText(f"{h.kind} (leg {h.leg})", [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2,
                               hi[2] + 0.3], [0.6, 0.0, 0.0], textSize=1.5,
                               physicsClientId=env.CLIENT)
    if args.top and not args.follow:
        # Camera high above the arena centre, tilted down, x to the right
        centre = world.bounds.mean(axis=0)
        p.resetDebugVisualizerCamera(cameraDistance=TOP_CAMERA_DISTANCE, cameraYaw=0.0,
                                     cameraPitch=TOP_CAMERA_PITCH, cameraTargetPosition=[centre[0], centre[1], 0.0],
                                     physicsClientId=env.CLIENT)
    elif hidden:
        # Camera on the first hidden obstacle, looking along the flight direction
        ob = hidden[0].obstacle
        p.resetDebugVisualizerCamera(cameraDistance=6.0, cameraYaw=np.degrees(ob.yaw) - 90.0 - 35.0,
                                     cameraPitch=-25.0, cameraTargetPosition=[ob.x, ob.y, 1.5],
                                     physicsClientId=env.CLIENT)
    else:
        # Camera looking at the arena centre from the start side, from above
        centre = world.bounds.mean(axis=0)
        p.resetDebugVisualizerCamera(cameraDistance=20.0, cameraYaw=-90.0, cameraPitch=-55.0,
                                     cameraTargetPosition=centre, physicsClientId=env.CLIENT)

    if args.follow:
        # A visual-only yellow ball moves along the reference; the camera chases it from behind
        marker = p.createMultiBody(
            baseMass=0.0,
            baseVisualShapeIndex=p.createVisualShape(p.GEOM_SPHERE, radius=FOLLOW_MARKER_RADIUS,
                                                     rgbaColor=[1.0, 0.85, 0.0, 1.0],
                                                     physicsClientId=env.CLIENT),
            basePosition=reference[0], physicsClientId=env.CLIENT)
        lead = reference[np.searchsorted(t_ref, np.minimum(t_ref + FOLLOW_LOOKAHEAD, t_ref[-1]))]
        heading = np.arctan2(lead[:, 1] - reference[:, 1], lead[:, 0] - reference[:, 0])
        heading[-1] = heading[-2]
        cam_yaw = heading[0]
        args.duration = t_ref[-1] + 2.0   # the whole reference, plus a short pause at the goal

    # The drones just sit on the ground (zero motor speeds)
    action = np.zeros((len(world.drone_starts), 4))
    start = time.time()
    for i in range(int(args.duration * env.CTRL_FREQ)):
        env.step(action)
        if args.follow and i % FOLLOW_UPDATE_STEPS == 0:
            k = min(np.searchsorted(t_ref, i * env.CTRL_TIMESTEP), len(t_ref) - 1)
            p.resetBasePositionAndOrientation(marker, reference[k], [0, 0, 0, 1],
                                              physicsClientId=env.CLIENT)
            # Low-pass on the yaw (shortest way round), so the camera turns smoothly
            cam_yaw += FOLLOW_YAW_GAIN * np.arctan2(np.sin(heading[k] - cam_yaw),
                                                    np.cos(heading[k] - cam_yaw))
            p.resetDebugVisualizerCamera(cameraDistance=FOLLOW_CAMERA_DISTANCE,
                                         cameraYaw=np.degrees(cam_yaw) - 90.0,
                                         cameraPitch=FOLLOW_CAMERA_PITCH,
                                         cameraTargetPosition=reference[k],
                                         physicsClientId=env.CLIENT)
        sync(i, start, env.CTRL_TIMESTEP)
    env.close()
