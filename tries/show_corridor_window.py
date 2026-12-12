"""Show the corridor_window test scene: straight corridor + hidden wall with an off-axis hole.

The known map (grey) is what the global planner sees; the hidden window wall (red) is unknown
to it, so the straight reference (green) runs into the wall and the MPC must deviate through
the hole.

Run from the repo root:
    python tries/show_corridor_window.py                 # top view + front view of the wall
    python tries/show_corridor_window.py --out results/corridor_window.png
    python tries/show_corridor_window.py --3d            # 3D view
    python tries/show_corridor_window.py --pybullet      # PyBullet GUI, known + hidden obstacles

In your own code:
    from world_generation.scenes import corridor_window
    from planning.trajectory import fit_trajectory
    world, hidden = corridor_window()                    # known map, [WindowWall]
    traj, _ = fit_trajectory(world, world.via_points())  # straight reference
"""

import argparse
import os
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Polygon, Rectangle
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.spatial import ConvexHull

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from planning.trajectory import fit_trajectory
from world_generation import world_config as cfg
from world_generation.plot_world import footprint, plot_topdown
from world_generation.scenes import corridor_window

HIDDEN_COLOR = "tab:red"
TRAJ_COLOR = "tab:green"
DRONE_RADIUS = cfg.R_DRONE + cfg.DELTA   # [m] one drone with its safety margin
FRONT_HALF_WIDTH = 2.0                   # [m] y extent of the front view around the axis
TOP_MARGIN_X = 3.0                       # [m] top view: x margin around start and goal
TOP_HALF_WIDTH = 4.0                     # [m] top view: y extent around the axis
PYBULLET_HIDDEN_RGBA = [0.85, 0.1, 0.1, 1.0]
DEMO_DURATION_SEC = 30.0


def hidden_parts(hidden):
    return [part for obstacle in hidden for part in obstacle.convex_parts()]


def corridor_faces(world, x, y_axis, z):
    """y of the left and right corridor walls (inner faces) at (x, z), measured on the known
    map along y. Returns (y_left, y_right) [m]."""
    ys = np.linspace(y_axis - FRONT_HALF_WIDTH, y_axis + FRONT_HALF_WIDTH, 2001)
    d = world.obstacle_set().distance_lb(np.column_stack([np.full_like(ys, x), ys,
                                                          np.full_like(ys, z)]))
    free = ys[d > 0]
    return free.max(), free.min()


def plot_scene(world, hidden, traj):
    """Top view of the corridor (zoomed) and front view of the hidden wall (y-z plane)."""
    fig, (ax_top, ax_front) = plt.subplots(1, 2, figsize=(15, 5.5),
                                           gridspec_kw={"width_ratios": [2.6, 1]})

    # Top view: known map + hidden wall + reference
    plot_topdown(world, ax=ax_top)
    for part in hidden_parts(hidden):
        ax_top.add_patch(Polygon(footprint(part), closed=True, fc=HIDDEN_COLOR, ec=HIDDEN_COLOR,
                                 hatch="///", alpha=0.8, zorder=5))
    _, p, _, _ = traj.sample()
    ax_top.plot(p[:, 0], p[:, 1], "-", color=TRAJ_COLOR, lw=2, zorder=6, label="reference")
    ax_top.plot([], [], "s", color=HIDDEN_COLOR, label="hidden wall")
    via = world.via_points()
    ax_top.set_xlim(via[:, 0].min() - TOP_MARGIN_X, via[:, 0].max() + TOP_MARGIN_X)
    ax_top.set_ylim(via[:, 1].mean() - TOP_HALF_WIDTH, via[:, 1].mean() + TOP_HALF_WIDTH)
    ax_top.legend(loc="upper right", fontsize=8)

    # Front view (looking along +x, so +y on the left): wall parts, corridor walls, reference
    (_, _, z0), (_, _, z1) = world.bounds
    y_axis = via[:, 1].mean()
    for part in hidden_parts(hidden):
        y_lo, z_lo = part[:, 1].min(), part[:, 2].min()
        y_hi, z_hi = part[:, 1].max(), part[:, 2].max()
        ax_front.add_patch(Rectangle((y_lo, z_lo), y_hi - y_lo, z_hi - z_lo, fc=HIDDEN_COLOR,
                                     ec="darkred", hatch="///", alpha=0.6))
    # corridor inner faces at the wall position (known map, measured along y)
    x_wall = np.mean([o.aabb()[0][0] for o in hidden])
    faces = corridor_faces(world, x_wall - 0.5, y_axis, (z0 + z1) / 2)
    for y_face, side in zip(faces, (1, -1)):
        ax_front.add_patch(Rectangle((y_face, z0), side * FRONT_HALF_WIDTH, z1 - z0,
                                     fc="0.45", alpha=0.9))
    # reference crossing point and the drone sphere around it
    k = np.argmin(np.abs(p[:, 0] - x_wall))
    ax_front.add_patch(Circle((p[k, 1], p[k, 2]), DRONE_RADIUS, fill=False, color=TRAJ_COLOR,
                              lw=1.5, label=f"drone r = {DRONE_RADIUS:.3f} m"))
    ax_front.plot(p[k, 1], p[k, 2], "o", color=TRAJ_COLOR, label="reference")
    ax_front.set_xlim(y_axis + FRONT_HALF_WIDTH, y_axis - FRONT_HALF_WIDTH)   # +y on the left
    ax_front.set_ylim(z0, z1)
    ax_front.set_aspect("equal")
    ax_front.set_xlabel("y [m]  (+y = left)")
    ax_front.set_ylabel("z [m]")
    ax_front.set_title(f"hidden wall at x = {x_wall:.2f} m, looking along +x", fontsize=9)
    ax_front.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    return fig


def plot_scene_3d(world, hidden, traj):
    """3D view of the corridor only: its two inner wall faces (translucent grey), the hidden
    wall (red) and the reference (green). The rest of the arena is solid wall and would hide
    everything, so it is not drawn (plot_3d of the whole world is unreadable here)."""
    fig = plt.figure(figsize=(13, 6))
    ax = fig.add_subplot(projection="3d")
    (_, _, z0), (_, _, z1) = world.bounds
    via = world.via_points()
    y_axis = via[:, 1].mean()
    # straight part of the corridor: between the two clearings
    xa = via[0, 0] + world.start.clear_radius
    xb = via[-1, 0] - world.goal.clear_radius
    for y_face in corridor_faces(world, (xa + xb) / 2, y_axis, (z0 + z1) / 2):
        quad = [[xa, y_face, z0], [xb, y_face, z0], [xb, y_face, z1], [xa, y_face, z1]]
        ax.add_collection3d(Poly3DCollection([quad], facecolor="0.6", edgecolor="0.3",
                                             alpha=0.15))
    faces = []
    for part in hidden_parts(hidden):
        hull = ConvexHull(part)
        faces += [part[s] for s in hull.simplices]
    ax.add_collection3d(Poly3DCollection(faces, facecolor=HIDDEN_COLOR, edgecolor="none",
                                         alpha=0.7))
    _, p, _, _ = traj.sample()
    ax.plot(*p.T, "-", color=TRAJ_COLOR, lw=2, label="reference")
    ax.scatter(*via.T, color="tab:red", s=20)
    for label, c in zip(("S", "G"), via[[0, -1]]):
        ax.text(*c, f" {label}", color="tab:red", weight="bold")

    x_lo, x_hi = via[0, 0] - 1.0, via[-1, 0] + 1.0
    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(y_axis - FRONT_HALF_WIDTH, y_axis + FRONT_HALF_WIDTH)
    ax.set_zlim(z0, z1)
    ax.set_box_aspect((x_hi - x_lo, 2 * FRONT_HALF_WIDTH, z1 - z0))
    ax.set_yticks([y_axis - FRONT_HALF_WIDTH, y_axis, y_axis + FRONT_HALF_WIDTH])
    ax.set_zticks(np.arange(z0, z1 + 1e-9, 1.0))
    ax.view_init(elev=20, azim=-60)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_zlabel("z [m]")
    ax.set_title(f"{world.name}: corridor walls (grey), hidden wall (red), reference (green)")
    return fig


def run_pybullet(world, hidden, traj, duration):
    """PyBullet GUI: known obstacles (grey), hidden wall (red), reference (green debug line).
    The drones just sit on the ground at their start slots."""
    import pybullet as pb
    from gym_pybullet_drones.utils.enums import DroneModel, Physics
    from gym_pybullet_drones.utils.utils import sync

    from world_generation.obstacle_spawning import ObstacleAviary, spawn_obstacle

    class WindowAviary(ObstacleAviary):
        def _addObstacles(self):   # called at every reset: spawn both layers
            super()._addObstacles()
            for obstacle in hidden:
                spawn_obstacle(self.CLIENT, obstacle, PYBULLET_HIDDEN_RGBA)

    env = WindowAviary(world, drone_model=DroneModel.CF2X, physics=Physics.PYB, gui=True)
    _, p, _, _ = traj.sample()
    for a, b in zip(p[:-1:5], p[5::5]):
        pb.addUserDebugLine(a, b, [0.0, 0.7, 0.0], lineWidth=3, physicsClientId=env.CLIENT)
    target = np.mean([o.aabb()[0] + o.aabb()[1] for o in hidden], axis=0) / 2
    pb.resetDebugVisualizerCamera(cameraDistance=8.0, cameraYaw=-60.0, cameraPitch=-25.0,
                                  cameraTargetPosition=target, physicsClientId=env.CLIENT)
    action = np.zeros((len(world.drone_starts), 4))
    start = time.time()
    for i in range(int(duration * env.CTRL_FREQ)):
        env.step(action)
        sync(i, start, env.CTRL_TIMESTEP)
    env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--3d", dest="three_d", action="store_true", help="3D view")
    parser.add_argument("--pybullet", action="store_true", help="PyBullet GUI instead of plots")
    parser.add_argument("--duration", type=float, default=DEMO_DURATION_SEC,
                        help="PyBullet demo length [s]")
    parser.add_argument("--out", help="save the figure here instead of showing it")
    args = parser.parse_args()

    world, hidden = corridor_window()
    traj, _ = fit_trajectory(world, world.via_points())
    print(f"{world.name}: {len(world.obstacles)} known boxes, {len(hidden)} hidden obstacle(s), "
          f"reference T = {traj.T:.1f} s")

    if args.pybullet:
        run_pybullet(world, hidden, traj, args.duration)
    else:
        fig = plot_scene_3d(world, hidden, traj) if args.three_d else plot_scene(world, hidden, traj)
        if args.out:
            fig.savefig(args.out, dpi=150, bbox_inches="tight")
            print("saved", args.out)
        else:
            plt.show()
