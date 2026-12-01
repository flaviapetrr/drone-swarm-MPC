"""Top-down plot of a World.

Run from the world_generation folder:
    python plot_world.py                       # shows the demo world
    python plot_world.py --out ../results/world_demo.png
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Polygon, Rectangle
from scipy.spatial import ConvexHull

from obstacles import Hoop
from world import World, demo_world

GROUND_COLOR = "0.45"      # obstacles standing on the ground (walls, poles)
FLOATING_COLOR = "tab:blue"  # obstacles that do not touch the ground (beams): can be passed under
GATE_COLOR = "tab:orange"


def footprint(part):
    """2D convex polygon (k, 2) of a convex part seen from above."""
    xy = part[:, :2]
    return xy[ConvexHull(xy).vertices]


def plot_topdown(world, ax=None):
    """Draw the arena, obstacles, gates, via points, start and goal seen from above.

    Floating obstacles (bottom above the ground) are drawn transparent, because
    the group may pass under or over them.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(12, 7))

    # Arena
    (x0, y0, _), (x1, y1, _) = world.bounds
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, lw=1.5, color="k"))

    # Obstacles and gates: one polygon per convex part
    for obstacle in world.all_obstacles():
        is_gate = isinstance(obstacle, Hoop)
        for part in obstacle.convex_parts():
            floating = part[:, 2].min() > 1e-9
            if is_gate:
                color, alpha = GATE_COLOR, 0.9
            elif floating:
                color, alpha = FLOATING_COLOR, 0.35
            else:
                color, alpha = GROUND_COLOR, 0.9
            ax.add_patch(Polygon(footprint(part), closed=True, color=color, alpha=alpha))

    # Gate crossing directions
    for hoop in world.gates:
        c, n = hoop.center(), hoop.normal()
        ax.arrow(c[0], c[1], 0.6 * n[0], 0.6 * n[1], width=0.03, color="tab:red", zorder=5)

    # Via points, connected in order by straight dashed lines
    via = world.via_points()
    ax.plot(via[:, 0], via[:, 1], "--", color="tab:green", lw=1, zorder=4)
    ax.plot(via[:, 0], via[:, 1], "o", color="tab:green", ms=4, zorder=6)
    for i, p in enumerate(via):
        ax.annotate(str(i), p[:2], textcoords="offset points", xytext=(4, 4), fontsize=8)

    # Start and goal with the nominal and minimum clearance circles
    for point, label in ((world.start, "start"), (world.goal, "goal")):
        ax.add_patch(Circle(point[:2], world.clearance_nominal, fill=False, ls="--", color="k"))
        ax.add_patch(Circle(point[:2], world.clearance_min, fill=False, ls=":", color="k"))
        ax.annotate(label, point[:2], textcoords="offset points", xytext=(0, -14),
                    ha="center", fontsize=9)

    ax.set_xlim(x0 - 0.5, x1 + 0.5)
    ax.set_ylim(y0 - 0.5, y1 + 0.5)
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title(f"{world.name}  (seed {world.seed})")
    return ax


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", help="world JSON file (default: demo world)")
    parser.add_argument("--out", help="save the figure here instead of showing it")
    args = parser.parse_args()

    world = World.load_json(args.json) if args.json else demo_world()
    plot_topdown(world)
    plt.tight_layout()
    if args.out:
        plt.savefig(args.out, dpi=150)
        print("saved", args.out)
    else:
        plt.show()
