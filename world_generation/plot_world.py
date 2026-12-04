"""Plots of a World: top view and 3D view.

Run from the repo root:
    python -m world_generation.plot_world --seed 0 --out results/world_seed0.png
    python -m world_generation.plot_world --scene u_trap
    python -m world_generation.plot_world --gallery 9 --out results/gallery.png
    python -m world_generation.plot_world --seed 3 --graph --cfree     # debug overlays
    python -m world_generation.plot_world --seed 0 --3d
Without --out the figure is shown in a window.

Units: metres. Frame: world frame (x forward, y left, z up).
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Polygon, Rectangle
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.spatial import ConvexHull

from world_generation import world_config as cfg
from world_generation.generators import generate_corridor_world
from world_generation.scenes import SCENES, make_scene
from world_generation.world import World

GROUND_COLOR = "0.45"          # parts standing on the ground (walls)
FLOATING_COLOR = "tab:blue"    # parts that do not touch the ground (can be passed under)
CLEARING_COLOR = "tab:orange"
VIA_COLOR = "tab:red"
GRAPH_COLOR = "tab:blue"
CFREE_RES = 0.1                # [m] grid resolution of the free-space shading


def _via_labels(world):
    return ["S"] + [str(i + 1) for i in range(len(world.waypoints))] + ["G"]


def _formation_radius(world):
    return world.params.get("R_F", cfg.R_F)


def footprint(part):
    """2D convex polygon (k, 2) of a convex part seen from above."""
    xy = part[:, :2]
    return xy[ConvexHull(xy).vertices]


def plot_topdown(world, ax=None, show_inflation=True, show_graph=False, show_cfree=False):
    """Top view: arena, obstacles, clearings, numbered via points, start and goal.

    show_inflation: at start and goal, draw the formation circle (R_F, solid) and the
        inflation circle (dashed): the formation must fit in it.
    show_graph: overlay the generator graph meta["graph"]. Debug only: it is privileged
        information that the planner must never use.
    show_cfree: shade the free space of the centroid (green). 2.5D shortcut: evaluated on a
        single horizontal slice at mid-height, so it is exact only when every obstacle is
        full height (true for the corridor generator and the scenes).
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(12, 7.5))
    (x0, y0, z0), (x1, y1, z1) = world.bounds

    if show_cfree:
        xs = np.arange(x0 + CFREE_RES / 2, x1, CFREE_RES)
        ys = np.arange(y0 + CFREE_RES / 2, y1, CFREE_RES)
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        pts = np.column_stack([X.ravel(), Y.ravel(), np.full(X.size, (z0 + z1) / 2)])
        free = world.obstacle_set().distance_lb(pts) >= world.inflation
        r = world.inflation
        free &= (pts[:, 0] >= x0 + r) & (pts[:, 0] <= x1 - r)
        free &= (pts[:, 1] >= y0 + r) & (pts[:, 1] <= y1 - r)
        ax.imshow(free.reshape(X.shape).T, origin="lower", extent=[x0, x1, y0, y1],
                  cmap="Greens", alpha=0.3, vmin=0, vmax=1.5, zorder=0)

    # Arena and obstacles (one polygon per convex part)
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, lw=1.5, color="k"))
    for part in world.all_convex_parts():
        floating = part[:, 2].min() > z0 + 1e-9
        ax.add_patch(Polygon(footprint(part), closed=True, lw=0.2,
                             fc=FLOATING_COLOR if floating else GROUND_COLOR,
                             ec="0.2", alpha=0.35 if floating else 0.9, zorder=1))

    if show_graph and "graph" in world.meta:
        graph = world.meta["graph"]
        nodes = np.asarray(graph["nodes"])
        for a, b in graph["edges"]:
            ax.plot(*nodes[[a, b]].T, "--", color=GRAPH_COLOR, lw=0.8, zorder=2)
        ax.plot(*nodes.T, ".", color=GRAPH_COLOR, ms=4, zorder=2)

    # Clearings and via points
    via = world.via_points()
    ax.plot(via[:, 0], via[:, 1], ":", color=VIA_COLOR, lw=0.8, zorder=3)
    for label, wp in zip(_via_labels(world), world.clearings()):
        c = wp.center
        ax.add_patch(Circle(c[:2], wp.clear_radius, fill=False, ls=":", lw=1.2,
                            color=CLEARING_COLOR, zorder=3))
        ax.plot(*c[:2], "o", color=VIA_COLOR, ms=4, zorder=4)
        ax.annotate(f"{label}  z={c[2]:.1f}", c[:2], textcoords="offset points",
                    xytext=(5, 5), fontsize=8, color=VIA_COLOR, weight="bold", zorder=4)

    if show_inflation:
        r_f = _formation_radius(world)
        for wp in (world.start, world.goal):
            ax.add_patch(Circle(wp.center[:2], r_f, fill=False, lw=0.8, color="k", zorder=3))
            ax.add_patch(Circle(wp.center[:2], world.inflation, fill=False, ls="--", lw=0.8,
                                color="k", zorder=3))
        ax.plot(*world.drone_starts[:, :2].T, "k.", ms=3, zorder=4)

    ax.set_xlim(x0 - 0.5, x1 + 0.5)
    ax.set_ylim(y0 - 0.5, y1 + 0.5)
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    title = world.name if world.seed is None else f"{world.name}  seed {world.seed}"
    if "n_boxes" in world.meta:
        title += f"  ({world.meta['n_boxes']} boxes, blocked legs {world.meta['blocked_legs']})"
    ax.set_title(title, fontsize=9)
    return ax


def plot_3d(world, ax=None):
    """3D view: convex parts as hull faces, via points, clearings as wire cylinders."""
    if ax is None:
        fig = plt.figure(figsize=(12, 8))
        ax = fig.add_subplot(projection="3d")
    (x0, y0, z0), (x1, y1, z1) = world.bounds

    # Hull faces: tops dark, sides light and almost transparent, bottoms skipped
    # (hundreds of overlapping translucent walls are unreadable otherwise)
    tops, sides = [], []
    for part in world.all_convex_parts():
        hull = ConvexHull(part)
        for simplex, eq in zip(hull.simplices, hull.equations):
            nz = eq[2]
            if nz > 0.9:
                tops.append(part[simplex])
            elif nz > -0.9:
                sides.append(part[simplex])
    if sides:
        ax.add_collection3d(Poly3DCollection(sides, facecolor="0.75", edgecolor="none",
                                             alpha=0.12))
    if tops:
        ax.add_collection3d(Poly3DCollection(tops, facecolor="0.35", edgecolor="none",
                                             alpha=0.9))

    angles = np.linspace(0, 2 * np.pi, 40)
    for label, wp in zip(_via_labels(world), world.clearings()):
        c, r = wp.center, wp.clear_radius
        cx, cy = c[0] + r * np.cos(angles), c[1] + r * np.sin(angles)
        for z in (z0, z1):
            ax.plot(cx, cy, np.full_like(angles, z), color=CLEARING_COLOR, lw=0.6)
        for k in range(0, len(angles) - 1, 5):
            ax.plot([cx[k]] * 2, [cy[k]] * 2, [z0, z1], color=CLEARING_COLOR, lw=0.4)
        ax.scatter(*c, color=VIA_COLOR, s=20)
        ax.text(*c, f" {label}", color=VIA_COLOR, fontsize=9, weight="bold")
    via = world.via_points()
    ax.plot(*via.T, ":", color=VIA_COLOR, lw=0.8)

    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_zlim(z0, z1)
    ax.set_box_aspect((x1 - x0, y1 - y0, z1 - z0))
    ax.view_init(elev=55, azim=-75)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_zlabel("z [m]")
    ax.set_title(world.name if world.seed is None else f"{world.name}  seed {world.seed}")
    return ax


def plot_gallery(seeds, **topdown_kwargs):
    """Grid of top views of generated worlds, one per seed. Returns the figure."""
    seeds = list(seeds)
    n_cols = int(np.ceil(np.sqrt(len(seeds))))
    n_rows = int(np.ceil(len(seeds) / n_cols))
    fig, axs = plt.subplots(n_rows, n_cols, figsize=(6 * n_cols, 3.9 * n_rows), squeeze=False)
    for ax, seed in zip(axs.ravel(), seeds):
        plot_topdown(generate_corridor_world(seed), ax, **topdown_kwargs)
    for ax in axs.ravel()[len(seeds):]:
        ax.axis("off")
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--seed", type=int, default=0, help="random corridor world (default 0)")
    source.add_argument("--scene", choices=sorted(SCENES), help="hand-made scene")
    source.add_argument("--json", help="world JSON file")
    source.add_argument("--gallery", type=int, metavar="N", help="top views of seeds 0..N-1")
    parser.add_argument("--3d", dest="three_d", action="store_true", help="3D view")
    parser.add_argument("--graph", action="store_true", help="overlay the generator graph (debug)")
    parser.add_argument("--cfree", action="store_true", help="shade the centroid free space")
    parser.add_argument("--out", help="save the figure here instead of showing it")
    args = parser.parse_args()

    options = dict(show_graph=args.graph, show_cfree=args.cfree)
    if args.gallery:
        fig = plot_gallery(range(args.gallery), **options)
    else:
        if args.json:
            world = World.load_json(args.json)
        elif args.scene:
            world = make_scene(args.scene)
        else:
            world = generate_corridor_world(args.seed)
        if args.three_d:
            ax = plot_3d(world)
        else:
            ax = plot_topdown(world, **options)
        fig = ax.figure
    fig.tight_layout()
    if args.out:
        fig.savefig(args.out, dpi=150)
        print("saved", args.out)
    else:
        plt.show()
