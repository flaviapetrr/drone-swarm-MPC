"""Random world generation, built from simple elements.

Every random choice uses the numpy Generator `rng` passed in, so the same
seed always gives the same world.

Units: metres and radians, world frame (x forward, y left, z up).
"""

import numpy as np

import world_config as cfg
from obstacles import Hoop, Wall
from world import World


def _set_gap_edges(gap, lo, hi, clearance_nominal):
    """Update a gap dictionary so that it spans [lo, hi] along y."""
    gap["y"] = (lo + hi) / 2.0
    gap["width"] = hi - lo
    gap["kappa"] = gap["width"] / (2.0 * clearance_nominal)


def make_wall_layer(x, rng, bounds, clearance_nominal):
    """One full-height wall line across the arena (along y) at position x, with gaps.

    - number of gaps: uniform in cfg.N_GAPS_RANGE;
    - gap width = 2 * kappa * clearance_nominal, kappa uniform in cfg.KAPPA_GAP_RANGE
      (kappa < 1: the group has to shrink to pass);
    - gaps are at least cfg.GAP_MIN_SEPARATION apart and inside the arena;
    - the walls fill the rest; pieces shorter than cfg.MIN_WALL_SEGMENT are dropped.

    Returns
    -------
    walls : list of Wall
    gaps : list of dict with keys "y" (gap centre), "width" [m] and "kappa", sorted by y.
    """
    y_min, y_max = bounds[0][1], bounds[1][1]
    height = bounds[1][2]  # walls reach the (virtual) ceiling: they cannot be flown over

    n_gaps = rng.integers(cfg.N_GAPS_RANGE[0], cfg.N_GAPS_RANGE[1] + 1)
    kappas = rng.uniform(*cfg.KAPPA_GAP_RANGE, size=n_gaps)
    widths = 2.0 * kappas * clearance_nominal

    # Free length left once the gaps and the minimum separations are placed.
    # check_config() guarantees it is never negative.
    free = (y_max - y_min) - widths.sum() - (n_gaps - 1) * cfg.GAP_MIN_SEPARATION

    # Split the free length randomly into n_gaps + 1 slacks (before, between, after the gaps)
    cuts = np.sort(rng.uniform(0.0, free, size=n_gaps))

    # Walk from y_min to y_max: slack, gap, separation, slack, gap, ...
    gaps = []
    y = y_min
    previous_cut = 0.0
    for i in range(n_gaps):
        y += cuts[i] - previous_cut  # slack before this gap
        previous_cut = cuts[i]
        gaps.append({"y": y + widths[i] / 2.0, "width": widths[i], "kappa": kappas[i]})
        y += widths[i] + cfg.GAP_MIN_SEPARATION

    # A wall piece between the first/last gap and the arena edge that is too short
    # is dropped: that gap then extends to the edge, so record its real size.
    # (Pieces between two gaps are >= GAP_MIN_SEPARATION, so they are never dropped.)
    first, last = gaps[0], gaps[-1]
    first_lo = first["y"] - first["width"] / 2.0
    if first_lo - y_min < cfg.MIN_WALL_SEGMENT:
        _set_gap_edges(first, y_min, first_lo + first["width"], clearance_nominal)
    last_hi = last["y"] + last["width"] / 2.0
    if y_max - last_hi < cfg.MIN_WALL_SEGMENT:
        _set_gap_edges(last, last_hi - last["width"], y_max, clearance_nominal)

    # Walls are the complement of the gaps over [y_min, y_max]
    walls = []
    wall_start = y_min
    edges = [(g["y"] - g["width"] / 2.0, g["y"] + g["width"] / 2.0) for g in gaps]
    for gap_lo, gap_hi in edges + [(y_max, y_max)]:
        length = gap_lo - wall_start
        if length >= cfg.MIN_WALL_SEGMENT:
            walls.append(Wall(x=x, y=wall_start + length / 2.0, length=length,
                              thickness=cfg.WALL_THICKNESS, height=height, yaw=np.pi / 2))
        wall_start = gap_hi

    return walls, gaps


def make_gate(x_mid, rng, bounds, clearance_nominal):
    """One hoop near x_mid, crossed along +x (up to cfg.GATE_YAW_JITTER).

    - kappa uniform in cfg.KAPPA_GATE_RANGE (kappa < 1: the group has to shrink);
    - x = x_mid +- cfg.GATE_X_JITTER;
    - y uniform with the whole ring inside the arena and the centre at least
      clearance_nominal from the arena sides;
    - z uniform in cfg.GATE_Z_RANGE, restricted so that the ring stays between
      the ground and the ceiling (check_config() guarantees it is not empty).
    """
    kappa = rng.uniform(*cfg.KAPPA_GATE_RANGE)
    hoop = Hoop.for_clearance(x=0.0, y=0.0, z=0.0, clearance=clearance_nominal, kappa=kappa,
                              thickness=cfg.HOOP_THICKNESS, depth=cfg.HOOP_DEPTH)
    r_out = hoop.outer_radius

    hoop.x = x_mid + rng.uniform(-cfg.GATE_X_JITTER, cfg.GATE_X_JITTER)
    # The ring stays inside the arena, and the entry/exit points leave room
    # for the group at nominal size to the arena side
    y_margin = max(r_out, clearance_nominal)
    hoop.y = rng.uniform(bounds[0][1] + y_margin, bounds[1][1] - y_margin)
    hoop.z = rng.uniform(max(cfg.GATE_Z_RANGE[0], r_out),
                         min(cfg.GATE_Z_RANGE[1], bounds[1][2] - r_out))
    hoop.yaw = rng.uniform(-cfg.GATE_YAW_JITTER, cfg.GATE_YAW_JITTER)
    return hoop


def generate_world(seed):
    """Random world: wall layers at cfg.LAYER_X and one gate between each pair of layers.

    The gaps of every layer are stored in world.meta["layers"].
    """
    cfg.check_config()
    rng = np.random.default_rng(seed)
    bounds = np.array([cfg.ARENA_MIN, cfg.ARENA_MAX])

    obstacles = []
    layers = []
    for x in cfg.LAYER_X:
        walls, gaps = make_wall_layer(x, rng, bounds, cfg.CLEARANCE_NOMINAL)
        obstacles += walls
        layers.append({"x": float(x), "gaps": [{k: float(v) for k, v in g.items()} for g in gaps]})

    # One gate in the middle of each zone between two consecutive layers
    gates = [make_gate((x_a + x_b) / 2.0, rng, bounds, cfg.CLEARANCE_NOMINAL)
             for x_a, x_b in zip(cfg.LAYER_X[:-1], cfg.LAYER_X[1:])]

    return World(bounds=bounds, start=cfg.START, goal=cfg.GOAL,
                 clearance_nominal=cfg.CLEARANCE_NOMINAL, clearance_min=cfg.CLEARANCE_MIN,
                 obstacles=obstacles, gates=gates, name="layers + gates", seed=seed,
                 meta={"layers": layers})


if __name__ == "__main__":
    import argparse

    import matplotlib.pyplot as plt

    from plot_world import plot_topdown

    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", help="save the figure here instead of showing it")
    args = parser.parse_args()

    world = generate_world(args.seed)
    for layer in world.meta["layers"]:
        print(f"layer x = {layer['x']}:")
        for g in layer["gaps"]:
            print(f"   gap y = {g['y']:+.2f}  width = {g['width']:.2f}  kappa = {g['kappa']:.2f}")
    for i, h in enumerate(world.gates, 1):
        print(f"gate {i}: x = {h.x:.2f}  y = {h.y:+.2f}  z = {h.z:.2f}  usable r = {h.usable_radius:.2f}"
              f"  kappa = {h.usable_radius / world.clearance_nominal:.2f}")

    plot_topdown(world)
    plt.tight_layout()
    if args.out:
        plt.savefig(args.out, dpi=150)
        print("saved", args.out)
    else:
        plt.show()
