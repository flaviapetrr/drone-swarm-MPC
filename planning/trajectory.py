"""Time-parameterized trajectory through a planned route.

A C2 cubic spline p(t) is fitted through the route points (start and goal at rest, waypoints
flown through), so position, velocity and acceleration are continuous: exactly what the MPC
reference (model inversion) needs. Two loops make it usable:

1. collision: if the sampled spline leaves the free space between two route points, the
   midpoint of that route segment is added and the spline is refitted;
2. limits: all times are scaled by one factor k so that max |v| <= V_MAX and max |a| <= A_MAX
   (3D norms). Scaling time does not change the curve, so the collision check still holds.

Run: python -m planning.trajectory --seed 0
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import CubicSpline

from world_generation.geometry import is_segment_free

# --- parameters -------------------------------------------------------------
V_MAX = 2.0          # [m/s] max speed (3D norm), team decision
A_MAX = 3.0          # [m/s^2] max acceleration (3D norm), team decision
V_CRUISE = 1.5       # [m/s] speed used for the initial time allocation (< V_MAX: room for the spline)
SAMPLE_DT = 0.02     # [s] sampling step for the collision and limit checks
MAX_REFINE = 30      # max refit rounds of the collision loop


class Trajectory:
    """p(t), v(t), a(t) of a cubic spline on [0, T]; t is clipped to that interval."""

    def __init__(self, times, points):
        self.times = np.asarray(times, dtype=float)
        self.points = np.asarray(points, dtype=float)
        # 'clamped': zero velocity at start and goal
        self.spline = CubicSpline(self.times, self.points, axis=0, bc_type="clamped")
        self.T = float(self.times[-1])

    def save(self, path):
        """Save the spline knots (times, points) to an .npz file: enough to rebuild it exactly."""
        np.savez(path, times=self.times, points=self.points)

    @classmethod
    def load(cls, path):
        """Trajectory rebuilt from a file written by save()."""
        data = np.load(path)
        return cls(data["times"], data["points"])

    def _t(self, t):
        return np.clip(t, 0.0, self.T)

    def pos(self, t):
        return self.spline(self._t(t))

    def vel(self, t):
        return self.spline(self._t(t), 1)

    def acc(self, t):
        return self.spline(self._t(t), 2)

    def sample(self, dt=SAMPLE_DT):
        """Times (n,) and positions, velocities, accelerations (n, 3) every dt."""
        t = np.append(np.arange(0.0, self.T, dt), self.T)
        return t, self.pos(t), self.vel(t), self.acc(t)

    def sample_positions(self, dt):
        """Position-only reference for an MPC that tracks positions: times (n,) and positions
        (n, 3) every dt (e.g. the env control timestep), last sample at T."""
        t = np.append(np.arange(0.0, self.T, dt), self.T)
        return t, self.pos(t)


def allocate_times(points, v_cruise=V_CRUISE):
    """Knot times: each route segment takes length / v_cruise."""
    seg = np.linalg.norm(np.diff(points, axis=0), axis=1)
    return np.concatenate([[0.0], np.cumsum(seg / v_cruise)])


def colliding_segments(world, traj, dt=SAMPLE_DT):
    """Indices i of the route segments [knot i, knot i+1] where the sampled spline collides."""
    obstacles = world.obstacle_set()
    t, p, _, _ = traj.sample(dt)
    bad = set()
    for k in range(len(t) - 1):
        if not is_segment_free(obstacles, world.bounds, world.inflation, p[k], p[k + 1]):
            i = np.searchsorted(traj.times, t[k], side="right") - 1
            bad.add(int(min(i, len(traj.times) - 2)))
    return sorted(bad)


def fit_trajectory(world, route, v_cruise=V_CRUISE, v_max=V_MAX, a_max=A_MAX,
                   dt=SAMPLE_DT, max_refine=MAX_REFINE, verbose=False):
    """Collision-free, limit-respecting cubic-spline trajectory through route (N, 3).

    Returns (traj, info): info has the refit rounds, added midpoints and the time scale k.
    Raises RuntimeError if the collision loop does not converge in max_refine rounds.
    """
    points = np.asarray(route, dtype=float)
    n_added = 0
    for rounds in range(max_refine + 1):
        traj = Trajectory(allocate_times(points, v_cruise), points)
        bad = colliding_segments(world, traj, dt)
        if not bad:
            break
        if rounds == max_refine:
            raise RuntimeError(f"spline still collides after {max_refine} refinements "
                               f"(segments {bad})")
        mids = (points[bad] + points[np.array(bad) + 1]) / 2
        points = np.insert(points, np.array(bad) + 1, mids, axis=0)
        n_added += len(bad)
        if verbose:
            print(f"  round {rounds}: {len(bad)} colliding segments -> {len(points)} points")

    # uniform time scaling: v scales as 1/k, a as 1/k^2, the curve stays the same
    _, _, v, a = traj.sample(dt)
    v_peak = np.linalg.norm(v, axis=1).max()
    a_peak = np.linalg.norm(a, axis=1).max()
    k = max(1.0, v_peak / v_max, np.sqrt(a_peak / a_max))
    if k > 1.0:
        traj = Trajectory(traj.times * k, points)
    info = {"rounds": rounds, "added_points": n_added, "k": k,
            "v_peak_before": v_peak, "a_peak_before": a_peak}
    return traj, info


def plot_trajectory(world, route, traj, v_max=V_MAX, a_max=A_MAX):
    """Top view (route polyline and spline) and |v|, |a| profiles with their limits."""
    from world_generation.plot_world import plot_topdown

    fig = plt.figure(figsize=(12, 11))
    gs = fig.add_gridspec(3, 1, height_ratios=[3, 1, 1])
    ax_top = fig.add_subplot(gs[0])
    plot_topdown(world, ax=ax_top)
    ax_top.plot(route[:, 0], route[:, 1], '--', color="tab:purple", linewidth=1, label="route")
    t, p, v, a = traj.sample()
    ax_top.plot(p[:, 0], p[:, 1], '-g', linewidth=2, label="spline")
    ax_top.legend(loc="upper right")

    ax_v = fig.add_subplot(gs[1])
    ax_v.plot(t, np.linalg.norm(v, axis=1), '-b')
    ax_v.axhline(v_max, color="r", linestyle="--")
    ax_v.set_ylabel("|v| [m/s]")
    ax_v.grid(True)
    ax_a = fig.add_subplot(gs[2], sharex=ax_v)
    ax_a.plot(t, np.linalg.norm(a, axis=1), '-b')
    ax_a.axhline(a_max, color="r", linestyle="--")
    ax_a.set_ylabel("|a| [m/s²]")
    ax_a.set_xlabel("t [s]")
    ax_a.grid(True)
    return fig


if __name__ == "__main__":
    import random

    from planning.rrt_star import plan_route
    from world_generation.generators import generate_corridor_world

    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0, help="world seed")
    parser.add_argument("--informed", action="store_true", help="use informed RRT* sampling")
    parser.add_argument("--out", default=None, help="save the plot here instead of showing it")
    parser.add_argument("--save", default=None, help="save the trajectory (.npz) here")
    args = parser.parse_args()

    random.seed(0)
    world = generate_corridor_world(args.seed)
    route, _ = plan_route(world, informed=args.informed, verbose=True)
    traj, info = fit_trajectory(world, route, verbose=True)
    print(f"trajectory: T = {traj.T:.1f} s, {len(traj.points)} knots "
          f"(+{info['added_points']}), time scale k = {info['k']:.2f} "
          f"(peaks before scaling: |v| {info['v_peak_before']:.2f}, |a| {info['a_peak_before']:.2f})")
    if args.save:
        traj.save(args.save)
        print(f"trajectory saved to {args.save}")
    plot_trajectory(world, route, traj)
    if args.out:
        plt.savefig(args.out, dpi=150, bbox_inches="tight")
    else:
        plt.show()
