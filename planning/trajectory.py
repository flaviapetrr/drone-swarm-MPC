"""Time-parameterized trajectory through a planned route.

A C2 cubic spline p(t) is fitted through the route points (start and goal at rest, waypoints
flown through), so position, velocity and acceleration are continuous: exactly what the MPC
reference (model inversion) needs. Two loops make it usable:

1. collision: if the sampled spline leaves the free space between two route points, the
   midpoint of that route segment is added and the spline is refitted;
2. limits: all times are scaled by one factor k so that max |v| <= V_MAX and max |a| <= A_MAX
   (3D norms). Scaling time does not change the curve, so the collision check still holds.

Optional: time_optimal() retimes that same curve with TOPP-RA (time-optimal path
parameterization, Pham & Pham 2018, library `toppra`): the fastest timing along the curve with
|v| <= margin * V_MAX and |a| <= TOPP_A_MAX, so the drone flies fast on straights and brakes
only before bends. The curve is unchanged (collision check still valid); the result is a
TimeOptimalTrajectory with the same interface as Trajectory (pos, vel, acc, sample, save, ...).
Its acceleration is piecewise continuous (it jumps where TOPP-RA switches between accelerating,
cruising and braking), position and velocity stay continuous.

Run: python -m planning.trajectory --seed 0 [--time-optimal] [--save file.npz]
Load any saved trajectory with load_trajectory(path): it picks the right class from the file.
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
TOPP_MARGIN = 0.85   # TOPP-RA uses this fraction of V_MAX (and of the tilt acceleration below)
TILT_MAX_DEG = 15.0  # [deg] soft tilt limit of the FULL MPC (rules/soft_angle.py)
# [m/s^2] TOPP-RA acceleration limit: tilting by TILT_MAX_DEG gives g * tan(tilt) = 2.63 m/s^2 of
# horizontal acceleration, less than A_MAX, so the tilt is the real limit; 85% of it leaves the
# MPC room (seed 2: tilt stays below 15 deg, 1% slower than 0.85 * A_MAX)
TOPP_A_MAX = TOPP_MARGIN * 9.81 * np.tan(np.radians(TILT_MAX_DEG))   # = 2.23
TOPP_DS = 0.05       # TOPP-RA grid step along the path parameter (the knot times of the spline)
TOPP_N_DIR = 200     # directions of the polyhedron that approximates the ball |a| <= a_max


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


class TimeOptimalTrajectory:
    """The curve of a Trajectory, retimed by TOPP-RA: p(t) = path(s(t)).

    path(s) is the clamped cubic spline through (path_times, points): the same curve as the
    Trajectory it came from, with its knot times used as the path parameter s. The timing s(t)
    comes from the TOPP-RA grid: path velocity sd[i] = ds/dt at ss[i], and constant path
    acceleration sdd on each grid interval, so s(t) is exact and piecewise quadratic.
        vel = path'(s) * sd,   acc = path'(s) * sdd + path''(s) * sd^2
    Same interface as Trajectory (T, pos, vel, acc, sample, sample_positions, save, load);
    there is no `times` attribute on purpose: the knot times are not the flight times here.
    """

    def __init__(self, path_times, points, ss, sd):
        self.path_times = np.asarray(path_times, dtype=float)
        self.points = np.asarray(points, dtype=float)
        self.ss = np.asarray(ss, dtype=float)
        self.sd = np.asarray(sd, dtype=float)
        self.path = CubicSpline(self.path_times, self.points, axis=0, bc_type="clamped")
        self._d1 = self.path.derivative(1)
        self._d2 = self.path.derivative(2)
        ds = np.diff(self.ss)
        # constant path acceleration per interval: sd[i+1]^2 = sd[i]^2 + 2 * sdd[i] * ds[i]
        self.sdd = (self.sd[1:] ** 2 - self.sd[:-1] ** 2) / (2 * ds)
        # interval duration with constant sdd: ds / mean path velocity
        dt = 2 * ds / np.maximum(self.sd[:-1] + self.sd[1:], 1e-12)
        self.t_grid = np.concatenate([[0.0], np.cumsum(dt)])
        self.T = float(self.t_grid[-1])

    def save(self, path):
        """Save the path knots and the TOPP-RA grid to an .npz file: enough to rebuild it exactly."""
        np.savez(path, path_times=self.path_times, points=self.points, ss=self.ss, sd=self.sd)

    @classmethod
    def load(cls, path):
        """TimeOptimalTrajectory rebuilt from a file written by save()."""
        data = np.load(path)
        return cls(data["path_times"], data["points"], data["ss"], data["sd"])

    def _timing(self, t):
        """s, ds/dt and d2s/dt2 at time(s) t (clipped to [0, T])."""
        t = np.clip(np.asarray(t, dtype=float), 0.0, self.T)
        i = np.clip(np.searchsorted(self.t_grid, t, side="right") - 1, 0, len(self.sdd) - 1)
        tau = t - self.t_grid[i]
        s = np.minimum(self.ss[i] + self.sd[i] * tau + 0.5 * self.sdd[i] * tau ** 2, self.ss[-1])
        sd = self.sd[i] + self.sdd[i] * tau
        return s, sd, self.sdd[i]

    def pos(self, t):
        s, _, _ = self._timing(t)
        return self.path(s)

    def vel(self, t):
        s, sd, _ = self._timing(t)
        return self._d1(s) * np.expand_dims(sd, -1)

    def acc(self, t):
        s, sd, sdd = self._timing(t)
        return self._d1(s) * np.expand_dims(sdd, -1) + self._d2(s) * np.expand_dims(sd ** 2, -1)

    def sample(self, dt=SAMPLE_DT):
        """Times (n,) and positions, velocities, accelerations (n, 3) every dt."""
        t = np.append(np.arange(0.0, self.T, dt), self.T)
        return t, self.pos(t), self.vel(t), self.acc(t)

    def sample_positions(self, dt):
        """Times (n,) and positions (n, 3) every dt, last sample at T."""
        t = np.append(np.arange(0.0, self.T, dt), self.T)
        return t, self.pos(t)


def _sphere_directions(n):
    """n unit vectors spread evenly on the sphere (Fibonacci lattice), shape (n, 3)."""
    k = np.arange(n) + 0.5
    polar = np.arccos(1.0 - 2.0 * k / n)
    azimuth = np.pi * (1.0 + 5.0 ** 0.5) * k
    return np.column_stack([np.cos(azimuth) * np.sin(polar),
                            np.sin(azimuth) * np.sin(polar),
                            np.cos(polar)])


def time_optimal(traj, v_max=V_MAX, a_max=TOPP_A_MAX, margin=TOPP_MARGIN, ds=TOPP_DS,
                 n_dir=TOPP_N_DIR, dt=SAMPLE_DT, slow_zones=None):
    """Retime the curve of traj (a Trajectory) with TOPP-RA. Returns (TimeOptimalTrajectory, info).

    Limits (3D norms; margin scales v_max only, a_max is used as given):
    - speed: |path'(s)| * sd <= v, imposed exactly as per-axis bounds proportional to the path
      direction, |path_i'(s) * sd| <= v * |path_i'(s)| / |path'(s)|;
    - acceleration: |a| <= a, approximated from inside by the polyhedron d_j . a <= c * a for
      n_dir directions d_j, where c < 1 shrinks it until it lies inside the ball.
    slow_zones (optional, default None = off): list of (center (3,), radius [m], speed [m/s]);
    where the path is within radius of center, the speed limit is lowered to that speed (the
    smallest one if zones overlap). TOPP-RA brakes before a zone and accelerates after it within
    the same acceleration limit. Meant for obstacles the planner learns about later (e.g. detected
    ones): the path is unchanged, only its timing.
    The trajectory starts and ends at rest. info has the durations before and after and the
    peaks |v|, |a| of the result, checked on a dense sampling (every dt).
    Raises RuntimeError if TOPP-RA finds no feasible timing.
    """
    import toppra as ta
    import toppra.constraint as tc

    ta.setup_logging("WARNING")
    v_lim, a_lim = margin * v_max, a_max

    path = ta.SplineInterpolator(traj.times, traj.points, bc_type="clamped")
    d1 = traj.spline.derivative(1)
    zones = [(np.asarray(c, dtype=float), float(r), float(v)) for c, r, v in (slow_zones or [])]

    def speed_at(s):
        """Speed limit [m/s] at path parameter s: v_lim, lowered inside slow zones."""
        v = v_lim
        if zones:
            # the limit holds only at grid points: also test the neighbouring grid points, so
            # the drone has finished braking when it crosses the zone boundary
            p = traj.spline(np.clip([s - ds, s, s + ds], 0.0, traj.T))
            for center, radius, v_zone in zones:
                if np.linalg.norm(p - center, axis=1).min() < radius:
                    v = min(v, v_zone)
        return v

    def speed_limits(s):
        tangent = d1(s)
        norm = np.linalg.norm(tangent)
        if norm < 1e-9:   # clamped ends: path'(s) = 0, the speed bound is void there
            lim = np.full(3, 1e3)
        else:             # floor avoids a zero bound (and a division by zero) on a flat axis
            lim = speed_at(s) * np.maximum(np.abs(tangent), 1e-6 * norm) / norm
        return np.column_stack([-lim, lim])

    dirs = _sphere_directions(n_dir)
    # c = smallest support of the polyhedron over all unit vectors u, max_j d_j . u, estimated
    # on many random u; scaling by c puts the polyhedron inside the ball
    u = np.random.default_rng(0).normal(size=(100_000, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    c = float((u @ dirs.T).max(axis=1).min())
    bounds = np.full(n_dir, c * a_lim)

    constraints = [
        tc.JointVelocityConstraintVarying(speed_limits),
        tc.SecondOrderConstraint(lambda q, qd, qdd: qdd, lambda q: dirs, lambda q: bounds, dof=3),
    ]
    n_grid = int(np.ceil(traj.T / ds))
    grid = np.linspace(0.0, traj.T, n_grid + 1)
    solver = ta.algorithm.TOPPRA(constraints, path, gridpoints=grid, solver_wrapper="seidel")
    _, sd, _ = solver.compute_parameterization(0.0, 0.0)
    if sd is None or np.isnan(sd).any():
        raise RuntimeError("TOPP-RA found no feasible timing for this path")

    topp = TimeOptimalTrajectory(traj.times, traj.points, grid, np.maximum(sd, 0.0))
    _, _, v, a = topp.sample(dt)
    info = {"T_before": traj.T, "T_after": topp.T, "v_limit": v_lim, "a_limit": a_lim,
            "v_peak": float(np.linalg.norm(v, axis=1).max()),
            "a_peak": float(np.linalg.norm(a, axis=1).max()), "slow_zones": len(zones)}
    return topp, info


def load_trajectory(path):
    """Load a trajectory saved by Trajectory.save or TimeOptimalTrajectory.save."""
    with np.load(path) as data:
        time_optimal_file = "ss" in data.files
    return TimeOptimalTrajectory.load(path) if time_optimal_file else Trajectory.load(path)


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
    parser.add_argument("--time-optimal", action="store_true",
                        help="retime the spline with TOPP-RA (needs the toppra package)")
    parser.add_argument("--margin", type=float, default=TOPP_MARGIN,
                        help=f"fraction of V_MAX used by TOPP-RA (default {TOPP_MARGIN})")
    parser.add_argument("--a-max", type=float, default=TOPP_A_MAX,
                        help=f"TOPP-RA acceleration limit [m/s^2] (default {TOPP_A_MAX:.2f})")
    args = parser.parse_args()

    random.seed(0)
    world = generate_corridor_world(args.seed)
    route, _ = plan_route(world, informed=args.informed, verbose=True)
    traj, info = fit_trajectory(world, route, verbose=True)
    print(f"trajectory: T = {traj.T:.1f} s, {len(traj.points)} knots "
          f"(+{info['added_points']}), time scale k = {info['k']:.2f} "
          f"(peaks before scaling: |v| {info['v_peak_before']:.2f}, |a| {info['a_peak_before']:.2f})")
    if args.time_optimal:
        traj, topp_info = time_optimal(traj, a_max=args.a_max, margin=args.margin)
        print(f"TOPP-RA: T = {topp_info['T_before']:.1f} s -> {topp_info['T_after']:.1f} s, "
              f"peaks |v| {topp_info['v_peak']:.2f} (limit {topp_info['v_limit']:.2f}), "
              f"|a| {topp_info['a_peak']:.2f} (limit {topp_info['a_limit']:.2f})")
    if args.save:
        traj.save(args.save)
        print(f"trajectory saved to {args.save}")
    plot_trajectory(world, route, traj)
    if args.out:
        plt.savefig(args.out, dpi=150, bbox_inches="tight")
    else:
        plt.show()
