"""Score card of ONE saved run: how good is the flight, in numbers, next to a physical lower bound.

Run:  uv run python tries/obstacle_avoidance/scorecard.py results/corridor_window_w1.npz [more .npz ...]

Reads the .npz that tries/obstacle_avoidance/run.py saves (no simulation). The "best possible" column is a
simple estimate of MY OWN (double integrator, a_max = 3 m/s^2, no PID, only the edge of the opening
has to be reached), not a proven optimum: it says how much room there might be, not how much there is.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))  # tries/
from plot_runs import crossing, openings_of, walls_distance  # same distance function as the figure

A_MAX = 3.0        # [m/s^2] team decision (planning/trajectory.py)
OFF_TOL = 0.10     # [m] "on the reference line" = within this distance in y and z


def shift_time(distance, a=A_MAX):
    """Shortest time to move sideways by `distance` and be at rest sideways (bang-bang): 2 sqrt(d/a)."""
    return 2.0 * np.sqrt(max(distance, 0.0) / a)


def overshoot(path, ref, pos_side, x_back):
    """How far `path` goes PAST the reference line (to the other side of the detour) after the wall [m].

    The detour direction is given by pos_side = (drone - reference) at the crossing, per axis (index 1, 2).
    The path may contain NaN (the MPC plan exists only at the samples where the MPC was solved).
    """
    after = (path[:, 0] > x_back) & np.isfinite(path[:, 0])  # samples without a plan (NaN) are skipped
    worst = 0.0
    for axis in (1, 2):
        side = pos_side[axis]
        if abs(side) < 0.05 or not after.any():  # no detour on this axis (e.g. z in a slot)
            continue
        past = -np.sign(side) * (path[after, axis] - ref[after, axis])
        worst = max(worst, float(past.max()))
    return worst


def score(d):
    t, pos, vel, ref = d["t"], d["pos"], d["vel"], d["ref"]
    openings = openings_of(d)   # several walls: timing per wall, "after the wall" = after the LAST wall
    r, dt = float(d["r"]), float(d["mpc_dt"])
    off = np.abs(pos[:, 1:] - ref[:, 1:]).max(axis=1)  # distance to the reference line (y,z)
    away = np.where(off > OFF_TOL)[0]  # samples where the drone is NOT on the line
    speed = np.linalg.norm(vel, axis=1)
    # The log can have a sample at every control step (much faster than the MPC step). Differentiating
    # such a fast, noisy velocity gives nonsense, so acceleration and jerk use one sample per MPC step.
    stride = max(1, int(round(dt / np.median(np.diff(t)))))
    dt_acc = np.median(np.diff(t[::stride]))
    acc = np.diff(vel[::stride], axis=0) / dt_acc
    jerk = np.diff(acc, axis=0) / dt_acc

    rows, needs, best_len = [], [], 0.0
    side = np.zeros(3)  # stays 0 (no overshoot measured) if the first wall is never reached
    for n, opening in enumerate(openings):
        _, x_back, y_lo, y_hi, z_lo, z_hi = opening
        x_mid = 0.5 * (opening[0] + x_back)
        i = crossing(pos, opening)  # drone crosses the wall plane
        if i is None:
            rows.append((f"wall {n + 1}: NOT reached", "-", ""))
            break
        j = int(np.argmax(ref[:, 0] >= x_mid))  # reference crosses it
        side = pos[i] - ref[i]  # which side of the reference line the detour is on, at the crossing
        # lower bound on the sideways detour length: the opening box (shrunk by r) must be reached
        # at the wall; moving at the speed the reference has there. Entering and leaving cost the same.
        need = max(abs(np.clip(ref[j, 1], y_lo + r, y_hi - r) - ref[j, 1]),
                   abs(np.clip(ref[j, 2], z_lo + r, z_hi - r) - ref[j, 2]))
        v_wall = speed[j] if speed[j] > 0.5 else 2.0
        best_len += 2 * v_wall * shift_time(need)   # several walls: sum (rough, as for one wall)
        needs.append(need)
        name = f"wall {n + 1}: " if len(openings) > 1 else ""
        rows += [(f"{name}reached the wall plane at t [s]", f"{t[i]:.2f}", f"reference {t[j]:.2f}"),
                 (f"{name}time lost at the wall [s]", f"{t[i] - t[j]:+.2f}", "about 0 (shift while moving)")]

    rows += [
        ("detour: length along x with offset > 10 cm [m]",
         f"{pos[away[-1], 0] - pos[away[0], 0]:.1f}" if len(away) else "0.0", f"about {best_len:.1f}"),
        ("detour: largest offset from the reference [m]", f"{off.max():.2f}", f"{max(needs, default=0):.2f} (needed at the wall)"),
        ("clearance: smallest distance to the wall [m]", f"{walls_distance(pos, openings).min():+.3f}",
         f">= {r:.3f}, comfortable 0.3"),
        ("overshoot past the reference line, DRONE [m]", f"{overshoot(pos, ref, side, x_back):.3f}", "0"),
        ("overshoot past the reference line, MPC PLAN [m]", f"{overshoot(d['plan1'], ref, side, x_back):.3f}",
         "plan high too: MPC cost; only drone: PID"),
        ("largest speed [m/s]", f"{speed.max():.2f}", "reference speed"),
        ("largest acceleration [m/s^2]", f"{np.linalg.norm(acc, axis=1).max():.2f}", f"<= {A_MAX:.0f}"),
        ("largest jerk [m/s^3]", f"{np.linalg.norm(jerk, axis=1).max():.0f}", "lower is smoother"),
        ("largest slack [m]", f"{d['slack'].max():.4f}", "0"),
    ]
    w = max(len(r_[0]) for r_ in rows)
    print(f"{'':{w}s}   {'this run':>10s}   rough best case / need")
    for name, value, best in rows:
        print(f"{name:{w}s}   {value:>10s}   {best}")


if __name__ == "__main__":
    for f in sys.argv[1:]:
        print(f"\n{f}")
        score(np.load(f))
