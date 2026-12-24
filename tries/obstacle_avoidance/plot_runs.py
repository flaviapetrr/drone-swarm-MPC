"""Plot and numbers of one run of tries/obstacle_avoidance/run.py (read from its saved .npz).

    uv run python tries/obstacle_avoidance/plot_runs.py results/corridor_window_w1.npz [--no-show]
    uv run python tries/obstacle_avoidance/plot_runs.py run1.npz run2.npz run3.npz   # compare up to 4 runs

Shows where the drone went compared with the reference and with what the MPC aimed at
(the target the MPC tracked), plus how far the real drone is from the MPC's own plan.
The figure is saved next to the .npz.
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np

DRONE_COLOR, TARGET_COLOR = "#257de0", "#f47230"   # blue: drone, orange: MPC target
RUN_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]   # one colour per run when comparing
REF_COLOR, WALL_COLOR = "0.45", "0.25"
BOX_NAMES = {0: "BEFORE", 1: "THROUGH", 2: "AFTER"}                       # rules/corridor.py
BACK_TOL = 0.10   # [m] "back on the reference line" = within this distance in y and z


def wall_distance(pos, opening):
    """Distance [m] from points (n, 3) to the wall: a slab with one rectangular hole."""
    x_front, x_back, y_lo, y_hi, z_lo, z_hi = opening
    dx = np.maximum(np.maximum(x_front - pos[:, 0], pos[:, 0] - x_back), 0.0)
    inside_hole = (pos[:, 1] > y_lo) & (pos[:, 1] < y_hi) & (pos[:, 2] > z_lo) & (pos[:, 2] < z_hi)
    edge = np.minimum.reduce([pos[:, 1] - y_lo, y_hi - pos[:, 1], pos[:, 2] - z_lo, z_hi - pos[:, 2]])
    return np.hypot(dx, np.where(inside_hole, edge, 0.0))


def openings_of(d):
    """(n_walls, 6) array of the walls of a run (older runs saved only one wall, as 'opening')."""
    return np.atleast_2d(d["openings"]) if "openings" in d.files else np.atleast_2d(d["opening"])


def walls_distance(pos, openings):
    """Distance [m] from points (n, 3) to the nearest of several walls."""
    return np.min([wall_distance(pos, o) for o in openings], axis=0)


def crossing(pos, opening):
    """Index of the first sample at or past the middle of the wall, or None if never reached."""
    x_mid = (opening[0] + opening[1]) / 2
    return int(np.argmax(pos[:, 0] >= x_mid)) if (pos[:, 0] >= x_mid).any() else None


def side_sign(pos, ref, i):
    """+1 or -1 per axis (y, z): the side of the reference line the detour is on at sample i, so
    that "negative = past the reference line" holds for a hole on either side (+1 if no detour)."""
    side = pos[i, 1:] - ref[i, 1:]
    return np.where(np.abs(side) < 0.05, 1.0, np.sign(side))


def forward_fill(a):
    """Replace NaN rows by the last valid row (the target only changes at each MPC solve)."""
    a = a.copy()
    for i in range(1, len(a)):
        if np.isnan(a[i]).any():
            a[i] = a[i - 1]
    return a


def numbers(d):
    """Dictionary of the numbers that describe the run."""
    t, pos, ref = d["t"], d["pos"], d["ref"]
    openings, r = openings_of(d), float(d["r"])
    out = {}
    out["mode"] = str(d["mode"])
    out["distance to wall: smallest [m]"] = f"{walls_distance(pos, openings).min():+.3f}   (need >= {r:.3f})"

    i_cross = None
    for n, opening in enumerate(openings):
        x_front, x_back, y_lo, y_hi, z_lo, z_hi = opening
        name = f"wall {n + 1} " if len(openings) > 1 else ""
        i = crossing(pos, opening)
        if i is None:
            out[f"{name}crossing"] = "the drone never reached the wall"
            i_cross = None
            break
        i_cross = i
        y, z = pos[i_cross, 1], pos[i_cross, 2]
        margin = min(y - y_lo, y_hi - y, z - z_lo, z_hi - z)
        out[f"{name}crossing: time [s]"] = f"{t[i_cross]:.2f}   (reference is at the wall at {t[np.argmax(ref[:, 0] >= (x_front + x_back) / 2)]:.2f} s)"
        out[f"{name}crossing: y, z [m]"] = f"{y:.2f}, {z:.2f}   (hole centre {(y_lo + y_hi) / 2:.2f}, {(z_lo + z_hi) / 2:.2f})"
        out[f"{name}crossing: gap to hole edge [m]"] = f"{margin:.3f}   (need >= {r:.3f})"
    if i_cross is not None:   # after the LAST wall
        after = slice(i_cross, None)
        sy, sz = side_sign(pos, ref, i_cross)
        dy, dz = sy * (pos[after, 1] - ref[after, 1]), sz * (pos[after, 2] - ref[after, 2])
        out["after the wall: lowest y - ref [m]"] = f"{dy.min():+.2f}   (negative = past the reference line)"
        out["after the wall: lowest z - ref [m]"] = f"{dz.min():+.2f}   (negative = below the reference line)"
        near = (np.abs(dy) < BACK_TOL) & (np.abs(dz) < BACK_TOL)
        stay = next((j for j in range(len(near)) if near[j:].all()), None)
        out["metres after the wall until back on the line"] = (
            f"{pos[i_cross + stay, 0] - x_back:.1f}" if stay is not None else "never")

    speed = np.linalg.norm(d["vel"], axis=1)
    out["speed: max / mean [m/s]"] = f"{speed.max():.2f} / {speed.mean():.2f}"
    err = plan_error(d)
    if len(err):
        out["drone vs MPC plan after 0.1 s: mean / max [m]"] = f"{err[:, 1].mean():.3f} / {err[:, 1].max():.3f}"
    out["largest slack used [m]"] = f"{np.nanmax(d['slack']):.4f}   (0 = the wall limits were never broken)"
    box = d["box"].astype(int)
    wall = d["wall"].astype(int) if "wall" in d.files else np.zeros_like(box)
    names = BOX_NAMES
    prefix = (lambda w: f"w{w + 1} ") if len(openings) > 1 else (lambda w: "")
    changes = [f"{prefix(wall[i])}{names.get(int(b), b)} @ {t[i]:.1f} s" for i, b in enumerate(box)
               if i == 0 or b != box[i - 1] or wall[i] != wall[i - 1]]
    out["region of step 1"] = " -> ".join(changes)
    return out


def plan_error(d):
    """(n, 2) rows [x of the drone, |position after mpc_dt - plan of the MPC for it|]."""
    t, pos, plan1 = d["t"], d["pos"], d["plan1"]
    rows = []
    for i in np.where(np.isfinite(plan1[:, 0]))[0]:
        j = np.searchsorted(t, t[i] + float(d["mpc_dt"]) - 1e-9)
        if j < len(t):
            rows.append([pos[i, 0], np.linalg.norm(pos[j] - plan1[i])])
    return np.array(rows)


def draw_wall(ax, opening, horizontal, lo, hi, span):
    """Wall pieces as grey rectangles: `horizontal` is the x axis, the other axis is y or z."""
    x_front, x_back = opening[0], opening[1]
    a, b = opening[2:4] if span == "y" else opening[4:6]
    for y0, y1 in ((lo, a), (b, hi)):
        if y1 <= y0:   # nothing to draw (a slot has no piece below or above the opening)
            continue
        ax.add_patch(plt.Rectangle((x_front, y0), x_back - x_front, y1 - y0, color=WALL_COLOR, zorder=3))


def make_figure(d):
    t, pos, ref, vel = d["t"], d["pos"], d["ref"], d["vel"]
    target = forward_fill(d["target"])
    openings, r = openings_of(d), float(d["r"])
    x_front, x_back = openings[0][0], openings[-1][1]   # first wall's front, last wall's back
    x_lo, x_hi = x_front - 10.0, min(x_back + 12.0, max(pos[:, 0].max() + 1.0, x_back + 4.0))
    fig, axes = plt.subplots(2, 3, figsize=(17, 8.5))
    wall_band = dict(color="0.85", zorder=0)

    ax = axes[0, 0]   # top view
    for opening in openings:
        draw_wall(ax, opening, True, -3.0, 3.0, "y")
    ax.plot(ref[:, 0], ref[:, 1], "--", color=REF_COLOR, lw=1.2, label="reference")
    ax.plot(target[:, 0], target[:, 1], ":", color=TARGET_COLOR, lw=1.5, label="MPC target")
    ax.plot(pos[:, 0], pos[:, 1], color=DRONE_COLOR, lw=2, label="drone")
    ax.set(title="top view (x, y)", xlabel="x [m]", ylabel="y [m]", xlim=(x_lo, x_hi), ylim=(-1.5, 2.0))
    ax.legend(loc="upper left", fontsize=8)

    ax = axes[0, 1]   # side view
    for opening in openings:
        draw_wall(ax, opening, True, 0.0, 3.0, "z")
    ax.plot(ref[:, 0], ref[:, 2], "--", color=REF_COLOR, lw=1.2)
    ax.plot(target[:, 0], target[:, 2], ":", color=TARGET_COLOR, lw=1.5)
    ax.plot(pos[:, 0], pos[:, 2], color=DRONE_COLOR, lw=2)
    ax.set(title="side view (x, z)", xlabel="x [m]", ylabel="z [m]", xlim=(x_lo, x_hi), ylim=(0, 3))

    ax = axes[0, 2]   # offset from the reference
    for opening in openings:
        ax.axvspan(opening[0], opening[1], **wall_band)
    ax.axhline(0, color=REF_COLOR, lw=1)
    ax.plot(pos[:, 0], pos[:, 1] - ref[:, 1], color=DRONE_COLOR, lw=2, label="drone y - reference y")
    ax.plot(pos[:, 0], pos[:, 2] - ref[:, 2], color=DRONE_COLOR, lw=2, ls="--", label="drone z - reference z")
    ax.plot(target[:, 0], target[:, 1] - ref[:, 1], color=TARGET_COLOR, lw=1.2, ls=":", label="target y - reference y")
    ax.plot(target[:, 0], target[:, 2] - ref[:, 2], color=TARGET_COLOR, lw=1.2, ls="-.", label="target z - reference z")
    ax.set(title="sideways (y) and vertical (z) offset from the reference", xlabel="x [m]", ylabel="[m]",
           xlim=(x_lo, x_hi))
    ax.legend(loc="upper left", fontsize=7)

    ax = axes[1, 0]   # speed
    for opening in openings:
        ax.axvspan(opening[0], opening[1], **wall_band)
    ax.plot(pos[:, 0], np.linalg.norm(vel, axis=1), color=DRONE_COLOR, lw=2)
    ax.plot(ref[:, 0], np.r_[0, np.linalg.norm(np.diff(ref, axis=0), axis=1) / np.diff(t)], "--", color=REF_COLOR, lw=1.2,
            label="reference speed")
    ax.set(title="speed", xlabel="x [m]", ylabel="[m/s]", xlim=(x_lo, x_hi))
    ax.legend(loc="upper left", fontsize=8)

    ax = axes[1, 1]   # distance to the wall and tracking error
    for opening in openings:
        ax.axvspan(opening[0], opening[1], **wall_band)
    ax.plot(pos[:, 0], np.minimum(walls_distance(pos, openings), 1.5), color=DRONE_COLOR, lw=2, label="distance to wall")
    ax.axhline(r, color=TARGET_COLOR, lw=1.2, ls="--", label=f"needed: r = {r:.3f}")
    err = plan_error(d)
    if len(err):
        ax.plot(err[:, 0], err[:, 1], color="0.2", lw=1, label="drone vs MPC plan after 0.1 s")
    ax.set(title="distance to the wall (cut at 1.5 m) and plan-following error", xlabel="x [m]", ylabel="[m]",
           xlim=(x_lo, x_hi), ylim=(0, 1.5))
    ax.legend(loc="upper left", fontsize=8)

    ax = axes[1, 2]   # numbers
    ax.axis("off")
    lines = [f"{k}: {v}" for k, v in numbers(d).items()]
    ax.text(0.0, 1.0, "\n".join(lines), va="top", ha="left", family="monospace", fontsize=7.5, wrap=True)
    fig.suptitle(f"run {d['mode']}   (grey = wall, blue = drone, orange = what the MPC aimed at)")
    fig.tight_layout()
    return fig


def summary_row(d):
    """The numbers of one run as floats, for the comparison table."""
    pos, ref, openings = d["pos"], d["ref"], openings_of(d)
    gaps = []
    for opening in openings:   # gap to the hole edge at each crossing
        _, _, y_lo, y_hi, z_lo, z_hi = opening
        k = crossing(pos, opening) or 0
        y, z = pos[k, 1], pos[k, 2]
        gaps.append(min(y - y_lo, y_hi - y, z - z_lo, z_hi - z))
    x_back = openings[-1][1]   # "after the wall" = after the LAST wall
    sy, sz = side_sign(pos, ref, k)
    dy, dz = sy * (pos[k:, 1] - ref[k:, 1]), sz * (pos[k:, 2] - ref[k:, 2])
    near = (np.abs(dy) < BACK_TOL) & (np.abs(dz) < BACK_TOL)
    stay = next((j for j in range(len(near)) if near[j:].all()), None)
    err = plan_error(d)
    return {"distance to wall": walls_distance(pos, openings).min(),
            "gap to hole edge": min(gaps),
            "lowest y-ref": dy.min(), "lowest z-ref": dz.min(),
            "m back on line": pos[k + stay, 0] - x_back if stay is not None else np.nan,
            "max speed": np.linalg.norm(d["vel"], axis=1).max(),
            "plan error max": err[:, 1].max() if len(err) else np.nan,
            "largest slack": float(np.max(d["slack"]))}


def compare(files, data):
    """Table in the terminal and overlay figure of several runs."""
    names = [os.path.splitext(os.path.basename(f))[0] for f in files]
    rows = [summary_row(d) for d in data]
    width = max(len(n) for n in names) + 2
    cols = list(rows[0])
    print(f"{'run':{width}s}" + "".join(f"{c:>18s}" for c in cols))
    for n, r in zip(names, rows):
        print(f"{n:{width}s}" + "".join(f"{r[c]:18.3f}" for c in cols))
    print("(distance to wall and gap to hole edge need >= r; lowest y-ref, z-ref: negative = past the reference line)")

    openings = openings_of(data[0])
    fig = plt.figure(figsize=(17, 7.5))
    grid = fig.add_gridspec(2, 3, height_ratios=[3.2, 1.0])
    axes = [fig.add_subplot(grid[0, i]) for i in range(3)]
    ax_table = fig.add_subplot(grid[1, :])
    ax_table.axis("off")
    r = float(data[0]["r"])
    lines = [f"{'run':{width}s}" + "".join(f"{c:>17s}" for c in cols)]
    lines += [f"{n:{width}s}" + "".join(f"{row[c]:17.3f}" for c in cols) for n, row in zip(names, rows)]
    lines.append(f"distance to wall and gap to hole edge must be >= r = {r:.3f} m;  "
                 "lowest y-ref / z-ref: negative = past the reference line")
    ax_table.text(0.0, 1.0, "\n".join(lines), va="top", ha="left", family="monospace", fontsize=8)
    panels = [("y offset from the reference [m]", lambda d: d["pos"][:, 1] - d["ref"][:, 1]),
              ("z offset from the reference [m]", lambda d: d["pos"][:, 2] - d["ref"][:, 2]),
              ("speed [m/s]", lambda d: np.linalg.norm(d["vel"], axis=1))]
    for ax, (title, fn) in zip(axes, panels):
        for opening in openings:
            ax.axvspan(opening[0], opening[1], color="0.85", zorder=0)
        if "offset" in title:
            ax.axhline(0, color=REF_COLOR, lw=0.8)
        for i, (n, d) in enumerate(zip(names, data)):
            ax.plot(d["pos"][:, 0], fn(d), color=RUN_COLORS[i], lw=2, label=n)
        ax.set(title=title, xlabel="x [m]", xlim=(openings[0][0] - 10, openings[-1][1] + 12))
    axes[0].legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+", help=".npz saved by tries/obstacle_avoidance/run.py (1 to 4)")
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()
    data = [np.load(f) for f in args.files[:4]]
    if len(data) == 1:
        for key, value in numbers(data[0]).items():
            print(f"{key}: {value}")
        figure = make_figure(data[0])
        png = os.path.splitext(args.files[0])[0] + ".png"
    else:
        figure = compare(args.files[:4], data)
        png = os.path.join(os.path.dirname(args.files[0]), "compare.png")
    figure.savefig(png, dpi=130)
    print(f"saved {png}")
    if not args.no_show:
        plt.show()
