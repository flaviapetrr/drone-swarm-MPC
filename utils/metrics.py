"""Metrics for traced distributed_metrics.npz runs.

Ported from the tmp validation harness (compute_metrics.py). Reads the npz
an example run writes by default (SWARM_TRACE=0 opts out; keys: pos, target,
wp_index, wp, c0, R_app, R_des, solve_time, wall, offsets, meta). §2
formation/rotation metrics over K_T = union of leg intervals
[a_j + LEG_SKIP, a_{j+1}) from the wp_index transitions (tail leg runs to
K); §4 path/goal metrics over the full run. R_des is stored drone-0-only
(K,3,3) and broadcast over N; chord1 is reconstructed as c0 + (wp - c0) / H_p.
`wall` is milliseconds per step.

Only measured values are reported: there are no thresholds and no pass/fail
gates by design (train/validate/test comes later).

Usage:
    python utils/metrics.py run.npz [run2.npz ...]
"""

import json
import os
import sys

import numpy as np

LEG_SKIP = 10          # steps discarded right after each wp transition


def _angles_deg(R1, R2):
    """Rotation angle of R1^T R2, deg, over leading dims."""
    M = np.swapaxes(R1, -1, -2) @ R2
    c = (np.trace(M, axis1=-2, axis2=-1) - 1.0) / 2.0
    return np.rad2deg(np.arccos(np.clip(c, -1.0, 1.0)))


def _diameters(P):
    """Max pairwise distance over the N axis of (...,N,3)."""
    return np.linalg.norm(P[..., :, None, :] - P[..., None, :, :], axis=-1).max(
        axis=(-2, -1))


def leg_starts(wp_index):
    """First step of each leg (a change between k and k+1 starts leg k+1)."""
    return [int(k) + 1 for k in np.flatnonzero(np.diff(wp_index) != 0)] + [0]


def compute(d):
    """d: loaded npz (dict-like) -> metrics dict for one run."""
    pos, wp_index = d["pos"], d["wp_index"]
    R_app, R_des = d["R_app"], d["R_des"]
    offs = d["offsets"]
    K, N, _ = pos.shape
    raw = d["meta"]
    if isinstance(raw, np.ndarray):
        raw = raw.item()
    if isinstance(raw, bytes):
        raw = raw.decode()
    meta = json.loads(raw)
    W = np.asarray(meta["WAYPOINTS"], dtype=float)
    c0, wp = d["c0"], d["wp"]
    chord1 = c0 + (wp - c0) / float(meta["H_p"])

    starts = leg_starts(wp_index)
    bounds = sorted(set(starts + [K]))
    k_mask = np.zeros(K, dtype=bool)
    for j in range(len(bounds) - 1):
        k_mask[bounds[j] + LEG_SKIP:bounds[j + 1]] = True

    c_bar = np.nanmean(pos, axis=1)                        # (K,3)
    e_form = pos - c_bar[:, None, :] - np.einsum("knij,nj->kni", R_app, offs)
    e_form_n = np.linalg.norm(e_form, axis=-1)             # (K,N)

    D_k = _diameters(pos)                                  # (K,)
    rho_D = D_k / _diameters(offs[None])

    e_centre = np.linalg.norm(c_bar[1:] - chord1[:-1], axis=-1)  # (K-1,)

    lag = _angles_deg(R_app, R_des[:, None, :, :])         # (K,N)
    rate = _angles_deg(R_app[:-1], R_app[1:])              # (K-1,N)

    steps = np.linalg.norm(np.diff(pos, axis=0), axis=-1)  # (K-1,N)
    L = steps.sum(axis=0)
    # Per-leg straightness: centre path length inside the leg window divided
    # by the distance between consecutive leg-entry c_bar points. The spawn
    # leg (starts at 0) is skipped: take-off curl is not a tracking metric.
    legs = []
    for p, q in zip(bounds[:-1], bounds[1:]):
        if p == 0:
            continue
        hi = min(q, K - 1)
        direct = float(np.linalg.norm(c_bar[hi] - c_bar[p]))
        if direct > 0.1:
            legs.append(
                float(np.linalg.norm(np.diff(c_bar[p:hi + 1], axis=0),
                                     axis=-1).sum() / direct)
            )
    rho_L = np.asarray(legs) if legs else None
    rho_L_min = float(np.nanmin(rho_L)) if rho_L is not None else None

    w_last = wp[-1]                             # last leg the run chased
    e_goal = np.linalg.norm(
        pos[-1] - (w_last + np.einsum("nij,nj->ni", R_app[-1], offs)), axis=-1)
    track = np.linalg.norm(pos - d["target"], axis=-1)     # (K,N)

    st, wl = d["solve_time"], d["wall"]         # wall already in ms
    errs = np.asarray(meta["errors"], dtype=float)
    hits = [float(np.linalg.norm(c_bar[k] - W[wp_index[k] - 1]))
            for k in starts if k > 0 and wp_index[k] >= 1]

    return dict(meta=meta, K=K, N=N, k_mask=k_mask,
                E_form_mean=float(np.nanmean(e_form_n[k_mask])),
                E_form_max=float(np.nanmax(e_form_n[k_mask])),
                rho_D_mean=float(np.nanmean(rho_D[k_mask])),
                rho_D_min=float(np.nanmin(rho_D[k_mask])),
                rho_D_max=float(np.nanmax(rho_D[k_mask])),
                E_centre_mean=float(np.nanmean(e_centre[k_mask[:-1]])),
                E_centre_std=float(np.nanstd(e_centre)),
                lag_mean=float(np.nanmean(lag[k_mask])),
                lag_max=float(np.nanmax(lag[k_mask])),
                lag_max_raw=float(np.nanmax(lag)),
                rate_max=float(np.nanmax(rate)),
                L=L, L_straight=L_straight(pos, c_bar, W, wp_index),
                rho_L=rho_L, rho_L_min=rho_L_min,
                e_goal_max=float(np.nanmax(e_goal)),
                track_mean=float(np.nanmean(track)),
                solve_mean_ms=1e3 * float(np.nanmean(st)),
                solve_max_ms=1e3 * float(np.nanmax(st)),
                wall_mean_ms=float(np.mean(wl)),
                wall_total=float(np.sum(wl)) / 1e3,
                err_mean=float(np.mean(errs)) if len(errs) else np.nan,
                err_last=float(errs[-1]) if len(errs) else np.nan,
                n_transitions=len(starts) - 1,
                hit_max=max(hits) if hits else 0.0,
                monotone=bool(np.all(np.diff(wp_index) >= 0)),
                notes=meta.get("notes", []) + [meta.get("crash") or ""])


def L_straight(pos, c_bar, W, wp_index):
    """Straight-line reference length: first waypoint onward + spawn hop."""
    visited = sorted(set(int(j) for j in wp_index if j >= 0))
    if not visited:
        return 0.0
    total = float(np.linalg.norm(W[visited[0]] - c_bar[0]))
    total += float(np.sum(np.linalg.norm(np.diff(W[visited], axis=0), axis=-1)))
    return total


ROWS = [
    ("K / N", lambda m: f"{m['K']} / {m['N']}"),
    ("K_T steps", lambda m: f"{int(m['k_mask'].sum())}"),
    ("transitions", lambda m: str(m["n_transitions"])),
    ("E_form mean (m)", lambda m: f"{m['E_form_mean']:.3f}"),
    ("E_form max (m)", lambda m: f"{m['E_form_max']:.3f}"),
    ("rho_D mean[min,max]", lambda m:
     f"{m['rho_D_mean']:.3f} [{m['rho_D_min']:.2f},{m['rho_D_max']:.2f}]"),
    ("E_centre mean (m)", lambda m: f"{m['E_centre_mean']:.3f}"),
    ("E_centre std", lambda m: f"{m['E_centre_std']:.4f}"),
    ("lag mean / max (deg)", lambda m: f"{m['lag_mean']:.2f} / {m['lag_max']:.2f}"),
    ("lag max raw (deg)", lambda m: f"{m['lag_max_raw']:.2f}"),
    ("R_app rate max (deg/st)", lambda m: f"{m['rate_max']:.4f}"),
    ("L per drone (m)", lambda m: np.array2string(m["L"], precision=2)),
    ("L_straight (m)", lambda m: f"{m['L_straight']:.2f}"),
    ("rho_L per leg", lambda m: "skipped" if m["rho_L"] is None
     else np.array2string(m["rho_L"], precision=3)),
    ("rho_L min", lambda m: "skipped" if m["rho_L_min"] is None
     else f"{m['rho_L_min']:.3f}"),
    ("e_goal max (m)", lambda m: f"{m['e_goal_max']:.3f}"),
    ("track->target mean (m)", lambda m: f"{m['track_mean']:.3f}"),
    ("solve mean / max (ms)", lambda m:
     f"{m['solve_mean_ms']:.1f} / {m['solve_max_ms']:.1f}"),
    ("wall mean (ms) / total (s)", lambda m:
     f"{m['wall_mean_ms']:.1f} / {m['wall_total']:.1f}"),
    ("errors mean / last (m)", lambda m:
     f"{m['err_mean']:.3f} / {m['err_last']:.3f}"),
]


def report(paths):
    runs = []
    for pth in paths:
        with np.load(pth, allow_pickle=False) as f:
            runs.append((os.path.basename(pth), compute(f)))
    label_w = max(len(r) for r, _ in ROWS)
    col_w = max(18, max(len(n) for n, _ in runs) + 2)
    print("\n" + "Metric".ljust(label_w) + "".join(n.ljust(col_w) for n, _ in runs))
    print("-" * (label_w + col_w * len(runs)))
    for label, fn in ROWS:
        print(label.ljust(label_w) + "".join(str(fn(m)).ljust(col_w) for _, m in runs))
    for name, m in runs:
        for note in [n for n in m["notes"] if n]:
            print(f"  NOTE  {name}: {note}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("usage: python utils/metrics.py run.npz [run2.npz ...]")
    report(sys.argv[1:])
