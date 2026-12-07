"""Test 1 — random waypoint sequential tracking, cascade MPC vs soft MPC.

Layout mirrors test_model.py (dual envs, 24 Hz, same DroneModel/Physics).
100 (override via N_WAYPOINTS env var or first CLI arg) random waypoints in a
sphere r=2.0 around [0,0,2], z clamped >= 0.2, tracked in order.
--only cascade|soft flies a single controller (other env never constructed);
waypoints are deterministic (fixed seed) so both processes see the same ones.

Target-change mechanism: each controller's rule set is applied once before the
first solve. Cascade receives each waypoint via its named `target_pos` argument,
which updates its target Parameter without rebuilding the cached QP. Soft MPC
also refreshes its target Parameter on every call.

Waypoint advance rule (shared by both controllers so envs stay in sync):
next waypoint when BOTH have stayed within 0.3 m and below 0.1 m/s for 1 s,
or after 8 s (192 steps). Per-controller settle time is when the full dwell
completes; NaN if never.

Run from tests/pid_soft_test with
PYTHONPATH=<repo>/tests/pid_soft_test:<repo> ..../../.venv/bin/python test1_random.py
"""

import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from rules.soft_angle import apply as apply_soft_angles
from rules.basic_target import apply as apply_basic_target
from settling import update_settle_count

from gym_pybullet_drones.utils.enums import DroneModel, Physics
from gym_pybullet_drones.utils.Logger import Logger

from src.DRONE.drone_model import OurModel
from src.MPC.CASCADE.controller import CascadeController
from src.MPC.FULL.controller import FullMPCController as SoftMPCController

DRONE = DroneModel.CF2X
NUM_DRONES = 1
SIMULATION_FREQ_HZ = 240
CONTROL_FREQ_HZ = 24

_argv = list(sys.argv[1:])
ONLY = "both"
if "--only" in _argv:
    _i = _argv.index("--only")
    ONLY = _argv[_i + 1]
    del _argv[_i : _i + 2]
    if ONLY not in ("cascade", "soft"):
        raise ValueError("--only must be 'cascade' or 'soft'")
RUN_CASCADE = ONLY in ("both", "cascade")
RUN_SOFT = ONLY in ("both", "soft")

N_WAYPOINTS = int(_argv[0] if _argv else os.environ.get("N_WAYPOINTS", 100))
CAPTURE_R = 0.3  # m
SETTLE_SPEED = 0.1  # m/s
SETTLE_DURATION = 1.0  # s
SETTLE_STEPS = int(SETTLE_DURATION * CONTROL_FREQ_HZ)
WP_CAP_STEPS = 8 * CONTROL_FREQ_HZ  # 8 s per waypoint

# SOFT-MPC (same fixed horizon as example_soft.py)
SOFT_HORIZON = 15

# CASCADE-MPC (same params as test_model.py)
CASCADE_HORIZON = 15
CASCADE_DT = 0.1

CENTER = np.array([0.0, 0.0, 2.0])
RADIUS = 2.0


def make_waypoints(n: int) -> np.ndarray:
    rng = np.random.default_rng(0)
    pts = []
    while len(pts) < n:
        p = rng.normal(size=3)
        p /= np.linalg.norm(p)
        p *= RADIUS * rng.uniform() ** (1.0 / 3.0)
        p += CENTER
        if p[2] >= 0.2:
            pts.append(p)
    return np.array(pts)


waypoints = make_waypoints(N_WAYPOINTS)

initial_xyzs = np.array([[0.0, 0.0, 0.1]])
initial_rpys = np.zeros((NUM_DRONES, 3))

# Logger does a non-recursive os.mkdir on its folder, so pre-create the parent.
os.makedirs("./results/test1", exist_ok=True)

if RUN_CASCADE:
    cascade_env = OurModel(
        drone_model=DRONE,
        num_drones=NUM_DRONES,
        initial_xyzs=initial_xyzs,
        initial_rpys=initial_rpys,
        physics=Physics.PYB,
        pyb_freq=SIMULATION_FREQ_HZ,
        ctrl_freq=CONTROL_FREQ_HZ,
        gui=False,
        record=False,
        output_folder=r"./results/test1/cascade",
        obstacles=False,
        user_debug_gui=False,
    )

    cascade_mpc = CascadeController(
        DRONE,
        horizon=CASCADE_HORIZON,
        dt=CASCADE_DT,
        a_max=8.0,
    )

    cascade_logger = Logger(
        logging_freq_hz=cascade_env.CTRL_FREQ,
        num_drones=NUM_DRONES,
        output_folder=r"./results/test1/cascade/",
    )

if RUN_SOFT:
    soft_env = OurModel(
        drone_model=DRONE,
        num_drones=NUM_DRONES,
        initial_xyzs=initial_xyzs,
        initial_rpys=initial_rpys,
        physics=Physics.PYB,
        pyb_freq=SIMULATION_FREQ_HZ,
        ctrl_freq=CONTROL_FREQ_HZ,
        gui=False,
        record=False,
        output_folder=r"./results/test1/soft",
        obstacles=False,
        user_debug_gui=False,
    )

    SOFT_DT = soft_env.CTRL_TIMESTEP
    soft_mpc = SoftMPCController(
        drone_model=DRONE,
        horizon=SOFT_HORIZON,
        dt=SOFT_DT,
        min_rpm=0.0,
        max_rpm=soft_env.MAX_RPM,
        hover_rpm=soft_env.HOVER_RPM,
    )

    soft_logger = Logger(
        logging_freq_hz=soft_env.CTRL_FREQ,
        num_drones=NUM_DRONES,
        output_folder=r"./results/test1/soft/",
    )

# Rules applied ONCE, and strictly before the first solve (the soft problem is
# cached after it builds).
soft_target = waypoints[0].copy()
if RUN_CASCADE:
    apply_basic_target(cascade_mpc)
if RUN_SOFT:
    apply_basic_target(soft_mpc)
    apply_soft_angles(soft_mpc)

cascade_errors, cascade_solve_times = [], []
soft_errors, soft_solve_times = [], []
casc_captured = np.full(N_WAYPOINTS, np.nan)  # settle time [s], NaN = never
soft_captured = np.full(N_WAYPOINTS, np.nan)

step = 0
fell = False  # terminated/truncated on either env

try:
    if RUN_SOFT:
        soft_obs, _ = soft_env.reset()
        soft_action = np.zeros((NUM_DRONES, 4))
    if RUN_CASCADE:
        casc_obs, _ = cascade_env.reset()
        casc_action = np.zeros((NUM_DRONES, 4))
    time.sleep(1)

    for wi, wp in enumerate(waypoints):
        if fell:
            break
        if RUN_SOFT:
            soft_target[:] = wp
        print(f"[wp {wi}] target {np.round(wp, 2)}", flush=True)

        got_c = not RUN_CASCADE
        got_s = not RUN_SOFT
        casc_settle_count = 0
        soft_settle_count = 0
        for i in range(WP_CAP_STEPS):
            t = step / CONTROL_FREQ_HZ

            if RUN_CASCADE:
                casc_action[0, :], _, _ = cascade_mpc.computeControlFromState(
                    cascade_env.CTRL_TIMESTEP,
                    casc_obs[0],
                    step,
                    target_pos=wp,
                )
                # Cascade solves only on MPC ticks; PID-only steps have no solve stats.
                if step % cascade_mpc._pid_steps_per_mpc == 0:
                    cascade_solve_times.append(
                        cascade_mpc.problem.solver_stats.solve_time
                    )
            if RUN_SOFT:
                soft_action[0, :] = soft_mpc.computeControlFromState(
                    soft_env.CTRL_TIMESTEP, soft_obs[0], soft_target
                )
                _stats = getattr(soft_mpc.problem, "solver_stats", None)
                soft_solve_times.append(_stats.solve_time if _stats else 0.0)

            if RUN_CASCADE:
                casc_obs, _, casc_done, casc_trunc, _ = cascade_env.step(casc_action)
            if RUN_SOFT:
                soft_obs, _, soft_done, soft_trunc, _ = soft_env.step(soft_action)
            step += 1

            if RUN_CASCADE:
                d_c = np.linalg.norm(casc_obs[0][0:3] - wp)
                casc_settle_count = update_settle_count(
                    casc_settle_count,
                    d_c,
                    np.linalg.norm(casc_obs[0][10:13]),
                    CAPTURE_R,
                    SETTLE_SPEED,
                )
                cascade_errors.append(d_c)
                cascade_logger.log(drone=0, timestamp=t, state=casc_obs[0])
                if not got_c and casc_settle_count >= SETTLE_STEPS:
                    got_c = True
                    casc_captured[wi] = (i + 1) / CONTROL_FREQ_HZ
            if RUN_SOFT:
                d_s = np.linalg.norm(soft_obs[0][0:3] - wp)
                soft_settle_count = update_settle_count(
                    soft_settle_count,
                    d_s,
                    np.linalg.norm(soft_obs[0][10:13]),
                    CAPTURE_R,
                    SETTLE_SPEED,
                )
                soft_errors.append(d_s)
                soft_logger.log(drone=0, timestamp=t, state=soft_obs[0])
                if not got_s and soft_settle_count >= SETTLE_STEPS:
                    got_s = True
                    soft_captured[wi] = (i + 1) / CONTROL_FREQ_HZ

            if got_c and got_s:
                break
            if (RUN_CASCADE and (casc_done or casc_trunc)) or (
                RUN_SOFT and (soft_done or soft_trunc)
            ):
                print(f"[!] env terminated at wp {wi} step {i}", flush=True)
                fell = True
                break
finally:
    if RUN_CASCADE:
        cascade_env.close()
        np.savez(
            "./results/test1/cascade/metrics.npz",
            errors=cascade_errors,
            solve_times=cascade_solve_times,
            waypoints=waypoints,
            captured=casc_captured,
            capture_radius=CAPTURE_R,
            speed_threshold=SETTLE_SPEED,
            settle_duration=SETTLE_DURATION,
            settle_samples=SETTLE_STEPS,
        )
    if RUN_SOFT:
        soft_env.close()
        np.savez(
            "./results/test1/soft/metrics.npz",
            errors=soft_errors,
            solve_times=soft_solve_times,
            waypoints=waypoints,
            captured=soft_captured,
            capture_radius=CAPTURE_R,
            speed_threshold=SETTLE_SPEED,
            settle_duration=SETTLE_DURATION,
            settle_samples=SETTLE_STEPS,
        )
    for name, errors, solve_times, captured in [
        (n, e, s, c)
        for n, e, s, c in [
            ("cascade", cascade_errors, cascade_solve_times, casc_captured),
            ("soft", soft_errors, soft_solve_times, soft_captured),
        ]
        if (n == "cascade" and RUN_CASCADE) or (n == "soft" and RUN_SOFT)
    ]:
        n_cap = int(np.sum(~np.isnan(captured)))
        cap_t = captured[~np.isnan(captured)]
        print(
            f"[{name}] waypoints settled: {n_cap}/{len(captured)}, "
            f"mean settle time: {np.mean(cap_t) if len(cap_t) else float('nan'):.2f} s, "
            f"final error: {errors[-1] if errors else float('nan'):.3f} m, "
            f"mean solve: {1000 * np.mean(solve_times) if solve_times else 0:.1f} ms "
            f"(over {len(solve_times)} MPC solves, {step} sim steps)"
        )
    if RUN_CASCADE:
        cascade_logger.save()
        cascade_logger.save_as_csv("mpc_cascade")
    if RUN_SOFT:
        soft_logger.save()
        soft_logger.save_as_csv("mpc_soft")
