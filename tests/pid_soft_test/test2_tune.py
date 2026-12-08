"""Test 2 — soft MPC tuning sweep (horizon x control freq), static target.

Cascade baseline is NOT re-run: it is loaded from the existing
results/cascade/metrics.npz (final error); fallback 0.130 m if absent.

Grid — 8 cells, horizon x ctrl_freq. Full horizon sweep at the current 24 Hz
(sparse -> dense: 12..48 covers 0.5 s..2 s windows); at 48 Hz only the three
horizons matching 0.31 s/0.5 s/0.75 s windows, since 48 Hz doubles solves:
    (12,24) (15,24) (24,24) (36,24) (48,24) (15,48) (24,48) (36,48)
SOFT_DT is always 1/ctrl_freq (matches env timestep; the controller's dt
guard is currently disabled but do not rely on it). Rules: soft_target +
soft_angle tilt slack (lambda=1000), applied once per cell BEFORE the first
solve (the soft problem is built once there and cached). Target static
[6,0,1], 10 s per cell. A cell whose solve raises (e.g. env/solver failure) or
whose env terminates is completed=False with partial data salvaged.

Winner: lowest mean solve among cells with final error <= 0.2 m; else closest
final error. Run from tests/pid_soft_test with
PYTHONPATH=<repo>/tests/pid_soft_test:<repo> ../../.venv/bin/python test2_tune.py
(--smoke: first 2 cells, 2 s each).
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

from gym_pybullet_drones.utils.enums import DroneModel, Physics
from gym_pybullet_drones.utils.Logger import Logger

from src.DRONE.drone_model import OurModel
from src.MPC.FULL.controller import FullMPCController as SoftMPCController

DRONE = DroneModel.CF2X
NUM_DRONES = 1
SIMULATION_FREQ_HZ = 240
TARGET_POS = np.array([6.0, 0.0, 1.0])
DURATION_SEC = 10
WIN_ERR = 0.2

SMOKE = "--smoke" in sys.argv
GRID = [(12, 24), (15, 24), (24, 24), (36, 24), (48, 24), (15, 48), (24, 48), (36, 48)]
if SMOKE:
    GRID = GRID[:2]
    DURATION_SEC = 2

here = os.path.dirname(os.path.abspath(__file__))
baseline_file = os.path.join(here, "results", "cascade", "metrics.npz")
if os.path.exists(baseline_file):
    baseline = float(np.load(baseline_file)["errors"][-1])
    print(f"[baseline] cascade final error from {baseline_file}: {baseline:.3f} m")
else:
    baseline = 0.130
    print(f"[baseline] results/cascade/metrics.npz missing, using {baseline:.3f} m")

initial_xyzs = np.array([[0.0, 0.0, 0.1]])
initial_rpys = np.zeros((NUM_DRONES, 3))

cells = []
for horizon, ctrl_freq in GRID:
    os.makedirs("./results/test2", exist_ok=True)
    env = controller = logger = None
    errors, solve_ms = [], []
    completed = True
    try:
        env = OurModel(
            drone_model=DRONE,
            num_drones=NUM_DRONES,
            initial_xyzs=initial_xyzs,
            initial_rpys=initial_rpys,
            physics=Physics.PYB,
            pyb_freq=SIMULATION_FREQ_HZ,
            ctrl_freq=ctrl_freq,
            gui=False,
            record=False,
            output_folder=r"./results/test2",
            obstacles=False,
            user_debug_gui=False,
        )
        controller = SoftMPCController(
            drone_model=DRONE,
            horizon=horizon,
            dt=env.CTRL_TIMESTEP,
            min_rpm=0.0,
            max_rpm=env.MAX_RPM,
            hover_rpm=env.HOVER_RPM,
        )
        logger = Logger(
            logging_freq_hz=env.CTRL_FREQ,
            num_drones=NUM_DRONES,
            output_folder=r"./results/test2/",
        )
        apply_basic_target(controller)
        apply_soft_angles(controller)

        obs, _ = env.reset()
        time.sleep(1)
        action = np.zeros((NUM_DRONES, 4))
        for i in range(DURATION_SEC * ctrl_freq):
            action[0, :] = controller.computeControlFromState(
                env.CTRL_TIMESTEP, obs[0], TARGET_POS
            )
            _stats = getattr(controller.problem, "solver_stats", None)
            solve_ms.append(1000 * (_stats.solve_time if _stats else 0.0))
            obs, _, terminated, truncated, _ = env.step(action)
            errors.append(np.linalg.norm(obs[0][0:3] - TARGET_POS))
            logger.log(drone=0, timestamp=i / ctrl_freq, state=obs[0])
            if terminated or truncated:
                print(f"[!] env terminated at cell H={horizon} f={ctrl_freq} step {i}")
                completed = False
                break
    except RuntimeError as e:
        print(f"[!] solve failed in cell H={horizon} f={ctrl_freq}: {e}")
        completed = False
    finally:
        if env is not None:
            env.close()

    final_err = errors[-1] if errors else np.nan
    mean_ms = float(np.mean(solve_ms)) if solve_ms else np.nan
    max_ms = float(np.max(solve_ms)) if solve_ms else np.nan
    cells.append((horizon, ctrl_freq, final_err, mean_ms, max_ms, completed))
    print(
        f"[cell] H={horizon:2d} f={ctrl_freq:2d}Hz  final err {final_err:.3f} m, "
        f"mean solve {mean_ms:.1f} ms, max {max_ms:.1f} ms, completed={completed}",
        flush=True,
    )
    if logger is not None:
        logger.save()

np.savez(
    "./results/test2/sweep.npz",
    horizons=[c[0] for c in cells],
    ctrl_freqs=[c[1] for c in cells],
    final_errors=[c[2] for c in cells],
    mean_solves=[c[3] for c in cells],
    max_solves=[c[4] for c in cells],
    completed=[c[5] for c in cells],
    cascade_baseline=baseline,
)

good = [c for c in cells if c[5] and np.isfinite(c[2]) and c[2] <= WIN_ERR]
if good:
    w = min(good, key=lambda c: c[3])
else:
    w = min((c for c in cells if np.isfinite(c[2])), key=lambda c: c[2], default=None)
if w:
    print(
        f"[winner] H={w[0]} f={w[1]}Hz  final err {w[2]:.3f} m, mean solve {w[3]:.1f} ms "
        f"(cascade baseline {baseline:.3f} m)"
    )
else:
    print("[winner] no cell produced usable data")
