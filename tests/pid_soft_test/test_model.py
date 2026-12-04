import os
import time

import numpy as np
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from rules.test_soft_angle import apply as apply_soft_angles
from rules.basic_target import apply as apply_basic_target

from gym_pybullet_drones.utils.enums import DroneModel, Physics
from gym_pybullet_drones.utils.utils import sync
from gym_pybullet_drones.utils.Logger import Logger

from src.DRONE.drone_model import OurModel
from src.MPC.cascade_controller import CascadeController
from src.MPC.mpc_controller_soft import MPCController as SoftMPCController

DRONE = DroneModel.CF2X
NUM_DRONES = 1
SIMULATION_FREQ_HZ = 240
CONTROL_FREQ_HZ = 24
DURATION_SEC = 10
TARGET_POS = np.array([6.0, 0.0, 1.0])

# SOFT-MPC
SOFT_HORIZON = int(1.5 * CONTROL_FREQ_HZ)  # 1.5 s window, matches cascade 15x0.1 s
SOFT_DT = 1.0 / CONTROL_FREQ_HZ

# CASCADE-MPC
CASCADE_HORIZON = 15
CASCADE_DT = 0.1

initial_xyzs = np.array([[0.0, 0.0, 0.1]])
initial_rpys = np.zeros((NUM_DRONES, 3))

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
    output_folder=r"./results/cascade",
    obstacles=False,
    user_debug_gui=False,
)

cascade_mpc = CascadeController(
    DRONE,
    horizon=CASCADE_HORIZON,
    dt=CASCADE_DT,
    # bisect: crash is caused only by the 24 Hz ctrl change (48 Hz is fine with
    # stock params); at 24 Hz the inner DSLPID overshoots plan vel to ~2.4,
    # breaking the x0-equality vs |vel|<=v_max cap. Keep v_max default (caps the
    # plant at ~2.4), give decel headroom instead: a_max*dt=0.8 > observed gap 0.4.
    a_max=8.0,
)

cascade_logger = Logger(
    logging_freq_hz=cascade_env.CTRL_FREQ,
    num_drones=NUM_DRONES,
    output_folder=r"./results/cascade/",
)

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
    output_folder=r"./results/soft",
    obstacles=False,
    user_debug_gui=False,
)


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
    output_folder=r"./results/soft/",
)


# Store the results
cascade_errors, cascade_solve_times = [], []
soft_errors, soft_solve_times = [], []

# Rules
apply_basic_target(cascade_mpc, TARGET_POS, CASCADE_HORIZON)
apply_basic_target(soft_mpc, TARGET_POS, SOFT_HORIZON)
apply_soft_angles(soft_mpc, TARGET_POS, SOFT_HORIZON)

# Run the simulation

try:
    # Reset
    soft_obs, soft_info = soft_env.reset()
    casc_obs, casc_info = cascade_env.reset()
    time.sleep(1)
    soft_action = np.zeros((NUM_DRONES, 4))
    casc_action = np.zeros((NUM_DRONES, 4))
    start = time.time()

    n_casc_mpc = 0
    for i in range(DURATION_SEC * CONTROL_FREQ_HZ):
        t = i / CONTROL_FREQ_HZ

        (casc_action[0, :], _, _), casc_solve_time = (
            cascade_mpc.computeControlFromState(
                cascade_env.CTRL_TIMESTEP, casc_obs[0], i
            )
        )
        # cascade runs MPC only every Nth step; solve_time == 0.0 on PID-only steps
        if casc_solve_time > 0.0:
            cascade_solve_times.append(cascade_mpc._problem.solver_stats.solve_time)
            n_casc_mpc += 1
        soft_action[0, :] = soft_mpc.computeControlFromState(
            soft_env.CTRL_TIMESTEP, soft_obs[0], TARGET_POS
        )
        _stats = getattr(soft_mpc.problem, "solver_stats", None)
        soft_solve_times.append(_stats.solve_time if _stats else 0.0)

        casc_obs, _, casc_terminated, casc_truncated, _ = cascade_env.step(casc_action)
        soft_obs, _, soft_terminated, soft_truncated, _ = soft_env.step(soft_action)

        cascade_errors.append(np.linalg.norm(casc_obs[0][0:3] - TARGET_POS))
        cascade_logger.log(drone=0, timestamp=t, state=casc_obs[0])

        soft_errors.append(np.linalg.norm(soft_obs[0][0:3] - TARGET_POS))
        soft_logger.log(drone=0, timestamp=t, state=soft_obs[0])

        if casc_terminated or casc_truncated or soft_terminated or soft_truncated:
            break
finally:
    cascade_env.close()
    soft_env.close()
    np.savez(
        "./results/cascade/metrics.npz",
        errors=cascade_errors,
        solve_times=cascade_solve_times,
        mpc_steps=n_casc_mpc,
    )
    np.savez(
        "./results/soft/metrics.npz",
        errors=soft_errors,
        solve_times=soft_solve_times,
        mpc_steps=len(soft_solve_times),
    )
    for name, errors, solve_times, n_mpc in [
        ("cascade", cascade_errors, cascade_solve_times, n_casc_mpc),
        ("soft", soft_errors, soft_solve_times, len(soft_solve_times)),
    ]:
        if errors:
            print(
                f"[{name}] final error: {errors[-1]:.3f} m, max error: {np.max(errors):.3f} m, "
                f"mean OSQP solve: {1000 * np.mean(solve_times):.1f} ms, max: {1000 * np.max(solve_times):.1f} ms "
                f"(pure solve, over {n_mpc}/{len(errors)} MPC steps)"
            )
    cascade_logger.save()
    cascade_logger.save_as_csv("mpc_cascade")
    soft_logger.save()
    soft_logger.save_as_csv("mpc_soft")
