import os
import time

import numpy as np
import pybullet as p
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from rules.basic_target import apply as apply_basic_target

from gym_pybullet_drones.utils.enums import DroneModel, Physics
from gym_pybullet_drones.utils.utils import sync
from gym_pybullet_drones.utils.Logger import Logger

from src.DRONE.drone_model import OurModel
from src.MPC.cascade_controller import CascadeController
from src.MPC.mpc_controller_soft import MPCController as SoftMPCController

# IGNORE - Draws points for the future predicitions from MPC
def draw_prediction_points(client_id, positions, debug_item_ids):
    for item_id in debug_item_ids:
        p.removeUserDebugItem(item_id, physicsClientId=client_id)
    debug_item_ids.clear()

    points = positions.T.tolist()
    if not points:
        return

    item_id = p.addUserDebugPoints(
        pointPositions=points,
        pointColorsRGB=[[1.0, 0, 0]] * len(points),
        pointSize=2,
        lifeTime=0,
        physicsClientId=client_id,
    )
    debug_item_ids.append(item_id)


DRONE = DroneModel.CF2X
NUM_DRONES = 1
SIMULATION_FREQ_HZ = 240
CONTROL_FREQ_HZ = 24
DURATION_SEC = 10
TARGET_POS = np.array([6.0, 0.0, 1.0])

# CASCADE-MPC
CASCADE_HORIZON = 30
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
    gui=True,
    record=False,
    output_folder="results/",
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
    output_folder="results/",
)


# Store the results
cascade_errors, cascade_solve_times = [], []

# Rules
apply_basic_target(cascade_mpc, TARGET_POS, CASCADE_HORIZON)

# Run the simulation

try:
    # Reset
    casc_obs, casc_info = cascade_env.reset()
    time.sleep(3)
    casc_action = np.zeros((NUM_DRONES, 4))
    start = time.time()

    n_casc_mpc = 0
    prediction_line_ids = []

    client_id = cascade_env.getPyBulletClient()
    for i in range(DURATION_SEC * CONTROL_FREQ_HZ):
        t = i / CONTROL_FREQ_HZ

        (casc_action[0, :], _, _), casc_solve_time = (
            cascade_mpc.computeControlFromState(
                cascade_env.CTRL_TIMESTEP, casc_obs[0], i
            )
        )

        # draw the predicted positions
        draw_prediction_points(
            client_id,
            cascade_mpc._x_pred[0:3, :],
            prediction_line_ids,
        )

        # cascade runs MPC only every Nth step; solve_time == 0.0 on PID-only steps
        if casc_solve_time > 0.0:
            cascade_solve_times.append(cascade_mpc._problem.solver_stats.solve_time)
            n_casc_mpc += 1

        casc_obs, _, casc_terminated, casc_truncated, _ = cascade_env.step(casc_action)

        cascade_errors.append(np.linalg.norm(casc_obs[0][0:3] - TARGET_POS))
        cascade_logger.log(drone=0, timestamp=t, state=casc_obs[0])

        cascade_env.render()
        if cascade_env.GUI:
            sync(i, start, cascade_env.CTRL_TIMESTEP)
        if casc_terminated or casc_truncated:
            break

        if casc_terminated or casc_truncated:
            break
finally:
    cascade_env.close()
    np.savez(
        "results/",
        errors=cascade_errors,
        solve_times=cascade_solve_times,
        mpc_steps=n_casc_mpc,
    )
    for name, errors, solve_times, n_mpc in [
        ("cascade", cascade_errors, cascade_solve_times, n_casc_mpc),
    ]:
        if errors:
            print(
                f"[{name}] final error: {errors[-1]:.3f} m, max error: {np.max(errors):.3f} m, "
                f"mean OSQP solve: {1000 * np.mean(solve_times):.1f} ms, max: {1000 * np.max(solve_times):.1f} ms "
                f"(pure solve, over {n_mpc}/{len(errors)} MPC steps)"
            )
    cascade_logger.save()
    cascade_logger.save_as_csv("mpc_cascade")
