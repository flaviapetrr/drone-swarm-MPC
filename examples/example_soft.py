import os
import time

import numpy as np
import pybullet as p
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from utils.graph_drones import place_drones
from rules.basic_target import apply as apply_basic_target
from rules.soft_angle import apply as apply_soft_angle

from gym_pybullet_drones.utils.enums import DroneModel, Physics
from gym_pybullet_drones.utils.utils import sync
from gym_pybullet_drones.utils.Logger import Logger

from src.DRONE.drone_model import OurModel
from src.MPC.FULL.controller import FullMPCController as SoftMPCController
from utils.pybullet_debug import draw_waypoints

np.random.seed(50)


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
WAYPOINTS = np.array(
    [[2.0, 0.0, 1.0]],
    dtype=float,
)

# Soft-MPC
SOFT_MPC_HORIZON = 40
WAYPOINT_TOLERANCE = 0.1
SAFETY_DISTANCE = 0.5

initial_xyzs = place_drones(NUM_DRONES, SAFETY_DISTANCE, box_size=(5.5, 5.5, 5.0), seed=50)
initial_rpys = np.zeros((NUM_DRONES, 3))

os.makedirs("results/", exist_ok=True)

soft_env = OurModel(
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

# Controller dt must match the env control timestep (dt guard in the controller)
SOFT_MPC_DT = soft_env.CTRL_TIMESTEP

soft_mpc = SoftMPCController(
    DRONE,
    horizon=SOFT_MPC_HORIZON,
    dt=SOFT_MPC_DT,
    min_rpm=0.0,
    max_rpm=soft_env.MAX_RPM,
    hover_rpm=soft_env.HOVER_RPM,
)

soft_logger = Logger(
    logging_freq_hz=soft_env.CTRL_FREQ,
    num_drones=NUM_DRONES,
    output_folder="results/",
)


# Store the results
soft_errors, soft_solve_times = [], []

# Rules
apply_basic_target(soft_mpc)
apply_soft_angle(soft_mpc)
# Run the simulation

try:
    # Reset
    soft_obs, soft_info = soft_env.reset()
    time.sleep(3)
    soft_action = np.zeros((NUM_DRONES, 4))
    start = time.time()

    n_soft_mpc = 0
    prediction_line_ids = []

    client_id = soft_env.getPyBulletClient()
    waypoint_debug_item_ids = []
    rendered_waypoint_index = None
    waypoint_index = 0
    draw_waypoints(client_id, WAYPOINTS, waypoint_index, waypoint_debug_item_ids)
    rendered_waypoint_index = waypoint_index

    for i in range(DURATION_SEC * CONTROL_FREQ_HZ):
        t = i / CONTROL_FREQ_HZ

        while (
            waypoint_index < len(WAYPOINTS)
            and np.linalg.norm(soft_obs[0, 0:3] - WAYPOINTS[waypoint_index])
            <= WAYPOINT_TOLERANCE
        ):
            waypoint_index += 1
        if waypoint_index != rendered_waypoint_index:
            draw_waypoints(
                client_id, WAYPOINTS, waypoint_index, waypoint_debug_item_ids
            )
            rendered_waypoint_index = waypoint_index
        if waypoint_index == len(WAYPOINTS):
            break
        target_pos = WAYPOINTS[waypoint_index]

        soft_action[0, :] = soft_mpc.computeControlFromState(
            soft_env.CTRL_TIMESTEP, soft_obs[0], target_pos
        )

        # draw the predicted positions
        draw_prediction_points(
            client_id,
            soft_mpc.predicted_positions,
            prediction_line_ids,
        )

        # soft solves every step
        _stats = getattr(soft_mpc.problem, "solver_stats", None)
        if _stats is not None:
            soft_solve_times.append(_stats.solve_time)
            n_soft_mpc += 1

        soft_obs, _, soft_terminated, soft_truncated, _ = soft_env.step(soft_action)

        soft_errors.append(np.linalg.norm(soft_obs[0][0:3] - target_pos))
        soft_logger.log(drone=0, timestamp=t, state=soft_obs[0])

        if np.linalg.norm(soft_obs[0, 0:3] - target_pos) <= WAYPOINT_TOLERANCE:
            waypoint_index += 1
            if waypoint_index != rendered_waypoint_index:
                draw_waypoints(
                    client_id, WAYPOINTS, waypoint_index, waypoint_debug_item_ids
                )
                rendered_waypoint_index = waypoint_index
            if waypoint_index == len(WAYPOINTS):
                break

        soft_env.render()
        if soft_env.GUI:
            sync(i, start, soft_env.CTRL_TIMESTEP)
        if soft_terminated or soft_truncated:
            break

        if soft_terminated or soft_truncated:
            break
finally:
    soft_env.close()
    np.savez(
        "results/soft_metrics.npz",
        errors=soft_errors,
        solve_times=soft_solve_times,
        mpc_steps=n_soft_mpc,
    )
    for name, errors, solve_times, n_mpc in [
        ("soft", soft_errors, soft_solve_times, n_soft_mpc),
    ]:
        if errors:
            print(
                f"[{name}] final error: {errors[-1]:.3f} m, max error: {np.max(errors):.3f} m, "
                f"mean OSQP solve: {1000 * np.mean(solve_times):.1f} ms, max: {1000 * np.max(solve_times):.1f} ms "
                f"(pure solve, over {n_mpc}/{len(errors)} MPC steps)"
            )
    soft_logger.save()
    soft_logger.save_as_csv("mpc_soft")
