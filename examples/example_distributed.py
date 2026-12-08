import os
import time

import numpy as np
from numpy._core.umath import NINF
import pybullet as p
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from gym_pybullet_drones.utils.enums import DroneModel, Physics
from gym_pybullet_drones.utils.utils import sync
from gym_pybullet_drones.utils.Logger import Logger

from src.DRONE.drone_model import OurModel
from src.MPC.DISTRIBUTED.controller import (
    DistributedDataBundle,
    DistributedMPCDynamics,
    DistributedMPCController,
)

from utils.graph_drones import place_drones, radius_graph_dict
from rules.soft_angle import apply as apply_soft_angle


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
NUM_DRONES = 3
SIMULATION_FREQ_HZ = 240
CONTROL_FREQ_HZ = 24
DURATION_SEC = 10
H_P = 30
H_U = 15
TARGET_POS = np.array([6.0, 0.0, 1.0])
SAFETY_DISTANCE = 0.5
COMMUNICATION_LIMIT = 10.0


initial_xyzs = place_drones(NUM_DRONES, SAFETY_DISTANCE, box_size=(5.5, 5.5, 5.0))
indices_graph = radius_graph_dict(initial_xyzs, COMMUNICATION_LIMIT)
initial_rpys = np.zeros((NUM_DRONES, 3))

assert initial_xyzs.shape == (NUM_DRONES, 3)

os.makedirs("results/", exist_ok=True)

env = OurModel(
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
MPC_DT = env.CTRL_TIMESTEP

controllers = [
    DistributedMPCController(
        DRONE,
        H_p=H_P,
        H_u=H_U,
        comms_limit=COMMUNICATION_LIMIT,
        safety_limit=SAFETY_DISTANCE,
        dt=MPC_DT,
        min_rpm=0.0,
        max_rpm=env.MAX_RPM,
        hover_rpm=env.HOVER_RPM,
    )
    for i in range(NUM_DRONES)
]

for controller in controllers:
    apply_soft_angle(controller)


offsets = np.array(
    [[0.5, 0.0, 0.0], [-0.25, 0.433, 0.0], [-0.25, -0.433, 0.0]], dtype=float
)
d_tilde_array = np.hstack([offsets, np.zeros((NUM_DRONES, 9), dtype=float)])

for i in range(NUM_DRONES):
    controllers[i].set_offset(offsets[i].reshape(3, 1))

logger = Logger(
    logging_freq_hz=env.CTRL_FREQ,
    num_drones=NUM_DRONES,
    output_folder="results/",
)


def collect_states(obs_dict: dict, num_drones: int) -> np.ndarray:
    """Extracts (num_drones, 12) state array matching [pos, q_xyz, vel, pqr]."""
    states = np.zeros((num_drones, 12), dtype=float)
    for idx in range(num_drones):
        s = obs_dict[idx]
        states[idx] = np.concatenate([s[0:3], s[3:6], s[10:13], s[13:16]])
    return states


# Store the results
# errors, soft_solve_times = [], []

# Rules
errors, solve_times = [], []
n_mpc_solves = 0
try:
    # Reset
    obs, info = env.reset()
    time.sleep(3)
    action = np.zeros((NUM_DRONES, 4))
    prev_u_array = np.zeros((NUM_DRONES, 4))
    start = time.time()

    prediction_debug_item_ids = [[] for _ in range(NUM_DRONES)]
    client_id = env.getPyBulletClient()
    p.addUserDebugPoints(
        [TARGET_POS.tolist()],
        [[0, 0, 1]],
        pointSize=5,
        lifeTime=0,
        physicsClientId=client_id,
    )
    for offset in offsets:
        x, y, z = TARGET_POS + offset
        triangle = [
            [x - 0.15, y - 0.0866, z],
            [x + 0.15, y - 0.0866, z],
            [x, y + 0.1732, z],
        ]
        for start_pos, end_pos in zip(triangle, triangle[1:] + triangle[:1]):
            p.addUserDebugLine(
                start_pos,
                end_pos,
                lineColorRGB=[1, 1, 0],
                lineWidth=2,
                lifeTime=0,
                physicsClientId=client_id,
            )

    for i in range(DURATION_SEC * CONTROL_FREQ_HZ):
        t = i / CONTROL_FREQ_HZ

        # 1. Gather current 12D states and update communication graph
        state_array = collect_states(obs, NUM_DRONES)
        indices_graph = radius_graph_dict(state_array[:, 0:3], COMMUNICATION_LIMIT)

        # 2. Broadcast/update neighbor states, previous inputs, and offsets
        for drone_id, neighbour_ids in indices_graph.items():
            controllers[drone_id].update_neighbour_information(
                neighbour_states=state_array[neighbour_ids, :],
                neighbour_prev_u=prev_u_array[neighbour_ids, :],
                neighbour_d_tilde=d_tilde_array[neighbour_ids, :],
            )

        # 3. Solve distributed MPC for each drone independently
        for drone_id in range(NUM_DRONES):
            action[drone_id, :] = controllers[drone_id].computeControlFromState(
                env.CTRL_TIMESTEP, obs[drone_id], TARGET_POS
            )
            draw_prediction_points(
                client_id,
                controllers[drone_id].predicted_positions + offsets[drone_id][:, None],
                prediction_debug_item_ids[drone_id],
            )
            logger.log(drone=drone_id, timestamp=t, state=obs[drone_id])
            _stats = getattr(controllers[drone_id].problem, "solver_stats", None)
            if _stats is not None and _stats.solve_time is not None:
                solve_times.append(_stats.solve_time)
                n_mpc_solves += 1

        # 4. Store normalized optimal inputs for the next step's neighbor broadcast
        for drone_id in range(NUM_DRONES):
            prev_u_array[drone_id, :] = controllers[drone_id]._u_prev_i

        # 5. Step environment
        obs, _, terminated, truncated, _ = env.step(action)
        step_errors = [
            np.linalg.norm(obs[d][0:3] - (TARGET_POS + offsets[d]))
            for d in range(NUM_DRONES)
        ]
        errors.append(float(np.mean(step_errors)))

        env.render()
        if env.GUI:
            sync(i, start, env.CTRL_TIMESTEP)
        if terminated or truncated:
            break
finally:
    env.close()
    np.savez(
        "results/distributed_metrics.npz",
        errors=errors,
        solve_times=solve_times,
        mpc_steps=n_mpc_solves,
    )
    if errors:
        print(
            f"[distributed] final mean error: {errors[-1]:.3f} m, max error: {np.max(errors):.3f} m, "
            f"mean OSQP solve: {1000 * np.mean(solve_times):.1f} ms, max: {1000 * np.max(solve_times):.1f} ms "
            f"(per-drone solve, over {n_mpc_solves} total QP solves)"
        )
    logger.save()
    logger.save_as_csv("mpc_distributed")
