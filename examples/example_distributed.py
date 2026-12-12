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
    unpack_state,
)

from utils.graph_drones import place_drones, radius_graph_dict
from utils.formation import assign_offsets_to_positions, generate_circle_offsets
from utils.pybullet_debug import draw_target_markers, draw_waypoints
from rules.soft_angle import apply as apply_soft_angle
from rules.basic_target import velocity_cost, ang_velocity_cost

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
NUM_DRONES = 4
SIMULATION_FREQ_HZ = 240
CONTROL_FREQ_HZ = 24
DURATION_SEC = 10
H_P = 40
H_U = 30
WAYPOINTS = np.array(
    [[2.0, 0.0, 1.0], [4.0, 2.0, 0.5], [-1.0, 1.0, 1.5]],
    dtype=float,
)
WAYPOINT_TOLERANCE = 0.1
SAFETY_DISTANCE = 0.5
COMMUNICATION_LIMIT = 10.0


offsets = generate_circle_offsets(NUM_DRONES, radius=2.0)
if NUM_DRONES == 1:
    offsets = np.zeros((1, 3))
initial_xyzs = place_drones(
    NUM_DRONES, SAFETY_DISTANCE, box_size=(5.5, 5.5, 5.0), seed=50
)
offsets = assign_offsets_to_positions(initial_xyzs, offsets, WAYPOINTS[0])
indices_graph = radius_graph_dict(initial_xyzs, COMMUNICATION_LIMIT)
initial_rpys = np.zeros((NUM_DRONES, 3))

assert initial_xyzs.shape == (NUM_DRONES, 3)
assert set(indices_graph) == set(range(NUM_DRONES))
assert all(
    set(neighbour_ids) <= set(range(NUM_DRONES)) and drone_id not in neighbour_ids
    for drone_id, neighbour_ids in indices_graph.items()
)
assert all(
    np.linalg.norm(initial_xyzs[drone_id] - initial_xyzs[neighbour_id])
    <= COMMUNICATION_LIMIT
    for drone_id, neighbour_ids in indices_graph.items()
    for neighbour_id in neighbour_ids
)
assert all(
    drone_id in indices_graph[neighbour_id]
    for drone_id, neighbour_ids in indices_graph.items()
    for neighbour_id in neighbour_ids
)
pairwise_distances = np.linalg.norm(
    initial_xyzs[:, None, :] - initial_xyzs[None, :, :], axis=-1
)
assert np.all(pairwise_distances[np.triu_indices(NUM_DRONES, 1)] > SAFETY_DISTANCE)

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

dynamics = [c.dynamics for c in controllers]

for controller in controllers:
    apply_soft_angle(controller)
    controller.add_cost(
        lambda c, k: velocity_cost(c, k, weight=2), steps=range(1, controller.H_p + 1)
    )
    controller.add_cost(
        lambda c, k: ang_velocity_cost(c, k, weight=1),
        steps=range(1, controller.H_p + 1),
    )


d_tilde_array = np.hstack([offsets, np.zeros((NUM_DRONES, 9), dtype=float)])

for i in range(NUM_DRONES):
    controllers[i].set_offset(offsets[i].reshape(3, 1))

logger = Logger(
    logging_freq_hz=env.CTRL_FREQ,
    num_drones=NUM_DRONES,
    output_folder="results/",
)


def collect_neighbours(
    obs_dict: dict, action_array: np.ndarray, num_drones: int, dynamics=dynamics
) -> dict[int, DistributedDataBundle]:
    """Extracts (num_drones, 12) state array matching [pos, q_xyz, vel, pqr]."""

    assert action_array.shape == (num_drones, 4)
    assert obs_dict.__len__() == num_drones

    state_dict = {}
    for idx in range(num_drones):
        curr_state = np.asarray(unpack_state(obs_dict[idx]))
        action = action_array[idx, :]
        state_dict[idx] = DistributedDataBundle(
            curr_state, action, dynamics=dynamics[idx]
        )
    return state_dict


# Store the results
# errors, soft_solve_times = [], []

# Rules
errors, solve_times = [], []
n_mpc_solves = 0
try:
    # Reset
    obs, info = env.reset()
    time.sleep(3)
    action_array = np.zeros((NUM_DRONES, 4))
    prev_u_array = np.zeros((NUM_DRONES, 4))
    start = time.time()

    prediction_debug_item_ids = [[] for _ in range(NUM_DRONES)]
    client_id = env.getPyBulletClient()
    target_marker_debug_item_ids = []

    def update_target_markers(index):
        for item_id in target_marker_debug_item_ids:
            p.removeUserDebugItem(item_id, physicsClientId=client_id)
        target_marker_debug_item_ids.clear()
        if index < len(WAYPOINTS):
            target_marker_debug_item_ids.extend(
                draw_target_markers(client_id, WAYPOINTS[index], offsets)
            )

    waypoint_debug_item_ids = []
    rendered_waypoint_index = None
    waypoint_index = 0

    for i in range(DURATION_SEC * CONTROL_FREQ_HZ):
        t = i / CONTROL_FREQ_HZ

        formation_position = (
            obs[0, 0:3] if NUM_DRONES == 1 else np.mean(obs[:, 0:3], axis=0)
        )
        while (
            waypoint_index < len(WAYPOINTS)
            and np.linalg.norm(formation_position - WAYPOINTS[waypoint_index])
            <= WAYPOINT_TOLERANCE
        ):
            waypoint_index += 1
        if waypoint_index != rendered_waypoint_index:
            draw_waypoints(
                client_id, WAYPOINTS, waypoint_index, waypoint_debug_item_ids
            )
            update_target_markers(waypoint_index)
            rendered_waypoint_index = waypoint_index
        if waypoint_index == len(WAYPOINTS):
            break
        target_pos = WAYPOINTS[waypoint_index]

        # 1. Gather current 12D states
        neighbour_dict = collect_neighbours(obs, prev_u_array, NUM_DRONES)

        # 2. Broadcast/update neighbor states, previous inputs, and offsets
        for drone_id, neighbour_ids in indices_graph.items():
            subset = {k: neighbour_dict[k] for k in neighbour_ids}
            controllers[drone_id].update_neighbour_information(subset)

        # 3. Solve distributed MPC for each drone independently
        for drone_id in range(NUM_DRONES):
            action_array[drone_id, :] = controllers[drone_id].computeControlFromState(
                env.CTRL_TIMESTEP, obs[drone_id], target_pos
            )
            draw_prediction_points(
                client_id,
                controllers[drone_id].predicted_positions,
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
        obs, _, terminated, truncated, _ = env.step(action_array)
        formation_position = (
            obs[0, 0:3] if NUM_DRONES == 1 else np.mean(obs[:, 0:3], axis=0)
        )
        step_errors = [
            np.linalg.norm(obs[d][0:3] - (target_pos + offsets[d]))
            for d in range(NUM_DRONES)
        ]
        errors.append(float(np.mean(step_errors)))

        if np.linalg.norm(formation_position - target_pos) <= WAYPOINT_TOLERANCE:
            waypoint_index += 1
            if waypoint_index != rendered_waypoint_index:
                draw_waypoints(
                    client_id, WAYPOINTS, waypoint_index, waypoint_debug_item_ids
                )
                update_target_markers(waypoint_index)
                rendered_waypoint_index = waypoint_index
            if waypoint_index == len(WAYPOINTS):
                break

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
            f"(over {n_mpc_solves} total QP solves)"
        )
    logger.save()
    logger.save_as_csv("mpc_distributed")
