import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from gym_pybullet_drones.utils.enums import DroneModel, Physics
from gym_pybullet_drones.utils.utils import sync
from gym_pybullet_drones.utils.Logger import Logger

from src.DRONE.drone_model import OurModel
from src.MPC.DISTRIBUTED.controller import (
    DistributedDataBundle,
    DistributedMPCController,
    unpack_state,
)
from rules.soft_angle import apply as apply_soft_angle
from utils.formation import (
    minimum_interpolated_pair_distance,
    smoothstep_formation_offsets,
)
from utils.graph_drones import radius_graph_dict
from utils.pybullet_debug import draw_safety_spheres


GUI = os.environ.get("SWARM_GUI", "1") != "0"
OUT_DIR = os.environ.get("SWARM_OUT", "results/distributed_safety_distance/")
DRONE = DroneModel.CF2X
NUM_DRONES = 3
SIMULATION_FREQ_HZ = 240
CONTROL_FREQ_HZ = 24
DURATION_SEC = 15
OFFSET_CONTRACTION_SEC = 10.0
VELOCITY_TRACKING_WEIGHT = 1.0
H_P = 30
H_U = 20
SAFETY_DISTANCE = 0.5
COMMUNICATION_LIMIT = 4.0
initial_offsets = np.array(
    [
        [-0.286726, 0.006624, 0.0],
        [0.137627, 0.251624, 0.0],
        [0.149099, -0.258247, 0.0],
    ]
)
target_offsets = initial_offsets.copy()
pair_axis = initial_offsets[1] - initial_offsets[0]
pair_axis /= np.linalg.norm(pair_axis)
target_offsets[0] -= 0.020 * pair_axis
target_offsets[1] += 0.020 * pair_axis

# All three drones pursue the same slowly moving target through their shared
# center area; the complete fixed graph applies safety constraints to every pair.
# Widening target pair 0-1 to 0.53 m keeps all target pairs just outside D.
target_start = np.array([1.25, 1.2, 1.2])
target_end = target_start + np.array([0.25, 0.0, 0.0])
initial_xyzs = target_start + 6.0 * initial_offsets
initial_rpys = np.zeros((NUM_DRONES, 3))
target_positions = target_end + target_offsets
indices_graph = radius_graph_dict(initial_xyzs, COMMUNICATION_LIMIT)

assert initial_xyzs.shape == (NUM_DRONES, 3)
assert indices_graph == {0: [1, 2], 1: [0, 2], 2: [0, 1]}
initial_pair_distances = np.linalg.norm(
    initial_xyzs[:, None, :] - initial_xyzs[None, :, :], axis=-1
)[np.triu_indices(NUM_DRONES, 1)]
target_pair_distances = np.linalg.norm(
    target_positions[:, None, :] - target_positions[None, :, :], axis=-1
)[np.triu_indices(NUM_DRONES, 1)]
assert np.allclose(initial_pair_distances, [2.94, 3.06, 3.06], atol=1e-6)
assert np.all(initial_pair_distances > SAFETY_DISTANCE)
assert np.allclose(target_pair_distances, [0.53, 0.519904, 0.519904], atol=1e-6)
assert np.allclose(initial_xyzs[:, 2], target_positions[:, 2])
assert (
    minimum_interpolated_pair_distance(6.0 * initial_offsets, target_offsets)
    >= SAFETY_DISTANCE
)

os.makedirs(OUT_DIR, exist_ok=True)
env = OurModel(
    drone_model=DRONE,
    num_drones=NUM_DRONES,
    initial_xyzs=initial_xyzs,
    initial_rpys=initial_rpys,
    physics=Physics.PYB,
    pyb_freq=SIMULATION_FREQ_HZ,
    ctrl_freq=CONTROL_FREQ_HZ,
    gui=GUI,
    record=True,
    output_folder=OUT_DIR,
    obstacles=False,
    user_debug_gui=False,
)

controllers = [
    DistributedMPCController(
        DRONE,
        H_p=H_P,
        H_u=H_U,
        comms_limit=COMMUNICATION_LIMIT,
        safety_limit=SAFETY_DISTANCE,
        dt=env.CTRL_TIMESTEP,
        min_rpm=0.0,
        max_rpm=env.MAX_RPM,
        hover_rpm=env.HOVER_RPM,
    )
    for _ in range(NUM_DRONES)
]
dynamics = [controller.dynamics for controller in controllers]
for controller in controllers:
    apply_soft_angle(controller)

# set_centre_path aligns local z with the +x path; seed that frame so its
# rate limiter does not sweep this horizontal formation through altitude.
path_rotation = np.array(
    [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]
)
target_local_offsets = (path_rotation.T @ target_offsets.T).T
initial_local_offsets = (path_rotation.T @ (6.0 * initial_offsets).T).T
for controller, offset in zip(controllers, initial_local_offsets):
    controller._last_rotation = path_rotation.copy()
    controller.set_offset(offset.reshape(3, 1))

logger = Logger(
    logging_freq_hz=env.CTRL_FREQ,
    num_drones=NUM_DRONES,
    output_folder=OUT_DIR,
)
errors, solve_times = [], []
predicted_min_safety_plane_slacks = []
n_mpc_solves = 0
solver_statuses = []
max_displacements = np.zeros(NUM_DRONES)
min_pairwise_separation = np.inf
min_altitude = np.inf
min_roll_pitch = np.full(2, np.inf)
max_roll_pitch = np.full(2, -np.inf)
steps_completed = 0


def collect_neighbours(obs, previous_inputs):
    bundles = {}
    for drone_id in range(NUM_DRONES):
        state = np.asarray(unpack_state(obs[drone_id]), dtype=float).reshape(12)
        bundles[drone_id] = DistributedDataBundle(
            state=state,
            previous_u=previous_inputs[drone_id],
            dynamics=dynamics[drone_id],
        )
    return bundles


try:
    obs, _ = env.reset()
    time.sleep(3)
    action_array = np.zeros((NUM_DRONES, 4))
    previous_inputs = np.zeros((NUM_DRONES, 4))
    pairwise = np.linalg.norm(
        obs[:, None, 0:3] - obs[None, :, 0:3], axis=-1
    )[np.triu_indices(NUM_DRONES, 1)]
    min_pairwise_separation = float(np.min(pairwise))
    min_altitude = float(np.min(obs[:, 2]))
    min_roll_pitch = np.min(obs[:, 7:9], axis=0)
    max_roll_pitch = np.max(obs[:, 7:9], axis=0)
    start = time.time()
    client_id = env.getPyBulletClient()
    safety_sphere_body_ids = []

    for i in range(DURATION_SEC * CONTROL_FREQ_HZ):
        t = i / CONTROL_FREQ_HZ
        path_times = np.minimum(
            t + np.arange(H_P + 1) * env.CTRL_TIMESTEP, DURATION_SEC
        )
        path_fraction = np.square(path_times / DURATION_SEC)
        center_path = target_start + path_fraction[:, None] * (
            target_end - target_start
        )
        offset_path, offset_velocity_path = smoothstep_formation_offsets(
            initial_local_offsets,
            target_local_offsets,
            path_times,
            OFFSET_CONTRACTION_SEC,
        )
        center_velocity = (
            2.0
            * path_times[:, None]
            / DURATION_SEC**2
            * (target_end - target_start)
        )
        center_velocity[path_times >= DURATION_SEC] = 0.0
        neighbour_bundles = collect_neighbours(obs, previous_inputs)

        reference_velocities = []
        for drone_id, controller in enumerate(controllers):
            controller.set_offset(offset_path[0, drone_id].reshape(3, 1))
            controller.set_centre_path(center_path)
            rotated_offsets = np.einsum(
                "ahb,b->ah",
                controller.offset_rotations.value.reshape(3, H_P, 3),
                controller.offset,
            )
            assert np.allclose(
                rotated_offsets.T,
                path_rotation @ offset_path[0, drone_id],
                atol=1e-8,
            )
            rotations = controller.offset_rotations.value.reshape(3, H_P, 3)
            controller.offset_reference.value = np.einsum(
                "ahb,hb->ah", rotations, offset_path[1:, drone_id]
            )
            rotations = np.concatenate((rotations, rotations[:, -1:, :]), axis=1)
            offset_velocity_world = np.einsum(
                "ahb,hb->ah", rotations, offset_velocity_path[:, drone_id]
            )
            reference_velocities.append(
                (center_velocity.T + offset_velocity_world)
            )
            sliced_graph = {
                neighbour_id: neighbour_bundles[neighbour_id]
                for neighbour_id in indices_graph[drone_id]
            }
            controller.update_neighbour_information(
                sliced_graph,
                neighbour_bundles[drone_id].state,
                drone_id,
            )

        for drone_id, controller in enumerate(controllers):
            try:
                action_array[drone_id] = controller.computeControlFromState(
                    env.CTRL_TIMESTEP,
                    obs[drone_id],
                    center_path,
                    target_vel=reference_velocities[drone_id],
                )
            except RuntimeError:
                if controller.problem is not None:
                    n_mpc_solves += 1
                    solver_statuses.append(controller.problem.status)
                    stats = getattr(controller.problem, "solver_stats", None)
                    if stats is not None and stats.solve_time is not None:
                        solve_times.append(stats.solve_time)
                    info = getattr(getattr(stats, "extra_stats", None), "info", None)
                    print(
                        f"QP failure: drone={drone_id}, "
                        f"status={controller.problem.status}, "
                        f"iterations={getattr(info, 'iter', None)}, "
                        f"primal_residual={getattr(info, 'prim_res', None)}, "
                        f"dual_residual={getattr(info, 'dual_res', None)}"
                    )
                raise
            logger.log(drone=drone_id, timestamp=t, state=obs[drone_id])
            stats = getattr(controller.problem, "solver_stats", None)
            n_mpc_solves += 1
            solver_statuses.append(controller.problem.status)
            if stats is not None and stats.solve_time is not None:
                solve_times.append(stats.solve_time)

        predicted_min_safety_plane_slacks.append(
            min(
                float(
                    plane.value[:3, k] @ controller.predicted_positions[:, k + 1]
                    - plane.value[3, k]
                    - SAFETY_DISTANCE
                )
                for controller in controllers
                for plane in controller.safety_planes.values()
                for k in range(H_P)
            )
        )
        previous_inputs = np.array(
            [controller._u_prev_i for controller in controllers], dtype=float
        )
        obs, _, terminated, truncated, _ = env.step(action_array)
        steps_completed += 1
        max_displacements = np.maximum(
            max_displacements,
            np.linalg.norm(obs[:, 0:3] - initial_xyzs, axis=1),
        )
        min_pairwise_separation = min(
            min_pairwise_separation,
            float(
                np.min(
                    np.linalg.norm(
                        obs[:, None, 0:3] - obs[None, :, 0:3], axis=-1
                    )[np.triu_indices(NUM_DRONES, 1)]
                )
            ),
        )
        min_altitude = min(min_altitude, float(np.min(obs[:, 2])))
        min_roll_pitch = np.minimum(
            min_roll_pitch, np.min(obs[:, 7:9], axis=0)
        )
        max_roll_pitch = np.maximum(
            max_roll_pitch, np.max(obs[:, 7:9], axis=0)
        )
        draw_safety_spheres(
            client_id,
            obs[:, 0:3],
            SAFETY_DISTANCE,
            safety_sphere_body_ids,
        )
        errors.append(
            float(np.mean(np.linalg.norm(obs[:, 0:3] - target_positions, axis=1)))
        )

        env.render()
        if env.GUI:
            sync(i, start, env.CTRL_TIMESTEP)
        if terminated or truncated:
            break
finally:
    try:
        np.savez(
            os.path.join(OUT_DIR, "distributed_safety_distance_metrics.npz"),
            errors=errors,
            solve_times=solve_times,
            predicted_min_safety_plane_slacks=predicted_min_safety_plane_slacks,
            mpc_steps=n_mpc_solves,
            solver_statuses=solver_statuses,
            max_displacements=max_displacements,
            min_pairwise_separation=min_pairwise_separation,
            min_altitude=min_altitude,
            min_roll_pitch_rad=min_roll_pitch,
            max_roll_pitch_rad=max_roll_pitch,
            steps_completed=steps_completed,
        )
        logger.save()
        if steps_completed:
            logger.save_as_csv("mpc_distributed_safety_distance")
        if solver_statuses:
            status_counts = {
                status: solver_statuses.count(status)
                for status in sorted(set(solver_statuses))
            }
            failed_solves = sum(
                status not in ("optimal", "optimal_inaccurate")
                for status in solver_statuses
            )
            minimum_predicted_slack = (
                min(predicted_min_safety_plane_slacks)
                if predicted_min_safety_plane_slacks
                else float("nan")
            )
            print(
                f"[distributed safety distance] completed {steps_completed} steps; "
                f"MPC solves: {n_mpc_solves}; max displacement by drone: "
                f"{np.round(max_displacements, 3).tolist()} m; min pairwise "
                f"separation: {min_pairwise_separation:.3f} m "
                f"(D={SAFETY_DISTANCE:.3f} m); min predicted safety slack: "
                f"{minimum_predicted_slack:.3f} m; failed solves: {failed_solves}; "
                f"min altitude: {min_altitude:.3f} m; "
                f"roll range: {np.rad2deg([min_roll_pitch[0], max_roll_pitch[0]]).round(2).tolist()} deg; "
                f"pitch range: {np.rad2deg([min_roll_pitch[1], max_roll_pitch[1]]).round(2).tolist()} deg; "
                f"optimal_inaccurate: {status_counts.get('optimal_inaccurate', 0)}; "
                f"user_limit: {status_counts.get('user_limit', 0)}; "
                f"solver statuses: {status_counts}; final mean error: "
                f"{errors[-1] if errors else float('nan'):.3f} m; max error: "
                f"{np.max(errors) if errors else float('nan'):.3f} m; "
                f"output: {OUT_DIR}"
            )
    finally:
        env.close()
