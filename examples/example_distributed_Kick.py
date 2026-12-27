import os
import time

import numpy as np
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
    DistributedMPCController,
    unpack_state,
)

from utils.graph_drones import place_drones, radius_graph_dict
from utils.formation import assign_offsets_to_positions, generate_circle_offsets
from utils.pybullet_debug import draw_target_markers
from utils.settle import update_settle_count
from utils.velocity_kick import apply_velocity_kick
from rules.soft_angle import apply as apply_soft_angle

# Scenario knobs; SWARM_TRACE=1 by default (set SWARM_TRACE=0 to opt out).
GUI = os.environ.get("SWARM_GUI", "1") != "0"
SEED = int(os.environ.get("SWARM_SEED", "50"))
NUM_DRONES = int(os.environ.get("SWARM_N", "3"))
OUT_DIR = os.environ.get("SWARM_OUT", "results/distributed_kick/")
TRACE = os.environ.get("SWARM_TRACE", "1") != "0"

np.random.seed(SEED)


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
SIMULATION_FREQ_HZ = 240
CONTROL_FREQ_HZ = 24
SETTLE_TIMEOUT_SEC = 30
SETTLE_WINDOW_STEPS = 24
POST_KICK_HOLD_SEC = 5
H_P = 30
H_U = 20
KICK_DELTA_V = np.array([0.0, 2.0, 0.0])


SAFETY_DISTANCE = 0.5
COMMUNICATION_LIMIT = 10.0


offsets = generate_circle_offsets(NUM_DRONES, radius=1.0)
if NUM_DRONES == 1:
    offsets = np.zeros((1, 3))

# place_drones uses its own default_rng: np.random.seed alone does NOT make
# the spawn deterministic, so pass SEED through explicitly.
initial_xyzs = place_drones(
    NUM_DRONES, SAFETY_DISTANCE, box_size=(5.0, 5.0, 3.0), seed=SEED
)
FIXED_CENTER = np.mean(initial_xyzs, axis=0)
WAYPOINTS = [FIXED_CENTER.tolist()]
offsets = assign_offsets_to_positions(initial_xyzs, offsets, FIXED_CENTER)
FIXED_TARGETS = FIXED_CENTER + offsets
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
    record=False,
    output_folder=OUT_DIR,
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

for i in range(NUM_DRONES):
    controllers[i].set_offset(offsets[i].reshape(3, 1))

logger = Logger(
    logging_freq_hz=env.CTRL_FREQ,
    num_drones=NUM_DRONES,
    output_folder=OUT_DIR,
)


def collect_neighbours(
    obs_dict: dict, action_array: np.ndarray, num_drones: int, dynamics=dynamics
) -> dict[int, DistributedDataBundle]:
    """One DistributedDataBundle per drone: flat 12-D state [pos, q_xyz, vel, pqr],
    last applied action, and the drone's dynamics, keyed by drone id."""

    assert action_array.shape == (num_drones, 4)
    assert obs_dict.__len__() == num_drones

    state_dict = {}
    for idx in range(num_drones):
        curr_state = np.concatenate(unpack_state(obs_dict[idx]))
        action = action_array[idx, :]
        state_dict[idx] = DistributedDataBundle(
            curr_state, action, dynamics=dynamics[idx]
        )
    return state_dict


# Store the results

# Rules
errors, solve_times = [], []
n_mpc_solves = 0

# Raw per-step trace on exit (SWARM_OUT, default results/distributed_kick/).
if TRACE:
    for controller in controllers:
        controller.trace = []
    tr_pos, tr_target, tr_solve, tr_velocity = [], [], [], []
    tr_wp, tr_wp_index, tr_wall_ms = [], [], []
    tr_c0, tr_R_app, tr_R_des, tr_settle_count, tr_kick_event = [], [], [], [], []


def trace_npz():
    """Stack per-control-step records, including values stable across dedup."""
    lens = {
        "pos": len(tr_pos),
        "target": len(tr_target),
        "solve_time": len(tr_solve),
        "velocity": len(tr_velocity),
        "wp": len(tr_wp),
        "wp_index": len(tr_wp_index),
        "wall": len(tr_wall_ms),
        "c0": len(tr_c0),
        "R_app": len(tr_R_app),
        "R_des": len(tr_R_des),
        "settle_count": len(tr_settle_count),
        "kick_event": len(tr_kick_event),
    }
    K = min(lens.values())
    if any(v != K for v in lens.values()):
        print(f"[trace] recorder length mismatch {lens}; truncated to K={K}")
    if K == 0:
        return {}  # shortcut: no paired steps, fall back to the 3 base keys
    trace = dict(
        pos=np.stack(tr_pos[:K]),  # (K,N,3) measured, start of step
        target=np.stack(tr_target[:K]),  # (K,N,3) fixed assigned targets
        velocity=np.stack(tr_velocity[:K]),  # (K,N,3) measured, start of step
        wp_index=np.array(tr_wp_index[:K], dtype=int),  # (K,)
        wp=np.stack(tr_wp[:K]),  # (K,3) leg waypoint chased that step
        c0=np.stack(tr_c0[:K]),  # (K,3) shared fixed path anchor
        R_app=np.stack(tr_R_app[:K]),
        R_des=np.stack(tr_R_des[:K]),  # (K,3,3) drone-0 only
        solve_time=np.stack(tr_solve[:K]),  # (K,N) seconds
        wall=np.asarray(tr_wall_ms[:K], dtype=float),  # (K,) milliseconds
        offsets=np.array([c.offset for c in controllers]),  # (N,3)
        fixed_center=FIXED_CENTER.copy(),
        settle_step=np.array(settle_step, dtype=int),
        kick_step=np.array(kick_applied_at, dtype=int),
        kick_delta_v=KICK_DELTA_V.copy(),
        settle_timeout=np.array(settle_timeout, dtype=bool),
        settle_count=np.asarray(tr_settle_count[:K], dtype=int),
        kick_event=np.asarray(tr_kick_event[:K], dtype=bool),
        kick_velocity_before=kick_velocity_before.copy(),
        kick_velocity_after=kick_velocity_after.copy(),
    )
    return trace


settle_step = -1
kick_applied_at = -1
settle_timeout = False
kick_velocity_before = np.full(3, np.nan)
kick_velocity_after = np.full(3, np.nan)
try:
    # Reset
    obs, info = env.reset()
    time.sleep(10)
    action_array = np.zeros((NUM_DRONES, 4))
    prev_u_array = np.zeros((NUM_DRONES, 4))
    start = time.time()

    prediction_debug_item_ids = [[] for _ in range(NUM_DRONES)]
    client_id = env.getPyBulletClient()
    target_marker_debug_item_ids = []
    last_marker_targets = None

    def update_target_markers(center, world_targets):
        global last_marker_targets
        world_targets = np.asarray(world_targets, dtype=float)
        # Keep the markers persistent: only remove/redraw when the per-drone
        # targets moved significantly, so they sit on the target instead of
        # flickering / gliding every control step.
        if (
            last_marker_targets is not None
            and np.max(np.abs(world_targets - last_marker_targets)) <= 0.1
        ):
            return
        for item_id in target_marker_debug_item_ids:
            p.removeUserDebugItem(item_id, physicsClientId=client_id)
        target_marker_debug_item_ids.clear()
        target_marker_debug_item_ids.extend(
            draw_target_markers(client_id, center, world_targets - center)
        )
        last_marker_targets = world_targets

    settle_count = 0
    post_kick_steps = 0
    center_path = np.tile(FIXED_CENTER, (H_P + 1, 1))

    for i in range(
        (SETTLE_TIMEOUT_SEC + POST_KICK_HOLD_SEC) * CONTROL_FREQ_HZ
    ):
        if kick_applied_at < 0 and i >= SETTLE_TIMEOUT_SEC * CONTROL_FREQ_HZ:
            settle_timeout = True
            print("[scenario] Settle timeout after 30s; no velocity kick applied")
            break

        t = i / CONTROL_FREQ_HZ
        if kick_applied_at < 0:
            settle_count = update_settle_count(
                settle_count,
                obs[:, 0:3],
                FIXED_TARGETS,
                obs[:, 10:13],
            )
            if settle_count >= SETTLE_WINDOW_STEPS and settle_step < 0:
                settle_step = i

        for controller in controllers:
            controller.set_centre_path(center_path)
        if TRACE:
            tr_wp_index.append(0)
            tr_wp.append(FIXED_CENTER.copy())
            tr_pos.append(np.array(obs[:, 0:3], dtype=float))
            tr_target.append(FIXED_TARGETS.copy())
            tr_velocity.append(np.array(obs[:, 10:13], dtype=float))
            tr_c0.append(FIXED_CENTER.copy())
            tr_R_app.append(
                np.array([c.offset_rotations.value[:, 0:3] for c in controllers])
            )
            tr_R_des.append(controllers[0].trace[-1][1].copy())
            tr_settle_count.append(settle_count)
            tr_kick_event.append(False)
            tr_solve.append(np.full(NUM_DRONES, np.nan))

        # 1. Gather current 12D states
        neighbour_dict = collect_neighbours(obs, prev_u_array, NUM_DRONES)

        # 2. Broadcast/update neighbor states, previous inputs, and offsets
        for drone_id, neighbour_ids in indices_graph.items():
            subset = {k: neighbour_dict[k] for k in neighbour_ids}
            controllers[drone_id].update_neighbour_information(
                subset, neighbour_dict[drone_id].state, drone_id
            )

        # 3. Solve distributed MPC for each drone independently
        for drone_id in range(NUM_DRONES):
            action_array[drone_id, :] = controllers[drone_id].computeControlFromState(
                env.CTRL_TIMESTEP, obs[drone_id], center_path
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
                if TRACE:
                    tr_solve[-1][drone_id] = _stats.solve_time

        update_target_markers(FIXED_CENTER, FIXED_TARGETS)

        # 4. Store normalized optimal inputs for the next step's neighbor broadcast
        for drone_id in range(NUM_DRONES):
            prev_u_array[drone_id, :] = controllers[drone_id]._u_prev_i

        # 5. Step environment
        step_t0 = time.perf_counter()
        if settle_step == i:
            body_id = int(env.getDroneIds()[0])
            kick_velocity_before = np.asarray(
                p.getBaseVelocity(body_id, physicsClientId=client_id)[0],
                dtype=float,
            )
            apply_velocity_kick(client_id, body_id, KICK_DELTA_V)
            kick_applied_at = i
            kick_velocity_after = np.asarray(
                p.getBaseVelocity(body_id, physicsClientId=client_id)[0],
                dtype=float,
            )
            if TRACE:
                tr_kick_event[-1] = True
            print(
                f"[scenario] Applied +2 m/s lateral velocity kick to drone 0 "
                f"at control step {i} after {SETTLE_WINDOW_STEPS} settled steps"
            )
            if GUI:
                p.addUserDebugText(
                    "+2 m/s lateral kick",
                    (obs[0, 0:3] + np.array([0.0, 0.0, 0.5])).tolist(),
                    textColorRGB=[1.0, 0.0, 1.0],
                    textSize=1.2,
                    lifeTime=0,
                    physicsClientId=client_id,
                )
        obs, _, terminated, truncated, _ = env.step(action_array)
        if TRACE:
            tr_wall_ms.append((time.perf_counter() - step_t0) * 1e3)
        step_errors = [
            np.linalg.norm(obs[d][0:3] - controllers[d].target)
            for d in range(NUM_DRONES)
        ]
        errors.append(float(np.mean(step_errors)))

        env.render()
        if env.GUI:
            sync(i, start, env.CTRL_TIMESTEP)
        if kick_applied_at >= 0:
            post_kick_steps += 1
            if post_kick_steps >= POST_KICK_HOLD_SEC * CONTROL_FREQ_HZ:
                break
        if terminated or truncated:
            break
    if errors:
        print(
            f"[distributed] final mean error: {errors[-1]:.3f} m, "
            f"max error: {np.max(errors):.3f} m"
        )
        if solve_times:
            print(
                f"[distributed] mean OSQP solve: {1000 * np.mean(solve_times):.1f} ms, "
                f"max: {1000 * np.max(solve_times):.1f} ms "
                f"(over {n_mpc_solves} total QP solves)"
            )
finally:
    try:
        trace = trace_npz() if TRACE else {}
        np.savez(
            os.path.join(OUT_DIR, "distributed_metrics.npz"),
            errors=errors,
            solve_times=solve_times,
            mpc_steps=n_mpc_solves,
            **trace,
        )
        logger.save()
        logger.save_as_csv("mpc_distributed")
    finally:
        env.close()
