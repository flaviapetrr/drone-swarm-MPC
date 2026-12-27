import json
import os
import time
from pathlib import Path

import numpy as np
import pybullet as p
import sys
import cvxpy as cp
import osqp
from scipy.sparse import vstack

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

from utils import metrics
from utils.graph_drones import place_drones, radius_graph_dict
from utils.formation import assign_offsets_to_positions, generate_circle_offsets
from utils.pybullet_debug import (
    draw_safety_spheres,
    draw_target_markers,
    draw_waypoints,
)
from rules.soft_angle import apply as apply_soft_angle

# Metrics-harness knobs; SWARM_TRACE=1 by default (set SWARM_TRACE=0 to opt out).
GUI = os.environ.get("SWARM_GUI", "1") != "0"
SEED = int(os.environ.get("SWARM_SEED", "50"))
NUM_DRONES = int(os.environ.get("SWARM_N", "3"))
WAYPOINT_TOLERANCE = float(os.environ.get("SWARM_TOL", "0.2"))
OUT_DIR = os.environ.get("SWARM_OUT", "results/")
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
DURATION_SEC = 30
H_P = 30
H_U = 20
WAYPOINTS = [
    [ 2.0,  0.0, 3.0],   # leg 1 — out along +x
    [ 5.0,  2.0, 3.0],   # leg 2 — diagonally +y
    [ 7.0,  0.0, 3.0],   # leg 3 — back to -y
    [ 9.0,  2.0, 3.0],   # leg 4 — +y again
    [11.0,  0.0, 3.0],   # leg 5 — settle -y
    [13.0,  1.0, 3.5],   # exit leg
]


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

# Trace artifacts on exit (SWARM_OUT): distributed_metrics.npz (errors,
# solve_times, mpc_steps + the trace_npz() keys) and the compact
# distributed_metrics_summary.json (config, compute() metrics, definitions, ts).
if TRACE:
    for controller in controllers:
        controller.trace = []
    tr_pos, tr_target, tr_solve = [], [], []
    tr_wp, tr_wp_index, tr_wall_ms, tr_notes = [], [], [], []


def trace_npz():
    """Stack per-controller traces + per-step records into the extra npz keys.

    Trace entry k pairs with loop step k (set_centre_path runs first each
    step; a dedup-skip would shift the pairing, which the note below flags).
    """
    lens = {"steps": len(tr_pos)}
    lens.update({f"drone{i}": len(c.trace) for i, c in enumerate(controllers)})
    K = min(lens.values())
    if any(v != K for v in lens.values()):
        tr_notes.append(f"recorder length mismatch {lens}; truncated to K={K}")
    if K == 0:
        return {}  # shortcut: no paired steps, fall back to the 3 base keys
    trace0 = controllers[0].trace
    return dict(
        pos=np.stack(tr_pos[:K]),  # (K,N,3) measured, start of step
        target=np.stack(tr_target[:K]),  # (K,N,3) controller.target after set
        wp_index=np.array(tr_wp_index[:K], dtype=int),  # (K,)
        wp=np.stack(tr_wp[:K]),  # (K,3) leg waypoint chased that step
        c0=np.stack([t[0] for t in trace0[:K]]),  # (K,3) shared path anchor
        R_app=np.stack([[c.trace[k][2] for c in controllers] for k in range(K)]),
        R_des=np.stack([t[1] for t in trace0[:K]]),  # (K,3,3) drone-0 only
        solve_time=np.stack(tr_solve[:K]),  # (K,N) seconds
        wall=np.asarray(tr_wall_ms[:K], dtype=float),  # (K,) milliseconds
        offsets=np.array([c.offset for c in controllers]),  # (N,3)
        meta=json.dumps(
            dict(
                version=1,
                seed=SEED,
                num_drones=NUM_DRONES,
                tolerance=WAYPOINT_TOLERANCE,
                H_p=H_P,
                gui=GUI,
                WAYPOINTS=np.asarray(WAYPOINTS, dtype=float).tolist(),
                errors=[float(e) for e in errors],
                notes=tr_notes,
            )
        ),
    )


try:
    # Reset
    obs, info = env.reset()
    time.sleep(10)
    action_array = np.zeros((NUM_DRONES, 4))
    prev_u_array = np.zeros((NUM_DRONES, 4))
    start = time.time()

    prediction_debug_item_ids = [[] for _ in range(NUM_DRONES)]
    client_id = env.getPyBulletClient()
    safety_sphere_body_ids = []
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
            rendered_waypoint_index = waypoint_index
        if waypoint_index == len(WAYPOINTS):
            break
        target_pos = WAYPOINTS[waypoint_index]
        # Nominal centre path: blend the drones' previous predictions (keeps
        # the near-term detour shape) with a straight leg to the waypoint
        # (weights decay to 0 at the horizon end, so switching legs works).
        # Falls back to the straight leg while predictions are unavailable.
        chord = np.linspace(formation_position, target_pos, H_P + 1)
        predictions = [controller.predicted_positions for controller in controllers]
        if all(pred is not None for pred in predictions):
            # Columns are (prev measured pos, k+1, ..., k+H_p): shift forward
            # so row t predicts time k+t, repeat the last point, then anchor
            # the path at the current measured formation centre.
            mean_pred = np.mean(predictions, axis=0)
            nominal = np.concatenate([mean_pred[:, 1:], mean_pred[:, -1:]], axis=1).T
            nominal += formation_position - nominal[0]
            weights = (H_P - np.arange(H_P + 1)) / H_P
            centre_path = weights[:, None] * nominal + (1.0 - weights)[:, None] * chord
        else:
            centre_path = chord
        for controller in controllers:
            # Arrival freeze: anchor the desired formation rotation on the leg
            # direction near the waypoint (controller-side fix, see
            # set_centre_path).
            controller.set_centre_path(centre_path, waypoint=target_pos)
        if TRACE:
            tr_wp_index.append(int(waypoint_index))
            tr_wp.append(np.asarray(target_pos, dtype=float))
            tr_pos.append(np.array(obs[:, 0:3], dtype=float))
            tr_target.append(np.array([c.target for c in controllers]))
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
            controller = controllers[drone_id]
            try:
                action_array[drone_id, :] = controller.computeControlFromState(
                    env.CTRL_TIMESTEP, obs[drone_id], centre_path, waypoint=target_pos
                )
            except RuntimeError:
                try:
                    problem = getattr(controller, "problem", None)
                    stats = getattr(problem, "solver_stats", None)
                    info = getattr(getattr(stats, "extra_stats", None), "info", None)
                    original_status = getattr(problem, "status", None)
                    osqp_info = {
                        key: getattr(info, key, None)
                        for key in (
                            "status",
                            "status_val",
                            "iter",
                            "prim_res",
                            "dual_res",
                            "run_time",
                            "obj_val",
                            "rho_updates",
                            "rho_estimate",
                        )
                    }
                    snapshot = {
                        "loop": {
                            "i": int(i),
                            "t": float(t),
                            "drone_id": int(drone_id),
                        },
                        "problem": {
                            "status": original_status,
                            "solver_name": getattr(stats, "solver_name", None),
                            "solve_time": getattr(stats, "solve_time", None),
                            "num_iters": getattr(stats, "num_iters", None),
                        },
                        "osqp": osqp_info,
                        "obs": np.asarray(obs[drone_id]).tolist(),
                        "parameters": [
                            {
                                "name": parameter.name(),
                                "shape": list(parameter.shape),
                                "value": np.asarray(parameter.value).tolist(),
                            }
                            for parameter in problem.parameters()
                            if parameter.value is not None
                        ],
                    }
                    print(
                        f"Original QP failure: i={i}, t={t}, drone_id={drone_id}, "
                        f"status={snapshot['problem']['status']}, "
                        f"solver_name={snapshot['problem']['solver_name']}, "
                        f"osqp_status={osqp_info['status']}, "
                        f"status_val={osqp_info['status_val']}, "
                        f"iter={osqp_info['iter']}, "
                        f"prim_res={osqp_info['prim_res']}, "
                        f"dual_res={osqp_info['dual_res']}, "
                        f"run_time={osqp_info['run_time']}, "
                        f"solve_time={snapshot['problem']['solve_time']}, "
                        f"num_iters={snapshot['problem']['num_iters']}"
                    )

                    problem_data = problem.get_problem_data(cp.OSQP)[0]
                    P = problem_data["P"].tocsc()
                    A = vstack(
                        (problem_data["A"], problem_data["F"]), format="csc"
                    )
                    lower = np.concatenate(
                        (
                            np.asarray(problem_data["b"]).reshape(-1),
                            np.full(problem_data["F"].shape[0], -np.inf),
                        )
                    )
                    upper = np.concatenate(
                        (
                            np.asarray(problem_data["b"]).reshape(-1),
                            np.asarray(problem_data["G"]).reshape(-1),
                        )
                    )
                    manifest = {
                        "format": "cvxpy-osqp-qpsnapshot-v1",
                        "versions": {
                            "python": sys.version,
                            "cvxpy": cp.__version__,
                            "osqp": osqp.__version__,
                        },
                        "arrays": {
                            "P": list(P.shape),
                            "A": list(A.shape),
                            "q": list(np.shape(problem_data["q"])),
                            "l": list(lower.shape),
                            "u": list(upper.shape),
                        },
                        "config": {
                            "num_drones": int(NUM_DRONES),
                            "seed": int(SEED),
                            "H_p": int(H_P),
                            "H_u": int(H_U),
                        },
                    }
                    np.savez_compressed(
                        Path(OUT_DIR) / f"qp_failure_i{drone_id}_step{i}.npz",
                        P_data=P.data,
                        P_indices=P.indices,
                        P_indptr=P.indptr,
                        P_shape=np.asarray(P.shape, dtype=int),
                        A_data=A.data,
                        A_indices=A.indices,
                        A_indptr=A.indptr,
                        A_shape=np.asarray(A.shape, dtype=int),
                        q=np.asarray(problem_data["q"]),
                        l=lower,
                        u=upper,
                        snapshot=json.dumps(snapshot),
                        manifest=json.dumps(manifest),
                    )
                except Exception:
                    pass
                raise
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

        # Anchor the markers at the leg waypoint, keeping the controller's
        # rotated-offset semantics (target minus its centre-path point).
        rotated_offsets = np.array(
            [
                controller.offset_rotations.value[:, 0:3] @ controller.offset
                for controller in controllers
            ]
        )
        update_target_markers(target_pos, target_pos + rotated_offsets)

        # 4. Store normalized optimal inputs for the next step's neighbor broadcast
        for drone_id in range(NUM_DRONES):
            prev_u_array[drone_id, :] = controllers[drone_id]._u_prev_i

        # 5. Step environment
        step_t0 = time.perf_counter()
        obs, _, terminated, truncated, _ = env.step(action_array)
        draw_safety_spheres(
            client_id, obs[:, 0:3], SAFETY_DISTANCE, safety_sphere_body_ids
        )
        if TRACE:
            tr_wall_ms.append((time.perf_counter() - step_t0) * 1e3)
        formation_position = (
            obs[0, 0:3] if NUM_DRONES == 1 else np.mean(obs[:, 0:3], axis=0)
        )
        step_errors = [
            np.linalg.norm(obs[d][0:3] - controllers[d].target)
            for d in range(NUM_DRONES)
        ]
        errors.append(float(np.mean(step_errors)))

        if np.linalg.norm(formation_position - target_pos) <= WAYPOINT_TOLERANCE:
            waypoint_index += 1
            if waypoint_index != rendered_waypoint_index:
                draw_waypoints(
                    client_id, WAYPOINTS, waypoint_index, waypoint_debug_item_ids
                )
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
    trace = trace_npz() if TRACE else {}
    np.savez(
        os.path.join(OUT_DIR, "distributed_metrics.npz"),
        errors=errors,
        solve_times=solve_times,
        mpc_steps=n_mpc_solves,
        **trace,
    )
    if trace:
        m = metrics.compute(trace)
        print(
            f"\nDISTRIBUTED MPC — METRICS (N={NUM_DRONES}, H_p={H_P}, "
            f"H_u={H_U}, tol={WAYPOINT_TOLERANCE}, seed={SEED}, K={m['K']} "
            f"steps, {n_mpc_solves} QP solves, max err "
            f"{np.max(errors):.3f} m)"
        )
        label_w = max(len(r) for r, _ in metrics.ROWS)
        for label, fn in metrics.ROWS:
            print(label.ljust(label_w) + str(fn(m)))
        with open(
            os.path.join(OUT_DIR, "distributed_metrics_summary.json"), "w"
        ) as summary_file:
            json.dump(
                dict(
                    timestamp=time.strftime("%Y-%m-%dT%H:%M:%S"),
                    config=dict(N=NUM_DRONES, H_p=H_P, H_u=H_U,
                                tol=WAYPOINT_TOLERANCE, seed=SEED,
                                WAYPOINTS=WAYPOINTS),
                    definitions=dict(
                        LEG_SKIP=metrics.LEG_SKIP,
                        window="K_T = union of leg intervals "
                               "[a_j+LEG_SKIP, a_{j+1}) from wp_index "
                               "transitions, tail leg to K; means/maxes over "
                               "K_T unless named; rho_L per leg length/direct, "
                               "spawn leg skipped",
                    ),
                    metrics={
                        k: (v.tolist() if isinstance(v, np.ndarray) else v)
                        for k, v in m.items()
                        if k not in ("meta", "k_mask")
                    },
                ),
                summary_file,
                indent=1,
            )
    elif errors:
        print(
            f"[distributed] final mean error: {errors[-1]:.3f} m, max error: {np.max(errors):.3f} m, "
            f"mean OSQP solve: {1000 * np.mean(solve_times):.1f} ms, max: {1000 * np.max(solve_times):.1f} ms "
            f"(over {n_mpc_solves} total QP solves)"
        )
    logger.save()
    logger.save_as_csv("mpc_distributed")
