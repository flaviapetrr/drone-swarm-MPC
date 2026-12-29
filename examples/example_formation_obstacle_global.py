"""DPC formation follows a global corridor reference through hidden windows, serpentines and vertical S.

Run from the repository root:
    uv run python examples/example_formation_obstacle_global.py [--seed 0] [--no-gui]
"""

import argparse
import os
import sys
import time

import numpy as np
import pybullet as p

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from gym_pybullet_drones.utils.enums import DroneModel, Physics
from gym_pybullet_drones.utils.Logger import Logger
from gym_pybullet_drones.utils.utils import sync

from geometry.wall_geometry import (
    ObstacleFrame,
    serpentine_openings,
    vertical_s_openings,
    window_opening,
)
from planning.scenario import build_scenario
from rules import corridor, reference_tracking
from src.DRONE.drone_model import OurModel
from src.MPC.DISTRIBUTED.controller import (
    DistributedDataBundle,
    DistributedMPCController,
    unpack_state,
)
from tries.combined_world_trajectory_mpc import (
    ChaseCamera,
    draw_prediction,
    draw_reference,
    obstacle_contacts,
)
from utils.pybullet_debug import draw_safety_spheres
from world_generation import world_config as cfg
from world_generation.geometry import ObstacleSet
from world_generation.obstacle_spawning import spawn_world
from world_generation.world import formation_offsets
from utils.graph_drones import radius_graph_dict

DRONE = DroneModel.CF2X
N_DRONES = 3
FREQ = 240
DPC_CONTROL_FREQ = 24
DPC_PHYSICS_STEPS = FREQ // DPC_CONTROL_FREQ
DPC_HORIZON, DPC_CONTROL_HORIZON = 30, 20
DPC_COMMS_LIMIT = 2.0
END_MARGIN_SEC = 5.0
MAX_TIME_FACTOR = 2.0
WAIT = (0.3, 0.8)
R = cfg.R_DRONE + cfg.DELTA
AVOIDANCE = dict(L=0.8, aim_margin=cfg.R_F + R + 0.1, detect=4.0, approach=5.0,
                 leave=0.1, lateral=2.3)
OPENINGS = {
    "window": window_opening,
    "vertical_s": vertical_s_openings,
    "serpentine": serpentine_openings,
}
SWARM_OVERRIDES = {
    "WINDOW_HOLE_SIZE": cfg.SWARM_WINDOW_HOLE_SIZE,
    "VERTICAL_S_HIGH_BOTTOM": cfg.SWARM_VERTICAL_S_HIGH_BOTTOM,
    "SERPENTINE_GAP": cfg.SWARM_SERPENTINE_GAP,
}
CAM_DISTANCE, CAM_PITCH = 4.0, -35.0
TARGET_COLOR, TARGET_POINT_SIZE = [1.0, 0.84, 0.0], 10
RESULTS_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "results", "example_formation_obstacle_global")
)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0, help="generated world seed")
    parser.add_argument("--only", choices=OPENINGS, default=None,
                        help="keep only this kind of hidden obstacle")
    parser.add_argument("--no-avoidance", action="store_true",
                        help="comparison run without the corridor rule")
    parser.add_argument("--no-wait", action="store_true",
                        help="do not pause the shared reference clock")
    parser.add_argument("--no-gui", action="store_true")
    parser.add_argument("--draw-predictions", action="store_true",
                        help="draw each drone's full prediction horizon in the GUI")
    parser.add_argument("--draw-safety-spheres", action="store_true",
                        help="draw the DPC safety radius around each drone in the GUI")
    return parser


def advance_reference_clock(traj, clock, last_time, now, center, wait):
    return clock + (now - last_time) * reference_tracking.clock_rate(traj, clock, center, wait)


def reference_horizon_times(clock, dt, horizon, rate):
    return clock + dt * rate * np.arange(horizon + 1)


def swarm_neighbour_graph(initial_xyzs):
    graph = radius_graph_dict(initial_xyzs, DPC_COMMS_LIMIT)
    drone_ids = set(range(len(initial_xyzs)))
    if any(set(neighbours) != drone_ids - {drone_id}
           for drone_id, neighbours in graph.items()):
        raise ValueError("DPC initial neighbour graph must include every drone.")
    return graph


def drone_velocity_reference(ctrl, center_path, state, dt):
    position, _, velocity, _ = unpack_state(state)
    target_path = np.column_stack(
        (position, center_path[1:].T + ctrl.offset_reference.value)
    )
    target_vel = np.empty_like(target_path)
    target_vel[:, 0] = velocity
    target_vel[:, 1:] = np.diff(target_path, axis=1) / dt
    return target_vel


def update_swarm_corridor(controllers, updates, center, center_path):
    center_path = np.asarray(center_path, dtype=float)
    center = np.asarray(center, dtype=float)
    if not updates:
        guided_path = center_path
    elif len(updates) != len(controllers):
        raise ValueError("Give one corridor update for every DPC controller.")
    else:
        guided = []
        for ctrl, update in zip(controllers, updates):
            update(ctrl, center, center_path.T)
            guided.append(ctrl.xtarget.value.T.copy())
        if any(not np.allclose(guided[0], path) for path in guided[1:]):
            raise RuntimeError("DPC controllers received different shared corridor paths.")
        guided_path = guided[0]
    for ctrl in controllers:
        ctrl.set_centre_path(guided_path)
    return guided_path


def _save_logs_and_close(env, logger, name):
    try:
        if np.any(logger.counters):
            logger.save()
            logger.save_as_csv(name)
    finally:
        env.close()


def _hidden_obstacle_distances(hidden, positions):
    return np.array([
        ObstacleSet(h.obstacle.convex_parts()).distance_lb(positions)
        for h in hidden
    ])


def run_dpc(args):
    scenario = build_scenario(args.seed, **SWARM_OVERRIDES)
    world, traj = scenario.world, scenario.traj
    hidden = [h for h in scenario.hidden
              if h.kind in OPENINGS and args.only in (None, h.kind)]
    if not hidden:
        raise ValueError(f"seed {args.seed} has no selected hidden obstacle")
    print(f"seed {args.seed}: reference T = {traj.T:.1f} s, "
          f"{len(hidden)} of {len(scenario.hidden)} hidden obstacles selected")
    world.drone_starts = traj.pos(0.0) + formation_offsets(N_DRONES, cfg.R_F)
    initial_xyzs = world.drone_starts.copy()
    n_drones = len(initial_xyzs)
    name = f"example_formation_obstacle_global_seed{args.seed}"
    if args.only:
        name += f"_{args.only}"
    if args.no_avoidance:
        name += "_no_avoidance"
    if args.no_wait:
        name += "_no_wait"
    os.makedirs(RESULTS_DIR, exist_ok=True)
    logger = Logger(
        logging_freq_hz=DPC_CONTROL_FREQ,
        num_drones=n_drones,
        output_folder=RESULTS_DIR,
    )
    offsets = formation_offsets(n_drones, cfg.R_F)
    graph = swarm_neighbour_graph(initial_xyzs)
    dt = 1.0 / DPC_CONTROL_FREQ
    env = OurModel(
        drone_model=DRONE,
        num_drones=n_drones,
        initial_xyzs=initial_xyzs,
        initial_rpys=np.zeros((n_drones, 3)),
        physics=Physics.PYB,
        pyb_freq=FREQ,
        ctrl_freq=FREQ,
        gui=not args.no_gui,
        record=False,
        obstacles=False,
        user_debug_gui=False,
    )
    try:
        controllers = [
            DistributedMPCController(
                DRONE,
                H_p=DPC_HORIZON,
                H_u=DPC_CONTROL_HORIZON,
                comms_limit=DPC_COMMS_LIMIT,
                safety_limit=cfg.D_MIN,
                dt=dt,
                min_rpm=0.0,
                max_rpm=env.MAX_RPM,
                hover_rpm=env.HOVER_RPM,
            )
            for _ in range(n_drones)
        ]
        for ctrl, offset in zip(controllers, offsets):
            ctrl.set_offset(offset.reshape(3, 1))

        target_velocities = [None] * n_drones
        for drone_id, ctrl in enumerate(controllers):
            reference_tracking.apply(
                ctrl,
                target_source=lambda current, drone_id=drone_id: (
                    current.xtarget.value.copy(), target_velocities[drone_id].copy()
                ),
            )

        updates = []
        if not args.no_avoidance:
            obstacles = [h.obstacle for h in hidden]
            updates = [
                corridor.apply(
                    ctrl,
                    [OPENINGS[h.kind](h.obstacle) for h in hidden],
                    R,
                    bounds=world.bounds,
                    goal=traj.pos(traj.T),
                    frame=[ObstacleFrame(o.x, o.y, o.yaw) for o in obstacles],
                    **AVOIDANCE,
                )
                for ctrl in controllers
            ]

        obs, _ = env.reset()
        spawn_world(world, env.CLIENT, draw=env.GUI, hidden=hidden)
        if env.GUI:
            draw_reference(env.CLIENT, traj)
            camera = ChaseCamera(env.CLIENT, traj, dt)
            target_debug_ids = []
            prediction_debug_ids = [[] for _ in controllers]
            safety_sphere_body_ids = []
            center = initial_xyzs.mean(axis=0)
            p.resetDebugVisualizerCamera(
                cameraDistance=CAM_DISTANCE,
                cameraYaw=camera.yaw,
                cameraPitch=CAM_PITCH,
                cameraTargetPosition=center,
                physicsClientId=env.CLIENT,
            )
            if args.draw_safety_spheres:
                draw_safety_spheres(
                    env.CLIENT, obs[:, 0:3], cfg.D_MIN, safety_sphere_body_ids
                )

        action = np.zeros((n_drones, 4))
        t_log, clock, path, slack, solve_ms = [], [], [], [], []
        contacts, physics_ticks, stopped = 0, 0, None
        # Delay timer
        time.sleep(3.0)

        start = time.time()
        ref_clock = last_time = 0.0

        for i in range(int(MAX_TIME_FACTOR * traj.T * DPC_CONTROL_FREQ)):
            t = i * dt
            center = obs[:, 0:3].mean(axis=0)
            if args.no_wait:
                ref_clock, reference_rate = t, 1.0
            else:
                ref_clock = advance_reference_clock(traj, ref_clock, last_time, t, center, WAIT)
                reference_rate = reference_tracking.clock_rate(traj, ref_clock, center, WAIT)
            last_time = t
            if ref_clock > traj.T + END_MARGIN_SEC:
                break

            for drone_id in range(n_drones):
                logger.log(drone=drone_id, timestamp=t, state=obs[drone_id])
            ref_times = reference_horizon_times(ref_clock, dt, DPC_HORIZON, reference_rate)
            center_path = np.array([traj.pos(t_ref) for t_ref in ref_times])
            center_path = update_swarm_corridor(controllers, updates, center, center_path)

            states = [np.concatenate(unpack_state(obs[j])) for j in range(n_drones)]
            target_velocities = [
                drone_velocity_reference(ctrl, center_path, obs[j], dt)
                for j, ctrl in enumerate(controllers)
            ]
            neighbour_data = {
                j: DistributedDataBundle(
                    states[j], controllers[j]._u_prev_i.copy(), controllers[j].dynamics
                )
                for j in range(n_drones)
            }
            for drone_id, neighbour_ids in graph.items():
                controllers[drone_id].update_neighbour_information(
                    {j: neighbour_data[j] for j in neighbour_ids},
                    states[drone_id],
                    drone_id,
                )

            step_slack = []
            for drone_id, ctrl in enumerate(controllers):
                call_start = time.perf_counter()
                try:
                    action[drone_id] = ctrl.computeControlFromState(
                        dt, obs[drone_id], center_path,
                        target_vel=target_velocities[drone_id],
                    )
                except RuntimeError as err:
                    stopped = f"t = {t:.2f} s: {err}"
                    break
                if env.GUI and args.draw_predictions:
                    draw_prediction(
                        env.CLIENT, ctrl.predicted_positions, prediction_debug_ids[drone_id]
                    )
                solve_ms.append(1000 * (time.perf_counter() - call_start))
                rule_slack = ctrl._slacks.get("corridor")
                step_slack.append(
                    0.0 if rule_slack is None else float(np.max(rule_slack.value[:, 1:]))
                )
            if stopped:
                break

            slack.append(max(step_slack, default=0.0))
            t_log.append(t)
            clock.append(ref_clock)
            path.append(obs[:, 0:3].copy())
            for _ in range(DPC_PHYSICS_STEPS):
                obs, _, _, _, _ = env.step(action)
                contacts += obstacle_contacts(env) > 0
                physics_ticks += 1
            if env.GUI:
                if args.draw_safety_spheres:
                    draw_safety_spheres(
                        env.CLIENT, obs[:, 0:3], cfg.D_MIN, safety_sphere_body_ids
                    )
                camera.update(ref_clock, obs[:, 0:3].mean(axis=0))
                target_positions = controllers[0].xtarget.value[:, 1:2]
                draw_prediction(
                    env.CLIENT, target_positions, target_debug_ids,
                    color=TARGET_COLOR, point_size=TARGET_POINT_SIZE,
                )
                sync(i, start, dt)
    finally:
        _save_logs_and_close(env, logger, name)

    if not path:
        print(f"DPC STOPPED at {stopped or 'before the first control step'}")
        return

    t_log, clock, path = np.asarray(t_log), np.asarray(clock), np.asarray(path)
    center_path = path.mean(axis=1)
    ref = np.array([traj.pos(t_ref) for t_ref in clock])
    error = np.linalg.norm(center_path - ref, axis=1)
    all_positions = path.reshape(-1, 3)
    known = world.obstacle_set().distance_lb(all_positions)
    walls = _hidden_obstacle_distances(hidden, all_positions)
    if stopped:
        print(f"DPC STOPPED at {stopped}")
    print(f"distance to goal at the end: {np.linalg.norm(center_path[-1] - traj.pos(traj.T)):.2f} m")
    print(f"physics ticks with non-floor contact (any of {n_drones} drones): "
          f"{contacts}/{physics_ticks}")
    print(f"smallest distance (needed {R:.3f} m): known walls {known.min():.3f} m")
    for obstacle, distances in zip(hidden, walls):
        print(f"    {obstacle.kind} on leg {obstacle.leg}: {distances.min():.3f} m")
    print(f"distance from the reference: mean {error.mean():.3f} m, max {error.max():.3f} m")
    if solve_ms:
        print(f"flight time {t_log[-1]:.1f} s, reference waited {t_log[-1] - clock[-1]:.1f} s; "
              f"mean DPC solve {np.mean(solve_ms):.1f} ms")
    np.savez(os.path.join(RESULTS_DIR, name + ".npz"), t=t_log, clock=clock, pos=path,
             ref=ref, known=known, hidden=walls,
             hidden_kinds=[h.kind for h in hidden], hidden_legs=[h.leg for h in hidden],
             slack=slack)


if __name__ == "__main__":
    run_dpc(build_parser().parse_args())
