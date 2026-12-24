"""One drone on a generated world: it follows the global trajectory and avoids the hidden obstacles.

The scenario (known world, reference, hidden obstacles) comes from planning/scenario.py. The
cascade MPC tracks the reference (rules/reference_tracking.py) and rules/corridor.py takes it
through the openings of one obstacle at a time, in the frame of that obstacle.

Handled: windows and vertical S. Serpentines are not handled yet: they are not spawned.

Run from the repo root:
    python tries/scenario_avoidance.py [--seed 0] [--no-gui]
    python tries/scenario_avoidance.py --only window       # keep only the hidden windows
    python tries/scenario_avoidance.py --no-avoidance      # comparison: the drone hits the obstacles
The flight is saved in results/scenario_seed<seed>[_<only>][_no_avoidance][_no_wait].npz.
"""

import argparse
import os
import sys
import time

import numpy as np
import pybullet as p

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))  # repo root

from gym_pybullet_drones.utils.enums import DroneModel, Physics
from gym_pybullet_drones.utils.utils import sync

from geometry.wall_geometry import ObstacleFrame, vertical_s_openings, window_opening
from planning.scenario import build_scenario
from rules import corridor, reference_tracking
from src.DRONE.drone_model import OurModel
from src.MPC.CASCADE.controller import CascadeController
from tries.combined_world_trajectory_mpc import (ChaseCamera, draw_prediction, draw_reference,
                                                 obstacle_contacts)
from world_generation import world_config as cfg
from world_generation.geometry import ObstacleSet
from world_generation.obstacle_spawning import spawn_world

DRONE = DroneModel.CF2X
FREQ = 240                    # [Hz] physics and control
HORIZON, MPC_DT = 30, 0.1     # MPC steps, [s]
END_MARGIN_SEC = 5.0          # [s] keep flying after the end of the reference
MAX_TIME_FACTOR = 2.0         # give up after this many times the nominal duration of the reference
WAIT = (0.3, 0.8)             # [m] the reference slows down / stops when the drone is this far behind

R = cfg.R_DRONE + cfg.DELTA   # [m] distance the drone centre must keep from the walls
AVOIDANCE = dict(             # settings of rules/corridor.py
    L=0.8,                    # [m] overlap between the boxes
    aim_margin=R + 0.1,       # [m] aim at least this far from the edges of the hole
    detect=4.0,               # [m] a wall is seen from this distance
    approach=5.0,             # [m] the reference moves toward the opening over this distance
    leave=2.0,                # [m] and back to the global trajectory over this one
    lateral=1.5,              # [m] a wall only acts this close to its opening centre, sideways
)
OPENINGS = {"window": window_opening, "vertical_s": vertical_s_openings}   # hidden kind -> its openings

CAM_DISTANCE, CAM_PITCH = 2.5, -45.0   # [m], [deg] camera behind the drone
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--only", choices=OPENINGS, default=None, help="keep only this kind of obstacle")
    parser.add_argument("--no-avoidance", action="store_true", help="do not add the corridor rule")
    parser.add_argument("--no-wait", action="store_true", help="the reference does not wait for the drone")
    parser.add_argument("--no-gui", action="store_true")
    args = parser.parse_args()

    scenario = build_scenario(args.seed)
    world, traj = scenario.world, scenario.traj
    hidden = [h for h in scenario.hidden if h.kind in OPENINGS and args.only in (None, h.kind)]
    if not hidden:
        parser.error(f"seed {args.seed} has no such hidden obstacle")
    print(f"seed {args.seed}: reference T = {traj.T:.1f} s, "
          f"{len(hidden)} of {len(scenario.hidden)} hidden obstacles spawned")

    env = OurModel(drone_model=DRONE, num_drones=1,
                   initial_xyzs=traj.pos(0).reshape(1, 3), initial_rpys=np.zeros((1, 3)),
                   physics=Physics.PYB, pyb_freq=FREQ, ctrl_freq=FREQ,
                   gui=not args.no_gui, obstacles=False, user_debug_gui=False)
    mpc = CascadeController(DRONE, horizon=HORIZON, dt=MPC_DT)
    # first: corridor moves its reference
    reference_tracking.apply(mpc, traj, world.bounds, wait=None if args.no_wait else WAIT)
    if not args.no_avoidance:
        obstacles = [h.obstacle for h in hidden]
        corridor.apply(mpc, [OPENINGS[h.kind](h.obstacle) for h in hidden], R, bounds=world.bounds,
                       goal=traj.pos(traj.T), frame=[ObstacleFrame(o.x, o.y, o.yaw) for o in obstacles],
                       **AVOIDANCE)

    t_log, clock, path, slack, solve_ms, contacts, stopped = [], [], [], [], [], 0, None
    try:
        obs, _ = env.reset()
        spawn_world(world, env.CLIENT, draw=env.GUI, hidden=hidden)   # reset() wipes the simulation
        if env.GUI:
            draw_reference(env.CLIENT, traj)
            camera = ChaseCamera(env.CLIENT, traj, env.CTRL_TIMESTEP)
            p.resetDebugVisualizerCamera(cameraDistance=CAM_DISTANCE, cameraYaw=camera.yaw,
                                         cameraPitch=CAM_PITCH, cameraTargetPosition=obs[0][0:3],
                                         physicsClientId=env.CLIENT)
        action, pred_ids, start = np.zeros((1, 4)), [], time.time()
        for i in range(int(MAX_TIME_FACTOR * traj.T * FREQ)):
            t = i * env.CTRL_TIMESTEP
            mpc.ref_time = t   # used by rules/reference_tracking.py
            if mpc.ref_clock > traj.T + END_MARGIN_SEC:
                break
            call_start = time.perf_counter()
            try:
                action[0, :], _, _ = mpc.computeControlFromState(env.CTRL_TIMESTEP, obs[0], i,
                                                                 target_pos=traj.pos(t))
            except RuntimeError as err:   # infeasible MPC
                stopped = f"t = {t:.2f} s: {err}"
                break
            if i % mpc._pid_steps_per_mpc == 0:
                solve_ms.append(1000 * (time.perf_counter() - call_start))
                if env.GUI:
                    draw_prediction(env.CLIENT, mpc.predicted_positions, pred_ids)
            rule_slack = mpc._slacks.get("corridor")
            slack.append(0.0 if rule_slack is None else float(np.max(rule_slack.value[:, 1:])))
            t_log.append(t)
            clock.append(mpc.ref_clock)
            path.append(obs[0][0:3].copy())

            obs, _, _, _, _ = env.step(action)
            contacts += obstacle_contacts(env) > 0
            if env.GUI:
                camera.update(mpc.ref_clock, obs[0][0:3])
                sync(i, start, env.CTRL_TIMESTEP)
    finally:
        env.close()

    # ---- results ----
    t_log, clock, path = np.array(t_log), np.array(clock), np.array(path)
    ref = np.array([traj.pos(t) for t in clock])
    error = np.linalg.norm(path - ref, axis=1)
    known = world.obstacle_set().distance_lb(path)
    walls = np.array([ObstacleSet(h.obstacle.convex_parts()).distance_lb(path) for h in hidden])
    if stopped:
        print(f"MPC STOPPED at {stopped}")
    print(f"distance to goal at the end: {np.linalg.norm(path[-1] - traj.pos(traj.T)):.2f} m")
    print(f"physics steps with contact: {contacts}/{len(path)}")
    print(f"smallest distance (needed {R:.3f} m): known walls {known.min():.3f} m "
          f"at t = {t_log[known.argmin()]:.1f} s")
    for h, d in zip(hidden, walls):
        print(f"    {h.kind} on leg {h.leg} (trajectory time {h.t_in:.1f}-{h.t_out:.1f} s): "
              f"{d.min():.3f} m at t = {t_log[d.argmin()]:.1f} s")
    print(f"distance from the reference: mean {error.mean():.3f} m, max {error.max():.3f} m "
          f"at t = {t_log[error.argmax()]:.1f} s")
    print(f"flight time {t_log[-1]:.1f} s, of which the reference waited {t_log[-1] - clock[-1]:.1f} s")
    print(f"largest slack: {max(slack):.4f} m; MPC call: mean {np.mean(solve_ms):.1f} ms, "
          f"max after the first {max(solve_ms[1:]):.1f} ms")
    os.makedirs(RESULTS_DIR, exist_ok=True)
    name = (f"scenario_seed{args.seed}" + (f"_{args.only}" if args.only else "")
            + ("_no_avoidance" if args.no_avoidance else "") + ("_no_wait" if args.no_wait else ""))
    np.savez(os.path.join(RESULTS_DIR, name + ".npz"), t=t_log, clock=clock, pos=path, ref=ref,
             known=known, hidden=walls, slack=slack)
