"""Window test in PyBullet: one drone, the planner's straight reference, a hidden wall with a hole.

Same structure as tries/combined_world_trajectory_mpc.py (cascade MPC + inner PID), but the
scene is corridor_window() and the MPC gets an obstacle rule for the hidden wall. The MPC knows
the wall (position, thickness, hole) once it is within --detect: the global planner never does.

Run from the repo root:
    uv run python tries/try_window_mpc.py --no-gui                    # IMPROVED corridor (default)
    uv run python tries/try_window_mpc.py --no-gui --cost point --aim 0.5   # the previous corridor
    uv run python tries/try_window_mpc.py --no-gui --rule none        # no wall rule: hits the wall
    uv run python tries/try_window_mpc.py --no-gui --scene slot       # slot: open over the full height
Options: --mpc cascade|full        cascade = position MPC + PID (default); full = the 12-state MPC that gives RPMs
         --cost reference|point       reference = follow the trajectory at every step (rules/reference_tracking.py)
                                      point     = one target point (rules/world_target.py, the team's cost)
         --aim 0.315                  [m] aim this far from the edges of the opening (0.5 = its centre)
         --detect 4.0                 [m] the MPC only sees the wall within this distance (default: 4)
         --hole-dy 0.7 --hole-z 2.0   [m] hole centre: y offset from the axis, altitude
         --approach 5 --leave 5 --overlap 0.8   corridor settings
         --lookahead 0.0 [s], --no-gui
Every run is saved in results/ under a name with its settings. Then:
    uv run python tries/scorecard.py results/<file>.npz
    uv run python tries/plot_window_run.py results/<file>.npz [results/<other>.npz ...]
"""

import argparse
import os
import sys
import time

import numpy as np
import pybullet as p

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from gym_pybullet_drones.utils.enums import DroneModel, Physics
from gym_pybullet_drones.utils.utils import sync

from geometry.wall_geometry import WallOpening, x_range_of_boxes
from planning.trajectory import fit_trajectory
from rules import corridor, reference_tracking
from rules.world_target import apply as apply_world_target
from src.DRONE.drone_model import OurModel
from src.MPC.CASCADE.controller import CascadeController
from src.MPC.FULL.controller import FullMPCController
from world_generation import world_config as cfg
from world_generation.geometry import ObstacleSet
from world_generation.obstacle_spawning import spawn_obstacle
from world_generation import scenes
from world_generation.scenes import (WINDOW_HOLE_DY, WINDOW_HOLE_SIZE, WINDOW_HOLE_Z,
                                     corridor_window)

# PARAMETERS
DRONE = DroneModel.CF2X
SIMULATION_FREQ_HZ = 240
RESULTS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results"))
CASCADE_HORIZON = 30               # 30 steps of CASCADE_DT = 3 s preview (as in the combined test)
CASCADE_DT = 0.1                   # [s] MPC step
END_MARGIN_SEC = 5.0               # [s] keep flying after the trajectory end
R = cfg.R_DRONE + cfg.DELTA        # [m] drone radius + margin (0.215)
L = 0.8                            # [m] overlap between the corridor boxes (at least v_max^2 / (2 a_max) = 0.67)
HIDDEN_RGBA = [0.85, 0.1, 0.1, 1.0]
SLOT_Z = 10.0                      # [m] a slot is open far beyond the floor and the ceiling

# hole as six numbers
def window_opening(world, hidden, hole_dy, hole_z, slot=False):
    """WallOpening of the hidden wall: x from the boxes, hole size from the scene constants,
    hole position (hole_dy: y offset from the corridor axis, hole_z: altitude) as given.
    slot=True: same y range, but open over the full height."""
    y_axis = world.via_points()[:, 1].mean()
    width, height = WINDOW_HOLE_SIZE
    y_centre = y_axis + hole_dy
    z_lo, z_hi = hole_z - height / 2, hole_z + height / 2
    if slot:
        z_lo, z_hi = -SLOT_Z, SLOT_Z
    return WallOpening(*x_range_of_boxes(hidden),
                       y_lo=y_centre - width / 2, y_hi=y_centre + width / 2,
                       z_lo=z_lo, z_hi=z_hi)


def obstacle_contacts(env):
    """Number of contact points between the drone and anything but the floor."""
    contacts = p.getContactPoints(bodyA=env.DRONE_IDS[0], physicsClientId=env.CLIENT)
    return sum(1 for c in contacts if c[2] != env.PLANE_ID)


if __name__ == "__main__":
    # read options
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mpc", choices=["cascade", "full"], default="cascade",
                        help="cascade: position MPC + PID; full: 12-state MPC that outputs the motor RPMs")
    parser.add_argument("--rule", choices=["corridor", "none"], default="corridor")
    parser.add_argument("--cost", choices=["reference", "point"], default="reference",
                        help="reference: follow the trajectory at every step; point: one target point")
    parser.add_argument("--aim", type=float, default=R + 0.1,
                        help="[m] aim at least this far from the edges of the opening (0.5 = its centre)")
    parser.add_argument("--scene", choices=["window", "slot"], default="window",
                        help="slot = the window wall without the pieces below and above the hole")
    parser.add_argument("--lookahead", type=float, default=0.0,
                        help="[s] the target is traj.pos(t + lookahead)")
    parser.add_argument("--detect", type=float, default=4.0,
                        help="[m] the wall is known to the MPC only when its front is this close")
    parser.add_argument("--approach", type=float, default=5.0, help="[m] fade-in of the y-z shift")
    parser.add_argument("--leave", type=float, default=5.0, help="[m] fade-out of the y-z shift")
    parser.add_argument("--hole-dy", type=float, default=WINDOW_HOLE_DY,
                        help="[m] hole centre offset from the corridor axis (+y = left)")
    parser.add_argument("--hole-z", type=float, default=WINDOW_HOLE_Z, help="[m] hole centre altitude")
    parser.add_argument("--overlap", type=float, default=L, help="[m] overlap L between the corridor boxes")
    parser.add_argument("--no-gui", action="store_true")
    args = parser.parse_args()

    # build scene
    # write chosen offset into scenes module
    scenes.WINDOW_HOLE_DY, scenes.WINDOW_HOLE_Z = args.hole_dy, args.hole_z   # read by corridor_window()
    world, hidden = corridor_window()
    
    # for a slot: drop pieces above and below hole
    slot = args.scene == "slot"
    if slot:
        hidden = hidden[:2]   # window_wall returns [left, right, below, above]: keep the full-height sides
    
    # global traj thru planner waypoints (does not see hidden)
    traj, _ = fit_trajectory(world, world.via_points())
    # get window opening parameters
    opening = window_opening(world, hidden, args.hole_dy, args.hole_z, slot)
    # object formed from list of all the pieces in hidden
    hidden_set = ObstacleSet([part for o in hidden for part in o.convex_parts()])
    # set name of the run
    settings = {"none": "", "corridor": f"_aim{args.aim:g}_a{args.approach:g}_l{args.leave:g}_L{args.overlap:g}"}[args.rule]
    tag = (("full_" if args.mpc == "full" else "") + ("slot_" if slot else "") + args.rule + f"_{args.cost}" + settings
           + f"_hy{args.hole_dy:g}" + ("" if slot else f"_hz{args.hole_z:g}")
           + ("" if args.detect == float("inf") else f"_see{args.detect:g}"))
    # test prints
    print(f"rule {args.rule} ({tag}): wall x in [{opening.x_front:.2f}, {opening.x_back:.2f}], "
          f"hole y in [{opening.y_lo:.2f}, {opening.y_hi:.2f}], "
          f"z in [{opening.z_lo:.2f}, {opening.z_hi:.2f}], r = {R:.3f}, reference T = {traj.T:.1f} s")

    # create environment
    env = OurModel(drone_model=DRONE,
                   num_drones=1,
                   initial_xyzs=traj.pos(0).reshape(1, 3),   # spawn at the trajectory start
                   initial_rpys=np.zeros((1, 3)),
                   physics=Physics.PYB,
                   pyb_freq=SIMULATION_FREQ_HZ,
                   ctrl_freq=SIMULATION_FREQ_HZ,
                   gui=not args.no_gui,
                   obstacles=False,
                   user_debug_gui=False)
    # if controller == FULL need RPM
    if args.mpc == "full":   # the RPM limits come from the aviary, as FullMPCController asks
        mpc = FullMPCController(DRONE, horizon=CASCADE_HORIZON, dt=CASCADE_DT,
                                min_rpm=0.0, max_rpm=env.MAX_RPM, hover_rpm=env.HOVER_RPM)
    # CASCADE controller
    else:
        mpc = CascadeController(DRONE, horizon=CASCADE_HORIZON, dt=CASCADE_DT)

    # INIT
    # path: collection of drone pos
    # n_contacts: steps with contact, stopped: error msg if contact
    path, solve_times, n_contacts, stopped = [], [], 0, None
    # saves info for plot and scorecard
    log = {k: [] for k in ("t", "pos", "vel", "ref", "target", "plan1", "box", "slack")}
    # keep latest MPC values between solves
    last_target, last_box, last_slack = np.full(3, np.nan), -1, 0.0
    
    # prepare flight
    try:
        # reset simulator -> first measurement: obs
        obs, _ = env.reset()

        # reset() wipes the simulation: spawn the obstacles after it
        for obstacle in world.obstacles:        # known map (the planner sees it)
            spawn_obstacle(env.CLIENT, obstacle)
        for obstacle in hidden:                 # hidden wall (red)
            spawn_obstacle(env.CLIENT, obstacle, HIDDEN_RGBA)
        
        # add cost
        if args.cost == "reference":
            reference_tracking.apply(mpc, traj, world.bounds)   # + position bounds of the arena
        else:
            apply_world_target(mpc, world)                      # one target point + arena bounds
        
        # add corridor rules
        # after cost, so hook runs second and can move ref toward hole
        if args.rule == "corridor":
            corridor.apply(mpc, opening, R, args.overlap, world.bounds, guidance=True, aim_margin=args.aim,
                           approach=args.approach, leave=args.leave, detect=args.detect)
        
        # point camera at the wall
        if env.GUI:
            centre = np.mean([o.aabb()[0] + o.aabb()[1] for o in hidden], axis=0) / 2
            p.resetDebugVisualizerCamera(cameraDistance=6.0, cameraYaw=-60.0, cameraPitch=-25.0,
                                         cameraTargetPosition=centre, physicsClientId=env.CLIENT)

        # flight setup
        action = np.zeros((1, 4))
        n_steps = int((traj.T + END_MARGIN_SEC) * SIMULATION_FREQ_HZ)
        start = time.time()

        # flight loop
        for i in range(n_steps):
            t = i * env.CTRL_TIMESTEP # current time
            target = traj.pos(t + args.lookahead) # ref pos now
            mpc.ref_time = t + args.lookahead   # used by rules/reference_tracking.py
            
            try:
                # FULL solves at every control step and returns the RPMs
                if args.mpc == "full":   
                    action[0, :] = mpc.computeControlFromState(env.CTRL_TIMESTEP, obs[0], target_pos=target)
                # CASCADE solves every n steps
                else:
                    action[0, :], _, _ = mpc.computeControlFromState(env.CTRL_TIMESTEP, obs[0], i,
                                                                     target_pos=target)
            # infeasible MPC, or drone outside every box
            # stop and return msg
            except RuntimeError as err:   
                stopped = f"t = {t:.2f} s: {err}"
                break

            # check if MPC solved for this step
            solved = args.mpc == "full" or i % mpc._pid_steps_per_mpc == 0
            if solved:
                stats = getattr(mpc.problem, "solver_stats", None)
                if stats is not None and stats.solve_time is not None:
                    solve_times.append(stats.solve_time)
                # what the MPC really aimed at in this solve (the corridor rule changes it)
                last_target = np.array(mpc.xtarget.value, dtype=float)
                last_box = getattr(mpc, "corridor_box", -1)
                slack = mpc._slacks.get(args.rule)
                last_slack = float(np.max(slack.value[:, 1:])) if slack is not None else 0.0

            # log for tries/plot_window_run.py (state before this step)
            log["t"].append(t)
            log["pos"].append(obs[0][0:3].copy())
            log["vel"].append(obs[0][10:13].copy())
            log["ref"].append(traj.pos(t))
            log["target"].append(last_target)
            log["plan1"].append(mpc.predicted_positions[0:3, 1].copy() if solved else np.full(3, np.nan))
            log["box"].append(last_box)
            log["slack"].append(last_slack)

            # send RPM and move physics
            obs, _, terminated, truncated, _ = env.step(action)
            # append new position
            path.append(obs[0][0:3].copy())
            # count step if contact
            n_contacts += obstacle_contacts(env) > 0
            if env.GUI:
                sync(i, start, env.CTRL_TIMESTEP)
            if terminated or truncated:
                break
    finally:
        CTRL_PERIOD = env.CTRL_TIMESTEP   # FULL solves at every control step
        env.close()

    # print results
    path = np.array(path)
    goal = traj.pos(traj.T)
    print()
    if stopped:
        print(f"MPC STOPPED at {stopped}")
    if len(path):
        distance = hidden_set.distance_lb(path).min()
        print(f"final position {np.round(path[-1], 2)}, distance to goal "
              f"{np.linalg.norm(path[-1] - goal):.2f} m, passed the wall: {path[-1][0] > opening.x_back}")
        print(f"smallest distance to the hidden wall {distance:+.3f} m (the drone needs >= {R:.3f})")
        print(f"physics steps with contact with any obstacle: {n_contacts}/{len(path)}")
    if solve_times:
        ms = 1000 * np.array(solve_times)
        budget_ms = 1000 * (CTRL_PERIOD if args.mpc == "full" else CASCADE_DT)
        print(f"OSQP solve: mean {ms.mean():.1f} ms, 95% of solves below {np.percentile(ms, 95):.1f} ms, "
              f"max {ms.max():.1f} ms (solve {int(np.argmax(ms))} of {len(ms)}), "
              f"solves over the time budget: {int((ms > budget_ms).sum())} "
              f"(budget {budget_ms:.0f} ms = time between two solves)")

    # save results
    if log["t"]:
        os.makedirs(RESULTS_DIR, exist_ok=True)
        out = os.path.join(RESULTS_DIR, f"window_{tag}.npz")
        np.savez(out, **{k: np.array(v) for k, v in log.items()},
                 opening=[opening.x_front, opening.x_back, opening.y_lo, opening.y_hi,
                          opening.z_lo, opening.z_hi],
                 r=R, L=args.overlap, mpc_dt=CASCADE_DT, mode=tag)
        print(f"saved {out}\nplot it with:  uv run python tries/plot_window_run.py {out}")
