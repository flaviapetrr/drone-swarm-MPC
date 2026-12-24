"""PyBullet test of the obstacle avoidance: one drone, the planner's straight reference, hidden walls.

The global planner never sees the walls; the MPC sees a wall once it is within DETECT (config.py)
and avoids it with one of three methods:
    corridor : safe boxes + guidance toward the opening (QP, OSQP)             rules/corridor.py
    regions  : the MPC chooses the region by itself (MIQP, Gurobi or SCIP)     rules/regions_miqp.py
    bigm     : one yes/no per obstacle face, course method 2 (MIQP)            rules/bigm.py
    none     : no wall rule (the drone hits the wall)

ALL settings are in tries/obstacle_avoidance/config.py. Run from the repo root:
    uv run python tries/obstacle_avoidance/run.py --method corridor
    uv run python tries/obstacle_avoidance/run.py --method regions --walls 2 --no-gui
    uv run python tries/obstacle_avoidance/run.py --method bigm --scene slot --no-gui
Then:
    uv run python tries/obstacle_avoidance/scorecard.py results/<file>.npz
    uv run python tries/obstacle_avoidance/plot_runs.py results/<file>.npz [results/<other>.npz ...]
"""

import argparse
import json
import os
import sys
import time

import cvxpy as cp
import numpy as np
import pybullet as p

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # repo root
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))                           # config.py

from gym_pybullet_drones.utils.enums import DroneModel, Physics
from gym_pybullet_drones.utils.utils import sync

import config as C
from geometry.wall_geometry import WallOpening, x_range_of_boxes
from planning.trajectory import fit_trajectory
from rules import bigm, corridor, reference_tracking, regions_miqp
from rules.world_target import apply as apply_world_target
from src.DRONE.drone_model import OurModel
from src.MPC.CASCADE.controller import CascadeController
from src.MPC.FULL.controller import FullMPCController
from world_generation import scenes
from world_generation.geometry import ConvexPart, ObstacleSet
from world_generation.obstacle_spawning import spawn_obstacle
from world_generation.scenes import WINDOW_HOLE_SIZE, corridor_window

DRONE = DroneModel.CF2X
RESULTS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "results"))
HIDDEN_RGBA = [0.85, 0.1, 0.1, 1.0]
SLOT_Z = 10.0   # [m] a slot is open far beyond the floor and the ceiling
SETTINGS = {"corridor": C.CORRIDOR, "regions": C.REGIONS, "bigm": C.BIGM, "none": C.NONE}
SOLVERS = {"gurobi": lambda limit: (cp.GUROBI, {"TimeLimit": limit}),
           "scip": lambda limit: (cp.SCIP, {"scip_params": {"limits/time": limit}})}


# ---- scene ------------------------------------------------------------------------------------
def build_walls(first, n, spacing, hole_dy, hole_z):
    """n walls like `first` (the 4 boxes of corridor_window's wall), `spacing` metres apart along x,
    centred on the first one. Wall k has its hole at (-1)^k * hole_dy: the drone must cross sides."""
    if n == 1:
        return [first]
    lows, highs = zip(*(b.aabb() for b in first))
    lo, hi = np.min(lows, axis=0), np.max(highs, axis=0)
    x_mid, y_axis = (lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2
    return [scenes.window_wall(x_mid + spacing * (k - (n - 1) / 2), y_axis, (hi[1] - lo[1]) / 2, hi[2],
                               hi[0] - lo[0], WINDOW_HOLE_SIZE, hole_dy * (-1) ** k, hole_z)
            for k in range(n)]


def wall_opening(world, wall, hole_dy, hole_z, slot):
    """WallOpening of one wall: x from its boxes, hole size from the scene constants, hole position
    (hole_dy: y offset from the corridor axis, hole_z: altitude) as given. slot: open over the full height."""
    y_centre = world.via_points()[:, 1].mean() + hole_dy
    width, height = WINDOW_HOLE_SIZE
    z_lo, z_hi = (-SLOT_Z, SLOT_Z) if slot else (hole_z - height / 2, hole_z + height / 2)
    return WallOpening(*x_range_of_boxes(wall), y_lo=y_centre - width / 2, y_hi=y_centre + width / 2,
                       z_lo=z_lo, z_hi=z_hi)


def obstacle_contacts(env):
    """Number of contact points between the drone and anything but the floor."""
    contacts = p.getContactPoints(bodyA=env.DRONE_IDS[0], physicsClientId=env.CLIENT)
    return sum(1 for c in contacts if c[2] != env.PLANE_ID)


# ---- the obstacle rule of each method -----------------------------------------------------------
def add_method(mpc, method, s, openings, hidden, world, traj):
    """Add the wall rule of `method` (settings s from config.py) to the controller, before the first solve."""
    if method == "corridor":
        corridor.apply(mpc, openings, C.R, s["L"], world.bounds, guidance=True, penalty=s["penalty"],
                       approach=s["approach"], leave=s["leave"], aim_margin=s["aim_margin"],
                       detect=C.DETECT, goal=traj.pos(traj.T))
    elif method == "regions":   # no guidance: the MPC picks BEFORE / THROUGH / AFTER itself
        solver, options = SOLVERS[s["solver"]](s["time_limit"])
        regions_miqp.apply(mpc, openings, C.R, s["L"], world.bounds, detect=C.DETECT, penalty=s["penalty"],
                           solver=solver, solver_options=options)
    elif method == "bigm":      # no guidance: the MPC picks a separating face of every wall piece
        solver, options = SOLVERS[s["solver"]](s["time_limit"])
        parts = [ConvexPart(v) for box in hidden for v in box.convex_parts()]
        bigm.apply(mpc, parts, C.R, world.bounds, solver=solver, solver_options=options,
                   penalty=s["penalty"], block=s["block"], detect=C.DETECT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--method", choices=list(SETTINGS), default="corridor")
    parser.add_argument("--walls", type=int, default=C.WALLS, help="number of hidden walls (config.py: WALLS)")
    parser.add_argument("--scene", choices=["window", "slot"], default=C.SCENE)
    parser.add_argument("--name", default="", help="extra text for the file name, e.g. a setting you changed")
    parser.add_argument("--solver", choices=["gurobi", "scip"], default=None,
                        help="regions / bigm: use this solver instead of the one in config.py")
    parser.add_argument("--no-gui", action="store_true")
    args = parser.parse_args()
    s = SETTINGS[args.method]
    if args.solver:
        s = {**s, "solver": args.solver}
    if args.method in ("regions", "bigm") and C.MPC == "full":
        parser.error("regions and bigm only work with MPC = 'cascade' (config.py)")

    # scene: the known map, the hidden walls and the global reference (which ignores the walls)
    scenes.WINDOW_HOLE_DY, scenes.WINDOW_HOLE_Z = C.HOLE_DY, C.HOLE_Z   # read by corridor_window()
    world, first_wall = corridor_window()
    walls = build_walls(first_wall, args.walls, C.SPACING, C.HOLE_DY, C.HOLE_Z)
    slot = args.scene == "slot"
    if slot:
        walls = [wall[:2] for wall in walls]   # window_wall returns [left, right, below, above]: keep the full-height sides
    hidden = [box for wall in walls for box in wall]   # all wall pieces
    openings = [wall_opening(world, wall, C.HOLE_DY * (-1) ** k, C.HOLE_Z, slot) for k, wall in enumerate(walls)]
    hidden_set = ObstacleSet([part for o in hidden for part in o.convex_parts()])
    traj, _ = fit_trajectory(world, world.via_points())

    name = "_".join(x for x in (args.method, args.scene, f"w{args.walls}", ("full" if C.MPC == "full" else ""),
                                args.solver or "", args.name) if x)
    print(f"{name}: r = {C.R:.3f}, horizon {s['horizon']} x {s['dt']} s, reference T = {traj.T:.1f} s")
    for k, o in enumerate(openings):
        print(f"  wall {k + 1}: x in [{o.x_front:.2f}, {o.x_back:.2f}], hole y in [{o.y_lo:.2f}, {o.y_hi:.2f}], "
              f"z in [{o.z_lo:.2f}, {o.z_hi:.2f}]")

    env = OurModel(drone_model=DRONE, num_drones=1,
                   initial_xyzs=traj.pos(0).reshape(1, 3),   # spawn at the trajectory start
                   initial_rpys=np.zeros((1, 3)), physics=Physics.PYB,
                   pyb_freq=C.SIMULATION_FREQ_HZ, ctrl_freq=C.SIMULATION_FREQ_HZ,
                   gui=not args.no_gui, obstacles=False, user_debug_gui=False)
    if C.MPC == "full":   # the RPM limits come from the aviary, as FullMPCController asks
        mpc = FullMPCController(DRONE, horizon=s["horizon"], dt=s["dt"],
                                min_rpm=0.0, max_rpm=env.MAX_RPM, hover_rpm=env.HOVER_RPM)
    else:
        mpc = CascadeController(DRONE, horizon=s["horizon"], dt=s["dt"])

    solve_times, n_contacts, stopped, path = [], 0, None, []
    log = {k: [] for k in ("t", "pos", "vel", "ref", "target", "plan1", "box", "wall", "slack")}
    last_target, last_box, last_wall, last_slack = np.full(3, np.nan), -1, 0, 0.0
    try:
        obs, _ = env.reset()
        # reset() wipes the simulation: spawn the obstacles after it
        for obstacle in world.obstacles:        # known map (the planner sees it)
            spawn_obstacle(env.CLIENT, obstacle)
        for obstacle in hidden:                 # hidden wall (red)
            spawn_obstacle(env.CLIENT, obstacle, HIDDEN_RGBA)
        # the cost first: the corridor then moves its reference toward the opening
        if C.COST == "reference":
            reference_tracking.apply(mpc, traj, world.bounds)   # + position bounds of the arena
        else:
            apply_world_target(mpc, world)                      # one target point + arena bounds
        add_method(mpc, args.method, s, openings, hidden, world, traj)
        if env.GUI:
            centre = np.mean([o.aabb()[0] + o.aabb()[1] for o in hidden], axis=0) / 2
            p.resetDebugVisualizerCamera(cameraDistance=6.0 + C.SPACING * (args.walls - 1) / 2, cameraYaw=-60.0,
                                         cameraPitch=-25.0, cameraTargetPosition=centre, physicsClientId=env.CLIENT)

        action = np.zeros((1, 4))
        start = time.time()
        for i in range(int((traj.T + C.END_MARGIN_SEC) * C.SIMULATION_FREQ_HZ)):
            t = i * env.CTRL_TIMESTEP
            target = traj.pos(t + C.LOOKAHEAD)
            mpc.ref_time = t + C.LOOKAHEAD   # used by rules/reference_tracking.py
            call_start = time.perf_counter()
            try:
                if C.MPC == "full":   # FULL solves at every control step and returns the RPMs
                    action[0, :] = mpc.computeControlFromState(env.CTRL_TIMESTEP, obs[0], target_pos=target)
                else:
                    action[0, :], _, _ = mpc.computeControlFromState(env.CTRL_TIMESTEP, obs[0], i, target_pos=target)
            except RuntimeError as err:   # infeasible MPC
                stopped = f"t = {t:.2f} s: {err}"
                break
            solved = C.MPC == "full" or i % mpc._pid_steps_per_mpc == 0
            if solved:
                # whole MPC call: the solver's own time + the rule updates + CVXPY (for a MIQP CVXPY
                # rebuilds the problem at every solve, so its time counts too)
                solve_times.append(time.perf_counter() - call_start)
                # what the MPC really aimed at in this solve (the corridor rule changes it)
                last_target = np.array(mpc.xtarget.value, dtype=float)
                last_box = getattr(mpc, "corridor_box", -1)
                last_wall = getattr(mpc, "corridor_wall", 0)   # several walls: which wall the box belongs to
                slack = mpc._slacks.get(args.method)
                last_slack = float(np.max(slack.value[:, 1:])) if slack is not None else 0.0

            # log for plot_runs.py and scorecard.py (state before this step)
            log["t"].append(t)
            log["pos"].append(obs[0][0:3].copy())
            log["vel"].append(obs[0][10:13].copy())
            log["ref"].append(traj.pos(t))
            log["target"].append(last_target)
            log["plan1"].append(mpc.predicted_positions[0:3, 1].copy() if solved else np.full(3, np.nan))
            log["box"].append(last_box)
            log["wall"].append(last_wall)
            log["slack"].append(last_slack)

            obs, _, terminated, truncated, _ = env.step(action)
            path.append(obs[0][0:3].copy())
            n_contacts += obstacle_contacts(env) > 0
            if env.GUI:
                sync(i, start, env.CTRL_TIMESTEP)
            if terminated or truncated:
                break
    finally:
        budget_ms = 1000 * (env.CTRL_TIMESTEP if C.MPC == "full" else s["dt"])   # FULL solves at every control step
        env.close()

    # ---- results --------------------------------------------------------------------------------
    path = np.array(path)
    goal = traj.pos(traj.T)
    print()
    if stopped:
        print(f"MPC STOPPED at {stopped}")
    if len(path):
        print(f"final position {np.round(path[-1], 2)}, distance to goal {np.linalg.norm(path[-1] - goal):.2f} m, "
              f"passed the last wall: {path[-1][0] > openings[-1].x_back}")
        print(f"smallest distance to the hidden walls {hidden_set.distance_lb(path).min():+.3f} m "
              f"(the drone needs >= {C.R:.3f})")
        print(f"physics steps with contact with any obstacle: {n_contacts}/{len(path)}")
    if solve_times:
        ms = 1000 * np.array(solve_times)
        print(f"MPC call: mean {ms.mean():.1f} ms, 95% below {np.percentile(ms, 95):.1f} ms, max {ms.max():.1f} ms "
              f"(solve {int(np.argmax(ms))} of {len(ms)}); over the time budget: {int((ms > budget_ms).sum())} "
              f"(budget {budget_ms:.0f} ms = time between two solves)")

    if log["t"]:
        os.makedirs(RESULTS_DIR, exist_ok=True)
        out = os.path.join(RESULTS_DIR, f"{name}.npz")
        settings = {"method": args.method, "scene": args.scene, "walls": args.walls, "spacing": C.SPACING,
                    "hole_dy": C.HOLE_DY, "hole_z": C.HOLE_Z, "detect": C.DETECT, "mpc": C.MPC, "cost": C.COST,
                    "r": C.R, **s}
        np.savez(out, **{k: np.array(v) for k, v in log.items()},
                 opening=[openings[0].x_front, openings[0].x_back, openings[0].y_lo, openings[0].y_hi,
                          openings[0].z_lo, openings[0].z_hi],
                 openings=[[o.x_front, o.x_back, o.y_lo, o.y_hi, o.z_lo, o.z_hi] for o in openings],
                 r=C.R, L=s.get("L", 0.0), mpc_dt=s["dt"], mode=name, settings=json.dumps(settings),
                 solve_ms=1000 * np.array(solve_times))
        print(f"saved {out}   (the settings are saved inside it)")
