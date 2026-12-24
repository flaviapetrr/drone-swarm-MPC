"""Can one drone fly through a vertical S? Straight corridor, constant-speed reference at mid height.

The bars (world_generation/obstacles.py: VerticalS) are given to rules/corridor.py as openings.
Two simulations of the same flight:
    ideal    : the drone is exactly at the next state planned by the MPC (fast)
    pybullet : full simulation, with the inner PID

Run from the repo root:
    python tries/vertical_s_test.py                                   # ideal, table of cases
    python tries/vertical_s_test.py --pybullet --spacing 1.5 --count 3 --speed 1.5
    python tries/vertical_s_test.py --gui --spacing 1.5 --count 3 --speed 1.5
"""

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))  # repo root

from gym_pybullet_drones.utils.enums import DroneModel, Physics

from geometry.wall_geometry import ObstacleFrame, vertical_s_openings
from rules import corridor, reference_tracking
from src.MPC.CASCADE.controller import CascadeController
from world_generation import world_config as cfg
from world_generation.geometry import ObstacleSet
from world_generation.obstacles import VerticalS

DRONE = DroneModel.CF2X
FREQ = 240                    # [Hz] PyBullet physics and control
HORIZON, MPC_DT = 30, 0.1     # MPC steps, [s]
R = cfg.R_DRONE + cfg.DELTA   # [m] distance the drone centre must keep from the bars
HALF_LENGTH = 9.0             # [m] the reference goes from u = -9 to u = +9
Z_REF = 1.9                   # [m] between VERTICAL_S_HIGH_BOTTOM and VERTICAL_S_LOW_TOP: every bar blocks it
SETTLE_SEC = 5.0              # [s] flight time after the end of the reference
HALF_WIDTH = 1.3              # [m] corridor half-width
BOUNDS = np.array([(-12.0, -5.0, 0.0), (12.0, 5.0, 4.0)])
AVOIDANCE = dict(aim_margin=R + 0.1, detect=4.0, approach=5.0, leave=2.0, lateral=1.5)


class StraightReference:
    """Constant speed along u at Z_REF, then still at the end."""

    def __init__(self, speed):
        self.speed, self.T = speed, 2 * HALF_LENGTH / speed

    def pos(self, t):
        return np.array([min(self.speed * t, 2 * HALF_LENGTH) - HALF_LENGTH, 0.0, Z_REF])

    def vel(self, t):
        return np.array([self.speed if t < self.T else 0.0, 0.0, 0.0])


def make_bars(spacing, count):
    return VerticalS(x=0.0, y=0.0, yaw=0.0, left=HALF_WIDTH, right=HALF_WIDTH, anchor=cfg.HIDDEN_ANCHOR,
                     height=BOUNDS[1, 2], thickness=cfg.HIDDEN_THICKNESS, low_top=cfg.VERTICAL_S_LOW_TOP,
                     high_bottom=cfg.VERTICAL_S_HIGH_BOTTOM, spacing=spacing, count=count)


def make_mpc(traj, bars, L):
    mpc = CascadeController(DRONE, horizon=HORIZON, dt=MPC_DT)
    reference_tracking.apply(mpc, traj, BOUNDS)   # first: corridor moves its reference
    corridor.apply(mpc, vertical_s_openings(bars), R, L, BOUNDS, goal=traj.pos(traj.T),
                   frame=ObstacleFrame(bars.x, bars.y, bars.yaw), **AVOIDANCE)
    return mpc


def fly_ideal(traj, mpc):
    """Returns (t, positions, largest slack, contacts = 0, error message or None)."""
    state, t_log, path, slack = np.concatenate([traj.pos(0), traj.vel(0)]), [], [], 0.0
    for i in range(int((traj.T + SETTLE_SEC) / MPC_DT)):
        t_log.append(i * MPC_DT)
        path.append(state[:3])
        mpc.ref_time, mpc.x0.value = i * MPC_DT, state
        try:
            mpc.computeTrajectory(MPC_DT, state[:3], state[3:])
        except RuntimeError as err:
            return np.array(t_log), np.array(path), slack, 0, str(err)
        slack = max(slack, float(mpc._slacks["corridor"].value[:, 1:].max()))
        state = mpc._x_pred[:, 1].copy()
    return np.array(t_log), np.array(path), slack, 0, None


def fly_pybullet(traj, mpc, bars, gui=False):
    """Same as fly_ideal in PyBullet; contacts = physics steps in contact with the bars."""
    import pybullet as p
    from gym_pybullet_drones.utils.utils import sync
    from src.DRONE.drone_model import OurModel
    from world_generation.obstacle_spawning import HIDDEN_COLOR, draw_reference, spawn_obstacle

    env = OurModel(drone_model=DRONE, num_drones=1, initial_xyzs=traj.pos(0).reshape(1, 3),
                   initial_rpys=np.zeros((1, 3)), physics=Physics.PYB, pyb_freq=FREQ, ctrl_freq=FREQ,
                   gui=gui, obstacles=False, user_debug_gui=False)
    t_log, path, slack, contacts, error = [], [], 0.0, 0, None
    try:
        obs, _ = env.reset()
        spawn_obstacle(env.CLIENT, bars, HIDDEN_COLOR)
        if gui:
            draw_reference(env.CLIENT, [traj.pos(t) for t in np.arange(0, traj.T, 0.05)])
            p.resetDebugVisualizerCamera(cameraDistance=6.0, cameraYaw=0.0, cameraPitch=-10.0,
                                         cameraTargetPosition=[0, 0, 2], physicsClientId=env.CLIENT)
        action, start = np.zeros((1, 4)), time.time()
        for i in range(int((traj.T + SETTLE_SEC) * FREQ)):
            t = i * env.CTRL_TIMESTEP
            t_log.append(t)
            path.append(obs[0][0:3].copy())
            mpc.ref_time = t
            try:
                action[0, :], _, _ = mpc.computeControlFromState(env.CTRL_TIMESTEP, obs[0], i,
                                                                 target_pos=traj.pos(t))
            except RuntimeError as err:
                error = str(err)
                break
            slack = max(slack, float(mpc._slacks["corridor"].value[:, 1:].max()))
            obs, _, _, _, _ = env.step(action)
            hits = p.getContactPoints(bodyA=env.DRONE_IDS[0], physicsClientId=env.CLIENT)
            contacts += any(c[2] != env.PLANE_ID for c in hits)
            if gui:
                sync(i, start, env.CTRL_TIMESTEP)
    finally:
        env.close()
    return np.array(t_log), np.array(path), slack, contacts, error


def report(label, traj, bars, t, path, slack, contacts, error):
    fine = np.concatenate([np.linspace(a, b, 5) for a, b in zip(path[:-1], path[1:])])   # between steps too
    clearance = ObstacleSet(bars.convex_parts()).distance_lb(fine).min()
    # delay: how long after the reference the drone reaches the same u
    late = t - (np.maximum.accumulate(path[:, 0]) + HALF_LENGTH) / traj.speed
    to_goal = np.linalg.norm(path[-1] - traj.pos(traj.T))
    ok = error is None and contacts == 0 and clearance >= R - 0.01 and to_goal < 0.1
    print(f"{label} | distance {clearance:+.3f} m | slack {slack:.3f} m | "
          f"delay {late[t <= traj.T].max():.2f} s | contacts {contacts:4d} | to goal {to_goal:5.2f} m | "
          f"{'OK' if ok else 'FAILED'}{'' if error is None else ': ' + error}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--spacing", type=float, default=None, help="[m] between the bars (default: table)")
    parser.add_argument("--count", type=int, default=3, help="number of bars")
    parser.add_argument("--speed", type=float, default=1.5, help="[m/s] of the reference")
    parser.add_argument("--L", type=float, default=None, help="[m] overlap of the boxes")
    parser.add_argument("--pybullet", action="store_true", help="full simulation instead of the ideal one")
    parser.add_argument("--gui", action="store_true", help="PyBullet with its window")
    args = parser.parse_args()

    if args.spacing is not None:
        cases = [(args.count, args.spacing, args.speed, args.L or 0.8)]
    else:
        cases = [(count, spacing, speed, L)
                 for count, spacing in ((cfg.VERTICAL_S_COUNT, cfg.VERTICAL_S_SPACING),
                                        (cfg.SHORT_S_COUNT, cfg.SHORT_S_SPACING))
                 for speed in (1.5, 1.0, 0.7) for L in ((args.L,) if args.L else (0.8, 0.4))]
    print(f"distance needed: {R:.3f} m")
    for count, spacing, speed, L in cases:
        traj, bars = StraightReference(speed), make_bars(spacing, count)
        mpc = make_mpc(traj, bars, L)
        if args.pybullet or args.gui:
            result = fly_pybullet(traj, mpc, bars, args.gui)
        else:
            result = fly_ideal(traj, mpc)
        report(f"{count} bars, {spacing:.1f} m, {speed:.1f} m/s, L {L:.2f}", traj, bars, *result)
