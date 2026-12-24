"""Tests for rules/corridor.py with rotated walls (no PyBullet: the drone follows the MPC plan).

Run from the repo root: python -m pytest tests/test_corridor_rule.py
"""

import numpy as np
import pytest
from gym_pybullet_drones.utils.enums import DroneModel

from geometry.wall_geometry import ObstacleFrame, WallOpening, window_opening
from rules import corridor, reference_tracking
from src.MPC.CASCADE.controller import CascadeController
from world_generation import world_config as cfg
from world_generation.geometry import ObstacleSet
from world_generation.obstacles import WindowWall

R = cfg.R_DRONE + cfg.DELTA
BOUNDS = np.array([(-20.0, -20.0, 0.0), (20.0, 20.0, 4.0)])
SPEED, HALF_LENGTH = 1.5, 8.0   # [m/s], [m] straight reference from u = -8 to u = +8
X, Y = 2.0, -3.0                # anchor of the wall


class StraightReference:
    """Constant speed along the corridor axis at z = 1, then still at the end."""

    def __init__(self, frame):
        self.frame, self.T = frame, 2 * HALF_LENGTH / SPEED

    def pos(self, t):
        return self.frame.to_world([min(SPEED * t, 2 * HALF_LENGTH) - HALF_LENGTH, 0.0, 1.0])

    def vel(self, t):
        return self.frame.R.T @ np.array([SPEED if t < self.T else 0.0, 0.0, 0.0])


def make_window(yaw):
    return WindowWall(x=X, y=Y, yaw=yaw, left=1.3, right=1.3, anchor=0.05, height=4.0,
                      thickness=0.1, hole_width=1.0, hole_height=1.0, hole_offset=0.7, hole_z=2.0)


def fly(traj, opening=None, **kwargs):
    """Closed loop where the drone is exactly at the planned next state. Returns positions (P, 3)."""
    mpc = CascadeController(DroneModel.CF2X, horizon=30, dt=0.1)
    reference_tracking.apply(mpc, traj, BOUNDS)
    if opening is not None:
        corridor.apply(mpc, opening, R, 0.8, BOUNDS, aim_margin=R + 0.1, detect=4.0,
                       goal=traj.pos(traj.T), **kwargs)
    state, path = np.concatenate([traj.pos(0), traj.vel(0)]), []
    for i in range(int((traj.T + 3.0) / mpc.dt)):
        path.append(state[:3])
        mpc.ref_time = i * mpc.dt
        mpc.x0.value = state
        mpc.computeTrajectory(mpc.dt, state[:3], state[3:])
        state = mpc._x_pred[:, 1].copy()
    return np.array(path)


def clearance(path, window):
    """Smallest distance to the wall along the path, segments between the points included."""
    fine = np.concatenate([np.linspace(a, b, 10) for a, b in zip(path[:-1], path[1:])])
    return ObstacleSet(window.convex_parts()).distance_lb(fine).min()


@pytest.mark.parametrize("yaw_deg", [0, 45, -55, 90, 180])
def test_flies_through_a_rotated_window(yaw_deg):
    window = make_window(np.radians(yaw_deg))
    frame = ObstacleFrame(window.x, window.y, window.yaw)
    traj = StraightReference(frame)
    path = fly(traj, window_opening(window), frame=frame)
    assert clearance(path, window) >= R - 0.01
    assert np.linalg.norm(path[-1] - traj.pos(traj.T)) < 0.1


def test_without_the_rule_the_drone_hits_the_wall():
    window = make_window(np.radians(-55))
    path = fly(StraightReference(ObstacleFrame(X, Y, window.yaw)))
    assert clearance(path, window) < 0  # negative = inside the wall


def test_yaw_zero_gives_the_same_path_as_the_world_frame():
    frame = ObstacleFrame(X, Y, 0.0)
    o = window_opening(make_window(0.0))
    in_world = WallOpening(o.x_front + X, o.x_back + X, o.y_lo + Y, o.y_hi + Y, o.z_lo, o.z_hi)
    traj = StraightReference(frame)
    assert np.allclose(fly(traj, o, frame=frame), fly(traj, in_world), atol=5e-3)
