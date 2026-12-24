"""Tests for rules/corridor.py with rotated walls (no PyBullet: the drone follows the MPC plan).

Run from the repo root: python -m pytest tests/test_corridor_rule.py
"""

import numpy as np
import pytest
from gym_pybullet_drones.utils.enums import DroneModel

from geometry.wall_geometry import (ObstacleFrame, WallOpening, vertical_s_openings,
                                    window_opening)
from rules import corridor, reference_tracking
from src.MPC.CASCADE.controller import CascadeController
from world_generation import world_config as cfg
from world_generation.geometry import ObstacleSet
from world_generation.obstacles import VerticalS, WindowWall

R = cfg.R_DRONE + cfg.DELTA
BOUNDS = np.array([(-20.0, -20.0, 0.0), (20.0, 20.0, 4.0)])
SPEED, HALF_LENGTH = 1.5, 8.0   # [m/s], [m] straight reference from u = -8 to u = +8
X, Y = 2.0, -3.0                # anchor of the wall


class StraightReference:
    """Constant speed along the corridor axis at altitude z, then still at the end."""

    def __init__(self, frame, z=1.0):
        self.frame, self.z, self.T = frame, z, 2 * HALF_LENGTH / SPEED

    def pos(self, t):
        return self.frame.to_world([min(SPEED * t, 2 * HALF_LENGTH) - HALF_LENGTH, 0.0, self.z])

    def vel(self, t):
        return self.frame.R.T @ np.array([SPEED if t < self.T else 0.0, 0.0, 0.0])


def make_window(yaw):
    return WindowWall(x=X, y=Y, yaw=yaw, left=1.3, right=1.3, anchor=0.05, height=4.0,
                      thickness=0.1, hole_width=1.0, hole_height=1.0, hole_offset=0.7, hole_z=2.0)


class TurningReference:
    """Constant speed along corners (u, v) at z = 1: crosses the plane of the wall three times, but
    only the second crossing is at the wall (v = 0)."""

    CORNERS = np.array([(6, -8), (-7, -8), (-7, 0), (7, 0), (7, 8), (-6, 8)], dtype=float)

    def __init__(self, frame, corners=CORNERS):
        self.corners = np.asarray(corners, dtype=float)
        steps = np.linalg.norm(np.diff(self.corners, axis=0), axis=1)
        self.frame, self.times = frame, np.concatenate([[0.0], np.cumsum(steps)]) / SPEED
        self.T = self.times[-1]

    def pos(self, t):
        u, v = (np.interp(t, self.times, self.corners[:, i]) for i in (0, 1))
        return self.frame.to_world([u, v, 1.0])

    def vel(self, t):
        return (self.pos(t + 0.05) - self.pos(t)) / 0.05


def fly(traj, opening=None, bounds=BOUNDS, wait=None, extra=3.0, **kwargs):
    """Closed loop where the drone is exactly at the planned next state. Returns positions (P, 3).
    extra: [s] flight time after the nominal end of the reference."""
    mpc = CascadeController(DroneModel.CF2X, horizon=30, dt=0.1)
    reference_tracking.apply(mpc, traj, bounds, wait=wait)
    if opening is not None:
        corridor.apply(mpc, opening, R, 0.8, bounds, aim_margin=R + 0.1, detect=4.0,
                       goal=traj.pos(traj.T), **kwargs)
    state, path = np.concatenate([traj.pos(0), traj.vel(0)]), []
    for i in range(int((traj.T + extra) / mpc.dt)):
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


@pytest.mark.parametrize("yaw_deg", [0, -55])
def test_wall_acts_only_around_its_opening(yaw_deg):
    """Route that crosses the plane of the wall elsewhere, before and after the passage."""
    window = make_window(np.radians(yaw_deg))
    frame = ObstacleFrame(window.x, window.y, window.yaw)
    traj = TurningReference(frame)
    bounds = np.array([(-30.0, -30.0, 0.0), (30.0, 30.0, 4.0)])
    path = fly(traj, window_opening(window), bounds, frame=frame, leave=2.0, lateral=1.5)
    assert clearance(path, window) >= R - 0.01
    assert np.linalg.norm(path[-1] - traj.pos(traj.T)) < 0.1

    # same path as without the wall before it is seen (1 s kept for the MPC horizon and
    # the start) and once back on the reference
    free = fly(traj, None, bounds)
    error = np.linalg.norm(path - free, axis=1)
    u, v = frame.to_local(path)[:, :2].T
    on_wall_leg = np.abs(v) < 1.5
    first = np.argmax(on_wall_leg & (u > -4.0))
    assert error[:first].max() < 0.01
    assert error[np.argmax(on_wall_leg & (u > 5.0)):].max() < 0.1


def test_without_lateral_the_drone_stays_behind_the_wall_plane():
    window = make_window(0.0)
    frame = ObstacleFrame(window.x, window.y, window.yaw)
    traj = TurningReference(frame)
    bounds = np.array([(-30.0, -30.0, 0.0), (30.0, 30.0, 4.0)])
    path = fly(traj, window_opening(window), bounds, frame=frame, leave=2.0)
    assert np.linalg.norm(path[-1] - traj.pos(traj.T)) > 1.0


@pytest.mark.parametrize("yaw_deg", [0, 82])
@pytest.mark.parametrize("count, spacing", [(3, 1.5), (2, 1.2)])
def test_flies_through_a_vertical_s(count, spacing, yaw_deg):
    """The reference (z = 1.9, blocked by every bar) does not wait: while the drone climbs over the
    first bar, the reference is already at the next ones. The drone must not get stuck in front."""
    bars = VerticalS(x=X, y=Y, yaw=np.radians(yaw_deg), left=1.3, right=1.3, anchor=0.05, height=4.0,
                     thickness=0.1, low_top=2.2, high_bottom=1.6, spacing=spacing, count=count)
    frame = ObstacleFrame(bars.x, bars.y, bars.yaw)
    traj = StraightReference(frame, z=1.9)
    path = fly(traj, vertical_s_openings(bars), frame=frame, leave=2.0, lateral=1.5)
    assert clearance(path, bars) >= R - 0.01
    assert np.linalg.norm(path[-1] - traj.pos(traj.T)) < 0.1


def test_two_obstacles_with_different_orientations():
    """Window along x, then a turn and a vertical S along y: one acts at a time, then it is deleted."""
    window = WindowWall(x=0.0, y=0.0, yaw=0.0, left=1.3, right=1.3, anchor=0.05, height=4.0, thickness=0.1,
                        hole_width=1.0, hole_height=1.0, hole_offset=0.7, hole_z=2.0)
    bars = VerticalS(x=8.0, y=9.0, yaw=np.pi / 2, left=1.3, right=1.3, anchor=0.05, height=4.0,
                     thickness=0.1, low_top=2.2, high_bottom=0.9, spacing=1.5, count=3)
    frames = [ObstacleFrame(o.x, o.y, o.yaw) for o in (window, bars)]
    traj = TurningReference(ObstacleFrame(), [(-7, 0), (8, 0), (8, 18)])
    path = fly(traj, [window_opening(window), vertical_s_openings(bars)],
               np.array([(-30.0, -30.0, 0.0), (30.0, 30.0, 4.0)]), frame=frames, leave=2.0, lateral=1.5)
    assert clearance(path, window) >= R - 0.01
    assert clearance(path, bars) >= R - 0.01
    assert np.linalg.norm(path[-1] - traj.pos(traj.T)) < 0.1


def test_several_frames_need_lateral():
    mpc = CascadeController(DroneModel.CF2X, horizon=5, dt=0.1)
    o = window_opening(make_window(0.0))
    with pytest.raises(ValueError, match="lateral"):
        corridor.apply(mpc, [o, o], R, 0.8, BOUNDS, frame=[ObstacleFrame(), ObstacleFrame(yaw=1.0)])


def distance_to_corners(path, corners):
    """Horizontal distance of every path point from the polyline through `corners` (world x, y)."""
    distances = []
    for a, b in zip(corners[:-1], corners[1:]):
        s = np.clip((path[:, :2] - a) @ (b - a) / ((b - a) @ (b - a)), 0.0, 1.0)
        distances.append(np.linalg.norm(path[:, :2] - (a + s[:, None] * (b - a)), axis=1))
    return np.min(distances, axis=0)


def test_waiting_reference_does_not_cut_the_corner_after_an_obstacle():
    """Vertical S, then a bend 4 m after it: the time lost at the bars must not become a shortcut."""
    bars = VerticalS(x=0.0, y=0.0, yaw=0.0, left=1.3, right=1.3, anchor=0.05, height=4.0, thickness=0.1,
                     low_top=2.2, high_bottom=0.9, spacing=1.5, count=3)
    corners = np.array([(-7.0, 0.0), (5.0, 0.0), (5.0, 12.0)])
    traj = TurningReference(ObstacleFrame(), corners)
    settings = dict(bounds=np.array([(-30.0, -30.0, 0.0), (30.0, 30.0, 4.0)]), extra=12.0,
                    frame=ObstacleFrame(), leave=2.0, lateral=1.5)
    openings = vertical_s_openings(bars)
    chasing = fly(traj, openings, **settings)
    waiting = fly(traj, openings, wait=(0.3, 0.8), **settings)
    assert clearance(waiting, bars) >= R - 0.01
    assert np.linalg.norm(waiting[-1] - traj.pos(traj.T)) < 0.1
    assert distance_to_corners(chasing, corners).max() > 1.0   # without waiting: a big shortcut
    assert distance_to_corners(waiting, corners).max() < 0.5


def test_waiting_changes_nothing_when_the_drone_keeps_up():
    traj = StraightReference(ObstacleFrame())
    assert np.allclose(fly(traj), fly(traj, wait=(0.3, 0.8)), atol=1e-6)


def test_does_not_slide_sideways_while_waiting_at_a_bar():
    """Bend at the last bar of a vertical S: the reference points past the bend must not pull the
    drone sideways along the bars while it still has to pass them."""
    bars = VerticalS(x=0.0, y=0.0, yaw=0.0, left=1.3, right=1.3, anchor=0.05, height=4.0, thickness=0.1,
                     low_top=2.2, high_bottom=1.6, spacing=1.5, count=3)
    traj = TurningReference(ObstacleFrame(), [(-7, 0), (1.5, 0), (4.5, 3), (4.5, 12)])
    path = fly(traj, vertical_s_openings(bars), np.array([(-30.0, -30.0, 0.0), (30.0, 30.0, 4.0)]),
               wait=(0.3, 0.8), extra=12.0, frame=ObstacleFrame(), leave=2.0, lateral=1.5)
    assert clearance(path, bars) >= R - 0.01
    assert np.linalg.norm(path[-1] - traj.pos(traj.T)) < 0.1
    # until the drone leaves the front of the last bar (then it may start the bend)
    last_front = vertical_s_openings(bars)[-1].x_front - R
    waiting = np.arange(len(path)) < np.argmax(path[:, 0] > last_front + 0.01)
    assert waiting.any()
    assert np.abs(path[waiting, 1]).max() < 0.05
