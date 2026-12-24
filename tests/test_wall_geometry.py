"""Tests for geometry/wall_geometry.py: the opening of a rotated wall.

Run from the repo root: python -m pytest tests/test_wall_geometry.py
"""

import numpy as np
import pytest

from geometry.wall_geometry import window_opening
from world_generation.geometry import ObstacleSet
from world_generation.obstacles import WindowWall

EPS = 0.01  # [m] how far inside / outside an edge the test points are


def make_window(yaw):
    return WindowWall(x=5.0, y=-2.0, yaw=yaw, left=1.3, right=1.2, anchor=0.05, height=4.0,
                      thickness=0.1, hole_width=1.0, hole_height=0.8, hole_offset=0.4, hole_z=2.0)


def is_free(window, u, v, z):
    """True if the point (u, v, z) of the obstacle frame, moved to the world, is outside the wall."""
    c, s = np.cos(window.yaw), np.sin(window.yaw)
    point = np.array([[window.x + c * u - s * v, window.y + s * u + c * v, z]])
    return ObstacleSet(window.convex_parts()).distance_lb(point)[0] > 0


@pytest.mark.parametrize("yaw_deg", [0, 45, 90, 180, -120])
def test_window_opening_matches_the_real_wall(yaw_deg):
    """Compare the opening with the wall's boxes in the world, just inside and outside each edge."""
    window = make_window(np.radians(yaw_deg))
    o = window_opening(window)
    v_mid, z_mid = (o.y_lo + o.y_hi) / 2, (o.z_lo + o.z_hi) / 2

    # inside the wall thickness: free just inside each edge of the hole, wall just outside it
    for v, side in ((o.y_lo, 1), (o.y_hi, -1)):
        assert is_free(window, 0.0, v + side * EPS, z_mid)
        assert not is_free(window, 0.0, v - side * EPS, z_mid)
    for z, side in ((o.z_lo, 1), (o.z_hi, -1)):
        assert is_free(window, 0.0, v_mid, z + side * EPS)
        assert not is_free(window, 0.0, v_mid, z - side * EPS)

    # front and back faces, next to the hole
    v_wall = o.y_lo - 0.2
    for u, outward in ((o.x_front, -1), (o.x_back, 1)):
        assert is_free(window, u + outward * EPS, v_wall, z_mid)
        assert not is_free(window, u - outward * EPS, v_wall, z_mid)
