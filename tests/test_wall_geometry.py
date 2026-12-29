"""Tests for geometry/wall_geometry.py: the openings of rotated walls and bars.

Run from the repo root: python -m pytest tests/test_wall_geometry.py
"""

import numpy as np
import pytest

from geometry.wall_geometry import serpentine_openings, vertical_s_openings, window_opening
from world_generation.geometry import ObstacleSet
from world_generation.obstacles import Serpentine, VerticalS, WindowWall

EPS = 0.01  # [m] how far inside / outside an edge the test points are


def make_window(yaw):
    return WindowWall(x=5.0, y=-2.0, yaw=yaw, left=1.3, right=1.2, anchor=0.05, height=4.0,
                      thickness=0.1, hole_width=1.0, hole_height=0.8, hole_offset=0.4, hole_z=2.0)


def is_free(obstacle, u, v, z):
    """True if the point (u, v, z) of the obstacle frame, moved to the world, is outside the obstacle."""
    c, s = np.cos(obstacle.yaw), np.sin(obstacle.yaw)
    point = np.array([[obstacle.x + c * u - s * v, obstacle.y + s * u + c * v, z]])
    return ObstacleSet(obstacle.convex_parts()).distance_lb(point)[0] > 0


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


@pytest.mark.parametrize("first_low", [True, False])
@pytest.mark.parametrize("count, spacing", [(3, 1.5), (2, 1.2)])
@pytest.mark.parametrize("yaw_deg", [0, 82, -126])
def test_vertical_s_openings_match_the_real_bars(yaw_deg, count, spacing, first_low):
    left, right = np.linspace(1.4, 1.6, count), np.linspace(1.2, 1.0, count)
    bars = VerticalS(x=5.0, y=-2.0, yaw=np.radians(yaw_deg), left=left, right=right, anchor=0.05,
                     height=4.0, thickness=0.1, low_top=2.2, high_bottom=1.6, spacing=spacing,
                     count=count, first_low=first_low)
    openings = vertical_s_openings(bars)
    assert len(openings) == count
    for k, o in enumerate(openings):
        u = (o.x_front + o.x_back) / 2
        low = (k % 2 == 0) == first_low
        assert (o.z_lo, o.z_hi) == ((2.2, 4.0) if low else (0.0, 1.6))
        assert (o.y_lo, o.y_hi) == pytest.approx((-right[k], left[k]))

        # edge of the bar: free just inside the opening, bar just outside it, on the whole width
        edge, side = (o.z_lo, 1) if low else (o.z_hi, -1)
        for v in (o.y_lo + EPS, 0.0, o.y_hi - EPS):
            assert is_free(bars, u, v, edge + side * EPS)
            assert not is_free(bars, u, v, edge - side * EPS)

        # front and back faces
        z_bar = edge - side * 0.2
        for face, outward in ((o.x_front, -1), (o.x_back, 1)):
            assert is_free(bars, face + outward * EPS, 0.0, z_bar)
            assert not is_free(bars, face - outward * EPS, 0.0, z_bar)
    assert all(a.x_back < b.x_front for a, b in zip(openings[:-1], openings[1:]))   # flight order


@pytest.mark.parametrize("first_left", [True, False])
@pytest.mark.parametrize("count, spacing", [(3, 1.5), (2, 2.0)])
@pytest.mark.parametrize("yaw_deg", [0, 82, -126])
def test_serpentine_openings_match_the_real_baffles(yaw_deg, count, spacing, first_left):
    left, right = np.linspace(1.4, 1.6, count), np.linspace(1.2, 1.0, count)
    baffles = Serpentine(x=5.0, y=-2.0, yaw=np.radians(yaw_deg), left=left, right=right, anchor=0.05,
                         height=4.0, thickness=0.1, gap=1.0, spacing=spacing, count=count,
                         first_left=first_left)
    openings = serpentine_openings(baffles)
    assert len(openings) == count
    for k, o in enumerate(openings):
        u = (o.x_front + o.x_back) / 2
        on_left = (k % 2 == 0) == first_left
        assert (o.z_lo, o.z_hi) == (0.0, 4.0)
        assert o.y_hi - o.y_lo == pytest.approx(1.0)
        # one side of the gap is the corridor wall, the other the edge of the baffle
        wall, edge, side = (o.y_lo, o.y_hi, -1) if on_left else (o.y_hi, o.y_lo, 1)
        assert wall == pytest.approx(-right[k] if on_left else left[k])
        for z in (0.1, 2.0, 3.9):
            assert is_free(baffles, u, edge + side * EPS, z)
            assert not is_free(baffles, u, edge - side * EPS, z)

        # front and back faces
        v_baffle = edge - side * 0.2
        for face, outward in ((o.x_front, -1), (o.x_back, 1)):
            assert is_free(baffles, face + outward * EPS, v_baffle, 2.0)
            assert not is_free(baffles, face - outward * EPS, v_baffle, 2.0)
    assert all(a.x_back < b.x_front for a, b in zip(openings[:-1], openings[1:]))   # flight order
