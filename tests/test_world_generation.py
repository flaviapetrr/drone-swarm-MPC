"""Tests for the world generation (spec §10).

Step 1: config, primitives, geometry. Step 2: world, validation, solvability oracle.

Run from the repo root: python -m pytest
"""

import numpy as np
import pytest

from world_generation import world_config as cfg
from world_generation.geometry import (ConvexPart, ObstacleSet, in_bounds, is_point_free,
                                       is_segment_free, segment_point_distance_2d,
                                       segment_segment_distance_2d, segments_cross_2d)
from world_generation.obstacles import Box, Hoop, Wall, obstacle_from_dict
from world_generation.validation import check_solvable, validate_world
from world_generation.world import (Waypoint, World, drone_starts_from_centroid,
                                    formation_offsets)

# Hand-made test worlds (steps 1-2) use a fixed 24 x 14 x 4 m arena, independent of the config
BOUNDS = np.array([(0.0, -7.0, 0.0), (24.0, 7.0, 4.0)])


def box_true_distance(points, lo, hi):
    """Exact Euclidean distance from points (P, 3) to an axis-aligned box (0 inside)."""
    return np.linalg.norm(np.maximum(np.maximum(lo - points, points - hi), 0.0), axis=1)


# ---------------------------------------------------------------- config

def test_default_config_is_consistent():
    cfg.check_config()


@pytest.mark.parametrize("name, value", [
    ("R_F", 0.2),                 # neighbouring slots too close
    ("WP_CLEAR", 0.5),            # clearing smaller than OBSTACLE_INFLATION
    ("KAPPA_CORR", 1.0),
    ("WP_Z_RANGE", (0.5, 3.0)),   # below OBSTACLE_INFLATION
    ("Z_START_GOAL", 3.5),        # above ceiling - OBSTACLE_INFLATION
    ("START_REGION_DX", 0.0),
    ("WP_BAND_INSET", 100.0),     # empty waypoint bands
])
def test_check_config_rejects(monkeypatch, name, value):
    monkeypatch.setattr(cfg, name, value)
    with pytest.raises(ValueError):
        cfg.check_config()


# ---------------------------------------------------------------- primitives

def test_wall_vertices_unchanged_by_box_refactor():
    # Example of obstacles.py __main__, output of the pre-refactor Wall
    wall = Wall(x=1.0, y=2.0, length=4.0, thickness=0.2, height=3.0, yaw=np.pi / 2)
    expected = np.array([[1.1, 0.0, 0.0],
                         [1.1, 4.0, 0.0],
                         [0.9, 4.0, 0.0],
                         [0.9, 0.0, 0.0],
                         [1.1, 0.0, 3.0],
                         [1.1, 4.0, 3.0],
                         [0.9, 4.0, 3.0],
                         [0.9, 0.0, 3.0]])
    np.testing.assert_allclose(wall.vertices(), expected, rtol=0, atol=1e-12)


def test_box_parts_and_aabb():
    box = Box(center=(1.0, 2.0, 3.0), size=(2.0, 4.0, 1.0))
    parts = box.convex_parts()
    assert len(parts) == 1 and parts[0].shape == (8, 3)
    lo, hi = box.aabb()
    np.testing.assert_allclose(lo, [0.0, 0.0, 2.5])
    np.testing.assert_allclose(hi, [2.0, 4.0, 3.5])


def test_hoop_for_clearance():
    inflation, kappa = cfg.OBSTACLE_INFLATION, 1.3
    hoop = Hoop.for_clearance(x=1.0, y=2.0, z=1.5, inflation=inflation, kappa=kappa,
                              thickness=cfg.HOOP_THICKNESS, depth=cfg.HOOP_DEPTH, yaw=np.pi / 2)
    assert hoop.usable_radius == pytest.approx(kappa * inflation)
    assert hoop.outer_radius == pytest.approx(hoop.inner_radius + cfg.HOOP_THICKNESS)
    np.testing.assert_allclose(hoop.center(), [1.0, 2.0, 1.5])
    np.testing.assert_allclose(hoop.normal(), [0.0, 1.0, 0.0], atol=1e-12)
    # The usable circle (in the ring plane, through the centre) does not enter the ring.
    # Local (crossing, lateral, height); with yaw = 90 deg the lateral axis is world -x.
    angles = np.linspace(0, 2 * np.pi, 200, endpoint=False)
    circle = hoop.center() + hoop.usable_radius * np.column_stack(
        [-np.cos(angles), np.zeros_like(angles), np.sin(angles)])
    assert ObstacleSet(hoop.convex_parts()).distance_lb(circle).min() >= -1e-9


@pytest.mark.parametrize("obstacle", [
    Box(center=(1.0, 2.0, 3.0), size=(2.0, 4.0, 1.0), yaw=0.3),
    Wall(x=1.0, y=2.0, length=4.0, thickness=0.2, height=3.0, yaw=0.5),
    Hoop(x=7.0, y=0.0, z=1.5, inner_radius=0.7, thickness=0.1, depth=0.1, yaw=np.pi / 4),
])
def test_obstacle_dict_round_trip(obstacle):
    data = obstacle.to_dict()
    for rebuilt in (obstacle_from_dict(data), type(obstacle).from_dict(data)):
        assert type(rebuilt) is type(obstacle)
        assert rebuilt.to_dict() == data
        for a, b in zip(obstacle.convex_parts(), rebuilt.convex_parts()):
            np.testing.assert_array_equal(a, b)


def test_from_dict_rejects_wrong_type():
    with pytest.raises(ValueError):
        Wall.from_dict(Box(center=(0, 0, 0), size=(1, 1, 1)).to_dict())


# ---------------------------------------------------------------- geometry: distances

def test_degenerate_part_raises():
    flat = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0.5, 0.5, 0]], dtype=float)
    with pytest.raises(ValueError):
        ConvexPart(flat)


def test_box_distance_exact_along_face_normals():
    part = ConvexPart(Box(center=(1.0, -2.0, 0.5), size=(2.0, 4.0, 1.0)).vertices())
    centre = np.array([1.0, -2.0, 0.5])
    half = np.array([1.0, 2.0, 0.5])
    for axis in range(3):
        for sign in (-1, 1):
            for gap in (0.0, 0.37, 2.5):
                p = centre.copy()
                p[axis] += sign * (half[axis] + gap)
                assert part.distance_lb(p)[0] == pytest.approx(gap, abs=1e-12)
    assert part.distance_lb(centre)[0] < 0


def test_box_distance_is_exact_near_edges_and_corners():
    lo, hi = np.array([0.0, 0.0, 0.0]), np.array([2.0, 1.0, 3.0])
    part = ConvexPart(Box(center=(lo + hi) / 2, size=hi - lo).vertices())
    assert part.box is not None
    # Near an edge: exact distance sqrt(2) * 0.5 (the plane bound would give 0.5)
    assert part.distance_lb([[2.5, 1.5, 1.0]])[0] == pytest.approx(np.sqrt(0.5))
    # Random points: exact outside, < 0 strictly inside
    rng = np.random.default_rng(0)
    pts = rng.uniform(-3, 5, size=(5000, 3))
    d = part.distance_lb(pts)
    d_true = box_true_distance(pts, lo, hi)
    outside = d_true > 0
    np.testing.assert_allclose(d[outside], d_true[outside], rtol=0, atol=1e-12)
    inside = np.all((pts > lo) & (pts < hi), axis=1)
    assert np.all(d[inside] < 0)


def test_rotated_box_distance_is_exact():
    yaw = 0.7
    box = Box(center=(3.0, -1.0, 2.0), size=(2.0, 0.5, 4.0), yaw=yaw)
    part = ConvexPart(box.vertices())
    assert part.box is not None
    rng = np.random.default_rng(6)
    pts = rng.uniform(-2, 8, size=(3000, 3))
    # Same points in the box frame, where the box is axis-aligned and centred at the origin
    c, s = np.cos(yaw), np.sin(yaw)
    rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    local = (pts - box.center) @ rot
    d_true = box_true_distance(local, -box.size / 2, box.size / 2)
    outside = d_true > 0
    # Box planes are rounded to 1e-9 when deduplicated: errors of a few 1e-9 m
    np.testing.assert_allclose(part.distance_lb(pts)[outside], d_true[outside], rtol=0, atol=1e-7)


def test_general_part_distance_is_lower_bound():
    # A hoop ring segment is not a box: it keeps the plane bound
    seg = Hoop(x=0, y=0, z=1.5, inner_radius=0.8, thickness=0.2, depth=0.3).convex_parts()[0]
    part = ConvexPart(seg)
    assert part.box is None
    rng = np.random.default_rng(7)
    pts = rng.uniform(-2, 3, size=(2000, 3))
    # True distance to the hull by brute force on a dense sampling of its surface/volume
    w = rng.dirichlet(np.ones(len(seg)), size=20000)
    cloud = w @ seg
    d_true = np.min(np.linalg.norm(pts[:, None] - cloud[None], axis=2), axis=1)
    d = part.distance_lb(pts)
    # d_true from a sampled cloud overestimates slightly; the bound must stay below it
    assert np.all(d[d > 0] <= d_true[d > 0] + 1e-9)


def random_obstacle_set(rng):
    """A few rotated boxes and a hoop, as an ObstacleSet."""
    parts = []
    for _ in range(5):
        box = Box(center=rng.uniform([0, -5, 0], [20, 5, 3]), size=rng.uniform(0.2, 3, 3),
                  yaw=rng.uniform(-np.pi, np.pi))
        parts += box.convex_parts()
    parts += Hoop(x=10, y=0, z=1.5, inner_radius=0.8, thickness=0.1, depth=0.1, yaw=0.4).convex_parts()
    return ObstacleSet(parts)


def test_distance_lb_is_1_lipschitz():
    rng = np.random.default_rng(1)
    obs = random_obstacle_set(rng)
    p = rng.uniform([-2, -7, -1], [22, 7, 5], size=(4000, 3))
    q = p + rng.normal(scale=rng.uniform(0.01, 3.0, size=(4000, 1)), size=(4000, 3))
    lhs = np.abs(obs.distance_lb(p) - obs.distance_lb(q))
    assert np.all(lhs <= np.linalg.norm(p - q, axis=1) + 1e-12)


def test_obstacle_set_matches_per_part_min_across_chunks():
    rng = np.random.default_rng(2)
    obs = random_obstacle_set(rng)
    pts = rng.uniform([-2, -7, -1], [22, 7, 5], size=(5000, 3))   # more than one chunk
    expected = np.min([part.distance_lb(pts) for part in obs.parts], axis=0)
    np.testing.assert_allclose(obs.distance_lb(pts), expected, rtol=0, atol=1e-12)
    assert np.all(np.isinf(ObstacleSet([]).distance_lb(pts[:3])))


# ---------------------------------------------------------------- geometry: free-space checks

def test_in_bounds():
    pts = np.array([[1.0, 0.0, 1.0], [0.5, 0.0, 1.0], [23.5, 6.5, 3.5], [12.0, 0.0, 4.5]])
    np.testing.assert_array_equal(in_bounds(pts, BOUNDS, 0.0), [True, True, True, False])
    np.testing.assert_array_equal(in_bounds(pts, BOUNDS, 0.6), [True, False, False, False])


def test_point_free():
    obs = ObstacleSet(Box(center=(10, 0, 2), size=(1, 1, 4)).convex_parts())
    inflation = cfg.OBSTACLE_INFLATION
    assert is_point_free(obs, BOUNDS, inflation, (10.5 + inflation + 0.01, 0, 2))
    assert not is_point_free(obs, BOUNDS, inflation, (10.5 + inflation - 0.01, 0, 2))
    assert not is_point_free(obs, BOUNDS, inflation, (5, 0, inflation - 0.01))   # too close to the floor


def test_segment_free():
    obs = ObstacleSet(Box(center=(10, 0, 2), size=(1, 1, 4)).convex_parts())
    inflation = cfg.OBSTACLE_INFLATION
    assert not is_segment_free(obs, BOUNDS, inflation, (5, 0, 2), (15, 0, 2))           # through the box
    assert not is_segment_free(obs, BOUNDS, inflation, (5, 0.5 + inflation - 0.05, 2), (15, 0.5 + inflation - 0.05, 2))
    assert is_segment_free(obs, BOUNDS, inflation, (5, 0.5 + inflation + 0.05, 2), (15, 0.5 + inflation + 0.05, 2))
    assert not is_segment_free(obs, BOUNDS, inflation, (5, 3, 2), (5, 3, 4.0))          # leaves shrunk arena
    assert is_segment_free(obs, BOUNDS, inflation, (5, 3, 2), (5, 3, 2))                 # zero length


def test_segment_free_is_conservative():
    """Any accepted segment has d_lb >= inflation everywhere (checked on a very fine sampling)."""
    rng = np.random.default_rng(3)
    obs = random_obstacle_set(rng)
    inflation = cfg.OBSTACLE_INFLATION
    n_accepted = 0
    for _ in range(300):
        a = rng.uniform(BOUNDS[0] + inflation, BOUNDS[1] - inflation)
        b = a + rng.normal(scale=2.0, size=3)
        if not is_segment_free(obs, BOUNDS, inflation, a, b):
            continue
        n_accepted += 1
        fine = a + np.linspace(0, 1, 2000)[:, None] * (b - a)
        assert obs.distance_lb(fine).min() >= inflation
    assert n_accepted > 20


# ---------------------------------------------------------------- geometry: 2D segment distances

def brute_segment_point(points, a, b, n=20001):
    s = a + np.linspace(0, 1, n)[:, None] * (b - a)
    return np.min(np.linalg.norm(points[:, None, :] - s[None], axis=2), axis=1)


def test_segment_point_distance_2d_brute_force():
    rng = np.random.default_rng(4)
    for _ in range(20):
        a, b = rng.uniform(-5, 5, 2), rng.uniform(-5, 5, 2)
        pts = rng.uniform(-8, 8, size=(50, 2))
        np.testing.assert_allclose(segment_point_distance_2d(pts, a, b),
                                   brute_segment_point(pts, a, b), atol=1e-3)
    # Degenerate segment = point
    np.testing.assert_allclose(segment_point_distance_2d([[3.0, 4.0]], [0, 0], [0, 0]), [5.0])


def test_segments_cross_2d():
    assert segments_cross_2d((0, 0), (2, 2), (0, 2), (2, 0))          # X
    assert not segments_cross_2d((0, 0), (1, 0), (0, 1), (1, 1))      # parallel
    assert not segments_cross_2d((0, 0), (1, 1), (1, 1), (2, 0))      # shared endpoint
    assert not segments_cross_2d((0, 0), (1, 0), (2, -1), (2, 1))     # would cross if extended


def test_segment_segment_distance_2d_brute_force():
    rng = np.random.default_rng(5)
    checked = 0
    while checked < 30:
        a, b, c, d = rng.uniform(-5, 5, size=(4, 2))
        # Skip crossing pairs (the function assumes non-crossing segments)
        def orient(p, q, r):
            return np.sign((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]))
        if orient(a, b, c) != orient(a, b, d) and orient(c, d, a) != orient(c, d, b):
            continue
        s = a + np.linspace(0, 1, 2001)[:, None] * (b - a)
        brute = brute_segment_point(s, c, d, n=2001).min()
        assert segment_segment_distance_2d(a, b, c, d) == pytest.approx(brute, abs=1e-2)
        checked += 1


# ================================================================ step 2: world, validation, oracle

START = (3.0, 0.0, cfg.Z_START_GOAL)
GOAL = (21.0, 0.0, cfg.Z_START_GOAL)


def make_world(obstacles=(), waypoints=(), start=START, goal=GOAL, **kwargs):
    """Hand-made world in the fixed test arena, drones on their slots around the start."""
    return World(bounds=BOUNDS,
                 obstacles=list(obstacles),
                 waypoints=[Waypoint(w, cfg.WP_CLEAR) for w in waypoints],
                 start=Waypoint(start, cfg.WP_CLEAR),
                 goal=Waypoint(goal, cfg.WP_CLEAR),
                 drone_starts=drone_starts_from_centroid(start, cfg.N_DRONES, cfg.R_F,
                                                         cfg.DRONE_START_Z),
                 inflation=cfg.OBSTACLE_INFLATION, name="test", **kwargs)


def wall_with_gap(x, gap_half_width):
    """Full-height wall across the arena at x, open for |y| < gap_half_width (2 boxes)."""
    (_, y_min, _), (_, y_max, h) = BOUNDS
    boxes = []
    for lo, hi in ((y_min, -gap_half_width), (gap_half_width, y_max)):
        if hi > lo:
            boxes.append(Box(center=(x, (lo + hi) / 2, h / 2), size=(0.2, hi - lo, h)))
    return boxes


# ---------------------------------------------------------------- world

def test_formation_offsets_and_drone_starts():
    offsets = formation_offsets(cfg.N_DRONES, cfg.R_F)
    assert offsets.shape == (cfg.N_DRONES, 3)
    np.testing.assert_allclose(np.linalg.norm(offsets, axis=1), cfg.R_F)
    np.testing.assert_allclose(offsets[:, 2], 0.0)
    np.testing.assert_allclose(np.linalg.norm(offsets[1] - offsets[0]),
                               2 * cfg.R_F * np.sin(np.pi / cfg.N_DRONES))
    starts = drone_starts_from_centroid(START, cfg.N_DRONES, cfg.R_F, cfg.DRONE_START_Z)
    np.testing.assert_allclose(starts[:, 2], cfg.DRONE_START_Z)
    np.testing.assert_allclose(starts[:, :2].mean(axis=0), START[:2], atol=1e-12)


def test_world_via_points_and_legs():
    world = make_world(waypoints=[(8.0, 3.0, 2.0), (14.0, -3.0, 2.5)])
    via = world.via_points()
    assert via.shape == (4, 3)
    np.testing.assert_allclose(via[0], START)
    np.testing.assert_allclose(via[-1], GOAL)
    legs = world.legs()
    assert len(legs) == 3
    np.testing.assert_allclose(legs[1][0], (8.0, 3.0, 2.0))
    np.testing.assert_allclose(legs[1][1], (14.0, -3.0, 2.5))
    assert [w.clear_radius for w in world.clearings()] == [cfg.WP_CLEAR] * 4


def test_world_obstacle_set_cached():
    world = make_world(obstacles=wall_with_gap(12.0, 2.0))
    assert world.obstacle_set() is world.obstacle_set()
    assert len(world.obstacle_set()) == len(world.all_convex_parts()) == 2


def test_json_round_trip(tmp_path):
    world = make_world(obstacles=wall_with_gap(12.0, 2.0) + [Wall(5, 5, 2, 0.2, 4, yaw=0.3)],
                       waypoints=[(12.0, 0.0, 2.0)], seed=7,
                       params={"kappa": 1.5, "bands": np.array([1.0, 2.0])},
                       meta={"graph": {"nodes": np.array([[3.0, 0.0], [12.0, 0.0], [21.0, 0.0]]),
                                       "edges": [(0, 1), (1, 2)], "via_nodes": [0, 1, 2]},
                             "blocked_legs": [np.bool_(True), False], "tries": np.int64(3)})
    loaded = World.load_json(world.save_json(tmp_path / "world.json"))
    assert loaded.to_dict() == world.to_dict()
    assert isinstance(loaded.meta["graph"]["nodes"], np.ndarray)
    assert loaded.meta["graph"]["nodes"].shape == (3, 2)
    assert loaded.meta["graph"]["edges"] == [(0, 1), (1, 2)]
    for a, b in zip(world.all_convex_parts(), loaded.all_convex_parts()):
        np.testing.assert_array_equal(a, b)


# ---------------------------------------------------------------- validation

def test_valid_worlds():
    assert validate_world(make_world()) == []
    assert validate_world(make_world(obstacles=wall_with_gap(12.0, 2.5),
                                     waypoints=[(8.0, 3.0, 2.0), (16.0, -3.0, 2.5)])) == []


@pytest.mark.parametrize("world_kwargs, expected", [
    ({"obstacles": [Box(center=(23.9, 0, 2), size=(0.4, 1, 1))]}, "outside the arena"),
    ({"obstacles": [Box(center=(12, 0, 3.8), size=(1, 1, 1))]}, "outside the arena"),
    ({"obstacles": [Box(center=(3.5, 0, 1), size=(0.2, 0.2, 0.2))]}, "is not free"),
    ({"obstacles": [Box(center=(12, 1.5, 2), size=(0.2, 0.2, 4))],
      "waypoints": [(12.0, 0.0, 2.0)]}, "clearing (r = 2.00 m) is not empty"),
    ({"waypoints": [(6.0, 0.0, 2.0)]}, "overlap"),
    ({"start": (3.0, 0.0, 0.5)}, "is not free"),   # centroid too close to the floor
])
def test_validation_detects_problems(world_kwargs, expected):
    problems = validate_world(make_world(**world_kwargs))
    assert any(expected in p for p in problems), problems


def test_validation_drone_starts():
    world = make_world()
    world.drone_starts[1] = world.drone_starts[0] + [0.1, 0.0, 0.0]
    assert any("D_MIN" in p for p in validate_world(world))
    world = make_world()
    world.drone_starts[0] = (6.0, 0.0, cfg.DRONE_START_Z)
    assert any("start clearing" in p for p in validate_world(world))
    world = make_world()
    world.drone_starts[0, 2] = -0.1
    assert any("outside the arena" in p for p in validate_world(world))


# ---------------------------------------------------------------- solvability oracle

def test_oracle_open_world():
    world = make_world(waypoints=[(8.0, 3.0, 2.0), (16.0, -3.0, 3.0)])
    assert check_solvable(world) == {"legs": [True, True, True], "solvable": True}


def test_oracle_wall_and_gaps():
    # No gap: blocked
    assert check_solvable(make_world(obstacles=wall_with_gap(12.0, 0.0)))["legs"] == [False]
    # Gap narrower than the formation (half-width < inflation): not proven
    assert check_solvable(make_world(obstacles=wall_with_gap(12.0, 0.7)))["legs"] == [False]
    # Gap with room for the formation and the voxel margin
    assert check_solvable(make_world(obstacles=wall_with_gap(12.0, 1.5)))["legs"] == [True]


def test_oracle_partial_height_obstacle_is_3d():
    # Wall across the whole arena but only 1.5 m tall: the formation can fly over it
    # (free voxel centres need 1.5 + inflation + sqrt(3)/2 voxel <= z <= 4 - inflation - voxel/2,
    # i.e. 2.49 <= z <= 3.09). A 2.5D check would call this world unsolvable.
    low = [Box(center=(12.0, 0.0, 0.75), size=(0.2, 14.0, 1.5))]
    assert check_solvable(make_world(obstacles=low))["legs"] == [True]
    # 2 m tall: no room left under the ceiling
    high = [Box(center=(12.0, 0.0, 1.0), size=(0.2, 14.0, 2.0))]
    assert check_solvable(make_world(obstacles=high))["legs"] == [False]


def test_oracle_fill_clearings():
    # Leg start -> w1 must cross the wall through the gap, which is the clearing of w2:
    # solvable with empty clearings, not proven once the other clearings are filled.
    world = make_world(obstacles=wall_with_gap(12.0, 2.2),
                       waypoints=[(18.0, 4.0, 2.0), (12.0, 0.0, 2.0)],
                       goal=(21.0, -4.0, cfg.Z_START_GOAL))
    assert validate_world(world) == []
    assert check_solvable(world, fill_clearings=False)["legs"] == [True, True, True]
    assert check_solvable(world, fill_clearings=True)["legs"] == [False, True, True]


# ================================================================ step 3: corridor generator, scenes

from functools import lru_cache  # noqa: E402

from world_generation.generators import generate_corridor_world  # noqa: E402
from world_generation.scenes import SCENES, make_scene  # noqa: E402

SEEDS = range(50)


@lru_cache(maxsize=None)
def corridor_world(seed):
    """Generated once per seed and shared by the tests below (do not mutate)."""
    return generate_corridor_world(seed)


def test_generator_is_deterministic():
    assert generate_corridor_world(0).to_dict() == corridor_world(0).to_dict()
    assert corridor_world(1).to_dict() != corridor_world(0).to_dict()


def test_generator_json_round_trip(tmp_path):
    world = corridor_world(0)
    loaded = World.load_json(world.save_json(tmp_path / "w.json"))
    assert loaded.to_dict() == world.to_dict()


def test_generator_rejects_bad_arguments():
    with pytest.raises(NotImplementedError):
        generate_corridor_world(0, n_trusses=1)
    with pytest.raises(TypeError):
        generate_corridor_world(0, NOT_A_PARAM=1)
    with pytest.raises(ValueError):
        generate_corridor_world(0, KAPPA_CORR=0.9)
    with pytest.raises(RuntimeError, match="after 1 tries"):
        # 10 edge-disjoint routes per leg are impossible: every try is rejected
        generate_corridor_world(0, max_tries=1, MIN_ROUTES=10)


@pytest.mark.slow
@pytest.mark.parametrize("seed", SEEDS)
def test_corridor_world(seed):
    world = corridor_world(seed)
    p = world.params
    meta = world.meta
    graph = meta["graph"]
    nodes, edges, via_nodes = graph["nodes"], graph["edges"], graph["via_nodes"]
    obs = world.obstacle_set()

    # Valid, solvable (with filled clearings), at least one leg blocked
    assert validate_world(world) == []
    assert all(check_solvable(world, fill_clearings=True)["legs"])
    assert any(meta["blocked_legs"])

    # (a) corridor guarantee: graph edges are >= KAPPA_CORR * inflation from every wall
    #     (walls are full height: test at mid-height)
    z_mid = (world.bounds[0, 2] + world.bounds[1, 2]) / 2
    need = p["KAPPA_CORR"] * world.inflation - 1e-9
    for a, b in edges:
        n = max(int(np.ceil(np.linalg.norm(nodes[b] - nodes[a]) / 0.05)) + 1, 2)
        pts = nodes[a] + np.linspace(0, 1, n)[:, None] * (nodes[b] - nodes[a])
        assert obs.distance_lb(np.column_stack([pts, np.full(n, z_mid)])).min() >= need

    # (b) clearing guarantee: edges not incident to via node j stay >= WP_CLEAR + HALF_W from it
    for j in via_nodes:
        for a, b in edges:
            if j in (a, b):
                continue
            d = segment_point_distance_2d(nodes[[j]], nodes[a], nodes[b])[0]
            assert d >= p["WP_CLEAR"] + p["HALF_W"] - 1e-9

    # (c) routes and Euler
    assert min(meta["routes_per_leg"]) >= p["MIN_ROUTES"]
    assert meta["n_islands"] == meta["cycle_rank"]

    # (d) no dead ends, no isolated corridors, little wasted wall
    from world_generation import generators as gen
    deg = np.zeros(len(nodes), dtype=int)
    for a, b in edges:
        deg[a] += 1
        deg[b] += 1
    assert np.all(deg[deg > 0] >= 2), "dead end"
    used = np.flatnonzero(deg > 0)
    assert len(used) == len(nodes), "node without edges"
    adj = np.zeros((len(nodes), len(nodes)))
    for a, b in edges:
        adj[a, b] = 1
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    assert connected_components(csr_matrix(adj), directed=False)[0] == 1, "isolated corridor"
    occ = gen.carve(nodes, edges, via_nodes, p)
    assert gen.wasted_fraction(occ, p) <= p["MAX_WASTED_FRACTION"]
    assert meta["wasted_fraction"] == pytest.approx(gen.wasted_fraction(occ, p))

    # Via points progress along x and are not aligned (start -> last waypoint)
    via = world.via_points()
    assert np.all(np.diff(via[:, 0]) > 0)
    assert np.all(np.abs(np.diff(via[:-1, 1])) >= p["WP_MIN_DY"])
    # The graph nodes of the via points are the via points (xy)
    np.testing.assert_allclose(nodes[via_nodes], via[:, :2])
    assert len(meta["graph_leg_length_xy"]) == len(world.legs())


@pytest.mark.parametrize("name", sorted(SCENES))
def test_scene_is_valid_and_solvable(name):
    world = make_scene(name)
    assert world.name == name
    assert validate_world(world) == []
    assert all(check_solvable(world)["legs"])


def test_scene_u_trap_blocks_the_straight_line():
    world = make_scene("u_trap")
    a, b = world.legs()[0]
    assert not is_segment_free(world.obstacle_set(), world.bounds, world.inflation, a, b)


# ================================================================ step 4: plotting, spawning (smoke tests)

def test_plots_run(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from world_generation.plot_world import plot_3d, plot_topdown

    for world in (corridor_world(0), make_scene("u_trap")):
        ax = plot_topdown(world, show_graph=True, show_cfree=True)
        ax.figure.savefig(tmp_path / "top.png")
        ax = plot_3d(world)
        ax.figure.savefig(tmp_path / "3d.png")
        plt.close("all")


def test_obstacle_aviary_spawns_world():
    pybullet = pytest.importorskip("pybullet")
    pytest.importorskip("gym_pybullet_drones")
    from gym_pybullet_drones.utils.enums import DroneModel, Physics

    from world_generation.obstacle_spawning import ObstacleAviary

    world = corridor_world(0)
    env = ObstacleAviary(world, drone_model=DroneModel.CF2X, physics=Physics.PYB, gui=False)
    try:
        n_parts = len(world.all_convex_parts())
        n_drones = len(world.drone_starts)
        # plane + drones + one static body per convex part
        assert pybullet.getNumBodies(physicsClientId=env.CLIENT) == 1 + n_drones + n_parts
        for _ in range(48):   # 0.2 s with zero thrust: the drones settle on the ground
            env.step(np.zeros((n_drones, 4)))
        xy = np.array([env._getDroneStateVector(i)[:2] for i in range(n_drones)])
        np.testing.assert_allclose(xy, world.drone_starts[:, :2], atol=0.05)
    finally:
        env.close()


# --- hidden obstacles ---

@pytest.mark.parametrize("yaw_deg", [0, 130])
def test_route_through_the_hole_of_an_obstacle_counts_as_a_crossing(yaw_deg):
    """The hole is so wide that the route stays far from the wall pieces: only the footprint tells."""
    from world_generation.hidden_obstacles import _crosses, _frame

    yaw, origin = np.radians(yaw_deg), np.array([3.0, -2.0, 1.0])
    u_hat, v_hat = _frame(yaw)
    u = np.arange(-2.0, 2.0, 0.05)
    for v, crossing in ((0.0, True), (1.0, True), (-1.0, True), (1.5, False), (-1.5, False)):
        route = origin + u[:, None] * u_hat + v * v_hat
        inside = _crosses(origin, yaw, np.array([1.3]), np.array([1.2]), 0.1, route)
        assert inside.any() == crossing
        assert np.all(np.abs(u[inside]) <= 0.05 + 1e-9)
