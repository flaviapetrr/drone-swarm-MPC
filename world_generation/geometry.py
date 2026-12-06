"""Pure geometry for free-space checks (no PyBullet), reused by the RRT* collision checker.

Units: metres. Frame: world frame (x forward, y left, z up).

The distance d_lb(c) from a point c to a convex part is:
- for a box (any rotation): the EXACT signed distance. In the box frame, with
  gaps g = |c_local| - half_size: d = ||max(g, 0)|| outside, max(g) (< 0) inside;
- for any other convex part: the plane bound max_k (a_k . c + b_k) over the facet planes
  of its hull (unit outward normals a_k), exact along face normals and an underestimate
  near edges and corners.
Both satisfy the properties every check relies on:
- d_lb <= true Euclidean distance outside the part, = 0 on its boundary, < 0 inside;
- d_lb is 1-Lipschitz.
So every check below may reject free points but never accepts colliding ones.

Boxes get the exact formula because the plane bound underestimates by up to sqrt(2)
(sqrt(3) in 3D) near their edges, which made the corridor worlds (hundreds of boxes
whose corners form staircases) impossible to validate.
"""

import numpy as np
from scipy.spatial import ConvexHull, QhullError

from world_generation.world_config import CHECK_STEP

# Points evaluated at once in ObstacleSet.distance_lb: bounds the (chunk, parts, facets) array
_CHUNK_POINTS = 2048
# Facet planes closer than this (normal and offset) are merged: box hulls come triangulated
_PLANE_DEDUP_DECIMALS = 9
# Tolerance on unit normals when recognising a box (antiparallel / orthogonal face pairs)
_BOX_TOL = 1e-9


def _box_frame(A, b):
    """If the planes (A, b) bound a box, return (center (3,), axes (3, 3), half (3,)); else None.

    A box has 6 planes forming 3 antiparallel pairs with mutually orthogonal normals.
    axes rows are unit vectors; half are the half side lengths [m].
    """
    if len(b) != 6:
        return None
    axes, centers_1d, half = [], [], []
    used = set()
    for i in range(6):
        if i in used:
            continue
        match = [j for j in range(6) if j not in used and j != i
                 and np.allclose(A[j], -A[i], atol=_BOX_TOL)]
        if len(match) != 1:
            return None
        j = match[0]
        used |= {i, j}
        # Planes: n.x + b_i = 0 and -n.x + b_j = 0  ->  n.x in [b_j, -b_i]
        axes.append(A[i])
        centers_1d.append((b[j] - b[i]) / 2)
        half.append((-b[i] - b[j]) / 2)
    axes = np.array(axes)
    if not np.allclose(axes @ axes.T, np.eye(3), atol=_BOX_TOL):
        return None
    return axes.T @ np.array(centers_1d), axes, np.array(half)


def _box_signed_distance(points, centers, axes, half):
    """Exact signed distance from points (P, 3) to boxes, shape (P, B).

    centers (B, 3), axes (B, 3, 3) with unit rows, half (B, 3).
    """
    local = np.einsum("pd,bkd->pbk", points, axes) - np.einsum("bd,bkd->bk", centers, axes)
    gaps = np.abs(local) - half
    outside = np.linalg.norm(np.maximum(gaps, 0.0), axis=2)
    deepest = gaps.max(axis=2)
    return np.where(deepest > 0, outside, deepest)


class ConvexPart:
    """One convex obstacle part: its vertices, facet planes, AABB and (if a box) its frame.

    Parameters
    ----------
    vertices : (k, 3) array-like
        World-frame vertices [m]; the part is their convex hull.

    Attributes
    ----------
    vertices : (k, 3) array
    A : (F, 3) array
        Unit outward facet normals.
    b : (F,) array
        Facet offsets [m]: a point p is inside iff A @ p + b <= 0 for every facet.
    aabb_min, aabb_max : (3,) arrays
        Axis-aligned bounding box [m].
    box : (center, axes, half) or None
        Box frame if the part is a box (exact distance), None otherwise (plane bound).
    """

    def __init__(self, vertices):
        self.vertices = np.asarray(vertices, dtype=float)
        if self.vertices.ndim != 2 or self.vertices.shape[1] != 3 or len(self.vertices) < 4:
            raise ValueError(f"A convex part needs at least 4 points in 3D, got shape {self.vertices.shape}.")
        try:
            hull = ConvexHull(self.vertices)
        except QhullError as err:
            raise ValueError("Degenerate (flat) convex part: its vertices do not span a volume.") from err
        if hull.volume <= 1e-12:
            raise ValueError("Degenerate (flat) convex part: its vertices do not span a volume.")

        # Qhull returns unit normals; merge duplicated coplanar facets (triangulated faces)
        planes = np.unique(np.round(hull.equations, _PLANE_DEDUP_DECIMALS), axis=0)
        self.A = planes[:, :3]
        self.b = planes[:, 3]
        self.aabb_min = self.vertices.min(axis=0)
        self.aabb_max = self.vertices.max(axis=0)
        self.box = _box_frame(self.A, self.b)

    def distance_lb(self, points):
        """Distance [m] from points (P, 3) to this part, shape (P,): exact for boxes,
        plane lower bound otherwise (see the module docstring)."""
        points = np.atleast_2d(np.asarray(points, dtype=float))
        if self.box is not None:
            center, axes, half = self.box
            return _box_signed_distance(points, center[None], axes[None], half[None])[:, 0]
        return np.max(points @ self.A.T + self.b, axis=1)


class ObstacleSet:
    """All convex parts of a world, stacked for vectorized distance queries.

    Boxes and general parts are stored separately: boxes use the exact distance,
    the others the plane bound.

    Parameters
    ----------
    parts : list of ConvexPart or of (k, 3) vertex arrays
    """

    def __init__(self, parts):
        self.parts = [p if isinstance(p, ConvexPart) else ConvexPart(p) for p in parts]
        boxes = [p.box for p in self.parts if p.box is not None]
        general = [p for p in self.parts if p.box is None]

        # Boxes: centers (B, 3), axes (B, 3, 3), half sizes (B, 3)
        self.box_centers = np.array([bx[0] for bx in boxes]).reshape(-1, 3)
        self.box_axes = np.array([bx[1] for bx in boxes]).reshape(-1, 3, 3)
        self.box_half = np.array([bx[2] for bx in boxes]).reshape(-1, 3)

        # General parts: pad to n_facets planes with (a = 0, b = -inf), they never win the max
        n_facets = max((len(p.b) for p in general), default=0)
        self.A = np.zeros((len(general), n_facets, 3))
        self.b = np.full((len(general), n_facets), -np.inf)
        for i, part in enumerate(general):
            self.A[i, :len(part.b)] = part.A
            self.b[i, :len(part.b)] = part.b

    def __len__(self):
        return len(self.parts)

    def distance_lb(self, points):
        """Distance [m] from each point to the closest part (exact for boxes, lower bound
        for the other parts).

        points: (P, 3) or (3,) array, world frame [m]. Returns (P,) array, +inf if the set
        is empty.
        """
        points = np.atleast_2d(np.asarray(points, dtype=float))
        out = np.full(len(points), np.inf)
        # TODO (collision-checker task): AABB prefilter / KD-tree over parts, so only
        # nearby parts are evaluated instead of all of them.
        for start in range(0, len(points), _CHUNK_POINTS):
            chunk = points[start:start + _CHUNK_POINTS]
            d = out[start:start + _CHUNK_POINTS]
            if len(self.box_half):
                d = np.minimum(d, _box_signed_distance(chunk, self.box_centers, self.box_axes,
                                                       self.box_half).min(axis=1))
            if len(self.b):
                # (chunk, parts, facets) signed plane distances
                signed = np.einsum("pd,kfd->pkf", chunk, self.A) + self.b
                d = np.minimum(d, signed.max(axis=2).min(axis=1))
            out[start:start + _CHUNK_POINTS] = d
        return out


def in_bounds(points, bounds, margin=0.0):
    """True for each point inside the box `bounds` shrunk by `margin` on every side.

    points: (P, 3) or (3,) [m]; bounds: (2, 3) = [min_xyz, max_xyz] [m]; margin [m].
    Returns a (P,) bool array.
    """
    points = np.atleast_2d(np.asarray(points, dtype=float))
    lo, hi = np.asarray(bounds, dtype=float)
    return np.all((points >= lo + margin) & (points <= hi - margin), axis=1)


def is_point_free(obstacle_set, bounds, inflation, c):
    """True if a sphere of radius inflation [m] centred at c (3,) is free.

    Free means: d_lb(c) >= inflation and c inside the arena shrunk by inflation.
    """
    c = np.asarray(c, dtype=float)
    return bool(in_bounds(c, bounds, inflation)[0] and obstacle_set.distance_lb(c)[0] >= inflation)


def is_segment_free(obstacle_set, bounds, inflation, a, b, step=CHECK_STEP):
    """True if a sphere of radius inflation [m] can move along the segment a -> b.

    The segment is sampled with spacing delta <= step [m]. Every point of the segment is
    within delta/2 of a sample and d_lb is 1-Lipschitz, so requiring
    d_lb >= inflation + delta/2 at every sample proves d_lb >= inflation along the whole segment.
    The shrunk arena is convex, so checking the two endpoints covers the bounds.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if not np.all(in_bounds(np.vstack([a, b]), bounds, inflation)):
        return False
    length = np.linalg.norm(b - a)
    n_samples = max(int(np.ceil(length / step)) + 1, 2)
    delta = length / (n_samples - 1)
    samples = a + np.linspace(0.0, 1.0, n_samples)[:, None] * (b - a)
    return bool(np.all(obstacle_set.distance_lb(samples) >= inflation + delta / 2))


def segment_point_distance_2d(points, a, b):
    """Euclidean distance [m] from 2D points (P, 2) to the segment a-b, shape (P,).

    A degenerate segment (a == b) is treated as the point a.
    """
    points = np.atleast_2d(np.asarray(points, dtype=float))
    a = np.asarray(a, dtype=float)
    ab = np.asarray(b, dtype=float) - a
    denom = ab @ ab
    t = np.zeros(len(points)) if denom == 0 else np.clip(((points - a) @ ab) / denom, 0.0, 1.0)
    return np.linalg.norm(points - (a + t[:, None] * ab), axis=1)


def segments_cross_2d(a, b, c, d):
    """True if the 2D segments a-b and c-d properly cross (touching endpoints do not count)."""
    def orient(p, q, r):
        return np.sign((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]))
    return bool(orient(a, b, c) * orient(a, b, d) < 0 and orient(c, d, a) * orient(c, d, b) < 0)


def segment_segment_distance_2d(a, b, c, d):
    """Distance [m] between the 2D segments a-b and c-d.

    Assumes the segments do not cross (true for the edges of a planar graph), so the
    minimum is attained at an endpoint: min of the four endpoint-to-segment distances.
    """
    d_ab = segment_point_distance_2d(np.array([c, d], dtype=float), a, b)
    d_cd = segment_point_distance_2d(np.array([a, b], dtype=float), c, d)
    return float(min(d_ab.min(), d_cd.min()))
