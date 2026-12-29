"""Free-space boxes around a wall with an opening (no PyBullet, no MPC).

Units: metres. Frame: world frame (x forward, y left, z up).

The free space around a wall with an opening is not convex (see the midpoint example),
so one linear constraint per obstacle is not enough. We cover the free space with a few
overlapping boxes ("safe flight corridor", Liu et al., RA-L 2017). Inside one box the
constraint is just  lo <= p <= hi  for the drone centre p, which is linear: the MPC
stays a QP.

For one wall perpendicular to x there are three boxes, in the order the drone meets them:
    BEFORE  : everything in front of the wall
    THROUGH : the opening, plus a short funnel of length L before and after it
    AFTER   : everything behind the wall
BEFORE and THROUGH overlap over the funnel (length L), and so do THROUGH and AFTER, so
the drone can pass from one box to the next.

All boxes are already shrunk by r (the drone radius + safety margin): the centre p only
has to stay inside its box, nothing else needs inflating.

A box is a pair (lo, hi) of (3,) arrays [m]: lo = [x_min, y_min, z_min], hi = [x_max, ...].
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class WallOpening:
    """A wall perpendicular to x with one rectangular opening.

    x_front, x_back : float
        x of the face the drone meets first, and of the face it leaves by [m].
    y_lo, y_hi, z_lo, z_hi : float
        The opening in the y-z plane [m]. A window has all four inside the wall;
        a slot that leaves a vertical strip open has z_lo, z_hi = floor, ceiling.
    """
    # wall numers
    x_front: float
    x_back: float
    y_lo: float
    y_hi: float
    z_lo: float
    z_hi: float


def x_range_of_boxes(boxes):
    """x extent (x_front, x_back) of the wall pieces, from their aabb() [m].

    boxes: the obstacles that make up the wall (the 'hidden' boxes of the scene).
    """
    # lower and upper corners for each piece that build a wall
    lows, highs = zip(*(b.aabb() for b in boxes))
    return float(min(lo[0] for lo in lows)), float(max(hi[0] for hi in highs))


class ObstacleFrame:
    """Frame of an obstacle: origin (x, y) on the floor, rotated by yaw [rad] about z.

    Coordinates (u, v, z): u along the corridor (direction of flight), v to its left, z up.
    p_local = R (p_world - origin). R and origin are constants, so a linear constraint on
    p_local is also linear in p_world.
    """

    def __init__(self, x=0.0, y=0.0, yaw=0.0):
        c, s = np.cos(yaw), np.sin(yaw)
        self.origin = np.array([x, y, 0.0])
        self.R = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])

    def to_local(self, points):
        """World -> obstacle frame. points: (3,) or (P, 3)."""
        return (np.asarray(points, dtype=float) - self.origin) @ self.R.T

    def to_world(self, points):
        """Obstacle frame -> world. points: (3,) or (P, 3)."""
        return np.asarray(points, dtype=float) @ self.R + self.origin

    def local_bounds(self, bounds):
        """Smallest (2, 3) box of this frame that contains the world box `bounds`.

        For a rotated frame it is larger than the arena, so it does not replace the arena
        limits: those stay a separate constraint (rules/reference_tracking.py).
        """
        (x0, y0, z0), (x1, y1, z1) = bounds
        corners = self.to_local([(x, y, z) for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)])
        return np.array([corners.min(axis=0), corners.max(axis=0)])


def window_opening(window):
    """WallOpening of a WindowWall (world_generation/obstacles.py), in the frame of the obstacle.

    The frame has its origin at (window.x, window.y) on the floor and is rotated by window.yaw:
    u = along the corridor (direction of flight), v = across it (+v = left), z = up. In this
    frame the wall is always perpendicular to u, whatever its yaw in the world, so in the
    result x_front, x_back are u values and y_lo, y_hi are v values.
    """
    half_u = window.thickness / 2
    half_v, half_z = window.hole_width / 2, window.hole_height / 2
    return WallOpening(x_front=-half_u, x_back=half_u,
                       y_lo=window.hole_offset - half_v, y_hi=window.hole_offset + half_v,
                       z_lo=window.hole_z - half_z, z_hi=window.hole_z + half_z)


def vertical_s_openings(vertical_s):
    """One WallOpening per bar of a VerticalS (world_generation/obstacles.py), in flight order.

    Same frame (u, v, z) as window_opening. A bar is a wall whose opening is the whole corridor
    width, from its top to the ceiling (low bar) or from the floor to its bottom (high bar):

        z ^  ceiling --------------------------
          |   opening        ##       opening
          |     ##           ##         ##
          |     ##        opening       ##
        0 +-----##----------------------##----> u

    The sides of the opening are the corridor wall faces at that bar (left, right), and the
    ceiling is `height`: corridor_boxes keeps the drone r away from them too.
    """
    half_u = vertical_s.thickness / 2
    openings = []
    for u, low, left, right in zip(vertical_s.u_centers(), vertical_s.is_low(),
                                   vertical_s.left, vertical_s.right):
        z_lo, z_hi = (vertical_s.low_top, vertical_s.height) if low else (0.0, vertical_s.high_bottom)
        openings.append(WallOpening(x_front=float(u - half_u), x_back=float(u + half_u),
                                    y_lo=-float(right), y_hi=float(left), z_lo=z_lo, z_hi=z_hi))
    return openings


def serpentine_openings(serpentine):
    """One WallOpening per baffle of a Serpentine (world_generation/obstacles.py), in flight order.

    Same frame (u, v, z) as window_opening. A baffle is a full-height wall whose opening is the gap
    left at the opposite corridor wall (alternately right and left).
    """
    half_u, half_gap = serpentine.thickness / 2, serpentine.gap / 2
    return [WallOpening(x_front=float(u - half_u), x_back=float(u + half_u),
                        y_lo=float(v - half_gap), y_hi=float(v + half_gap),
                        z_lo=0.0, z_hi=serpentine.height)
            for u, v in zip(serpentine.u_centers(), serpentine.gap_centers_v())]


def corridor_boxes(opening, r, L, bounds):
    """The three boxes [BEFORE, THROUGH, AFTER] for drone centre positions.

    opening: WallOpening
    r:       inflation [m] (drone radius + margin)
    L:       length of the overlap funnel on each side of the wall [m]
    bounds:  (2, 3) array [min_xyz, max_xyz] of the arena [m]

    Why these limits: the centre must stay at least r from every wall piece. A point whose
    distance along one axis from a box is >= r is at Euclidean distance >= r from it
    (the Euclidean norm is never smaller than one coordinate), so each limit below is a
    single-axis gap of r.
    """
    # shrink arena
    o = opening
    lo_arena = np.asarray(bounds[0], dtype=float) + r  # arena shrunk by r, like in_bounds()
    hi_arena = np.asarray(bounds[1], dtype=float) - r

    # BEFORE
    # copy to not change the actual arena size
    before = (lo_arena.copy(), hi_arena.copy())
    # before[1][0] is the upper corner's x
    before[1][0] = o.x_front - r  # stop r before the front face

    # THROUGH
    through = (np.array([o.x_front - r - L, o.y_lo + r, o.z_lo + r]),
               np.array([o.x_back + r + L, o.y_hi - r, o.z_hi - r]))
    # prevent the box from going outside the shrunk arena
    through[0][1:] = np.maximum(through[0][1:], lo_arena[1:])  # stay in the arena
    through[1][1:] = np.minimum(through[1][1:], hi_arena[1:])

    # AFTER
    after = (lo_arena.copy(), hi_arena.copy())
    after[0][0] = o.x_back + r  # start r after the back face

    # ordered on how the drone sees them
    return [before, through, after]

# takes a point and a box(its 2 corners)
def in_box(p, box):
    """True if the point p (3,) is inside the box (lo, hi) [m]."""
    lo, hi = box
    return bool(np.all(np.asarray(p) >= lo) and np.all(np.asarray(p) <= hi))

