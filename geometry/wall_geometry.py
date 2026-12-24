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

