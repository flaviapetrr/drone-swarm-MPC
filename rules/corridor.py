from typing import TYPE_CHECKING

import numpy as np
import cvxpy as cp

from geometry.wall_geometry import corridor_boxes, in_box
from rules.hooks import before_each_solve

if TYPE_CHECKING:
    from src.mpc_template import ControllerTemplate

# Keeps the drone centre inside ONE box of the corridor around a wall with an opening
# (boxes: geometry/wall_geometry.py). Inside a box the constraint is linear, so the MPC
# stays a QP.
#
# Which box? The furthest one (BEFORE < THROUGH < AFTER) that contains the drone RIGHT NOW,
# the same box for every step of the horizon. A box is convex, so the straight line
# between two predicted points is inside it too: no collision between prediction steps.
# If the real drone is outside every box (it follows the plan with some error), the last
# box is kept.
#
# The box limits change at every solve, so they are cp.Parameter: the problem is built
# once and only the values are updated before each solve (rules/hooks.py).
#
# SOFT limits: the box limits may be broken by a slack s >= 0 that costs `penalty * s`
# (1-norm). A large enough penalty gives s = 0 whenever the hard problem is feasible
# (exact penalty, Zeilinger, Morari & Jones, IEEE TAC 2014), and when the real drone is
# already outside its box the MPC still has a solution and pushes it back.
#
# Visibility (optional, `detect`): a real drone senses the wall only within a range (the Crazyflie
# Multi-ranger deck: 4 m, https://www.bitcraze.io/documentation/hardware/multi_ranger_deck/multi_ranger_deck-datasheet.pdf).
# Before that the rule does nothing: no box, no guidance.
#
# Guidance (optional): around the wall, the y and z of the target are moved into the opening
# (fading in before it and out after it). The aim point is the target itself, pushed into
# the opening shrunk by `aim_margin` on each side (so a small hole is aimed at in its middle,
# and a slot that is open over the full height does not pull the drone up or down). The x
# of the target is left alone, so the global reference still sets the pace along the
# corridor. Without guidance the drone can get stuck in front of the wall, because the
# global target is behind it.


# when rules/reference_tracking.py is applied first: the MPC has a reference for EVERY step. The
# guidance then moves each reference point toward the opening according to its own x (see 
# guidance_weight), so the MPC sees the whole detour ahead. With aim_margin = r + 0.1
# the drone aims at the nearest safe point of the opening instead of its centre (shorter detour).
# Without reference_tracking the rule works as before, on the single target point xtarget.


# EVERY FUNCTION MUST HAVE ctrl and step as arguments
# lo − s_k  ≤  p_k  ≤  hi + s_k     s_k ≥ 0
# p_k = predicted position
# lo and hi = corners of the current box
# s_k = slack
def box_constraint(ctrl: "ControllerTemplate", step: int):
    s = ctrl.slack("corridor", step)[0]  # one number: how far the limits are broken
    return [
        ctrl.pos(step) >= ctrl.corridor_lo[:, step] - s,
        ctrl.pos(step) <= ctrl.corridor_hi[:, step] + s,
    ] # 3 inequalities: x, y, z

# cost: + 100 · s_k - soft contraint
def slack_cost(ctrl: "ControllerTemplate", step: int, weight: float):
    return weight * cp.sum(ctrl.slack("corridor", step))


def current_box(boxes, p, last: int, tol: float = 1e-3) -> int:
    """Index of the furthest box that contains the point p (tolerance tol [m]).

    If p is outside every box (the real drone is off its plan) the last box is kept, so the
    slack pushes the drone back into it. The "closest box" would be wrong: next to a wall
    it can be the box on the other side.
    """
    # reversed: so the first one that matches it the farthest
    for i in reversed(range(len(boxes))):
        # corners of box i
        lo, hi = boxes[i]
        # check if p is inside box + tol
        if in_box(p, (lo - tol, hi + tol)):
            return i
    # if in no box return last one
    return last


def guidance_weight(x, entry_x, exit_x, approach, leave):
    """How much a reference point at x is moved toward the opening: 1 between the entry and the
    exit of the opening, fading linearly to 0 over `approach` metres before and `leave` after."""
    # how far the point is before the entry (fraction of 5m)
    # = 0 -> already past
    before = max(entry_x - x, 0.0) / approach
    # same for after
    after = max(x - exit_x, 0.0) / leave
    # weight = 1 − the larger of the two, kept between 0 and 1
    return float(np.clip(1.0 - max(before, after), 0.0, 1.0))


def apply(
    ctrl: "ControllerTemplate",
    opening,        # the wall and hole (WallOpening)
    r: float,       # drone radius + margin
    L: float,       # overlap between boxes
    bounds,         # arena
    guidance: bool = True,      # whether to move the reference toward the hole
    penalty: float = 1e2,       # weight of the slack
    approach: float = 5.0,      # [m] the y-z shift of the target fades in over this distance
    leave: float = 5.0,         # [m] and out over this one after the opening
    aim_margin: float = 0.5,    # [m] aim at least this far from the edges of the opening (at most to its middle)
    detect: float = np.inf,     # [m] the wall is only known to the MPC once its front is this close (inf: always)
) -> None:
    """opening: WallOpening; r: inflation [m]; L: overlap length [m]; bounds: (2, 3) arena."""
    boxes = corridor_boxes(opening, r, L, bounds)
    # y-z limits of the aim point: the opening shrunk by aim_margin (never past its middle)
    hole_lo = np.array([opening.y_lo, opening.z_lo])
    hole_hi = np.array([opening.y_hi, opening.z_hi])
    # margin to use, but never more than half
    m = np.minimum(aim_margin, (hole_hi - hole_lo) / 2)
    # aim area: hole shrunk by the margin
    aim_lo, aim_hi = hole_lo + m, hole_hi - m
    entry_x = opening.x_front - r - L / 2  # middle of the overlap before the opening
    exit_x = opening.x_back + r + L / 2  # middle of the overlap after the opening
    
    # empty slots for box corners -> box_constraint()
    ctrl.corridor_lo = cp.Parameter((3, ctrl.horizon + 1))
    ctrl.corridor_hi = cp.Parameter((3, ctrl.horizon + 1))
    ctrl.corridor_box = 0  # index of the box in use, for logging

    # created inside apply
    def update(ctrl):
        # drone current pos
        p0 = ctrl.x0.value[0:3]
        # check if drone is within detectable range
        # Front face x - drone x ≤ detect
        seen = opening.x_front - p0[0] <= detect  # False: wall not visible yet
        # if detectable find current box
        # if not 0
        i = current_box(boxes, p0, ctrl.corridor_box) if seen else 0
        # corners
        # if not seen corners == arena
        lo, hi = boxes[i] if seen else (np.asarray(bounds[0], float), np.asarray(bounds[1], float))
        # copy corners into all cols, so every step gets same box
        ctrl.corridor_lo.value = np.tile(lo[:, None], (1, ctrl.horizon + 1))
        ctrl.corridor_hi.value = np.tile(hi[:, None], (1, ctrl.horizon + 1))
        # remember box
        ctrl.corridor_box = i
        # is reference_tracking.py in use, and has it already filled its reference?
        # IT runs first, so yes
        if getattr(ctrl, "ref_pos", None) is not None and ctrl.ref_pos.value is not None:
            # IMPROVED: a reference for every step (rules/reference_tracking.py). Each reference
            # point is moved toward the opening according to ITS OWN x, so the MPC sees the
            # whole detour ahead (shift, opening, return) instead of one moving point.
            # copy reference into P
            P = np.array(ctrl.ref_pos.value, dtype=float)
            # loop over horizon
            for k in range(P.shape[1]):
                if guidance and seen:
                    w = guidance_weight(P[0, k], entry_x, exit_x, approach, leave)
                    P[1:, k] = (1.0 - w) * P[1:, k] + w * np.clip(P[1:, k], aim_lo, aim_hi)
                P[:, k] = np.clip(P[:, k], lo, hi)  # never ask for a point outside the box
            ctrl.ref_pos.value = P
            ctrl.xtarget.value = P[:, 0]
            return
        # only runs with --cost point
        # ORIGINAL: one target point for the whole horizon (rules/basic_target.py)
        target = np.array(ctrl.xtarget.value, dtype=float)
        if guidance and seen:
            # 1 from the entry to the exit of the opening, fading to 0 over `approach` metres
            # before the entry and `leave` metres after the exit (a sudden jump back to the
            # reference makes the drone swing past it). After the exit the fade is over at
            # the latest when the target is reached, or the drone would stop short of it.
            before = max(entry_x - p0[0], 0.0) / approach
            after = max(p0[0] - exit_x, 0.0) / np.clip(target[0] - exit_x, 0.5, leave)
            w = 1.0 if i == 1 else np.clip(1.0 - max(before, after), 0.0, 1.0)
            aim = np.clip(target[1:], aim_lo, aim_hi)
            target[1:] = (1.0 - w) * target[1:] + w * aim
        # A target outside the box can only be reached by breaking the limits: the drone
        # would push against them. Aim at the closest point of the box instead.
        ctrl.xtarget.value = np.clip(target, lo, hi)
    
    # run update thru the hook 
    before_each_solve(ctrl, update)
    # create slack
    ctrl.add_slack("corridor", size=1)
    # add box constraint
    # step 0 is the measured state (fixed by the initial condition), so start at 1
    ctrl.add_constraint(box_constraint, steps=range(1, ctrl.horizon + 1))
    # add slack price at the same time steps
    ctrl.add_cost(lambda c, k: slack_cost(c, k, penalty), steps=range(1, ctrl.horizon + 1))
