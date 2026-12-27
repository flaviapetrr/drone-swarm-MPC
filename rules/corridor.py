from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np
import cvxpy as cp

from geometry.wall_geometry import ObstacleFrame, corridor_boxes, in_box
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


# SEVERAL WALLS (`opening` can be a list of WallOpening): every wall has its own three boxes and
# its own current box, chosen as above. The drone must be inside the current box of EVERY wall at
# once, i.e. inside their intersection, which is again a box (largest lower corner, smallest upper
# corner), so the constraint and the slack are the same as for one wall. Before wall 2 is seen its
# box is the whole arena, so it changes nothing. The walls must be far enough apart that the AFTER
# box of one and the BEFORE box of the next leave room between them (about 2 (r + L) + thickness).
# Guidance with several walls (my own rule, not from a paper): each seen wall pulls a reference point
# toward its own aim point with its own weight. Inside a wall's opening zone (weight 1) that wall
# alone decides; where two fades overlap, the two pulls are averaged, so the reference moves
# smoothly from one hole to the next.


# ROTATED WALLS (`frame`, an ObstacleFrame): the openings are given in the frame of the obstacle
# (u along the corridor, v to the left, z), where the wall is perpendicular to u. The boxes are
# limits on p_local = R (p - origin), so they turn with the wall and the MPC stays a QP. Every "x"
# below then means u and every "y" means v: the drone position and the reference are moved to this
# frame at the start of update() and the reference is moved back to the world at its end.
# Without `frame` it is the world frame.


# SWITCHING A WALL ON AND OFF (`lateral`): the BEFORE and AFTER boxes are half-spaces, so they also
# act far away from the wall, where a route with turns may have to cross the plane of the wall.
# With `lateral` a wall only acts around its opening:
#   on     : the drone is in front of the wall, within `detect` along u and within `lateral` of the
#            hole centre along v (so it is in the corridor of the wall, not in another one)
#   return : after the opening the guidance fades out over `leave` metres, back to the global reference
#   off    : once the drone is `leave` metres past the opening zone, for the rest of the flight
# Distances after the opening also count v beyond `lateral`, so a route that turns right after the
# wall still gets away from it. Without `lateral` a wall that has been seen acts until the end.


# SEVERAL OBSTACLES WITH DIFFERENT ORIENTATIONS (`frame` is a list, needs `lateral`): an obstacle is
# one or more walls with the same frame (a window: 1 wall, a vertical S: one per bar). Boxes with
# different orientations cannot be intersected into one box, so only ONE obstacle acts at a time:
# the first one that is seen. Once all its walls are passed it is deleted, and the next obstacle can
# take its place; in between there are only the arena limits. An obstacle seen while another one is
# still acting has to wait, so they must be further apart than the return of the first one.


# EVERY FUNCTION MUST HAVE ctrl and step as arguments
# lo − s_k  ≤  R (p_k − origin)  ≤  hi + s_k     s_k ≥ 0
# p_k = predicted position, R and origin = frame of the wall
# lo and hi = corners of the current box
# s_k = slack
def box_constraint(ctrl: "ControllerTemplate", step: int):
    s = ctrl.slack("corridor", step)[0]  # one number: how far the limits are broken
    p_local = ctrl.corridor_R @ ctrl.pos(step) - ctrl.corridor_offset  # R (p - origin)
    return [
        p_local >= ctrl.corridor_lo[:, step] - s,
        p_local <= ctrl.corridor_hi[:, step] + s,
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


def side_distance(y, wall, lateral):
    """How far y is outside the strip of half-width `lateral` around the hole centre [m] (0 inside)."""
    return max(abs(y - wall["y_mid"]) - lateral, 0.0)


def update_seen(wall, p, detect, lateral):
    """Switch one wall on or off for the drone at p (see SWITCHING A WALL ON AND OFF above)."""
    front, side = wall["opening"].x_front, side_distance(p[1], wall, lateral)
    if np.isinf(lateral):       # no switching off: seen as soon as the front is within `detect`
        wall["seen"] = front - p[0] <= detect
    elif wall["passed"]:
        wall["seen"] = False
    elif wall["box"] == 0:      # not in the opening yet: only from the front, in the wall's corridor
        near = side == 0.0 and front - p[0] <= detect
        wall["seen"] = near and (wall["seen"] or p[0] <= front)
    elif np.hypot(max(p[0] - wall["exit_x"], 0.0), side) >= wall["leave"]:
        wall["seen"], wall["passed"] = False, True


def guidance_weight(x, entry_x, exit_x, approach, leave, side=0.0):
    """How much a reference point at x is moved toward the opening: 1 between the entry and the
    exit of the opening, fading linearly to 0 over `approach` metres before and `leave` after.
    side: distance of the point from the strip of the wall (side_distance), it fades the weight too."""
    # how far the point is before the entry (fraction of 5m)
    # = 0 -> already past
    before = np.hypot(max(entry_x - x, 0.0), side) / approach
    # same for after
    after = np.hypot(max(x - exit_x, 0.0), side) / leave
    # weight = 1 − the larger of the two, kept between 0 and 1
    return float(np.clip(1.0 - max(before, after), 0.0, 1.0))


def wall_data(opening, r, L, bounds, aim_margin):
    """Boxes, aim limits and entry/exit x of ONE wall (see apply)."""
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
    return dict(opening=opening, boxes=boxes, aim_lo=aim_lo, aim_hi=aim_hi,
                entry_x=entry_x, exit_x=exit_x, y_mid=(opening.y_lo + opening.y_hi) / 2,
                box=0, seen=False, passed=False)


def obstacle_data(frame, opening, r, L, bounds, aim_margin, leave, lateral, goal):
    """One obstacle: its walls and the arena box, all in its frame (see apply)."""
    bounds = frame.local_bounds(bounds)
    goal = None if goal is None else frame.to_local(goal)
    openings = list(opening) if isinstance(opening, (list, tuple)) else [opening]
    walls = [wall_data(o, r, L, bounds, aim_margin) for o in openings]
    for wall in walls:  # a wall close to the goal: the fade-out must be over at the goal, or the drone stops off it
        wall["leave"] = leave if goal is None else float(np.clip(goal[0] - wall["exit_x"], 0.5, leave))
        if np.isfinite(lateral) and goal is not None and (
                goal[0] < wall["exit_x"] or side_distance(goal[1], wall, lateral) > 0):
            wall["leave"] = leave  # the route turns after the wall: the goal is not right behind it
    return dict(frame=frame, walls=walls, arena_lo=bounds[0].copy(), arena_hi=bounds[1].copy())


def choose_obstacle(obstacles, current, p_world, detect, lateral):
    """The obstacle that acts for the drone at p_world, or None (see SEVERAL OBSTACLES above).
    Passed obstacles are deleted from the list `obstacles`."""
    for obstacle in list(obstacles):
        p = obstacle["frame"].to_local(p_world)
        for wall in obstacle["walls"]:
            update_seen(wall, p, detect, lateral)
        if all(wall["passed"] for wall in obstacle["walls"]):
            obstacles[:] = [o for o in obstacles if o is not obstacle]
    seen = [o for o in obstacles if any(wall["seen"] for wall in o["walls"])]
    if any(o is current for o in seen):
        return current
    return seen[0] if seen else None


def hold_in_front(P, x_stop, obstacle):
    """From the first reference point of P (3, N+1) that is past x_stop, put all the points where the
    reference crosses x_stop. Moving back only their x would keep the y of the path after the wall:
    if the path bends there, the points would pull the drone sideways along the wall.
    Returns the index of the first point held (N+1: none)."""
    past = P[0] > x_stop
    if not past.any():
        return P.shape[1]
    k = int(np.argmax(past))
    if k > 0:   # the crossing is between the points k-1 and k
        a = (x_stop - P[0, k - 1]) / (P[0, k] - P[0, k - 1])
        obstacle["crossing"] = (x_stop, P[1:, k - 1] + a * (P[1:, k] - P[1:, k - 1]))
    x_known, yz = obstacle.get("crossing", (None, None))
    if x_known != x_stop:   # the whole reference is already past and the crossing was never seen
        yz = P[1:, 0].copy()
    P[0, k:], P[1:, k:] = x_stop, yz[:, None]
    return k


def pull(P_yz, weights, walls):
    """y-z of one reference point after the pull of the seen walls (see SEVERAL WALLS above).
    weights: one weight per wall (0 for a wall that is not seen or too far)."""
    if max(weights, default=0.0) >= 1.0:  # inside a wall's opening zone: that wall alone decides
        j = int(np.argmax(weights))
        return np.clip(P_yz, walls[j]["aim_lo"], walls[j]["aim_hi"])
    shift = sum(w * (np.clip(P_yz, wall["aim_lo"], wall["aim_hi"]) - P_yz) for w, wall in zip(weights, walls))
    return P_yz + shift / max(1.0, sum(weights))   # one wall: (1 - w) P + w aim, as before


def apply(
    ctrl: "ControllerTemplate",
    opening,        # the wall and hole (WallOpening), or a list of them (several walls);
                    # with a list of frames: a list with one such entry per frame
    r: float,       # drone radius + margin
    L: float,       # overlap between boxes
    bounds,         # arena
    guidance: bool = True,      # whether to move the reference toward the hole
    penalty: float = 1e2,       # weight of the slack
    approach: float = 5.0,      # [m] the y-z shift of the target fades in over this distance
    leave: float = 5.0,         # [m] and out over this one after the opening
    aim_margin: float = 0.5,    # [m] aim at least this far from the edges of the opening (at most to its middle)
    detect: float = np.inf,     # [m] the wall is only known to the MPC once its front is this close (inf: always)
    goal=None,                  # final point of the global reference: the fade-out ends there at the latest
    frame=None,                 # ObstacleFrame the openings are given in (None: world frame), or a list of
                                #     them: one per obstacle (see SEVERAL OBSTACLES above)
    lateral: float = np.inf,    # [m] a wall only acts within this distance of its hole centre along y, and is
                                #     switched off after the passage (inf: it acts until the end)
) -> Callable:
    """opening: WallOpening or list of them; r: inflation [m]; L: overlap length [m]; bounds: (2, 3) arena.
    bounds and goal are always in the world frame, the openings in `frame`."""
    if isinstance(frame, (list, tuple)):
        if len(opening) != len(frame):
            raise ValueError("Give one entry of `opening` per frame.")
        if len(frame) > 1 and np.isinf(lateral):
            raise ValueError("Several frames need a finite `lateral`: without it no obstacle is ever released.")
        groups = list(zip(frame, opening))
    else:
        groups = [(ObstacleFrame() if frame is None else frame, opening)]
    # what the MPC still has to pass, each obstacle in its own frame: deleted once passed
    obstacles = [obstacle_data(f, o, r, L, bounds, aim_margin, leave, lateral, goal) for f, o in groups]
    nothing = obstacle_data(ObstacleFrame(), [], r, L, bounds, aim_margin, leave, lateral, goal)
    ctrl.corridor_current = nothing  # the obstacle that acts now (nothing: only the arena limits)

    # frame of the current obstacle -> box_constraint()
    ctrl.corridor_R = cp.Parameter((3, 3))
    ctrl.corridor_offset = cp.Parameter(3)
    # empty slots for box corners -> box_constraint()
    ctrl.corridor_lo = cp.Parameter((3, ctrl.horizon + 1))
    ctrl.corridor_hi = cp.Parameter((3, ctrl.horizon + 1))
    ctrl.corridor_box = 0  # index of the box in use, for logging
    ctrl.corridor_wall = 0  # several walls: the wall that box belongs to (first wall not passed yet)

    # created inside apply
    def update(ctrl, shared_position=None, shared_path=None):
        if shared_position is None:
            shared_position = getattr(ctrl, "corridor_shared_position", None)
        p_world = ctrl.x0.value[0:3] if shared_position is None else np.asarray(shared_position)
        current = ctrl.corridor_current = choose_obstacle(
            obstacles, ctrl.corridor_current, p_world, detect, lateral) or nothing
        frame, walls, arena_lo, arena_hi = (current[k] for k in ("frame", "walls", "arena_lo", "arena_hi"))
        ctrl.corridor_R.value, ctrl.corridor_offset.value = frame.R, frame.R @ frame.origin
        # drone current pos, in the frame of the walls
        p0 = frame.to_local(p_world)
        lo, hi = arena_lo.copy(), arena_hi.copy()
        for wall in walls:
            # if detectable find current box
            # if not 0
            wall["box"] = current_box(wall["boxes"], p0, wall["box"]) if wall["seen"] else 0
            # corners
            # if not seen corners == arena
            w_lo, w_hi = wall["boxes"][wall["box"]] if wall["seen"] else (arena_lo, arena_hi)
            lo, hi = np.maximum(lo, w_lo), np.minimum(hi, w_hi)  # inside the box of EVERY wall
        # copy corners into all cols, so every step gets same box
        ctrl.corridor_lo.value = np.tile(lo[:, None], (1, ctrl.horizon + 1))
        ctrl.corridor_hi.value = np.tile(hi[:, None], (1, ctrl.horizon + 1))
        # remember box
        ctrl.corridor_wall = next((j for j, wall in enumerate(walls) if wall["box"] != 2), max(len(walls) - 1, 0))
        ctrl.corridor_box = walls[ctrl.corridor_wall]["box"] if walls else 0
        # is reference_tracking.py in use, and has it already filled its reference?
        # IT runs first, so yes
        if getattr(ctrl, "ref_pos", None) is not None and ctrl.ref_pos.value is not None:
            # IMPROVED: a reference for every step (rules/reference_tracking.py). Each reference
            # point is moved toward the opening according to ITS OWN x, so the MPC sees the
            # whole detour ahead (shift, opening, return) instead of one moving point.
            # copy reference into P
            P = frame.to_local(ctrl.ref_pos.value.T).T
            # loop over horizon
            # The reference does not wait for the drone: its points can already be behind a wall the
            # drone has not passed. Bring them back in front of that wall first, so they aim at ITS
            # opening. Otherwise they aim at the next walls, and with close walls (vertical S: one
            # opening up, the next one down) the drone stays stuck in front of the first one.
            held = hold_in_front(P, hi[0], current)
            # points held at one y must not ask for a sideways speed either (the speed of the bend)
            V = ctrl.ref_vel.value.T @ frame.R.T
            V[held:, 1] = 0.0
            ctrl.ref_vel.value = (V @ frame.R).T
            P[0] = np.clip(P[0], lo[0], hi[0])
            for k in range(P.shape[1]):
                if guidance:
                    weights = [guidance_weight(P[0, k], wall["entry_x"], wall["exit_x"], approach, wall["leave"],
                                               side_distance(P[1, k], wall, lateral))
                               if wall["seen"] else 0.0 for wall in walls]
                    P[1:, k] = pull(P[1:, k], weights, walls)
                P[:, k] = np.clip(P[:, k], lo, hi)  # never ask for a point outside the box
            P = frame.to_world(P.T).T
            ctrl.ref_pos.value = P
            ctrl.xtarget.value = P[:, 0]
            return
        # DPC stores its shared centre path as a (3, horizon + 1) target matrix.
        # Use the same corridor guidance on every point, not Cascade's single-vector target API.
        path = getattr(ctrl, "corridor_shared_path", None) if shared_path is None else shared_path
        target_path = ctrl.xtarget.value if path is None else np.asarray(path, dtype=float)
        if target_path is not None and target_path.ndim == 2:
            P = frame.to_local(target_path.T).T
            hold_in_front(P, hi[0], current)
            P[0] = np.clip(P[0], lo[0], hi[0])
            for k in range(P.shape[1]):
                if guidance:
                    weights = [guidance_weight(P[0, k], wall["entry_x"], wall["exit_x"], approach,
                                               wall["leave"], side_distance(P[1, k], wall, lateral))
                               if wall["seen"] else 0.0 for wall in walls]
                    P[1:, k] = pull(P[1:, k], weights, walls)
                P[:, k] = np.clip(P[:, k], lo, hi)
            ctrl.xtarget.value = frame.to_world(P.T).T
            return
        # only runs with --cost point
        # ORIGINAL: one target point for the whole horizon (rules/basic_target.py)
        target = frame.to_local(ctrl.xtarget.value)
        if guidance:
            weights = []
            for wall in walls:
                if not wall["seen"]:
                    weights.append(0.0)
                    continue
                # 1 from the entry to the exit of the opening, fading to 0 over `approach` metres
                # before the entry and `leave` metres after the exit (a sudden jump back to the
                # reference makes the drone swing past it). After the exit the fade is over at
                # the latest when the target is reached, or the drone would stop short of it.
                before = max(wall["entry_x"] - p0[0], 0.0) / approach
                after = max(p0[0] - wall["exit_x"], 0.0) / np.clip(target[0] - wall["exit_x"], 0.5, leave)
                weights.append(1.0 if wall["box"] == 1 else float(np.clip(1.0 - max(before, after), 0.0, 1.0)))
            target[1:] = pull(target[1:], weights, walls)
        # A target outside the box can only be reached by breaking the limits: the drone
        # would push against them. Aim at the closest point of the box instead.
        ctrl.xtarget.value = frame.to_world(np.clip(target, lo, hi))
    
    # run update thru the hook 
    before_each_solve(ctrl, update)
    # create slack
    ctrl.add_slack("corridor", size=1)
    # add box constraint
    # step 0 is the measured state (fixed by the initial condition), so start at 1
    ctrl.add_constraint(box_constraint, steps=range(1, ctrl.horizon + 1))
    # add slack price at the same time steps
    ctrl.add_cost(lambda c, k: slack_cost(c, k, penalty), steps=range(1, ctrl.horizon + 1))
    return update
