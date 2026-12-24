"""Region choice by the MPC (mixed-integer, ONE yes/no per region per step).

Same three regions as rules/corridor.py (BEFORE, THROUGH, AFTER from geometry/wall_geometry.py),
but the MPC chooses at every step which region the drone is in. There is NO guidance: the cost is
only the normal tracking cost, and the optimizer itself finds that going through the opening is
the way to reach the reference behind the wall.

Idea from Deits & Tedrake, "Efficient mixed-integer planning for UAVs in cluttered environments"
(ICRA 2015): "one integer variable for each region" instead of one for each face of every obstacle
(course method 2). For region i and step k, z[i, k] = 1 means "the segment from step k-1 to step k
is inside region i":

    lo_i - M (1 - z[i,k]) - s_k  <=  p_k      <=  hi_i + M (1 - z[i,k]) + s_k
    lo_i - M (1 - z[i,k]) - s_k  <=  p_{k-1}  <=  hi_i + M (1 - z[i,k]) + s_k
    sum_i z[i,k] = 1                                    (exactly one region per segment)
    region index never goes back: BEFORE -> THROUGH -> AFTER  (fewer cases to search)

Both ends of a segment in the same box -> the whole straight segment is in it (a box is convex).
M = the arena size: with z = 0 the limits are switched off. s_k = soft-constraint slack (as in
corridor.py). 3 regions x 30 steps = 90 yes/no variables (big-M per face had 720).

Several walls (`opening` can be a list): every wall gets its own three regions and its own yes/no
table, and the drone must be in one region of EVERY wall at once. BEFORE and AFTER of one wall reach
across the whole arena, so this gives the chain before 1 -> hole 1 -> between -> hole 2 -> ...
automatically. 3 x (number of walls) x N yes/no variables; a wall that is not seen yet is held in
BEFORE (z[0] = 1), so the solver has nothing to choose for it.

Solver: OSQP cannot do yes/no variables; as in rules/bigm.py the problem is switched to a
mixed-integer solver (SCIP by default).
"""

from typing import TYPE_CHECKING

import cvxpy as cp
import numpy as np

from geometry.wall_geometry import corridor_boxes
from rules.hooks import before_each_solve

if TYPE_CHECKING:
    from src.mpc_template import ControllerTemplate


def region_constraint(ctrl: "ControllerTemplate", step: int):
    out = []
    for wall in ctrl.regions_walls:  # several walls: one region of EVERY wall at once
        # get yes/no table, big M, slack
        z, M, s = wall["z"], ctrl.regions_M, ctrl.slack("regions", step)[0]
        off = wall["off"]  # cp.Parameter: 0 = wall seen, large = wall not seen (turns all region limits off)
        out += [cp.sum(z[:, step]) == 1]
        out += [z[0, step] >= wall["unseen"]]  # wall not seen yet: stay in BEFORE (nothing to choose)
        # iterate over the three boxes (regions)
        # lo, hi = lower, upper conrners
        for i, (lo, hi) in enumerate(wall["boxes"]):
            # how much each limit os loosened
            # if z = 1 -> relax = 0, slack = 0, wall seen
            # otherwise -> at least = M, limit off
            relax = M * (1 - z[i, step]) + s + off
            # both ends of the segment
            for p in (ctrl.pos(step), ctrl.pos(step - 1)):
                # inside box
                out += [p >= lo - relax, p <= hi + relax]
        if step > 1:  # never go back to an earlier region: cumulative sums only grow
            out += [cp.sum(z[1:, step]) >= cp.sum(z[1:, step - 1]), z[2, step] >= z[2, step - 1]]
    return out


def slack_cost(ctrl: "ControllerTemplate", step: int, weight: float):
    return weight * cp.sum(ctrl.slack("regions", step))


def apply(ctrl: "ControllerTemplate", opening, r: float, L: float, bounds,
          detect: float = np.inf, penalty: float = 1e2, solver=cp.SCIP, solver_options=None) -> None:
    """opening: WallOpening or list of them; r: drone radius + margin [m]; L: overlap [m]; bounds: (2, 3) arena."""
    bounds = np.asarray(bounds, dtype=float)
    openings = list(opening) if isinstance(opening, (list, tuple)) else [opening]
    ctrl.regions_M = float(np.max(bounds[1] - bounds[0]))  # larger than any distance in the arena
    ctrl.regions_walls = []
    for o in openings:
        wall = {"opening": o}
        # build boxes, shrunk by r
        wall["boxes"] = corridor_boxes(o, r, L, bounds)
        # yes/no table
        wall["z"] = cp.Variable((3, ctrl.horizon + 1), boolean=True)
        # init wall = 0
        wall["off"] = cp.Parameter(nonneg=True, value=0.0)
        wall["unseen"] = cp.Parameter(nonneg=True, value=0.0)  # 1 = not seen yet
        ctrl.regions_walls.append(wall)
    options = solver_options or {}

    def update(ctrl):
        p0 = ctrl.x0.value[0:3]
        for wall in ctrl.regions_walls:
            # wall within detection distance? yes -> off = 0 and limits on
            seen = wall["opening"].x_front - p0[0] <= detect
            wall["off"].value = 0.0 if seen else 10.0 * ctrl.regions_M
            wall["unseen"].value = 0.0 if seen else 1.0
        # switch this controller's problem to the mixed-integer solver (once)
        if not getattr(ctrl, "_regions_solver_set", False):
            # build problem if ctrller hasn't yet
            if ctrl.problem is None:
                ctrl._apply_rules()
                ctrl.problem = cp.Problem(cp.Minimize(ctrl.cost), ctrl.constraints)
            solve = ctrl.problem.solve

            def solve_with_mip_solver(*args, **kwargs):
                kwargs.pop("warm_start", None)
                kwargs.update(solver=solver, **options)
                return solve(*args, **kwargs)

            ctrl.problem.solve = solve_with_mip_solver
            ctrl._regions_solver_set = True

    # run update before each solve
    before_each_solve(ctrl, update)
    # create slck, one nr x step
    ctrl.add_slack("regions", size=1)
    # add region rule, steps 1 to N
    ctrl.add_constraint(region_constraint, steps=range(1, ctrl.horizon + 1))
    # add slack cost
    ctrl.add_cost(lambda c, k: slack_cost(c, k, penalty), steps=range(1, ctrl.horizon + 1))
