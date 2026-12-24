"""Big-M obstacle avoidance (course method 2, mixed-integer linear constraints -> MIQP).

The MPC itself chooses on which side of each obstacle the drone flies, so no path and no
hand-placed target are needed. Slides: 06-MPC.pdf slides 66-67, handout 06A section 8.2.

An obstacle part is convex: it is the set of points inside ALL of its faces. The drone is
outside if AT LEAST ONE face separates it from the obstacle. For every obstacle part o, face f
and predicted step k there is a yes/no variable z[o,f,k] (1 = "face f separates"):

    A_f . p_k + b_f  >=  r - M_f (1 - z[o,f,k])          (z = 1: the drone is r outside face f)
    sum_f z[o,f,k]   >=  1                                (at least one face separates)

With z = 0 the first line is switched off by the big number M_f. A_f is a unit normal, so
A_f . p + b_f is the distance of p to the plane of face f (positive = outside).

SEGMENTS: the face rule holds for BOTH ends of the segment from step k-1 to step k, with the same
z. Both ends on the outer side of the same face -> the whole straight segment is outside the part
(the outer side of a plane is convex). With only the points, a long step can jump over a thin wall
(seen with 0.3 s steps: the drone "passed" straight through it). Bellingham, Richards & How (2002)
note the same problem ("not enforced between points").

Visibility (`detect`, as in corridor.py): a part whose front (smallest x) is further than `detect`
ahead of the drone is switched off (its faces get an extra large offset) and its first face is
fixed as the separating one, so the solver has nothing to choose for it.

An obstacle part is any object with
    .A : (F, 3) unit outward normals,   .b : (F,) offsets,   inside iff A p + b <= 0 for all faces
(this is world_generation.geometry.ConvexPart).

Solver: OSQP cannot solve yes/no variables, and the controllers call
problem.solve(solver=cp.OSQP, ...) with OSQP written in. So before the first solve this rule
builds the problem exactly as the controllers do, and makes THAT problem use the mixed-integer
solver (SCIP by default) whatever solver the controller asks for. Nothing in src/ changes.
SCIP:  uv pip install pyscipopt   (check: cvxpy.installed_solvers() must list SCIP)
"""

from typing import TYPE_CHECKING

import cvxpy as cp
import numpy as np

from rules.hooks import before_each_solve

if TYPE_CHECKING:
    from src.mpc_template import ControllerTemplate


def outside_constraint(ctrl: "ControllerTemplate", step: int):
    """Rule (ctrl, step) -> constraints: the drone is r outside every obstacle part at this step."""
    constraints = []
    slack = ctrl.slack("bigm", step)  # one soft-constraint slack per obstacle part
    for o, (A, b, M, z, off, unseen) in enumerate(ctrl.bigm_parts):
        col = step // ctrl.bigm_block
        for p in (ctrl.pos(step), ctrl.pos(step - 1)):  # both ends of the segment, same z
            constraints += [A @ p + b >= ctrl.bigm_r - cp.multiply(M, 1 - z[:, col]) - slack[o] - off]
        constraints += [cp.sum(z[:, col]) >= 1, z[0, col] >= unseen]
    return constraints


def slack_cost(ctrl: "ControllerTemplate", step: int, weight: float):
    """Rule (ctrl, step) -> cost: using the slack is expensive, so it stays 0 when it can."""
    return weight * cp.sum(ctrl.slack("bigm", step))


def big_m(A: np.ndarray, b: np.ndarray, r: float, bounds: np.ndarray) -> np.ndarray:
    """Smallest valid M_f for every face: A_f.p + b_f >= r - M_f holds for ALL p in the arena.

    The smallest value of A_f.p over the arena box is a sum of one corner coordinate per axis.
    """
    lo, hi = bounds
    smallest = np.where(A > 0, A * lo, A * hi).sum(axis=1)  # min over the arena of A_f . p
    return np.maximum(r - b - smallest, 0.0)


def apply(
    ctrl: "ControllerTemplate",
    parts,
    r: float,
    bounds: np.ndarray,
    solver=cp.SCIP,
    solver_options: dict | None = None,
    penalty: float = 1e2,
    block: int = 1,
    detect: float = np.inf,
) -> None:
    """Add the big-M rule for `parts` (obstacle parts, see top of file) at steps 1..horizon.

    r: distance the drone centre must keep from every face [m]. bounds: arena [[min xyz], [max xyz]].
    solver: a MIP-capable solver (cp.SCIP, cp.GUROBI, ...); it replaces OSQP for this controller.
    solver_options: e.g. {"scip_params": {"limits/time": 3.0}} to stop SCIP after 3 s per solve.
    block: steps that share one yes/no choice (1 = a choice at every step; larger = fewer binaries).
    detect: [m] a part is only used once its front is this close to the drone (inf: always).
    """
    bounds = np.asarray(bounds, dtype=float)
    ctrl.bigm_r = float(r)
    ctrl.bigm_block = int(block)  # steps that share one yes/no choice (1 = a choice at every step)
    n_cols = ctrl.horizon // ctrl.bigm_block + 1
    ctrl.bigm_parts = []
    fronts = []  # smallest x of every part, for the visibility check
    off_value = 10.0 * float(np.max(bounds[1] - bounds[0]))  # far larger than any distance in the arena
    for part in parts:
        A, b = np.asarray(part.A, dtype=float), np.asarray(part.b, dtype=float)
        z = cp.Variable((len(b), n_cols), boolean=True)  # yes/no variables
        off = cp.Parameter(nonneg=True, value=0.0)      # 0 = part seen, large = not seen (switched off)
        unseen = cp.Parameter(nonneg=True, value=0.0)   # 1 = not seen: face 0 fixed, nothing to choose
        ctrl.bigm_parts.append((A, b, big_m(A, b, r, bounds), z, off, unseen))
        fronts.append(float(np.min(part.vertices[:, 0])) if hasattr(part, "vertices") else -np.inf)
    ctrl.n_binaries = sum(len(p[1]) for p in ctrl.bigm_parts) * (n_cols - 1)

    def update_seen(ctrl):
        """Before every solve: switch the parts that are not seen yet off."""
        x0 = ctrl.x0.value[0]
        for (_, _, _, _, off, unseen), front in zip(ctrl.bigm_parts, fronts):
            seen = front - x0 <= detect
            off.value, unseen.value = (0.0, 0.0) if seen else (off_value, 1.0)

    options = solver_options or {}

    def use_mip_solver(ctrl):
        """Before the first solve: build the problem as the controller would (all rules are already
        added), then make it use the mixed-integer solver instead of OSQP."""
        if getattr(ctrl, "_bigm_solver_set", False):
            return
        if ctrl.problem is None:
            ctrl._apply_rules()
            ctrl.problem = cp.Problem(cp.Minimize(ctrl.cost), ctrl.constraints)
        solve = ctrl.problem.solve

        def solve_with_mip_solver(*args, **kwargs):
            kwargs.pop("warm_start", None)  # not used by the mixed-integer solver
            kwargs.update(solver=solver, **options)
            return solve(*args, **kwargs)

        ctrl.problem.solve = solve_with_mip_solver
        ctrl._bigm_solver_set = True

    before_each_solve(ctrl, update_seen)
    before_each_solve(ctrl, use_mip_solver)
    ctrl.add_slack("bigm", size=len(ctrl.bigm_parts))
    ctrl.add_constraint(outside_constraint, steps=range(1, ctrl.horizon + 1))
    ctrl.add_cost(lambda c, k: slack_cost(c, k, penalty), steps=range(1, ctrl.horizon + 1))
