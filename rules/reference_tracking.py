from typing import TYPE_CHECKING

import numpy as np
import cvxpy as cp

from rules.hooks import before_each_solve

if TYPE_CHECKING:
    from src.mpc_template import ControllerTemplate

# REFERENCE TRACKING: the MPC follows the global trajectory over the WHOLE horizon.
#
# rules/basic_target.py pulls every step to ONE point (xtarget) and penalises the speed itself
# (|v|^2). With a moving reference this makes the drone lag behind it (in the sandbox it arrived
# 0.5 s late even with no wall at all). Here every step k gets its own reference, position AND
# velocity, read from the trajectory at t + k dt:
#
#     cost = sum_k  w_pos |p_k - p_ref(t + k dt)|^2 + w_vel |v_k - v_ref(t + k dt)|^2 + w_u |u_k|^2
#
# (the standard MPC tracking cost: course handout 06A, the cost on the error to a reference).
# ref_pos and ref_vel are cp.Parameter's (3 x (N+1)), filled before every solve.
#
# Other rules can reshape ctrl.ref_pos before the solve (rules/corridor.py moves it toward the
# opening of a wall). The script must set ctrl.ref_time = t before every computeControlFromState.
#
# Position bounds come from the world arena, as in rules/world_target.py.

# pos and speed costs
def tracking_cost(ctrl: "ControllerTemplate", step: int, w_pos: float, w_vel: float):
    return (w_pos * cp.sum_squares(ctrl.pos(step) - ctrl.ref_pos[:, step])
            + w_vel * cp.sum_squares(ctrl.vel(step) - ctrl.ref_vel[:, step]))


def input_cost(ctrl: "ControllerTemplate", step: int, w_u: float):
    return w_u * cp.sum_squares(ctrl.u[:, step])

# stay inside arena
def bounds_constraint(lo, hi):
    def rule(ctrl: "ControllerTemplate", step: int):
        return [ctrl.pos(step) <= hi, ctrl.pos(step) >= lo]
    return rule


def apply(
    ctrl: "ControllerTemplate",
    traj,                       # the global trajectory: traj.pos(t), traj.vel(t) (planning/trajectory.py)
    bounds,                     # arena [[min xyz], [max xyz]] (world.bounds)
    w_pos: float = 10.0,        # same weights as basic_target.py
    w_vel: float = 1.0,
    w_u: float = 0.1,
) -> None:
    N = ctrl.horizon
    lo, hi = np.asarray(bounds[0], dtype=float), np.asarray(bounds[1], dtype=float)
    # empty slots for target pos and speed
    ctrl.ref_pos = cp.Parameter((3, N + 1))
    ctrl.ref_vel = cp.Parameter((3, N + 1))
    ctrl.ref_time = 0.0
    steps = np.arange(N + 1)

    def update(ctrl):
        times = ctrl.ref_time + ctrl.dt * steps
        # where traj will be at each timestep
        p_ref = np.array([traj.pos(t) for t in times]).T  # (3, N+1)
        # same for speed
        v_ref = np.array([traj.vel(t) for t in times]).T
        # put values in the slots
        ctrl.ref_pos.value, ctrl.ref_vel.value = p_ref, v_ref
        ctrl.xtarget.value = p_ref[:, 0]  # for logging: the reference of step 0
    
    # update thru hook
    before_each_solve(ctrl, update) # first, runs before corridor
    
    ctrl.add_constraint(bounds_constraint(lo, hi), steps=range(0, N))
    ctrl.add_cost(lambda c, k: tracking_cost(c, k, w_pos, w_vel), steps=range(0, N + 1))
    ctrl.add_cost(lambda c, k: input_cost(c, k, w_u), steps=range(0, N))
