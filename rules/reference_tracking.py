from collections.abc import Callable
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
# The controller's xtarget and vtarget are (3 x (N+1)) Parameters, filled before every solve.
#
# Other rules can reshape ctrl.xtarget before the solve (rules/corridor.py moves it toward the
# opening of a wall). The script must set ctrl.ref_time = t before every computeControlFromState.
#
# WAITING (`wait`): an obstacle that is not in the global plan costs time. If the reference goes on
# without the drone, the drone then chases a point that is already past the next bends and cuts them,
# through walls the MPC does not know. With wait = (slow, stop) the reference has its own clock,
# ctrl.ref_clock: it runs at normal speed while the drone is less than `slow` metres behind the
# reference point, slows down linearly and stands still from `stop` metres on. "Behind" is measured
# along the direction of the reference, so a detour to the side or up does not stop it.
# The path is the same, only its timing changes: the flight ends later than traj.T.
#
# Position bounds come from the world arena, as in rules/world_target.py.

# pos and speed costs
def tracking_cost(ctrl: "ControllerTemplate", step: int, w_pos: float, w_vel: float):
    return (w_pos * cp.sum_squares(ctrl.pos(step) - ctrl.xtarget[:, step])
            + w_vel * cp.sum_squares(ctrl.vel(step) - ctrl.vtarget[:, step]))


def input_cost(ctrl: "ControllerTemplate", step: int, w_u: float):
    return w_u * cp.sum_squares(ctrl.u[:, step])

# stay inside arena
def bounds_constraint(lo, hi):
    def rule(ctrl: "ControllerTemplate", step: int):
        return [ctrl.pos(step) <= hi, ctrl.pos(step) >= lo]
    return rule


def clock_rate(traj, clock, position, wait):
    """Speed of the reference clock, 0 (stands still) to 1 (normal), for the drone at `position`."""
    velocity = traj.vel(clock)
    speed = np.linalg.norm(velocity)
    if speed < 0.05:  # [m/s] the reference itself stands still: no direction to be behind along
        return 1.0
    behind = (traj.pos(clock) - position) @ velocity / speed
    slow, stop = wait
    return float(np.clip((stop - behind) / (stop - slow), 0.0, 1.0))


def apply(
    ctrl: "ControllerTemplate",
    traj=None,                  # the global trajectory: traj.pos(t), traj.vel(t) (planning/trajectory.py)
    bounds=None,                # arena [[min xyz], [max xyz]] (world.bounds)
    w_pos: float = 10.0,        # same weights as basic_target.py
    w_vel: float = 1.0,
    w_u: float = 0.1,
    wait: tuple[float, float] | None = None,   # [m] (slow, stop): the reference waits for the drone (see WAITING)
    *,
    target_source: Callable[["ControllerTemplate"], tuple[np.ndarray, np.ndarray]] | None = None,
) -> None:
    if target_source is not None:
        if not callable(target_source):
            raise TypeError("target_source must be callable.")
        if traj is not None or bounds is not None or wait is not None:
            raise ValueError("target_source cannot be combined with traj, bounds, or wait.")

        def update(ctrl):
            ctrl.xtarget.value, ctrl.vtarget.value = target_source(ctrl)

        before_each_solve(ctrl, update)
        return
    if traj is None or bounds is None:
        raise TypeError("apply() requires traj and bounds unless target_source is provided.")
    if wait is not None and not 0.0 <= wait[0] < wait[1]:
        raise ValueError("wait must be (slow, stop) with 0 <= slow < stop.")
    N = ctrl.horizon
    lo, hi = np.asarray(bounds[0], dtype=float), np.asarray(bounds[1], dtype=float)
    ctrl.ref_time = 0.0   # real time, set by the script
    ctrl.ref_clock = 0.0  # time at which the trajectory is read (= ref_time without `wait`)
    last_time = 0.0       # ref_time at the previous solve
    steps = np.arange(N + 1)

    def update(ctrl):
        nonlocal last_time
        if wait is None:
            ctrl.ref_clock = ctrl.ref_time
        else:
            ctrl.ref_clock += (ctrl.ref_time - last_time) * clock_rate(traj, ctrl.ref_clock, ctrl.x0.value[0:3], wait)
            last_time = ctrl.ref_time
        times = ctrl.ref_clock + ctrl.dt * steps
        # where traj will be at each timestep
        p_ref = np.array([traj.pos(t) for t in times]).T  # (3, N+1)
        # same for speed
        v_ref = np.array([traj.vel(t) for t in times]).T
        # Set the full target horizon; other rules can edit it in later hooks.
        ctrl.xtarget.value, ctrl.vtarget.value = p_ref, v_ref
    
    # update thru hook
    before_each_solve(ctrl, update) # first, runs before corridor
    
    ctrl.add_constraint(bounds_constraint(lo, hi), steps=range(0, N))
    ctrl.add_cost(lambda c, k: tracking_cost(c, k, w_pos, w_vel), steps=range(0, N + 1))
    ctrl.add_cost(lambda c, k: input_cost(c, k, w_u), steps=range(ctrl.control_horizon))
