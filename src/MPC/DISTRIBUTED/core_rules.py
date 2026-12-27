from typing import TYPE_CHECKING

import numpy as np
import cvxpy as cp

if TYPE_CHECKING:
    from MPC.DISTRIBUTED.controller import DistributedMPCController


def motor_force_bounds(ctrl: "DistributedMPCController", k: int):
    f = ctrl.HOVER_FORCE_PER_MOTOR + ctrl.MOTOR_FORCE_FROM_WRENCH @ cp.multiply(
        ctrl.u[:, k], ctrl.dynamics.u_scale
    )
    return [f >= ctrl.MIN_MOTOR_FORCE, f <= ctrl.MAX_MOTOR_FORCE]


"""
Strictly for contraints and costs that are universally shared between all controllers.
For seperate rule sets, please create a new rule set under the rules/ folder
"""


def initial_condition_constraint(
    ctrl: "DistributedMPCController",
    step: int,
):
    """
    Pins the predicted state at ``step`` to the measured state x0.
    """
    assert ctrl.x0.value.shape == ctrl.x[:, step].shape
    return ctrl.x[:, step] == ctrl.x0


def dynamics_constraint(ctrl: "DistributedMPCController", step: int):
    # Clamp u index to H_u - 1 for steps between H_u and H_p
    u_idx = min(step, ctrl.H_u - 1)
    return [
        ctrl._x[:, step + 1] == ctrl.dynamics.next_x(ctrl.x[:, step], ctrl.u[:, u_idx])
    ]


def distance_cost(
    ctrl: "DistributedMPCController",
    step: int,
    weight: float = 10.0,
):
    """
    Error in the formations center to the destination
    """
    tgt = ctrl.xtarget[:, step + 1] + ctrl.offset_reference[:, step]
    return weight * cp.sum_squares(ctrl.pos(step + 1) - tgt)


def velocity_tracking_cost(ctrl, step, weight=1.0):
    return weight * cp.sum_squares(
        ctrl.vel(step + 1) - ctrl.vtarget[:, step + 1]
    )


def vargas_distance_cost(ctrl, step, lam=0.8):
    # consensus_scale is absorbed numerically into scaled_rotated_offset (kept
    # up to date by the controller), so the only param*variable term is
    # consensus_scale * pos and the expression stays DPP-compatible.
    error = (
        ctrl.consensus_scale * ctrl.pos(step + 1)
        - ctrl.neighbour_z_sum_scaled[:, step]
        - ctrl.scaled_rotated_offset[:, step]
    )
    return lam * cp.sum_squares(error)


def safety_distance_constraint(ctrl, step):
    return [
        plane[:3, step] @ ctrl.pos(step + 1) >= ctrl.D + plane[3, step]
        for plane in ctrl.safety_planes.values()
    ]


def vargas_energy_cost(ctrl, step, gamma=300.0, w=(1.0, 1.0, 1.0, 1.0)):
    w = np.asarray(w, dtype=float).reshape(4)
    return gamma * cp.sum_squares(cp.multiply(w, ctrl.u[:, step]))


def apply_core_rules(ctrl: "DistributedMPCController"):
    ctrl.add_constraint(initial_condition_constraint, steps=[0])
    ctrl.add_constraint(dynamics_constraint, steps=range(0, ctrl.H_p))
    # Motor bounds only apply over the active control horizon H_u
    ctrl.add_constraint(motor_force_bounds, steps=range(0, ctrl.H_u))
    ctrl.add_cost(distance_cost, steps=range(0, ctrl.H_p))
    ctrl.add_cost(velocity_tracking_cost, steps=range(0, ctrl.H_p))
    ctrl.add_cost(vargas_energy_cost, steps=range(0, ctrl.H_u))
    ctrl.add_cost(vargas_distance_cost, steps=range(0, ctrl.H_p))
    ctrl.add_constraint(safety_distance_constraint, steps=range(0, ctrl.H_p))
