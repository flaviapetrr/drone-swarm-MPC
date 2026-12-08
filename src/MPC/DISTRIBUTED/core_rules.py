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
    Computes the virual position of the controller (unique constraint)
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
    tgt = ctrl.xtarget
    return weight * cp.sum_squares(ctrl.pos(step) - tgt)


def vargas_cost(
    ctrl: "DistributedMPCController",
    step: int,
    lam: float = 20.0,
    gamma: float = 1000.0,
):
    cost = 0
    denom = ctrl.num_neighbors + 1.0

    # 1. Consensus tracking cost across prediction horizon (t = 1 ... H_p)
    for t in range(1, ctrl.H_p + 1):
        z_i_t = ctrl.pos(t)
        error_t = (ctrl.num_neighbors * z_i_t - ctrl.neighbor_z_sum[:, t - 1]) / denom
        cost += lam * cp.sum_squares(error_t)

    # 2. Control effort cost across control horizon (t = 0 ... H_u - 1)
    for t in range(ctrl.H_u):
        cost += gamma * cp.sum_squares(ctrl.u[:, t])

    return cost


# def vargas_cost(ctrl: "DistributedMPCController", step: int, l=0.01, gamma=0.01):
#     V = np.multiply(np.eye(ctrl.H_p), np.eye(3) * l)
#     TAU = np.multiply(np.eye(ctrl.H_u), np.eye(4) * gamma)
#     H_i = (
#         2
#         * (ctrl.dynamics.P_U_hat - ctrl.dynamics.S_i).T
#         @ V
#         @ (ctrl.dynamics.P_U_hat - ctrl.dynamics.S_i)
#         + 2 * TAU
#     )
#     f_i = 2
#         * (ctrl.dynamics.P_U_hat - ctrl.dynamics.S_i).T
#         @ V
#         @ (ctrl.dynamics.P_X_hat @ ctrl.dynamics.get_curr_x_vi(ctrl.x) - ctrl.dynamics.Q_i)
#
#     phi = 0.5 * ctrl.u.T @ H_i @ ctrl.u + f_i.T @ ctrl.u
#
#     #NOTE: We have excluded the g_i term
#     return phi


def apply_core_rules(
    ctrl: "DistributedMPCController",
    motion_limits: tuple[float, float] | None = None,
):
    ctrl.add_constraint(initial_condition_constraint, steps=[0])
    ctrl.add_constraint(dynamics_constraint, steps=range(0, ctrl.H_p))
    # Motor bounds only apply over the active control horizon H_u
    ctrl.add_constraint(motor_force_bounds, steps=range(0, ctrl.H_u))
    ctrl.add_cost(distance_cost, steps=range(0, ctrl.horizon))
    ctrl.add_cost(vargas_cost, steps=[0])
