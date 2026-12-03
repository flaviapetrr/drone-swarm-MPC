from typing import TYPE_CHECKING

import numpy as np
import cvxpy as cp

# IMPORTANT
# The MPC has some basic constraints already in place. These are:
# - Initial Conditions constraint (x[0] = x_init = state_O)
# - Dynamics constraint (x[k+1] = Ax[k] + Bu[k])
# - Controller input constraints (basically the rpm is capped at a minimum and maximum)
#
# This means YOU DO NOT NEED TO IMPLEMENT THEM, if you need to change something lmk

if TYPE_CHECKING:
    from src.MPC.cascade_controller import CascadeController

XI_MAX = 0.15  # rad, roughly 17 degrees of tilt on the perturbation state


# Simple bounding box for our drone
# EVERY FUNCTION MUST HAVE ctrl and step as arguments
def position_bounds(ctrl: "CascadeController", step: int):
    return [
        ctrl.pos(step) <= np.array([20.0, 10.0, 20.0]),
        ctrl.pos(step) >= np.array([-20.0, -10.0, -20.0]),
    ]


def tilt_bounds(ctrl: "CascadeController", step: int):
    xi = ctrl.quat(step)[0:2]  # [xi1, xi2] = [q_x, q_y]
    eps = ctrl.slack("tilt", step)
    return [
        xi <= XI_MAX + eps,
        xi >= -XI_MAX - eps,
    ]


def tilt_penalty(ctrl: "CascadeController", step: int, weights: np.ndarray):
    eps = ctrl.slack("tilt", step)
    return cp.sum_squares(cp.multiply(weights, eps))


def input_cost(ctrl: "CascadeController", step: int, weight: float = 0.2):
    return weight * cp.sum_squares(ctrl.u[:, step])


# A distance
def distance_cost(
    ctrl: "CascadeController", step: int, target_pos: np.ndarray, weight: float = 1.0
):
    return weight * cp.sum_squares(ctrl.pos(step) - target_pos)


def velocity_cost(ctrl: "CascadeController", step: int, weight: float = 1.0):
    return weight * cp.sum_squares(ctrl.vel(step))


def apply(ctrl: "CascadeController", target_pos: np.ndarray, horizon: int) -> None:
    LAMBDA_1 = 500.0  # penalty on roll perturbation slack
    LAMBDA_2 = 500.0  # penalty on pitch perturbation slack
    tilt_weights = np.array([LAMBDA_1, LAMBDA_2])

    # Slack block must exist before any rule uses it
    ctrl.add_slack("tilt", size=2)

    # Hard position limits at steps 0..horizon-1
    ctrl.add_constraint(position_bounds, steps=range(0, horizon))

    # Soft tilt limits at steps 1..horizon (the report indexes k from 1 to N)
    ctrl.add_constraint(tilt_bounds, steps=range(1, horizon + 1))

    ctrl.add_cost(velocity_cost, steps=range(0, horizon + 1))

    # Slack penalty in the cost
    ctrl.add_cost(
        lambda c, k: tilt_penalty(c, k, tilt_weights),
        steps=range(1, horizon + 1),
    )

    # Tracking and effort, unchanged
    ctrl.add_cost(
        lambda c, k: distance_cost(c, k, target_pos=target_pos),
        steps=range(0, horizon + 1),
    )
    ctrl.add_cost(input_cost, steps=range(0, horizon))
