from typing import TYPE_CHECKING

import numpy as np
from MPC.mpc_controller_soft import MPCController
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
    from src.MPC.mpc_controller_soft import MPCController as SoftMPCController


XI_MAX = 0.15  # rad, roughly 17 degrees of tilt on the perturbation state


def tilt_bounds(ctrl: "SoftMPCController", step: int):
    xi = ctrl.quat(step)[0:2]  # [xi1, xi2] = [q_x, q_y]
    eps = ctrl.slack("tilt", step)
    return [
        xi <= XI_MAX + eps,
        xi >= -XI_MAX - eps,
    ]


def tilt_penalty(ctrl: "SoftMPCController", step: int, weights: np.ndarray):
    eps = ctrl.slack("tilt", step)
    return cp.sum_squares(cp.multiply(weights, eps))


def apply(ctrl: "SoftMPCController", target_pos: np.ndarray, horizon: int) -> None:
    LAMBDA_1 = 500.0  # penalty on roll perturbation slack
    LAMBDA_2 = 500.0  # penalty on pitch perturbation slack
    tilt_weights = np.array([LAMBDA_1, LAMBDA_2])

    # Slack block must exist before any rule uses it
    ctrl.add_slack("tilt", size=2)

    # Soft tilt limits at steps 1..horizon (the report indexes k from 1 to N)
    ctrl.add_constraint(tilt_bounds, steps=range(1, horizon + 1))

    # Slack penalty in the cost
    ctrl.add_cost(
        lambda c, k: tilt_penalty(c, k, tilt_weights),
        steps=range(1, horizon + 1),
    )
