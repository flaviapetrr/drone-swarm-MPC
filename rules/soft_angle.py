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
    from src.mpc_template import ControllerTemplate


XI_MAX = float(np.sin(np.deg2rad(15.0) / 2.0))


def tilt_bounds(ctrl: "ControllerTemplate", step: int):
    xi = ctrl.quat(step)[0:2]  # [xi1, xi2] = [q_x, q_y]
    eps = ctrl.slack("tilt", step)
    return [
        xi <= XI_MAX + eps,
        xi >= -XI_MAX - eps,
    ]


def tilt_penalty(
    ctrl: "ControllerTemplate",
    step: int,
    weights: np.ndarray,
    slack_step: int | None = None,
):
    eps = ctrl.slack("tilt", step if slack_step is None else slack_step)
    return cp.sum(cp.multiply(weights, cp.square(eps)))


def quat_cost(ctrl: "ControllerTemplate", step: int, weight: float = 1.0):
    return weight * cp.sum_squares(ctrl.quat(step))


def ang_vel_cost(ctrl: "ControllerTemplate", step: int, weight: float = 0.1):
    return weight * cp.sum_squares(ctrl.ang_vel(step))


def apply(ctrl: "ControllerTemplate") -> None:
    LAMBDA_1 = 10000.0  # penalty on roll perturbation slack
    LAMBDA_2 = 10000.0  # penalty on pitch perturbation slack
    tilt_weights = np.array([LAMBDA_1, LAMBDA_2])

    # Slack block must exist before any rule uses it
    ctrl.add_slack("tilt", size=2)

    # State k+1 is constrained with epsilon[:, k+1]; column 0 is unused.
    ctrl.add_constraint(tilt_bounds, steps=range(1, ctrl.horizon + 1))

    # Slack penalty in the cost
    ctrl.add_cost(
        lambda c, k: tilt_penalty(c, k, tilt_weights, slack_step=k + 1),
        steps=range(0, ctrl.horizon),
    )

    # ctrl.add_cost(quat_cost, steps=range(0, ctrl.horizon))
    #
    # ctrl.add_cost(ang_vel_cost, steps=range(0, ctrl.horizon))
