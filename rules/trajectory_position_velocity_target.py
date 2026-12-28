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


# Default bounding box for our drone
def position_bounds(
    ctrl: "ControllerTemplate",
    step: int,
    low: np.ndarray,
    high: np.ndarray,
):
    return [
        ctrl.pos(step) <= high,
        ctrl.pos(step) >= low,
    ]


def input_cost(ctrl: "ControllerTemplate", step: int, weight: float = 0.1):
    return weight * cp.sum_squares(ctrl.u[:, step])


# A distance
def distance_cost(ctrl, step, weight=10.0):
    # We use the full trajectory tracking cost here (from step 0 to horizon)
    return weight * cp.sum_squares(ctrl.pos(step) - ctrl.xtarget[:, step])


def velocity_cost(ctrl, step, weight=1.0):
    # We use the full trajectory tracking cost here (from step 0 to horizon)
    return weight * cp.sum_squares(ctrl.vel(step) - ctrl.vtarget[:, step])


def apply(
    ctrl: "ControllerTemplate",
    low: tuple[float, float, float] = (-20.0, -10.0, -20.0),
    high: tuple[float, float, float] = (20.0, 10.0, 20.0),
) -> None:
    low, high = np.asarray(low, dtype=float), np.asarray(high, dtype=float)

    # Hard position limits at steps 0..horizon-1
    ctrl.add_constraint(
        lambda c, k: position_bounds(c, k, low, high),
        steps=range(0, ctrl.horizon),
    )

    ctrl.add_cost(input_cost, steps=range(0, ctrl.control_horizon))

    # Tracking and effort, unchanged
    ctrl.add_cost(
        distance_cost,
        steps=range(0, ctrl.horizon + 1),
    )
    ctrl.add_cost(
        velocity_cost,
        steps=range(0, ctrl.horizon + 1),
    )
    
