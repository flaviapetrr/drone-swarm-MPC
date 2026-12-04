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
    from src.MPC.mpc_controller_soft import MPCController as SoftMPCController


# Simple bounding box for our drone
# EVERY FUNCTION MUST HAVE ctrl and step as arguments
def position_bounds(ctrl: "CascadeController" | "SoftMPCController", step: int):
    return [
        ctrl.pos(step) <= np.array([20.0, 10.0, 20.0]),
        ctrl.pos(step) >= np.array([-20.0, -10.0, -20.0]),
    ]


def input_cost(
    ctrl: "CascadeController" | "SoftMPCController", step: int, weight: float = 0.2
):
    return weight * cp.sum_squares(ctrl.u[:, step])


# A distance
def distance_cost(
    ctrl: "CascadeController" | "SoftMPCController",
    step: int,
    target_pos: np.ndarray,
    weight: float = 1.0,
):
    return weight * cp.sum_squares(ctrl.pos(step) - target_pos)


def velocity_cost(
    ctrl: "CascadeController" | "SoftMPCController", step: int, weight: float = 1.0
):
    return weight * cp.sum_squares(ctrl.vel(step))


def apply(
    ctrl: "CascadeController" | "SoftMPCController",
    target_pos: np.ndarray,
    horizon: int,
) -> None:
    # Hard position limits at steps 0..horizon-1
    ctrl.add_constraint(position_bounds, steps=range(0, horizon))

    ctrl.add_cost(velocity_cost, steps=range(0, horizon + 1))

    # Tracking and effort, unchanged
    ctrl.add_cost(
        lambda c, k: distance_cost(c, k, target_pos=target_pos),
        steps=range(0, horizon + 1),
    )
    ctrl.add_cost(input_cost, steps=range(0, horizon))
