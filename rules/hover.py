from typing import TYPE_CHECKING

import numpy as np
import cvxpy as cp

if TYPE_CHECKING:
    from src.mpc_template import ControllerTemplate


def position_bounds(
    ctrl: "ControllerTemplate",
    step: int,
    pos_min: np.ndarray,
    pos_max: np.ndarray,
):
    return [
        ctrl.pos(step) <= pos_max,
        ctrl.pos(step) >= pos_min,
    ]


def distance_cost(
    ctrl: "ControllerTemplate", step: int, target_pos: np.ndarray, weight: float
):
    return weight * cp.sum_squares(ctrl.pos(step) - target_pos)


def velocity_cost(ctrl: "ControllerTemplate", step: int, weight: float):
    return weight * cp.sum_squares(ctrl.vel(step))


def input_cost(ctrl: "ControllerTemplate", step: int, weight: float):
    return weight * cp.sum_squares(ctrl.u[:, step])


def apply(
    ctrl: "ControllerTemplate",
    target_pos: np.ndarray,
    horizon: int,
    pos_min: np.ndarray,
    pos_max: np.ndarray,
    pos_weight: float,
    vel_weight: float,
    input_weight: float,
) -> None:
    ctrl.add_constraint(
        lambda c, k: position_bounds(c, k, pos_min=pos_min, pos_max=pos_max),
        steps=range(1, horizon + 1),
    )
    ctrl.add_cost(
        lambda c, k: distance_cost(c, k, target_pos=target_pos, weight=pos_weight),
        steps=range(0, horizon + 1),
    )
    ctrl.add_cost(
        lambda c, k: velocity_cost(c, k, weight=vel_weight),
        steps=range(0, horizon + 1),
    )
    ctrl.add_cost(
        lambda c, k: input_cost(c, k, weight=input_weight),
        steps=range(0, horizon),
    )
