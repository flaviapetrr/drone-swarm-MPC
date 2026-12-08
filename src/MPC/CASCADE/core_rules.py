from typing import TYPE_CHECKING

import numpy as np
import cvxpy as cp

if TYPE_CHECKING:
    from src.MPC.CASCADE.controller import CascadeController


"""
Strictly for contraints and costs that are universally shared between all controller instances of class CascadeController.
For seperate rule sets, please create a new rule set under the rules/ folder, which can potentially be shared with other controllers
"""


def initial_condition_constraint(
    ctrl: "CascadeController",
    step: int,
):
    assert ctrl.x0.value.shape == ctrl.x[:, step].shape
    return ctrl.x[:, step] == ctrl.x0


def dynamics_constraint(ctrl: "CascadeController", step: int):
    return [
        ctrl._x[:, step + 1] == ctrl.dynamics.next_x(ctrl.x[:, step], ctrl.u[:, step])
    ]


def motion_limit_constraint(
    ctrl: "CascadeController", step: int, v_max: float, a_max: float
):
    return [
        ctrl.u[:, step] >= -a_max,
        ctrl.u[:, step] <= a_max,
        ctrl.vel(step + 1) <= v_max,
        ctrl.vel(step + 1) >= -v_max,
    ]


def apply_core_rules(
    ctrl: "CascadeController",
    motion_limits: tuple[float, float] | None = None,
):
    ctrl.add_constraint(
        initial_condition_constraint,
        steps=[0],
    )

    ctrl.add_constraint(
        dynamics_constraint,
        steps=range(0, ctrl.horizon),
    )

    if motion_limits is not None:
        v_max, a_max = motion_limits
        ctrl.add_constraint(
            lambda c, k: motion_limit_constraint(c, k, v_max, a_max),
            steps=range(0, ctrl.horizon),
        )
