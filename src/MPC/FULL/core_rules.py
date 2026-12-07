from typing import TYPE_CHECKING

import numpy as np
import cvxpy as cp

if TYPE_CHECKING:
    from src.MPC.FULL.controller import FullMPCController


def motor_force_bounds(ctrl: "FullMPCController", k: int):
    f = ctrl.HOVER_FORCE_PER_MOTOR + ctrl.MOTOR_FORCE_FROM_WRENCH @ cp.multiply(
        ctrl.u[:, k], ctrl.dynamics.u_scale
    )
    return [f >= ctrl.MIN_MOTOR_FORCE, f <= ctrl.MAX_MOTOR_FORCE]


"""
Strictly for contraints and costs that are universally shared between all controllers.
For seperate rule sets, please create a new rule set under the rules/ folder
"""


def initial_condition_constraint(
    ctrl: "FullMPCController",
    step: int,
):
    assert ctrl.x0.value.shape == ctrl.x[:, step].shape
    return ctrl.x[:, step] == ctrl.x0


def dynamics_constraint(ctrl: "FullMPCController", step: int):
    return [
        ctrl._x[:, step + 1] == ctrl.dynamics.next_x(ctrl.x[:, step], ctrl.u[:, step])
    ]


def apply_core_rules(
    ctrl: "FullMPCController",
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

    ctrl.add_constraint(motor_force_bounds, steps=range(0, ctrl.horizon))
