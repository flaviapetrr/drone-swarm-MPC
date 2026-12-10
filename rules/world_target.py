from typing import TYPE_CHECKING

import numpy as np

# Same costs as basic_target, only the position bounds change
from rules.basic_target import distance_cost, input_cost, velocity_cost

# Same as rules/basic_target.py, but the hard position bounds come from the world
# (arena box world.bounds) instead of the fixed [-20, 20] x [-10, 10] x [-20, 20] box,
# which our arena (x up to 36 m) does not fit in.

if TYPE_CHECKING:
    from src.mpc_template import ControllerTemplate
    from world_generation.world import World


def world_position_bounds(lo: np.ndarray, hi: np.ndarray):
    """Rule (ctrl, step) -> constraints that keep the position inside [lo, hi]."""

    def rule(ctrl: "ControllerTemplate", step: int):
        return [
            ctrl.pos(step) <= hi,
            ctrl.pos(step) >= lo,
        ]

    return rule


def apply(ctrl: "ControllerTemplate", world: "World") -> None:
    lo, hi = np.asarray(world.bounds, dtype=float)

    # Hard position limits at steps 0..horizon-1 (as in basic_target)
    ctrl.add_constraint(world_position_bounds(lo, hi), steps=range(0, ctrl.horizon))

    ctrl.add_cost(velocity_cost, steps=range(0, ctrl.horizon + 1))
    ctrl.add_cost(distance_cost, steps=range(0, ctrl.horizon + 1))
    ctrl.add_cost(input_cost, steps=range(0, ctrl.horizon))
