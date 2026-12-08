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
    from src.MPC.DISTRIBUTED.controller import DistributedMPCController


def average_distance_neighbours_constraints(
    ctrl: "DistributedMPCController", step: int
):
    X_i = ctrl.next_Z_vi(ctrl.x, ctrl.u)

    return [(X_i - neigh) / ctrl.H_p]
