from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:
    from src.mpc_template import ControllerTemplate

# Run a function just before EVERY MPC solve.
#
# The obstacle rules change the values of cp.Parameter's (where the wall is, which constraint
# each step gets) before each solve. The problem itself is built only once, so this is fast
# (CVXPY "DPP": https://www.cvxpy.org/tutorial/dpp/index.html).
#
# Works with any version of the controller: the solve method of THIS controller object is wrapped
# (computeTrajectory for CASCADE, stepMPC for FULL), so nothing in src/ has to be changed.

def before_each_solve(ctrl: "ControllerTemplate", fn: Callable[["ControllerTemplate"], None]) -> None:
    # looks the list of fcns already registered in this controller
    hooks = getattr(ctrl, "_before_each_solve", None)
    if hooks is None:  # first rule on this controller: wrap its solve method once
        # make empty list
        hooks = []
        # attach it to controller
        ctrl._before_each_solve = hooks
        # get controller solve method
        name = "computeTrajectory" if hasattr(ctrl, "computeTrajectory") else "stepMPC"
        # saving original method
        solve = getattr(ctrl, name)

        # make new function that first runs every registered fcn
        # filling the slots
        # then sole og solve
        def solve_with_hooks(*args, **kwargs):
            for hook in hooks:
                hook(ctrl)
            return solve(*args, **kwargs)

        # put new fcn in place of the controller's solve
        setattr(ctrl, name, solve_with_hooks)
    # add fn to the list
    hooks.append(fn)

