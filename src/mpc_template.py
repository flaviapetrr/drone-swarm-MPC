from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Sequence

import cvxpy as cp
import numpy as np


class DynamicsTemplate(ABC):
    """Contract for a discrete-time dynamics model used by an MPC controller.

    Any class that uses this template must provide ``next_x(x, u)``. Additional
    model-specific fields are allowed.
    """

    @abstractmethod
    def next_x(self, x, u):
        """Return the next state for state ``x`` and input ``u``."""
        raise NotImplementedError


ConstraintRule = Callable[
    ["ControllerTemplate", int], cp.Constraint | Sequence[cp.Constraint]
]
CostRule = Callable[["ControllerTemplate", int], cp.Expression]


class ControllerTemplate(ABC):
    """Shared rule registration and active constraints for MPC controllers.

    Any controller using this template must provide ``_x`` and ``_u`` before
    and initialize implement the ``_add_core_constraints`` method.

    Concrete controllers remain
    responsible for their dynamics, costs, core constraints, and
    optimizer/problem lifecycle.

    A controller may expose additional fields (for example
    ``u_scale``); they are not universal requirements of this template.
    """

    def __init__(self):
        self.problem = None
        self.cost: cp.Expression = cp.Constant(0.0)
        self.constraints: list[cp.Constraint] = []
        # Slack Variables
        self._constraint_rules: list[tuple[ConstraintRule, list[int]]] = []
        self._cost_rules: list[tuple[CostRule, list[int]]] = []
        self._slacks: dict[str, cp.Variable] = {}

        self._add_core_constraints()

    @abstractmethod
    def _add_core_constraints(self):
        """
        Subclasses must implement this method for their core constraints
        """
        pass

    @property
    def x(self) -> cp.Variable:
        return self._x

    @property
    def u(self) -> cp.Variable:
        return self._u

    @property
    def horizon(self) -> int:
        return self._horizon

    @horizon.setter
    def horizon(self, value: int) -> None:
        self._horizon = value

    @property
    def control_horizon(self) -> int:
        return self._u.shape[1]

    def add_constraint(self, rule: ConstraintRule, steps: Iterable[int]) -> None:
        steps = list(steps)
        self._check_steps(steps, max_k=self.horizon)
        self._constraint_rules.append((rule, steps))
        self.problem = None

    def add_cost(self, rule: CostRule, steps: Iterable[int]) -> None:
        steps = list(steps)
        self._check_steps(steps, max_k=self.horizon)
        self._cost_rules.append((rule, steps))
        self.problem = None

    def add_slack(self, name: str, size: int) -> None:
        """Create a nonnegative slack block with one column per step (0..horizon)."""
        if name in self._slacks:
            raise ValueError(f"slack '{name}' already exists")
        self._slacks[name] = cp.Variable((size, self.horizon + 1), nonneg=True)

    def slack(self, name: str, k: int) -> cp.Expression:
        """Return the slack vector for step k."""
        return self._slacks[name][:, k]

    def _check_steps(self, steps: list[int], max_k: int) -> None:
        for k in steps:
            if not 0 <= k <= max_k:
                raise ValueError(f"step {k} is outside 0..{max_k}")

    def _apply_rules(self) -> None:
        self.cost = cp.Constant(0.0)
        self.constraints = []
        for rule, steps in self._constraint_rules:
            for k in steps:
                result = rule(self, k)
                items = [result] if isinstance(result, cp.Constraint) else list(result)
                for c in items:
                    if not c.variables():
                        raise ValueError(
                            f"constraint at step {k} has no decision variables"
                        )
                    self.constraints.append(c)
        for rule, steps in self._cost_rules:
            for k in steps:
                self.cost = self.cost + rule(self, k)
