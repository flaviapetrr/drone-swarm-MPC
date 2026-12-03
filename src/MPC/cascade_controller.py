from collections.abc import Callable, Iterable, Sequence
import time

from gym_pybullet_drones.control.BaseControl import BaseControl
from gym_pybullet_drones.utils.enums import DroneModel
from gym_pybullet_drones.control.DSLPIDControl import DSLPIDControl

import cvxpy as cp
import numpy as np

from src.MPC.core_rules import apply_core_rules

ConstraintRule = Callable[
    ["CascadeController", int], cp.Constraint | Sequence[cp.Constraint]
]

CostRule = Callable[["CascadeController", int], cp.Expression]


class DoubleIntegratorDynamics:
    """Double integrator model with state [pos, vel]."""

    def __init__(self, dt: float, dtype=np.float64):
        z33 = np.zeros((3, 3), dtype=dtype)
        i33 = np.eye(3, dtype=dtype)

        self.A_d = np.block([[i33, dt * i33], [z33, i33]])

        self.B_d = np.block([[0.5 * dt**2 * i33], [dt * i33]])

        self.dt = dt

    def next_x(self, x, u):
        return self.A_d @ x + self.B_d @ u


class CascadeController(BaseControl):
    """MPC for one drone. Plans position and velocity, acceleration is the input."""

    def __init__(
        self,
        drone_model: DroneModel,
        horizon: int,
        g: float = 9.8,
        dt: float = 0.1,
        a_max: float = 3.0,
        v_max: float = 2.0,
    ) -> None:
        super().__init__(drone_model=drone_model, g=g)

        if horizon < 1:
            raise ValueError("horizon must be at least 1")

        # Controller Properties
        self.horizon = int(horizon)
        self._pid_steps_per_mpc = None

        self.dt = float(dt)
        self.a_max = float(a_max)
        self.v_max = float(v_max)

        self.dynamics = DoubleIntegratorDynamics(dt=self.dt)

        # [position, velocity]
        self._x = cp.Variable((6, self.horizon + 1))
        # [acceleration]
        self._u = cp.Variable((3, self.horizon))
        # Initial Position
        self._x0 = cp.Parameter(6)

        self._problem: cp.Problem | None = None

        # Cascaded PID contoller
        self._pid = DSLPIDControl(drone_model=drone_model)

        # Constraints and Costs
        self._constraint_rules: list[tuple[ConstraintRule, list[int]]] = []
        self._cost_rules: list[tuple[CostRule, list[int]]] = []
        self._slacks: dict[str, cp.Variable] = {}

        self.reset()

    def reset(self):
        super().reset()

    def computeControlFromState(
        self,
        control_timestep,
        state,
        iteration,
        target_pos=None,
        target_rpy=np.zeros(3),
        target_vel=np.zeros(3),
        target_rpy_rates=np.zeros(3),
    ):
        if self._pid_steps_per_mpc is None:
            self._pid_steps_per_mpc = max(1, round(self.dt / control_timestep))

        inner_pid_step = iteration % self._pid_steps_per_mpc

        solve_time = 0.0
        if inner_pid_step == 0:
            solve_time = self.computeTrajectory(
                control_timestep, *self._unpack_state(state)
            )

        assert self._x_pred is not None

        alpha = (inner_pid_step + 1) / self._pid_steps_per_mpc
        target_pos = (1.0 - alpha) * self._x_pred[0:3, 0] + alpha * self._x_pred[0:3, 1]
        target_vel = (1.0 - alpha) * self._x_pred[3:6, 0] + alpha * self._x_pred[3:6, 1]

        return (
            self._pid.computeControlFromState(
                control_timestep=control_timestep,
                state=state,
                target_pos=target_pos,
                target_vel=target_vel,
            ),
            solve_time,
        )

    def computeTrajectory(self, control_timestep, cur_pos, cur_vel):
        t0 = time.time()
        if self._problem is None:
            self.cost: cp.Expression = cp.Constant(0.0)
            self.constraints: list[cp.Constraint] = []
            self._add_core_constraints()
            self._apply_rules()
            self._problem = cp.Problem(cp.Minimize(self.cost), self.constraints)

        self._x0.value = np.concatenate(
            [
                np.asarray(cur_pos, dtype=float).reshape(3),
                np.asarray(cur_vel, dtype=float).reshape(3),
            ]
        )

        self._x_pred = self.solveMPC()

        return time.time() - t0

    def solveMPC(self):
        assert self._problem is not None

        self._problem.solve(solver=cp.OSQP, warm_start=True, max_iter=5000)

        if self._problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
            raise RuntimeError(f"MPC solve failed: {self._problem.status}")
        if self.x.value is None or self.u.value is None:
            raise RuntimeError("MPC solver returned no solution")

        self.predicted_positions = np.array(self.x.value[0:3, :], copy=True)

        return np.array(self.x.value, copy=True)

    def _add_core_constraints(self):

        apply_core_rules(self, self._x0, self.v_max, self.a_max)

    def _unpack_state(self, state):
        # BaseAviary state: pos[0:3], quaternion[3:7], rpy[7:10],
        # velocity[10:13], angular velocity[13:16], motor RPM[16:20].
        return state[0:3], state[10:13]

    def _required_kwarg(self, kwargs, name):
        if name not in kwargs or kwargs[name] is None:
            raise ValueError(f"Missing required keyword argument: {name}")
        return kwargs[name]

    @property
    def x(self) -> cp.Variable:
        return self._x

    @property
    def u(self) -> cp.Variable:
        return self._u

    def pos(self, k: int) -> cp.Expression:
        return self._x[0:3, k]

    def vel(self, k: int) -> cp.Expression:
        return self._x[3:6, k]

    def add_constraint(self, rule: ConstraintRule, steps: Iterable[int]) -> None:
        steps = list(steps)
        self._check_steps(steps, max_k=self.horizon)
        self._constraint_rules.append((rule, steps))
        self._problem = None

    def add_cost(self, rule: CostRule, steps: Iterable[int]) -> None:
        steps = list(steps)
        self._check_steps(steps, max_k=self.horizon)
        self._cost_rules.append((rule, steps))
        self._problem = None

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
