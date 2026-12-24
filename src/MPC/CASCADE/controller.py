from collections.abc import Callable, Iterable, Sequence

from gym_pybullet_drones.control.BaseControl import BaseControl
from gym_pybullet_drones.utils.enums import DroneModel
from gym_pybullet_drones.control.DSLPIDControl import DSLPIDControl

import cvxpy as cp
import numpy as np

from src.MPC.CASCADE.core_rules import apply_core_rules
from src.mpc_template import (
    DynamicsTemplate,
    ControllerTemplate,
    ConstraintRule,
    CostRule,
)


class DoubleIntegratorDynamics(DynamicsTemplate):
    """Double integrator model with state [pos, vel]."""

    def __init__(self, dt: float, dtype=np.float64):
        """
        Building block matrices
        """
        z33 = np.zeros((3, 3), dtype=dtype)
        i33 = np.eye(3, dtype=dtype)

        """
        Discrete state matrices
        """
        self.A_d = np.block([[i33, dt * i33], [z33, i33]])

        self.B_d = np.block([[0.5 * dt**2 * i33], [dt * i33]])

        self.dt = dt

    def next_x(self, x, u):
        return self.A_d @ x + self.B_d @ u


class CascadeController(BaseControl, ControllerTemplate):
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

        """
        Drone Dynamics
        """
        self.dynamics = DoubleIntegratorDynamics(dt=dt)
        if horizon < 1:
            raise ValueError("horizon must be at least 1")

        """
        Cascaded Controller Construction
        """
        # Cascaded PID contoller
        self._pid = DSLPIDControl(drone_model=drone_model)
        self._mass = self._getURDFParameter("m")  # [kg]

        """
        Controller Properties
        """
        self.horizon = int(horizon)
        self.a_max = float(a_max)
        self.v_max = float(v_max)
        # Because the PID operates at a higher frequency, we compute how many cycles of PID control are equal to a single MPC control
        self._pid_steps_per_mpc = None
        self.dt = float(dt)

        """
        Controller Variables/Parameters
        """
        # [position, velocity]
        self._x = cp.Variable((6, self.horizon + 1))
        # [acceleration]
        self._u = cp.Variable((3, self.horizon))
        # Initial Position
        self.x0 = cp.Parameter(6)
        # Target State (position)
        self.xtarget = cp.Parameter(3)
        # Target State (velocity)
        self.vtarget = cp.Parameter(3)
        # Slack Variables
        self._slacks: dict[str, cp.Variable] = {}

        self._x_pred = None
        self._u_pred = None

        ControllerTemplate.__init__(self)
        self.reset()

    def reset(self):
        super().reset()

    def computeControlFromState(
        self,
        control_timestep,
        state,
        iteration,
        target_pos: np.ndarray,
        target_rpy=np.zeros(3),
        target_vel=np.zeros(3),
        target_rpy_rates=np.zeros(3),
    ):

        # Unpack the state coming from the API
        cur_pos, cur_vel = self._unpack_state(state)

        # Set the variable
        self.x0.value = np.concatenate(
            [
                np.asarray(cur_pos, dtype=float).reshape(3),
                np.asarray(cur_vel, dtype=float).reshape(3),
            ]
        )

        self.xtarget.value = target_pos

        self.vtarget.value = target_vel

        """
        MPC trajectory planning
        """
        if self._pid_steps_per_mpc is None:
            self._pid_steps_per_mpc = max(1, round(self.dt / control_timestep))

        inner_pid_step = iteration % self._pid_steps_per_mpc
        if inner_pid_step == 0 or self._x_pred is None:
            self.computeTrajectory(control_timestep, *self._unpack_state(state))

        """
        PID control
        """
        assert self._x_pred is not None
        # Compute the intermediate target for the PID
        alpha = (inner_pid_step + 1) / self._pid_steps_per_mpc
        pid_target_pos = (1.0 - alpha) * self._x_pred[0:3, 0] + alpha * self._x_pred[
            0:3, 1
        ]
        pid_target_vel = (1.0 - alpha) * self._x_pred[3:6, 0] + alpha * self._x_pred[
            3:6, 1
        ]
        # Acceleration feedforward. The PID has no input for the planned acceleration, so without
        # this it only accelerates after a velocity error has built up and lags in every bend. Its
        # force is ... + D (v_target - v), so adding m a / D to v_target adds exactly m a.
        pid_target_vel = pid_target_vel + self._mass * self._u_pred[:, 0] / self._pid.D_COEFF_FOR

        return self._pid.computeControlFromState(
            control_timestep=control_timestep,
            state=state,
            target_pos=pid_target_pos,
            target_vel=pid_target_vel,
        )

    def computeTrajectory(self, control_timestep, cur_pos, cur_vel):
        if self.problem is None:
            self._apply_rules()
            self.problem = cp.Problem(cp.Minimize(self.cost), self.constraints)

        assert self.problem is not None

        self.problem.solve(solver=cp.OSQP, warm_start=True)

        if self.problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
            raise RuntimeError(f"MPC solve failed: {self.problem.status}")
        if self.x.value is None or self.u.value is None:
            raise RuntimeError("MPC solver returned no solution")

        # Cartesian predicted position
        self.predicted_positions = np.array(self.x.value[0:3, :], copy=True)

        self._x_pred = np.array(self.x.value, copy=True)
        self._u_pred = np.array(self.u.value, copy=True)

    def _add_core_constraints(self):
        apply_core_rules(self, motion_limits=(self.v_max, self.a_max))

    def _unpack_state(self, state):
        # BaseAviary state: pos[0:3], quaternion[3:7], rpy[7:10],
        # velocity[10:13], angular velocity[13:16], motor RPM[16:20].
        return state[0:3], state[10:13]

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
