from collections.abc import Callable, Iterable, Sequence

from src.mpc_template import DynamicsTemplate
from src.mpc_template import ControllerTemplate
from src.MPC.FULL.core_rules import apply_core_rules
from gym_pybullet_drones.control.BaseControl import BaseControl
from gym_pybullet_drones.utils.enums import DroneModel

import cvxpy as cp
import numpy as np
from scipy.linalg import expm


class FullMPCDynamics(DynamicsTemplate):
    """Linearized model with state [pos, q_xyz, vel, pqr]."""

    def __init__(
        self,
        Ixx: float,
        Iyy: float,
        Izz: float,
        mass: float,
        g: float = 9.81,
        dt: float = 0.01,
        dtype=np.float64,
    ) -> None:
        """
        Building block matrices
        """
        z33 = np.zeros((3, 3), dtype=dtype)
        z31 = np.zeros((3, 1), dtype=dtype)
        i33 = np.eye(3, dtype=dtype)
        e3 = np.array([[0.0], [0.0], [1.0]], dtype=dtype)

        J_inv = np.diag([1.0 / Ixx, 1.0 / Iyy, 1.0 / Izz]).astype(dtype)

        G = np.array(
            [
                [0.0, 2.0 * g, 0.0],
                [-2.0 * g, 0.0, 0.0],
                [0.0, 0.0, 0.0],
            ],
            dtype=dtype,
        )

        """
        Continuous state matrices
        """
        # position, q_xyz, velocity, pqr.
        self.A_c = np.block(
            [
                [z33, z33, i33, z33],
                [z33, z33, z33, 0.5 * i33],
                [z33, G, z33, z33],
                [z33, z33, z33, z33],
            ]
        )

        # delta_thrust, roll, pitch, yaw
        self.B_c = np.block(
            [
                [z31, z33],
                [z31, z33],
                [e3 / mass, z33],
                [z31, J_inv],
            ]
        )

        self.dt = dt
        self.u_scale = np.array([mass * g, 3e-3, 3e-3, 1e-3], dtype=dtype)

        """
        Discretize the state matrices
        """
        self.A_d, self.B_d = self.discretize()

    def next_x(self, x, u):
        return self.A_d @ x + self.B_d @ u

    def discretize(self):
        """Exact zero-order-hold discretisation of x' = A x + B (u_scale * u_tilde)."""
        n, m = self.B_c.shape
        E = expm(
            np.block(
                [[self.A_c, self.B_c @ np.diag(self.u_scale)], [np.zeros((m, n + m))]]
            )
            * self.dt
        )
        return E[:n, :n], E[:n, n:]  # Ad, Bd (acting on the scaled input)


class FullMPCController(BaseControl, ControllerTemplate):
    """MPC controller returning four motor RPMs for one drone."""

    def __init__(
        self,
        drone_model: DroneModel,
        horizon: int,
        g: float = 9.8,
        dt: float = 0.1,
        min_rpm: float = 0.0,
        max_rpm: float = 0.0,
        hover_rpm: float = 0.0,
    ) -> None:
        super().__init__(drone_model=drone_model, g=g)

        if horizon < 1:
            raise ValueError("horizon must be at least 1")
        if not (0.0 <= min_rpm < hover_rpm < max_rpm):
            raise ValueError(
                "Require 0 <= min_rpm < hover_rpm < max_rpm; "
                "pass the limits from the aviary."
            )

        """
        Drone Properties
        """

        arm = self._getURDFParameter("arm")
        assert arm is not None
        Ixx = self._getURDFParameter("ixx")
        assert Ixx is not None
        Iyy = self._getURDFParameter("iyy")
        assert Iyy is not None
        Izz = self._getURDFParameter("izz")
        assert Izz is not None
        mass = self._getURDFParameter("m")
        assert mass is not None

        self.MIN_RPM = float(min_rpm)
        self.MAX_RPM = float(max_rpm)
        self.HOVER_RPM = float(hover_rpm)

        """
        Drone Mixer Matrices
        """

        assert self.KF is not None and self.KM is not None

        yaw_force_ratio = self.KM / self.KF

        if self.DRONE_MODEL == DroneModel.CF2X:
            lever = arm / np.sqrt(2.0)
            # Rows map motor forces to [total thrust, roll_x, pitch_y, yaw_z].
            self.WRENCH_FROM_MOTOR_FORCE = np.array(
                [
                    [1.0, 1.0, 1.0, 1.0],
                    [-lever, -lever, lever, lever],
                    [-lever, lever, lever, -lever],
                    [
                        -yaw_force_ratio,
                        yaw_force_ratio,
                        -yaw_force_ratio,
                        yaw_force_ratio,
                    ],
                ]
            )
        else:
            raise ValueError(f"Unsupported drone model: {self.DRONE_MODEL}")

        self.MOTOR_FORCE_FROM_WRENCH = np.linalg.inv(self.WRENCH_FROM_MOTOR_FORCE)
        self.HOVER_FORCE_PER_MOTOR = self.KF * self.HOVER_RPM**2
        self.MIN_MOTOR_FORCE = self.KF * self.MIN_RPM**2
        self.MAX_MOTOR_FORCE = self.KF * self.MAX_RPM**2

        """
        Drone Dynamics
        """
        self.dynamics = FullMPCDynamics(
            Ixx=Ixx,
            Iyy=Iyy,
            Izz=Izz,
            mass=mass,
            g=g,
            dt=dt,
        )

        """
        Controller Properties
        """

        self.horizon = int(horizon)
        self.dt = float(dt)

        """
        Controller Variables/Parameters
        """

        # [position, q_xyz, velocity, pqr].
        self._x = cp.Variable((12, self.horizon + 1))
        # [delta_thrust, roll_torque, pitch_torque, yaw_torque]
        self._u = cp.Variable((4, self.horizon))
        # Initial state
        self.x0 = cp.Parameter(12)
        # Target State (position)
        self.xtarget = cp.Parameter((3, self.horizon + 1))
        # Target State (velocity)
        self.vtarget = cp.Parameter((3, self.horizon + 1))

        """
        Copy the template stuff
        """

        ControllerTemplate.__init__(self)

        # Last API thing
        self.reset()

    def reset(self):
        super().reset()

    def computeControlFromState(
        self,
        control_timestep,
        state,
        target_pos:np.ndarray,
        target_rpy:np.ndarray=np.zeros(3),
        target_vel:np.ndarray=np.zeros(3),
        target_rpy_rates:np.ndarray=np.zeros(3),
    ):

        # Unpack the state coming from the API
        cur_pos, cur_quat, cur_vel, cur_ang_vel = self._unpack_state(state)

        # Set the variable
        self.x0.value = np.concatenate(
            [
                np.asarray(cur_pos, dtype=float).reshape(3),
                np.asarray(cur_quat, dtype=float).reshape(3),
                np.asarray(cur_vel, dtype=float).reshape(3),
                np.asarray(cur_ang_vel, dtype=float).reshape(3),
            ]
        )

        # Single end point tracking - We only pass the end point velocity or position
        #   - Use self.xtarget[-1] and self.vtarget[-1] in the cost function
        # Continuous tracking - We pass the entire trajectory of positions and velocities across the horizon
        #   - Use self.xtarget and self.vtarget in the cost function
        if target_pos.shape == (3,) or target_pos.shape == (3, 1):
            self.xtarget.value = np.tile(np.reshape(target_pos, (3, 1)), self.horizon + 1)
        else:
            assert target_pos.shape == (3, self.horizon + 1), "target_pos must be shape (3,) or (3, horizon + 1)"
            self.xtarget.value = target_pos
        if target_vel.shape == (3,) or target_vel.shape == (3, 1):
            self.vtarget.value = np.tile(np.reshape(target_vel, (3, 1)), self.horizon + 1)
        else:
            assert target_vel.shape == (3, self.horizon + 1), "target_vel must be shape (3,) or (3, horizon + 1)"
            self.vtarget.value = target_vel

        return self.stepMPC(
            control_timestep,
        )

    def stepMPC(
        self,
        control_timestep,
    ):

        if self.problem is None:

            self._apply_rules()

            self.problem = cp.Problem(cp.Minimize(self.cost), self.constraints)

        self.problem.solve(
            solver=cp.OSQP,
            warm_start=True,
        )
        if self.problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
            raise RuntimeError(f"MPC solve failed: {self.problem.status}")
        if self.u[:, 0].value is None:
            raise RuntimeError("MPC solver returned no control solution")

        if self.x.value is None:
            raise RuntimeError("MPC solver returned no state prediction")

        # Shape: (3, horizon + 1)
        self.predicted_positions = np.array(self.x.value[0:3, :], copy=True)

        return self._preprocessAction(self.u[:, 0].value)

    def _preprocessAction(self, action):
        """Allocate [delta thrust, roll, pitch, yaw] and convert to RPM."""
        action = np.asarray(action, dtype=float).reshape(4)

        motor_force_delta = self.MOTOR_FORCE_FROM_WRENCH @ (
            action * self.dynamics.u_scale
        )
        motor_forces = self.HOVER_FORCE_PER_MOTOR + motor_force_delta
        motor_forces = np.clip(
            motor_forces,
            self.MIN_MOTOR_FORCE,
            self.MAX_MOTOR_FORCE,
        )
        return np.sqrt(motor_forces / self.KF)

    # Core constraints that every scenario relies on
    def _add_core_constraints(self):
        apply_core_rules(self)

    def _unpack_state(self, state):
        """
        BaseAviary state: pos[0:3], quaternion[3:7] (x, y, z, w), rpy[7:10],
        velocity[10:13], angular velocity[13:16], motor RPM[16:20].
        Model quaternion slot is the vector part q_xyz, i.e., state[3:6].
        """
        return state[0:3], state[3:6], state[10:13], state[13:16]

    # Properties to protect important variables from being manually changed
    @property
    def x(self) -> cp.Variable:
        return self._x

    @property
    def u(self) -> cp.Variable:
        return self._u

    # Named accessors for the various state stuff
    def pos(self, k: int) -> cp.Expression:
        return self._x[0:3, k]

    def quat(self, k: int) -> cp.Expression:
        return self._x[3:6, k]

    def vel(self, k: int) -> cp.Expression:
        return self._x[6:9, k]

    def ang_vel(self, k: int) -> cp.Expression:
        return self._x[9:12, k]
