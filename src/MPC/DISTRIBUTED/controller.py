from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, astuple

from src.MPC.DISTRIBUTED.core_rules import apply_core_rules
from gym_pybullet_drones.control.BaseControl import BaseControl
from gym_pybullet_drones.utils.enums import DroneModel

import cvxpy as cp
import numpy as np
from scipy.linalg import expm


from src.mpc_template import (
    DynamicsTemplate,
    ControllerTemplate,
    ConstraintRule,
    CostRule,
)


class DistributedMPCDynamics(DynamicsTemplate):
    """Linearized model with state [pos, q_xyz, vel, pqr]."""

    def __init__(
        self,
        Ixx: float,
        Iyy: float,
        Izz: float,
        mass: float,
        H_p: int,
        H_u: int,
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
        self.H_u = H_u
        self.H_p = H_p

        """
        Discretize the state matrices
        """
        self.A_d, self.B_d = self.discretize()

        """
        Offset parameters
        """
        self._d = None
        self._d_tilde = None

        """
        State-Position matrix
        """
        self.C_p = np.hstack([np.eye(3), np.zeros((3, 9))])

        """
        Stacked predicition matrices
        """
        A_powers = []
        A_curr = np.eye(self.A_d.shape[0], dtype=dtype)
        for _ in range(H_p):
            A_curr = A_curr @ self.A_d
            A_powers.append(A_curr)
        self.P_X = np.vstack(A_powers)  # shape: (12 * H_p, 12)
        self.P_U = self.build_P_U(H_p, H_u)

        """
        Projected predicition matrices
        """
        C_p_stacked = np.kron(np.eye(H_p, dtype=dtype), self.C_p)
        self.C_p_stacked = C_p_stacked
        self.P_X_hat = C_p_stacked @ self.P_X
        self.P_U_hat = C_p_stacked @ self.P_U

    def get_curr_zi(self, x: np.ndarray) -> np.ndarray:
        assert self._d is not None, "Please set the offset distance with set_offset"
        return x.reshape(12) - self._d_tilde.reshape(12)

    def next_x(self, x, u):
        """
        Steps forward in the dynamics, computing k+1 from k

        x - state at k
        u - input at k
        """
        return self.A_d @ x + self.B_d @ u

    def next_X_pred_i(self, x, u):
        """
        Computes the predicted X matrix (k+1, k+H_u)

        x - state at k
        u - input at k

        Returns:
        Matrix X
        """

        return self.P_X @ x + self.P_U @ u

    def next_Z_vi(self, x, u_stacked):
        """
        Computes the predicted offseted state matrix Z (k+1, k+H_u)
        Note: It fitst computes the new horizon dynamics for the position only
        """

        predicted_positions = self.C_p_stacked @ self.next_X_pred_i(x, u_stacked)

        return predicted_positions

    def predict_neighbour_positions(self, state_j, last_u_j, dynamics_j):
        """Predicted real positions of neighbour j, shape (3*H_p,)."""
        assumed_U_j = np.tile(np.asarray(last_u_j).reshape(4), self.H_u).reshape(
            -1, 1
        )
        return (
            dynamics_j.C_p_stacked
            @ (dynamics_j.P_X @ state_j.reshape(12, 1) + dynamics_j.P_U @ assumed_U_j)
        ).reshape(-1)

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

    def build_P_U(self, Hp, Hu):
        """
        Constructs the MPC prediction matrix P_U of shape (Hp * n, Hu * m).

        Parameters:
        Hp : int, prediction horizon
        Hu : int, control horizon (Hu <= Hp)
        """

        A = self.A_d
        B = self.B_d

        n, m = B.shape
        P_U = np.zeros((Hp * n, Hu * m), dtype=np.result_type(A, B))

        # 1. Precompute [B, A@B, A^2@B, ..., A^(Hp-1)@B] iteratively
        AB_powers = [B]
        for _ in range(1, Hp):
            AB_powers.append(A @ AB_powers[-1])

        # 2. Fill the first (Hu - 1) block columns (lower block-Toeplitz)
        for col in range(Hu - 1):
            for row in range(col, Hp):
                P_U[row * n : (row + 1) * n, col * m : (col + 1) * m] = AB_powers[
                    row - col
                ]

        # 3. Fill the last block column (col = Hu - 1) with cumulative sums
        last_col = Hu - 1
        running_sum = np.zeros((n, m), dtype=P_U.dtype)
        for row in range(last_col, Hp):
            running_sum = running_sum + AB_powers[row - last_col]
            P_U[row * n : (row + 1) * n, last_col * m : (last_col + 1) * m] = (
                running_sum
            )

        return P_U


@dataclass
class DistributedDataBundle:
    state: np.ndarray
    previous_u: np.ndarray
    dynamics: DistributedMPCDynamics

    def __iter__(self):
        return iter(astuple(self))


class DistributedMPCController(BaseControl, ControllerTemplate):
    """MPC controller returning four motor RPMs for one drone."""

    def __init__(
        self,
        drone_model: DroneModel,
        H_p: int,
        H_u: int,
        comms_limit: float,
        safety_limit: float,
        g: float = 9.8,
        dt: float = 0.1,
        min_rpm: float = 0.0,
        max_rpm: float = 0.0,
        hover_rpm: float = 0.0,
        consensus_weight: float = 20.0,
    ) -> None:
        super().__init__(drone_model=drone_model, g=g)

        if min(H_p, H_u) < 1:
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
        self.dynamics = DistributedMPCDynamics(
            Ixx=Ixx, Iyy=Iyy, Izz=Izz, mass=mass, g=g, dt=dt, H_p=H_p, H_u=H_u
        )

        """
        Controller Properties
        """

        self.H_p = H_p
        self.H_u = H_u
        self.dt = float(dt)
        self.D = safety_limit
        self.E = comms_limit
        self.consensus_weight = float(consensus_weight)

        """
        Controller Variables/Parameters
        """

        # [position, q_xyz, velocity, pqr].
        self._x = cp.Variable((12, self.H_p + 1))
        # [delta_thrust, roll_torque, pitch_torque, yaw_torque]
        self._u = cp.Variable((4, self.H_u))
        self._u_prev_i = np.zeros(4)
        # Initial state
        self.x0 = cp.Parameter(12)
        # Target State (position)
        self.xtarget = cp.Parameter(3)

        # self.neighbor_z_sum = cp.Parameter((3, self.H_p), value=np.zeros((3, self.H_p)))

        """
        Copy the template stuff
        """

        ControllerTemplate.__init__(self)

        """
        Distributed Control
        """

        self.neighbours: dict[int, DistributedDataBundle] = {}
        self.n_neighbours = cp.Parameter(nonneg=True, value=0.0)
        self.neighbour_z_sum = cp.Parameter(
            (3, self.H_p), value=np.zeros((3, self.H_p))
        )
        self.neighbour_z_sum_scaled = cp.Parameter(
            (3, self.H_p), value=np.zeros((3, self.H_p))
        )
        self.consensus_scale = cp.Parameter(
            nonneg=True,
            value=0.0,
        )

        # Last API thing
        self.reset()

    def reset(self):
        super().reset()

        if hasattr(self, "problem"):
            self.problem = None

        if not hasattr(self, "neighbours"):
            return

        self.neighbours.clear()
        self.neighbour_z_sum.value = np.zeros((3, self.H_p))
        self.neighbour_z_sum_scaled.value = np.zeros((3, self.H_p))
        self.n_neighbours.value = 0.0
        self.consensus_scale.value = 0.0
        self.predicted_positions = None

    def computeControlFromState(
        self,
        control_timestep,
        state,
        target_pos: np.ndarray,
        target_rpy=np.zeros(3),
        target_vel=np.zeros(3),
        target_rpy_rates=np.zeros(3),
    ):
        assert (
            self.dynamics._d is not None
        ), "Please call set_offset before computing the control"

        # Unpack the state coming from the API
        cur_pos, cur_quat, cur_vel, cur_ang_vel = unpack_state(state)

        # Compute the virtual position
        x = np.concatenate(
            [
                np.asarray(cur_pos, dtype=float).reshape(3),
                np.asarray(cur_quat, dtype=float).reshape(3),
                np.asarray(cur_vel, dtype=float).reshape(3),
                np.asarray(cur_ang_vel, dtype=float).reshape(3),
            ]
        )

        self.x0.value = x
        # Set the target
        self.xtarget.value = target_pos

        return self.stepMPC(
            control_timestep,
        )

    def stepMPC(
        self,
        control_timestep,
    ):
        if not np.isclose(control_timestep, self.dt):
            raise ValueError(f"Expected dt={self.dt}, got {control_timestep}")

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

        self._u_prev_i = np.array(self.u[:, 0].value, copy=True)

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

    # Properties to protect important variables from being manually changed
    @property
    def x(self) -> cp.Variable:
        return self._x

    @property
    def u(self) -> cp.Variable:
        return self._u

    @property
    def horizon(self) -> int:
        return self.H_p

    @property
    def stacked_control(self) -> cp.Variable:
        """Stack u[:, k] as [u(k), u(k+1), ..., u(k+Hu-1)]"""
        return cp.hstack([self.u[:, k] for k in range(self.H_u)])

    # Named accessors for the various state stuff
    def pos(self, k: int) -> cp.Expression:
        return self._x[0:3, k]

    def quat(self, k: int) -> cp.Expression:
        return self._x[3:6, k]

    def vel(self, k: int) -> cp.Expression:
        return self._x[6:9, k]

    def ang_vel(self, k: int) -> cp.Expression:
        return self._x[9:12, k]

    def set_offset(self, distance_vec: np.ndarray):
        assert distance_vec.shape == (3, 1)

        self.dynamics._d = distance_vec
        self.dynamics._d_tilde = np.vstack([distance_vec, np.zeros((9, 1))])

    def update_neighbour_information(self, sliced_graph):
        self.neighbours = sliced_graph
        n = len(sliced_graph)
        self.n_neighbours.value = float(n)
        z_sum = np.zeros((3, self.H_p))
        for info in sliced_graph.values():
            p_j = self.dynamics.predict_neighbour_positions(
                info.state, info.previous_u, info.dynamics
            )
            z_j = p_j.reshape(self.H_p, 3).T - info.dynamics._d.reshape(
                3, 1
            )  # virtual position
            z_sum += z_j
        self.neighbour_z_sum.value = z_sum
        self.neighbour_z_sum_scaled.value = z_sum / (n + 1)
        self.consensus_scale.value = n / (n + 1)


def unpack_state(state):
    """
    BaseAviary state: pos[0:3], quaternion[3:7] (x, y, z, w), rpy[7:10],
    velocity[10:13], angular velocity[13:16], motor RPM[16:20].
    Model quaternion slot is the vector part q_xyz, i.e., state[3:6].
    """
    return state[0:3], state[3:6], state[10:13], state[13:16]
