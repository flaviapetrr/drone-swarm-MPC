from dataclasses import dataclass

from src.MPC.DISTRIBUTED.core_rules import apply_core_rules
from gym_pybullet_drones.control.BaseControl import BaseControl
from gym_pybullet_drones.utils.enums import DroneModel

import cvxpy as cp
import numpy as np
from scipy.linalg import expm

# Max change of the applied formation rotation per path step (~24 Hz control).
ROTATION_RATE_LIMIT = np.deg2rad(3.0)

# Below this |waypoint - centre| the chord direction is numerically
# meaningless: the creeping centre swings it wildly, so the arrival freeze
# keeps the last valid direction instead.
CHORD_MIN_DIR = 0.15

from src.mpc_template import (
    DynamicsTemplate,
    ControllerTemplate,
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
        Position projection of the stacked (H_p * 3) prediction vector
        """
        self.C_p_stacked = np.kron(np.eye(H_p, dtype=dtype), self.C_p)

    def next_x(self, x, u):
        """
        Steps forward in the dynamics, computing k+1 from k

        x - state at k
        u - input at k
        """
        return self.A_d @ x + self.B_d @ u

    def predict_neighbour_positions(self, state_j, last_u_j, dynamics_j):
        """Predicted real positions of neighbour j, shape (3*H_p,)."""
        last_u = np.asarray(last_u_j, dtype=float).reshape(4)
        assumed_U_j = np.zeros((dynamics_j.H_u, 4))
        assumed_U_j[0] = last_u
        assumed_U_j = assumed_U_j.reshape(-1, 1)
        x_pred = (
            dynamics_j.P_X @ np.asarray(state_j, dtype=float).reshape(12, 1)
            + dynamics_j.P_U @ assumed_U_j
        )
        return (dynamics_j.C_p_stacked @ x_pred).reshape(-1)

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


class DistributedMPCController(BaseControl, ControllerTemplate):
    """MPC controller returning four motor RPMs for one drone."""

    # Assign a list to record (centre_path[0], desired R_0, applied R_0) per
    # applied set_centre_path call; None (default) records nothing.
    trace = None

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
        self.velocity_tracking_weight = 0.0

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
        # Target position of center of formation (world frame)
        self.xtarget = cp.Parameter((3, self.H_p + 1))
        # Target velocity of center of formation (world frame)
        self.vtarget = cp.Parameter(
            (3, self.H_p + 1), value=np.zeros((3, self.H_p + 1))
        )
        # Offset rotations for each step of the horizon, shape (3, 3 * H_p)
        self.offset_rotations = cp.Parameter((3, 3 * self.H_p))
        # World-frame formation offset for each predicted position at k+1.
        self.offset_reference = cp.Parameter((3, self.H_p))

        """
        Copy the template stuff
        """

        ControllerTemplate.__init__(self)

        """
        Distributed Control
        """

        self.neighbours: dict[int, DistributedDataBundle] = {}
        self.safety_planes: dict[int, cp.Parameter] = {}
        self._neighbour_ids: frozenset[int] | None = None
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
        # consensus_scale * (R_k @ offset) folded into a single array Parameter
        # so vargas_distance_cost stays DPP-compatible and the update is bulk.
        self.scaled_rotated_offset = cp.Parameter(
            (3, self.H_p), value=np.zeros((3, self.H_p))
        )

        # Last API thing
        self.reset()

    def reset(self):
        super().reset()
        self._last_direction = None
        self._last_rotation = np.eye(3)
        # Accepted-input cache for set_centre_path's dedup guard.
        self._last_set = None

        if hasattr(self, "problem"):
            self.problem = None

        if not hasattr(self, "neighbours"):
            return

        self.neighbours.clear()
        self.safety_planes.clear()
        self._neighbour_ids = None
        self.neighbour_z_sum.value = np.zeros((3, self.H_p))
        self.neighbour_z_sum_scaled.value = np.zeros((3, self.H_p))
        self.consensus_scale.value = 0.0
        self.scaled_rotated_offset.value = np.zeros((3, self.H_p))
        self.predicted_positions = None

    def computeControlFromState(
        self,
        control_timestep,
        state,
        centre_path: np.ndarray,
        target_rpy=np.zeros(3),
        target_vel=np.zeros(3),
        target_rpy_rates=np.zeros(3),
        waypoint: np.ndarray | None = None,
    ):
        assert (
            self.dynamics._d is not None
        ), "Please call set_offset before computing the control"

        # Unpack the state coming from the API
        cur_pos, cur_quat, cur_vel, cur_ang_vel = unpack_state(state)

        # Assemble the 12-D model state [pos, q_xyz, vel, pqr]
        x = np.concatenate(
            [
                np.asarray(cur_pos, dtype=float).reshape(3),
                np.asarray(cur_quat, dtype=float).reshape(3),
                np.asarray(cur_vel, dtype=float).reshape(3),
                np.asarray(cur_ang_vel, dtype=float).reshape(3),
            ]
        )

        self.x0.value = x
        target_vel = np.asarray(target_vel, dtype=float)
        if target_vel.shape in ((3,), (3, 1)):
            self.vtarget.value = np.tile(
                target_vel.reshape(3, 1), (1, self.H_p + 1)
            )
        else:
            assert target_vel.shape == (3, self.H_p + 1), (
                "target_vel must be shape (3,) or (3, horizon + 1)"
            )
            self.vtarget.value = target_vel

        # set_centre_path's dedup guard makes the redundant re-set of an
        # already-accepted (path, waypoint) a cheap no-op.
        self.set_centre_path(centre_path, waypoint=waypoint)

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
            max_iter=20000,
        )
        if self.problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
            raise RuntimeError(f"MPC solve failed: {self.problem.status}")

        # Single read of each solution variable, then slice the locals.
        x_val = self._x.value
        u_val = self._u.value
        if u_val is None:
            raise RuntimeError("MPC solver returned no control solution")
        if x_val is None:
            raise RuntimeError("MPC solver returned no state prediction")

        # Shape: (3, horizon + 1)
        self.predicted_positions = x_val[0:3, :].copy()

        self._u_prev_i = u_val[:, 0].copy()

        return self._preprocessAction(u_val[:, 0])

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
    def control_horizon(self) -> int:
        return self.H_u

    @property
    def target(self) -> np.ndarray:
        """Immediate world-frame position reference for this drone."""
        if self.xtarget.value is None or self.offset_rotations.value is None:
            raise RuntimeError("Set the centre path before reading the target")
        return (
            self.xtarget.value[:, 1]
            + self.offset_reference.value[:, 0]
        )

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
        if self.offset_rotations.value is not None:
            rotations = self.offset_rotations.value.reshape(3, self.H_p, 3)
            self.offset_reference.value = np.einsum(
                "ahb,b->ah", rotations, self.offset
            )
            self._update_scaled_rotated_offset()

    @property
    def offset(self) -> np.ndarray:
        assert self.dynamics._d is not None, "Please set the offset with set_offset"
        return self.dynamics._d.reshape(3)

    def _update_scaled_rotated_offset(self):
        """Fold consensus_scale numerically into the rotated offset parameter."""
        scale = self.consensus_scale.value
        offset = self.offset
        rotations = self.offset_rotations.value.reshape(3, self.H_p, 3)
        self.scaled_rotated_offset.value = scale * np.einsum(
            "ahb,b->ah", rotations, offset
        )

    def set_centre_path(
        self,
        centre_path: np.ndarray,
        waypoint: np.ndarray | None = None,
        arrival_radius: float = 0.5,
    ):
        """Set a shared ``(H_p + 1, 3)`` centre path and its SO(3) rotations.

        When ``waypoint`` (the current leg target) is given and the formation
        centre is within ``arrival_radius`` of it, the desired rotation for the
        applied step R_0 is anchored on the leg (chord) direction instead of
        the blended segment direction, which near a waypoint follows the
        swarm's residual velocity and would keep the target ring sweeping
        after arrival. Re-setting the exact same (path, waypoint, radius) is a
        no-op: the rotation chain is stateful, and the redundant call a step
        makes must not advance the rate limiter a second time.
        """
        centre_path = np.asarray(centre_path, dtype=float)
        if centre_path.shape != (self.H_p + 1, 3):
            raise ValueError(f"centre_path must have shape ({self.H_p + 1}, 3)")
        if not np.all(np.isfinite(centre_path)):
            raise ValueError("centre_path must contain only finite values")
        if waypoint is not None:
            waypoint = np.asarray(waypoint, dtype=float).reshape(3)

        last_path, last_waypoint, last_arrival_radius = (
            self._last_set if self._last_set is not None else (None, None, None)
        )
        if (
            last_path is not None
            and np.array_equal(centre_path, last_path)
            and arrival_radius == last_arrival_radius
            and (waypoint is None) == (last_waypoint is None)
            and (waypoint is None or np.array_equal(waypoint, last_waypoint))
        ):
            return

        # Rotate the formation plane so its normal ez follows the 3D path
        # direction; zero-length segments reuse the last valid direction. The
        # applied rotation rate-limits toward the desired one so the target
        # offset cannot jump between control steps.
        directions = np.diff(centre_path, axis=0)
        norms = np.linalg.norm(directions, axis=1)
        valid = norms > 1e-12
        # Steps before the first valid segment reuse the direction cached by
        # the previous call (nan -> identity fallback when there is none).
        unit = np.full(
            (self.H_p, 3),
            np.nan if self._last_direction is None else self._last_direction,
        )
        if valid.any():
            first = int(np.flatnonzero(valid)[0])
            last = int(np.flatnonzero(valid)[-1])
            self._last_direction = directions[last] / norms[last]
            # Forward-fill: every step from the first valid segment onward
            # uses that segment direction, zero segments inherit the previous.
            carry = np.maximum.accumulate(np.where(valid, np.arange(self.H_p), first))
            unit[first:] = directions[carry[first:]] / norms[carry[first:]][:, None]
        # Arrival freeze (step 0 only, keeping rate limiting intact): inside
        # the arrival radius the chord direction replaces the blended one.
        # Near-singular chords (|g - centre| < CHORD_MIN_DIR) are ignored:
        # the creeping centre swings that direction wildly, so the filled
        # last-valid direction holds instead. No separate deviation test is
        # needed - when the blend already points along the chord this is a
        # no-op.
        if waypoint is not None:
            chord = waypoint - centre_path[0]
            chord_norm = np.linalg.norm(chord)
            if CHORD_MIN_DIR <= chord_norm <= arrival_radius:
                unit[0] = chord / chord_norm
        desired = _directions_to_rotations(unit)
        rotations = np.empty((3, 3, self.H_p))
        applied = self._last_rotation
        for step in range(self.H_p):
            applied = _rate_limited_rotation(applied, desired[step])
            rotations[:, :, step] = applied
        # Persist R_0 (not the chain end R_{H_p-1}) so the target shown to the
        # drone moves at most cap per control step; the horizon chain still
        # leads ahead toward the future directions.
        self._last_rotation = rotations[:, :, 0]

        self.xtarget.value = centre_path.T
        self.offset_rotations.value = np.moveaxis(rotations, 2, 1).reshape(
            3, 3 * self.H_p
        )
        self.offset_reference.value = np.einsum(
            "ahb,b->ah", np.moveaxis(rotations, 2, 1), self.offset
        )
        self._update_scaled_rotated_offset()
        self._last_set = (
            centre_path.copy(),
            None if waypoint is None else waypoint.copy(),
            arrival_radius,
        )
        if self.trace is not None:
            self.trace.append(
                (centre_path[0].copy(), desired[0].copy(), rotations[:, :, 0].copy())
            )

    def update_neighbour_information(self, sliced_graph, own_state, own_id):
        if own_id in sliced_graph:
            raise ValueError("sliced_graph must not contain the controller itself")
        if self.offset_rotations.value is None:
            raise RuntimeError("Set the centre path before updating neighbours")

        own_state = np.asarray(own_state, dtype=float)
        if own_state.shape != (12,):
            raise ValueError("own_state must have shape (12,)")

        neighbour_ids = frozenset(sliced_graph)
        if self._neighbour_ids is None:
            self._neighbour_ids = neighbour_ids
            self.safety_planes = {
                neighbour_id: cp.Parameter(
                    (4, self.H_p), value=np.zeros((4, self.H_p))
                )
                for neighbour_id in sliced_graph
            }
            self.problem = None
        elif neighbour_ids != self._neighbour_ids:
            raise ValueError("neighbour graph changed; call reset before changing it")

        self.neighbours = sliced_graph
        n = len(sliced_graph)
        rotations = self.offset_rotations.value.reshape(3, self.H_p, 3)
        z_sum = np.zeros((3, self.H_p))
        if self.predicted_positions is None:
            own_nominal = np.repeat(own_state[:3, None], self.H_p, axis=1)
        else:
            previous = self.predicted_positions
            own_nominal = np.column_stack((previous[:, 2:], previous[:, -1]))
            own_nominal += (own_state[:3] - previous[:, 1])[:, None]

        for neighbour_id, info in sliced_graph.items():
            p_j = self.dynamics.predict_neighbour_positions(
                info.state, info.previous_u, info.dynamics
            ).reshape(self.H_p, 3).T
            rotated_offset = np.einsum(
                "ahb,b->ah", rotations, info.dynamics._d.reshape(3)
            )
            z_sum += p_j - rotated_offset

            separation = own_nominal - p_j
            distances = np.linalg.norm(separation, axis=0)
            normals = np.zeros((3, self.H_p))
            normals[0] = 1.0 if own_id < neighbour_id else -1.0
            np.divide(
                separation,
                distances[None, :],
                out=normals,
                where=distances[None, :] > 1e-12,
            )
            self.safety_planes[neighbour_id].value = np.vstack(
                (normals, np.sum(normals * p_j, axis=0))
            )

        self.neighbour_z_sum.value = z_sum
        self.neighbour_z_sum_scaled.value = z_sum / (n + 1)
        self.consensus_scale.value = n / (n + 1)
        self._update_scaled_rotated_offset()


def _directions_to_rotations(directions: np.ndarray) -> np.ndarray:
    """Vectorized ez->direction rotations for unit rows; NaN rows -> identity."""
    out = np.tile(np.eye(3), (len(directions), 1, 1))
    finite = np.isfinite(directions).all(axis=1)
    d = directions[finite]
    if d.size == 0:
        return out
    cos_angle = np.clip(d[:, 2], -1.0, 1.0)
    v = np.cross(np.array([0.0, 0.0, 1.0]), d)
    v_cross = np.zeros((len(d), 3, 3))
    v_cross[:, 0, 1], v_cross[:, 0, 2] = -v[:, 2], v[:, 1]
    v_cross[:, 1, 0], v_cross[:, 1, 2] = v[:, 2], -v[:, 0]
    v_cross[:, 2, 0], v_cross[:, 2, 1] = -v[:, 1], v[:, 0]
    denom = np.where(np.abs(1.0 + cos_angle) > 1e-12, 1.0 + cos_angle, 1.0)
    rot = np.eye(3) + v_cross + np.matmul(v_cross, v_cross) / denom[:, None, None]
    rot[cos_angle > 1.0 - 1e-9] = np.eye(3)
    rot[cos_angle < -1.0 + 1e-9] = np.diag([1.0, -1.0, -1.0])
    out[finite] = rot
    return out


def _rate_limited_rotation(
    R_applied: np.ndarray, R_desired: np.ndarray
) -> np.ndarray:
    """Slerp R_applied toward R_desired along the shortest geodesic, capped at ROTATION_RATE_LIMIT."""
    R_rel = R_desired @ R_applied.T
    cos_theta = np.clip((np.trace(R_rel) - 1.0) / 2.0, -1.0, 1.0)
    theta = np.arccos(cos_theta)
    if theta <= ROTATION_RATE_LIMIT:
        return R_desired
    if theta > np.pi - 1e-7:
        # Near-180 deg relative rotation: the skew part degenerates, take the
        # axis as the eigenvector of (R_rel + I) / 2 with eigenvalue 1.
        _, eigvecs = np.linalg.eigh((R_rel + np.eye(3)) / 2.0)
        axis = eigvecs[:, -1]
    else:
        axis = np.array(
            [
                R_rel[2, 1] - R_rel[1, 2],
                R_rel[0, 2] - R_rel[2, 0],
                R_rel[1, 0] - R_rel[0, 1],
            ]
        )
        axis /= 2.0 * np.sin(theta)
    # Rodrigues step of ROTATION_RATE_LIMIT about `axis` (cheaper than scipy).
    x, y, z = axis
    K = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    step = np.eye(3) + np.sin(ROTATION_RATE_LIMIT) * K + (
        1.0 - np.cos(ROTATION_RATE_LIMIT)
    ) * (K @ K)
    return step @ R_applied


def unpack_state(state):
    """
    BaseAviary state: pos[0:3], quaternion[3:7] (x, y, z, w), rpy[7:10],
    velocity[10:13], angular velocity[13:16], motor RPM[16:20].
    Model quaternion slot is the vector part q_xyz, i.e., state[3:6].
    """
    return state[0:3], state[3:6], state[10:13], state[13:16]
