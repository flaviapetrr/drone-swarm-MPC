"""Apply velocity changes to PyBullet bodies."""

import numpy as np
import pybullet as p


def apply_velocity_kick(
    client_id: int, body_id: int, delta_v: np.ndarray
) -> None:
    """Add a world-frame velocity change without changing angular velocity."""
    linear_velocity, angular_velocity = p.getBaseVelocity(
        body_id, physicsClientId=client_id
    )
    p.resetBaseVelocity(
        body_id,
        linearVelocity=(np.asarray(linear_velocity) + np.asarray(delta_v)).tolist(),
        angularVelocity=angular_velocity,
        physicsClientId=client_id,
    )
