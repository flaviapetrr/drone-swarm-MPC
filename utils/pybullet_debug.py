"""Small, reusable PyBullet debug-drawing helpers."""

import numpy as np
import pybullet as p


def draw_safety_spheres(
    client_id: int,
    centers: np.ndarray | list,
    radius: float,
    body_ids: list[int],
) -> list[int]:
    """Draw translucent, collisionless spheres centered at ``centers``."""
    centers = np.asarray(centers, dtype=float)
    if centers.ndim != 2 or centers.shape[1] != 3:
        raise ValueError("centers must have shape (N, 3)")
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("radius must be finite and positive")

    while len(body_ids) > len(centers):
        p.removeBody(body_ids.pop(), physicsClientId=client_id)

    for index, center in enumerate(centers):
        if index < len(body_ids):
            p.resetBasePositionAndOrientation(
                body_ids[index],
                center.tolist(),
                [0.0, 0.0, 0.0, 1.0],
                physicsClientId=client_id,
            )
        else:
            # shortcut: body radii stay fixed; remove/recreate bodies if radius changes.
            visual_shape_id = p.createVisualShape(
                shapeType=p.GEOM_SPHERE,
                radius=radius,
                rgbaColor=[1.0, 0.25, 0.1, 0.25],
                physicsClientId=client_id,
            )
            body_ids.append(
                p.createMultiBody(
                    baseMass=0,
                    baseCollisionShapeIndex=-1,
                    baseVisualShapeIndex=visual_shape_id,
                    basePosition=center.tolist(),
                    physicsClientId=client_id,
                )
            )
    return body_ids
