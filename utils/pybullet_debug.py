"""Small, reusable PyBullet debug-drawing helpers."""

import numpy as np
import pybullet as p


def draw_target_markers(
    client_id: int, center: np.ndarray, offsets: np.ndarray
) -> list[int]:
    """Draw a target point and a triangular marker at each offset.

    Returns the PyBullet debug IDs for the point and triangle line segments.
    """
    center = np.asarray(center, dtype=float)
    offsets = np.asarray(offsets, dtype=float)
    if center.shape != (3,):
        raise ValueError("center must have shape (3,)")
    if offsets.ndim != 2 or offsets.shape[1] != 3:
        raise ValueError("offsets must have shape (N, 3)")

    debug_ids = [
        p.addUserDebugPoints(
            [center.tolist()],
            [[0, 0, 1]],
            pointSize=5,
            lifeTime=0,
            physicsClientId=client_id,
        )
    ]
    for offset in offsets:
        x, y, z = center + offset
        triangle = [
            [x - 0.15, y - 0.0866, z],
            [x + 0.15, y - 0.0866, z],
            [x, y + 0.1732, z],
        ]
        for start_pos, end_pos in zip(triangle, triangle[1:] + triangle[:1]):
            debug_ids.append(
                p.addUserDebugLine(
                    start_pos,
                    end_pos,
                    lineColorRGB=[1, 1, 0],
                    lineWidth=2,
                    lifeTime=0,
                    physicsClientId=client_id,
                )
            )
    return debug_ids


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


def draw_waypoints(
    client_id: int,
    waypoints: np.ndarray | list,
    active_index: int,
    debug_item_ids: list[int],
) -> list[int]:
    """Replace debug drawings for an ordered set of center waypoints.

    Completed, active, and upcoming waypoints are drawn in different colors.
    The supplied ID list is cleared and reused so callers can redraw without
    leaking PyBullet debug items.
    """
    waypoints = np.asarray(waypoints, dtype=float)
    if waypoints.ndim != 2 or waypoints.shape[1] != 3:
        raise ValueError("waypoints must have shape (N, 3)")

    for item_id in debug_item_ids:
        p.removeUserDebugItem(item_id, physicsClientId=client_id)
    debug_item_ids.clear()

    active_index = min(max(active_index, 0), len(waypoints))
    waypoint_groups = (
        (waypoints[:active_index], [0.2, 0.9, 0.2], 8),
        (waypoints[active_index : active_index + 1], [1.0, 0.65, 0.0], 14),
        (waypoints[active_index + 1 :], [0.2, 0.5, 1.0], 8),
    )
    for positions, color, point_size in waypoint_groups:
        if len(positions):
            debug_item_ids.append(
                p.addUserDebugPoints(
                    pointPositions=positions.tolist(),
                    pointColorsRGB=[color] * len(positions),
                    pointSize=point_size,
                    lifeTime=0,
                    physicsClientId=client_id,
                )
            )

    for index, position in enumerate(waypoints):
        is_current = index == active_index
        color = (
            [1.0, 0.65, 0.0]
            if is_current
            else ([0.2, 0.9, 0.2] if index < active_index else [0.2, 0.5, 1.0])
        )
        debug_item_ids.append(
            p.addUserDebugText(
                f"WP {index + 1}" + (" (current)" if is_current else ""),
                [position[0], position[1], position[2] + 0.2],
                textColorRGB=color,
                textSize=1.2 if is_current else 1.0,
                lifeTime=0,
                physicsClientId=client_id,
            )
        )

    if active_index < len(waypoints):
        position = waypoints[active_index]
        for axis in np.eye(3):
            debug_item_ids.append(
                p.addUserDebugLine(
                    (position - 0.25 * axis).tolist(),
                    (position + 0.25 * axis).tolist(),
                    lineColorRGB=[1.0, 0.65, 0.0],
                    lineWidth=3,
                    lifeTime=0,
                    physicsClientId=client_id,
                )
            )

    return debug_item_ids
