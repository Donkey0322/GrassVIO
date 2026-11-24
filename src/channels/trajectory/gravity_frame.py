# Third-party stubs type NumPy reductions as Unknown.
# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false
"""Camera-center chains and one shared gravity-aligned world frame.

``P_b = R_ba @ P_a + t_ba``. The camera center is ``-R.T @ t``. A specific-force
average ``f`` measured at rest points opposite physical gravity, so the downward
direction is ``-f / ||f||``. The world frame puts that direction on ``-Z``.
"""

from __future__ import annotations

import math

import numpy as np

from channels.geometry import camera_center, compose_pose

_PARALLEL = 0.95


def chain_camera_centers(
    rotations: list[np.ndarray],
    translations: list[np.ndarray],
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """Accumulate relative poses from an identity start.

    The returned lists include the start pose. Their length is one more than
    the number of steps. ``rotations[k]`` maps the start frame into the camera
    at that step: ``P_current = R @ P_start + t``.
    """
    if len(rotations) != len(translations):
        raise ValueError("each relative pose needs one rotation and one translation")
    rotation = np.eye(3, dtype=np.float64)
    translation = np.zeros(3, dtype=np.float64)
    out_rotation = [rotation.copy()]
    out_translation = [translation.copy()]
    centers = [np.zeros(3, dtype=np.float64)]
    for step_rotation, step_translation in zip(rotations, translations, strict=True):
        rotation, translation = compose_pose(step_rotation, step_translation, rotation, translation)
        out_rotation.append(rotation.copy())
        out_translation.append(translation.copy())
        centers.append(camera_center(rotation, translation))
    return out_rotation, out_translation, centers


def unit_vector(vector: np.ndarray) -> np.ndarray:
    """Return a finite unit vector."""
    values = np.asarray(vector, dtype=np.float64).reshape(3)
    if not np.isfinite(values).all():
        raise ValueError("direction must be finite")
    norm = float(np.linalg.norm(values))
    if norm < 1e-12:
        raise ValueError("direction must be nonzero")
    return values / norm


def downward_from_specific_force(specific_force: np.ndarray) -> np.ndarray:
    """Physical down. A resting accelerometer reads the opposite of gravity."""
    return -unit_vector(specific_force)


def world_rotation_from_down(
    down_in_camera: np.ndarray,
    *,
    camera_right: np.ndarray | None = None,
    camera_forward: np.ndarray | None = None,
) -> tuple[np.ndarray, str]:
    """Rows of ``R_WC`` are world axes expressed in the camera frame.

    Yaw uses the camera's right axis projected onto the horizontal plane.
    When that axis is nearly vertical, the camera forward axis is the recorded
    fallback. Both axes nearly vertical is an error, not a silent NaN.
    """
    down = unit_vector(down_in_camera)
    up = -down
    right = np.array([1.0, 0.0, 0.0]) if camera_right is None else unit_vector(camera_right)
    forward = np.array([0.0, 0.0, 1.0]) if camera_forward is None else unit_vector(camera_forward)
    yaw_source = "camera_right"
    seed = right
    if abs(float(np.dot(seed, up))) > _PARALLEL:
        yaw_source = "camera_forward"
        seed = forward
        if abs(float(np.dot(seed, up))) > _PARALLEL:
            raise ValueError("gravity is parallel to both the camera right and forward axes")
    horizontal = seed - float(np.dot(seed, up)) * up
    east = unit_vector(horizontal)
    north = np.cross(up, east)
    rotation = np.stack((east, north, up), axis=0)
    return rotation, yaw_source


def apply_world_rotation(centers: list[np.ndarray], rotation_wc: np.ndarray) -> list[np.ndarray]:
    """``C_W = R_WC @ C_C``. The same matrix must be used for every trajectory."""
    matrix = np.asarray(rotation_wc, dtype=np.float64).reshape(3, 3)
    return [matrix @ np.asarray(center, dtype=np.float64).reshape(3) for center in centers]


def adjacent_distances(centers: list[np.ndarray]) -> np.ndarray:
    """Euclidean length of each step. An empty or single-point path has no steps."""
    if len(centers) < 2:
        return np.zeros(0, dtype=np.float64)
    stacked = np.stack([np.asarray(center, dtype=np.float64).reshape(3) for center in centers])
    return np.linalg.norm(np.diff(stacked, axis=0), axis=1)


def rotation_is_proper(rotation: np.ndarray, *, atol: float = 1e-8) -> bool:
    """True when ``R`` is finite, orthogonal, and right-handed."""
    matrix = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
    if not np.isfinite(matrix).all():
        return False
    identity = matrix @ matrix.T
    orthogonal = float(np.max(np.abs(identity - np.eye(3)))) <= atol
    return orthogonal and abs(float(np.linalg.det(matrix)) - 1.0) <= atol


def angle_deg(left: np.ndarray, right: np.ndarray) -> float:
    """Unsigned angle between two nonzero vectors, in degrees."""
    cosine = float(np.dot(unit_vector(left), unit_vector(right)))
    return math.degrees(math.acos(float(np.clip(cosine, -1.0, 1.0))))
