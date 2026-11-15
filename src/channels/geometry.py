"""Six-DoF camera poses and the planar grass homography.

Conventions follow ``frames_DoFs`` and ``transform`` PDFs: world X right,
Y forward, Z up with the ground at Z=0, and OpenCV camera axes x right,
y down, z forward. A zero-angle camera points straight down.
"""

# pyright: reportUnknownMemberType=false

from __future__ import annotations

import math

import numpy as np


def rot_x(degrees: float) -> np.ndarray:
    a = np.deg2rad(degrees)
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=float)


def rot_y(degrees: float) -> np.ndarray:
    a = np.deg2rad(degrees)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=float)


def rot_z(degrees: float) -> np.ndarray:
    a = np.deg2rad(degrees)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=float)


def euler_rotation(rpy_degrees: tuple[float, float, float]) -> np.ndarray:
    """Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    rx, ry, rz = rpy_degrees
    return rot_z(rz) @ rot_y(ry) @ rot_x(rx)


# Camera-to-world orientation when the camera looks vertically downward.
_R_WC_DOWN = np.diag([1.0, -1.0, -1.0])
_GROUND_NORMAL = np.array([0.0, 0.0, 1.0])


def camera_pose_world(
    center_xyz: tuple[float, float, float],
    rpy_degrees: tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Return (C_w, R_wc); R_wc maps camera-frame vectors into world frame."""
    center = np.asarray(center_xyz, dtype=float)
    r_wc = _R_WC_DOWN @ euler_rotation(rpy_degrees)
    return center, r_wc


def plane_in_camera(
    c_w: np.ndarray,
    r_wc: np.ndarray,
    n_w: np.ndarray | None = None,
    d_w: float = 0.0,
) -> tuple[np.ndarray, float]:
    """Convert the world plane n_w^T P_w + d_w = 0 into camera coordinates."""
    if n_w is None:
        n_w = _GROUND_NORMAL
    r_cw = r_wc.T
    n_c = r_cw @ np.asarray(n_w, dtype=float)
    d_c = float(d_w + np.dot(np.asarray(n_w, dtype=float), c_w))
    return n_c, d_c


def relative_transform(
    c0: np.ndarray,
    r_wc0: np.ndarray,
    c1: np.ndarray,
    r_wc1: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (R10, t10) such that P1 = R10 P0 + t10 for static scene points."""
    r10 = r_wc1.T @ r_wc0
    t10 = r_wc1.T @ (c0 - c1)
    return r10, t10


def plane_homography(
    k0: np.ndarray,
    k1: np.ndarray,
    r10: np.ndarray,
    t10: np.ndarray,
    n0: np.ndarray,
    d0: float,
) -> np.ndarray:
    """H10 = K1 (R10 - t10 n0^T / d0) K0^-1 for the plane n0^T P0 + d0 = 0.

    The matrix is returned unnormalized. Its third row then encodes the
    physical depth ratio: for a homogeneous pixel ``x0 = [u, v, 1]``,
    ``H10[2, :] @ x0`` equals ``Z1 / Z0``, where ``Z0`` and ``Z1`` are the
    optical-axis depths of the corresponding ground point in frames 0 and 1.
    Normalizing by ``H[2, 2]`` would discard this scale information.
    """
    if abs(d0) < 1e-9:
        raise ValueError("camera center lies on the plane")
    h = k1 @ (r10 - np.outer(t10, n0) / d0) @ np.linalg.inv(k0)
    return h


def compose_pose(
    rotation_ba: np.ndarray,
    translation_ba: np.ndarray,
    rotation_a0: np.ndarray,
    translation_a0: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """``T_b0 = T_ba @ T_a0`` for ``P = R @ point + t``."""
    rotation_ba_m = np.asarray(rotation_ba, dtype=np.float64)
    translation_ba_m = np.asarray(translation_ba, dtype=np.float64).reshape(3)
    rotation_a0_m = np.asarray(rotation_a0, dtype=np.float64)
    translation_a0_m = np.asarray(translation_a0, dtype=np.float64).reshape(3)
    rotation = rotation_ba_m @ rotation_a0_m
    translation = rotation_ba_m @ translation_a0_m + translation_ba_m
    return rotation, translation


def camera_center(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    """Camera origin in the frame where ``P_cam = rotation @ P + translation``."""
    rotation_m = np.asarray(rotation, dtype=np.float64)
    translation_m = np.asarray(translation, dtype=np.float64).reshape(3)
    return -rotation_m.T @ translation_m


def format_float64(value: float) -> str:
    """Text that reads back as the same float64 value."""
    return f"{float(value):.17g}"


def rotation_angle_deg(rotation: np.ndarray) -> float:
    """Unsigned angle in degrees. The sine term keeps a small rotation intact."""
    matrix = np.asarray(rotation, dtype=np.float64)
    cosine = (float(np.trace(matrix)) - 1.0) / 2.0
    sine = 0.5 * math.sqrt(
        (matrix[2, 1] - matrix[1, 2]) ** 2
        + (matrix[0, 2] - matrix[2, 0]) ** 2
        + (matrix[1, 0] - matrix[0, 1]) ** 2
    )
    return math.degrees(math.atan2(sine, cosine))
