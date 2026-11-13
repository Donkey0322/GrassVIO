"""Fixed D455f sensor-to-sensor extrinsics for the IMU-motion step.

Values are copied from ``.idea/document/camera/d455f_calibration.txt``. The
gyro and accelerometer share one housing, so a single ``COLOR_TO_IMU``
transform covers both. ``COLOR_TO_IMU`` maps a point in the color camera
frame to the IMU frame: ``p_imu = R p_color + t``.
"""

# pyright: reportUnknownMemberType=false

from __future__ import annotations

import numpy as np

COLOR_TO_IMU = np.array(
    [
        [9.99999523e-01, 5.25172618e-06, -9.78047843e-04, 0.02881676],
        [-1.43843704e-06, 9.99992371e-01, 3.89883760e-03, 0.00732286],
        [9.78060882e-04, -3.89883434e-03, 9.99991894e-01, 0.01583407],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=float,
)

IMU_TO_COLOR = np.linalg.inv(COLOR_TO_IMU)


def imu_to_color(point: np.ndarray) -> np.ndarray:
    """Transform one point from the IMU frame to the color camera frame."""
    rotation = IMU_TO_COLOR[:3, :3]
    translation = IMU_TO_COLOR[:3, 3]
    return rotation @ np.asarray(point, dtype=float) + translation


def motion_imu_to_color(
    r10: np.ndarray,
    t10: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Express an IMU-relative motion in the color camera frame.

    Given ``P1 = R10 P0 + t10`` in the IMU frame, return ``(R_cam, t_cam)``
    with the same convention in the color frame. The lever arm between the
    IMU and the camera optical center is corrected exactly.
    """
    rotation = IMU_TO_COLOR[:3, :3]
    translation = IMU_TO_COLOR[:3, 3]
    r10 = np.asarray(r10, dtype=float)
    t10 = np.asarray(t10, dtype=float)
    r_cam = rotation @ r10 @ rotation.T
    t_cam = rotation @ t10 + (np.eye(3) - r_cam) @ translation
    return r_cam, t_cam


def motion_color_to_imu(
    r_ba: np.ndarray,
    t_ba: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Express a color-camera motion in the IMU frame.

    Given ``P_b = R_ba @ P_a + t_ba`` in the color frame, return ``(R_imu, t_imu)``
    with the same convention in the IMU frame. The camera–IMU lever arm is
    removed, so that offset is not treated as IMU translation when the camera rotates.
    """
    rotation = COLOR_TO_IMU[:3, :3]
    translation = COLOR_TO_IMU[:3, 3]
    r_ba = np.asarray(r_ba, dtype=float)
    t_ba = np.asarray(t_ba, dtype=float).reshape(3)
    r_imu = rotation @ r_ba @ rotation.T
    t_imu = rotation @ t_ba + (np.eye(3) - r_imu) @ translation
    return r_imu, t_imu
