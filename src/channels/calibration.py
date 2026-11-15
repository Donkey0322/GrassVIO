"""D455f calibration constants used by the simulator.

The values come from ``dump_d455f_calibration.py`` and its recorded output
``d455f_calibration.txt`` in the ``document/camera`` folder.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Intrinsics:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float

    def matrix(self) -> np.ndarray:
        return np.array(
            [
                [self.fx, 0.0, self.cx],
                [0.0, self.fy, self.cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=float,
        )


COLOR = Intrinsics(
    width=640,
    height=480,
    fx=385.30450439,
    fy=384.56600952,
    cx=323.05462646,
    cy=250.53097534,
)

DEPTH = Intrinsics(
    width=640,
    height=480,
    fx=386.00982666,
    fy=386.00982666,
    cx=320.77182007,
    cy=240.88958740,
)

# One raw mono16 depth unit equals one millimeter on the D455f.
DEPTH_SCALE = 0.001

# Fixed sensor-to-sensor extrinsics from the calibration dump. The gyro and
# accel share the same housing, so a single DEPTH_TO_IMU transform is stored.
DEPTH_TO_COLOR = np.array(
    [
        [9.99999523e-01, -1.43843704e-06, 9.78060882e-04, -5.90369143e-02],
        [5.25172618e-06, 9.99992371e-01, -3.89883434e-03, 7.79510665e-05],
        [-9.78047843e-04, 3.89883760e-03, 9.99991894e-01, 1.27889551e-04],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=float,
)

DEPTH_TO_IMU = np.array(
    [
        [1.0, 0.0, 0.0, -0.03022],
        [0.0, 1.0, 0.0, 0.0074],
        [0.0, 0.0, 1.0, 0.01602],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=float,
)

# COLOR_TO_IMU is the stored color-to-IMU extrinsic used by motion code.
# Composing DEPTH_TO_IMU @ inv(DEPTH_TO_COLOR) matches its rotation and differs
# by at most 0.12 mm of translation, so the stored matrix is kept as-is.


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
