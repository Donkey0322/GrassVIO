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
