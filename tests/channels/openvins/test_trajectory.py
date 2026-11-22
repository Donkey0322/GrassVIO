"""OpenVINS IMU poses become metric color-camera poses."""

from __future__ import annotations

import unittest

import numpy as np

from channels.calibration import COLOR_TO_IMU
from channels.openvins.trajectory import camera_trajectory_point, nearest_frame


class OpenVinsTrajectoryTests(unittest.TestCase):
    def test_camera_pose_applies_extrinsic_once(self) -> None:
        point = camera_trajectory_point(
            100,
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0, 1.0),
            frame=2,
        )
        np.testing.assert_allclose(point.position_m, COLOR_TO_IMU[:3, 3])
        np.testing.assert_allclose(
            point.rotation_world_from_body,
            COLOR_TO_IMU[:3, :3],
        )
        self.assertEqual(point.source, "openvins_camera")

    def test_nearest_frame_rejects_a_large_time_gap(self) -> None:
        self.assertEqual(nearest_frame(105, [0, 100, 200], 10), 1)
        self.assertIsNone(nearest_frame(130, [0, 100, 200], 10))


if __name__ == "__main__":
    unittest.main()
