"""Frame 0 stays uncovered when the IMU starts later."""

# Third-party stubs type NumPy reductions as Unknown.
# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false

from __future__ import annotations

import unittest

import numpy as np

from scripts.analysis.visual_inertial.gravity_vectors import gravity_vector_records


class CameraGravityVectorTests(unittest.TestCase):
    def test_frame0_before_imu_is_not_a_direct_measurement(self) -> None:
        rows = gravity_vector_records(
            recording="demo",
            frame0_timestamp_ns=1_000_000_000,
            frame2_timestamp_ns=1_050_000_000,
            down_color=np.array([0.0, 0.0, 2.0]),
            first_gyro_timestamp_ns=1_040_000_000,
            first_accel_timestamp_ns=1_045_000_000,
            rest_start_s=0.040,
            rest_end_s=0.080,
            assume_initial_rest=True,
        )
        frame0 = [row for row in rows if row["frame"] == "0"]
        frame2 = [row for row in rows if row["frame"] == "2"]
        self.assertTrue(all(row["direct_imu_coverage"] == "false" for row in frame0))
        self.assertNotIn("estimated_from_imu_rest", [row["status"] for row in frame0])
        self.assertEqual(frame2[0]["status"], "estimated_from_imu_rest")
        self.assertEqual(frame2[0]["direct_imu_coverage"], "true")
        self.assertEqual(frame2[0]["coordinate_frame"], "rgb_camera_frame_2")
        self.assertEqual(frame0[0]["coordinate_frame"], "rgb_camera_frame_0")
        self.assertEqual(frame0[0]["status"], "unavailable")
        self.assertEqual(frame0[0]["gravity_unit_z"], "")
        assumed = next(
            row for row in frame0 if row["status"] == "estimated_from_initial_rest_assumption"
        )
        self.assertEqual(float(assumed["gravity_unit_z"]), 1.0)
        self.assertEqual(assumed["gravity_unit_x"], frame2[0]["gravity_unit_x"])
        self.assertEqual(assumed["direct_imu_coverage"], "false")
        self.assertEqual(assumed["depends_on_rgbd"], "false")
        self.assertEqual(assumed["world_anchor_frame"], "2")
        self.assertNotEqual(assumed["timestamp_ns"], frame2[0]["timestamp_ns"])

    def test_physical_down_keeps_its_sign_and_unit_length(self) -> None:
        rows = gravity_vector_records(
            recording="demo",
            frame0_timestamp_ns=0,
            frame2_timestamp_ns=20_000_000,
            down_color=np.array([0.0, 0.0, 4.0]),
            first_gyro_timestamp_ns=10_000_000,
            first_accel_timestamp_ns=10_000_000,
            rest_start_s=0.01,
            rest_end_s=0.05,
        )
        anchor = next(row for row in rows if row["frame"] == "2")
        self.assertEqual(anchor["sign_convention"], "physical_down")
        self.assertEqual(float(anchor["gravity_unit_z"]), 1.0)
        self.assertGreater(float(anchor["gravity_unit_z"]), 0.0)
        self.assertAlmostEqual(float(anchor["norm"]), 1.0)

    def test_frame2_outside_the_imu_is_not_reported_as_measured(self) -> None:
        rows = gravity_vector_records(
            recording="demo",
            frame0_timestamp_ns=1_000_000_000,
            frame2_timestamp_ns=1_010_000_000,
            down_color=np.array([0.0, 1.0, 0.0]),
            first_gyro_timestamp_ns=1_050_000_000,
            first_accel_timestamp_ns=1_050_000_000,
            rest_start_s=0.04,
            rest_end_s=0.08,
        )
        self.assertTrue(all(row["direct_imu_coverage"] == "false" for row in rows))
        self.assertNotIn("estimated_from_imu_rest", [row["status"] for row in rows])
        self.assertTrue(all(row["gravity_unit_y"] == "" for row in rows))


if __name__ == "__main__":
    unittest.main()
