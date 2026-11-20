"""OpenVINS data conversion keeps one exact RealSense time axis."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from channels.openvins.io import (
    OpenVinsDataError,
    load_calibrations,
    load_camera_frames,
    merge_imu,
    timestamp_text,
)
from channels.openvins.types import TimedVector


class MergeImuTests(unittest.TestCase):
    def test_union_timeline_interpolates_the_missing_vector(self) -> None:
        gyro = [
            TimedVector(0, (0.0, 0.0, 0.0)),
            TimedVector(10, (2.0, 0.0, 0.0)),
            TimedVector(20, (4.0, 0.0, 0.0)),
        ]
        accel = [
            TimedVector(5, (0.0, 1.0, 0.0)),
            TimedVector(15, (0.0, 3.0, 0.0)),
        ]
        merged = merge_imu(gyro, accel)
        self.assertEqual([sample.timestamp_ns for sample in merged], [5, 10, 15])
        self.assertEqual(merged[0].angular_velocity, (1.0, 0.0, 0.0))
        self.assertEqual(merged[0].linear_acceleration, (0.0, 1.0, 0.0))
        self.assertEqual(merged[1].linear_acceleration, (0.0, 2.0, 0.0))
        self.assertEqual(merged[-1].linear_acceleration, (0.0, 3.0, 0.0))

    def test_nearest_policy_can_be_selected_for_an_ablation(self) -> None:
        gyro = [TimedVector(0, (0.0, 0.0, 0.0)), TimedVector(10, (2.0, 0.0, 0.0))]
        accel = [TimedVector(0, (0.0, 0.0, 9.8)), TimedVector(10, (0.0, 0.0, 10.0))]
        merged = merge_imu(gyro, accel, policy="nearest")
        self.assertEqual(merged[1].linear_acceleration, (0.0, 0.0, 10.0))

    def test_non_overlapping_streams_are_rejected(self) -> None:
        with self.assertRaises(OpenVinsDataError):
            merge_imu(
                [TimedVector(0, (0.0, 0.0, 0.0))],
                [TimedVector(1, (0.0, 0.0, 0.0))],
            )


class ExtractLoadingTests(unittest.TestCase):
    def test_camera_and_metadata_paths_are_read(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "rgb").mkdir()
            (root / "rgb" / "000000.png").write_bytes(b"image")
            (root / "rgb_timestamps.csv").write_text(
                "index,filename,global_timestamp_ns\n0,000000.png,100\n",
                encoding="utf-8",
            )
            (root / "metadata.json").write_text(
                '{"static_topics": {"/camera/info": {"value": "fx=1;fy=2"}}}',
                encoding="utf-8",
            )
            frames = load_camera_frames(root)
            calibrations = load_calibrations(root)
        self.assertEqual(len(frames), 1)
        self.assertEqual(frames[0].timestamp_ns, 100)
        self.assertEqual(calibrations["/camera/info"], "fx=1;fy=2")

    def test_timestamp_text_is_exact(self) -> None:
        self.assertEqual(timestamp_text(1_000_000_001), "1.000000001")
        self.assertEqual(timestamp_text(-1), "-0.000000001")


if __name__ == "__main__":
    unittest.main()
