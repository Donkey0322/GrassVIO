"""Replay ordering remains deterministic before ROS 2 is involved."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from scripts.analysis.openvins.replay import load_replay_events, split_timestamp


class ReplayTests(unittest.TestCase):
    def test_imu_precedes_image_at_equal_time(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            image = root / "frame.png"
            image.write_bytes(b"image")
            (root / "imu.csv").write_text(
                "timestamp,timestamp_ns,angular_velocity_x,angular_velocity_y,"
                "angular_velocity_z,linear_acceleration_x,linear_acceleration_y,"
                "linear_acceleration_z\n"
                "0.000000000,0,0,0,0,0,0,9.8\n",
                encoding="utf-8",
            )
            (root / "images.csv").write_text(
                f"timestamp,timestamp_ns,path,source_index\n0.000000000,0,{image},0\n",
                encoding="utf-8",
            )
            events = load_replay_events(root)
        self.assertEqual([event.order for event in events], [0, 1])

    def test_timestamp_split_rejects_negative_ros_time(self) -> None:
        self.assertEqual(split_timestamp(1_000_000_002), (1, 2))
        with self.assertRaises(ValueError):
            split_timestamp(-1)

    def test_relative_image_path_uses_the_explicit_root(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            dataset = root / "dataset"
            dataset.mkdir()
            (root / "rgb").mkdir()
            (root / "rgb" / "frame.png").write_bytes(b"image")
            (dataset / "imu.csv").write_text(
                "timestamp,timestamp_ns,angular_velocity_x,angular_velocity_y,"
                "angular_velocity_z,linear_acceleration_x,linear_acceleration_y,"
                "linear_acceleration_z\n"
                "0,0,0,0,0,0,0,9.8\n",
                encoding="utf-8",
            )
            (dataset / "images.csv").write_text(
                "timestamp,timestamp_ns,path,source_index\n0,0,rgb/frame.png,0\n",
                encoding="utf-8",
            )
            events = load_replay_events(dataset, path_root=root)
        self.assertEqual(events[-1].image, root / "rgb" / "frame.png")


if __name__ == "__main__":
    unittest.main()
