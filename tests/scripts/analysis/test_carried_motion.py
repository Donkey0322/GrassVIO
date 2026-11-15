"""Carried IMU translation stays unavailable without a reviewed stationary start."""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from extract.frames import Frame
from extract.repo import repo_root
from scripts.analysis.support.segments import read_segments, reference_policy
from scripts.analysis.visual_inertial.carried import clip_motion, moving_no_wind_clips

ROOT = repo_root()


def _write_imu(dataset: Path) -> None:
    dataset.mkdir()
    with (dataset / "gyro.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "global_timestamp_ns",
                "angular_velocity_x",
                "angular_velocity_y",
                "angular_velocity_z",
            ),
        )
        writer.writeheader()
        for stamp in (1_000_000_000, 1_500_000_000, 2_000_000_000):
            writer.writerow(
                {
                    "global_timestamp_ns": stamp,
                    "angular_velocity_x": 0.0,
                    "angular_velocity_y": 0.0,
                    "angular_velocity_z": 0.01,
                }
            )
    with (dataset / "accel.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "global_timestamp_ns",
                "linear_acceleration_x",
                "linear_acceleration_y",
                "linear_acceleration_z",
            ),
        )
        writer.writeheader()
        for stamp in (1_000_000_000, 1_500_000_000, 2_000_000_000):
            writer.writerow(
                {
                    "global_timestamp_ns": stamp,
                    "linear_acceleration_x": 0.0,
                    "linear_acceleration_y": 0.0,
                    "linear_acceleration_z": 9.80665,
                }
            )


class CarriedMotionTests(unittest.TestCase):
    def test_155419_has_no_carried_translation(self) -> None:
        rows = read_segments(ROOT / "data" / "recording_labels" / "segments.csv")
        with tempfile.TemporaryDirectory() as folder:
            dataset = Path(folder) / "20260926_155419"
            _write_imu(dataset)
            frames = (
                Frame(0, "000000.png", 0),
                Frame(1, "000001.png", 1_000_000_000),
                Frame(2, "000002.png", 2_000_000_000),
            )
            motion = clip_motion(dataset, frames, rows)
        self.assertFalse(motion.translation_available)
        self.assertIsNone(motion.stationary_start)
        self.assertTrue(all(step.translation_mm is None for step in motion.steps))
        self.assertIsNone(motion.steps[0].rotation_deg)
        self.assertTrue(any(step.rotation_deg is not None for step in motion.steps))
        self.assertIn("unavailable", motion.velocity_source)

    def test_reviewed_no_wind_walks_have_no_stationary_start(self) -> None:
        rows = read_segments(ROOT / "data" / "recording_labels" / "segments.csv")
        clips = moving_no_wind_clips(rows)
        self.assertGreater(len(clips), 0)
        self.assertTrue(all(clip.recording != "20260926_155419" for clip in clips))
        for clip in clips:
            policy = reference_policy(rows, clip.recording, clip.start_frame)
            self.assertFalse(policy.translation)


if __name__ == "__main__":
    unittest.main()
