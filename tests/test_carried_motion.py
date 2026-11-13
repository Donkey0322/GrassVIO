"""Carried IMU translation stays unavailable without a reviewed stationary start."""

from __future__ import annotations

import unittest
from pathlib import Path

from features.carried_motion import clip_motion, moving_no_wind_clips
from features.loop_vo import read_frames
from features.segment_policy import read_segments, reference_policy

ROOT = Path(__file__).resolve().parents[1]


class CarriedMotionTests(unittest.TestCase):
    def test_155419_has_no_carried_translation(self) -> None:
        rows = read_segments(ROOT / "data" / "recording_labels" / "segments.csv")
        dataset = ROOT / "out" / "source" / "20260926_155419"
        frames = tuple(
            frame for frame in read_frames(dataset / "rgb_timestamps.csv") if frame.index <= 54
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
