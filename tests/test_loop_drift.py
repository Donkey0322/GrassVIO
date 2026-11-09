"""Relative pose read from a chained trajectory, and the label check."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from features.errors import FeatureError
from features.loop_drift import (
    LOOPS,
    Attempt,
    Label,
    Pose,
    measure,
    read_labels,
    read_trajectory,
    summary_row,
)
from features.match import Frame
from simulate.transform import euler_rotation

_HEADER = (
    "recording,loop_status,revisit_type,first_frame,second_frame,evidence_source,review_state\n"
)


def _frames(count: int) -> list[Frame]:
    return [Frame(index, f"{index:06d}.png", index * 100_000_000) for index in range(count)]


def _pose(index: int, center: tuple[float, float, float], yaw_deg: float = 0.0) -> Pose:
    rotation = np.asarray(euler_rotation((0.0, 0.0, yaw_deg)), dtype=np.float64)
    return Pose(index, index * 100_000_000, None, rotation, np.asarray(center, dtype=np.float64))


class MeasureTests(unittest.TestCase):
    def test_distance_and_angle_use_the_start_pose(self) -> None:
        frames = _frames(4)
        poses = [
            _pose(0, (0.0, 0.0, 0.0)),
            _pose(1, (0.1, 0.0, 0.0), 10.0),
            _pose(2, (0.3, 0.0, 0.4), 30.0),
            _pose(3, (0.0, 0.0, 0.0), 0.0),
        ]
        result = measure(frames, poses, [], 0, 2)
        self.assertTrue(result.available)
        assert result.distance_m is not None and result.rotation_deg is not None
        self.assertAlmostEqual(result.distance_m, 0.5)
        self.assertAlmostEqual(result.rotation_deg, 30.0)
        self.assertAlmostEqual(result.target_time_s, 0.2)
        between = measure(frames, poses, [], 1, 2)
        assert between.distance_m is not None and between.rotation_deg is not None
        self.assertAlmostEqual(between.distance_m, math.hypot(0.2, 0.4))
        self.assertAlmostEqual(between.rotation_deg, 20.0)
        back = measure(frames, poses, [], 0, 3)
        assert back.distance_m is not None
        self.assertAlmostEqual(back.distance_m, 0.0)

    def test_missing_target_is_unavailable_with_last_success(self) -> None:
        frames = _frames(6)
        poses = [_pose(0, (0.0, 0.0, 0.0)), _pose(1, (0.1, 0.0, 0.0)), _pose(4, (0.2, 0.0, 0.0))]
        attempts = [
            Attempt(1, True, ""),
            Attempt(2, False, "too_few_matches"),
            Attempt(3, False, "bridge_interval_exceeded"),
            Attempt(4, True, ""),
            Attempt(5, False, "pose_failed"),
        ]
        result = measure(frames, poses, attempts, 0, 5)
        self.assertFalse(result.available)
        self.assertIsNone(result.distance_m)
        self.assertEqual(result.last_success_index, 4)
        self.assertEqual((result.localized, result.expected), (3, 6))
        self.assertEqual(result.failed_attempts, 3)
        self.assertEqual(result.bridged_steps, 1)
        self.assertEqual(result.longest_bridge_frames, 2)
        self.assertEqual(result.bridge_exceeded, 1)
        row = summary_row(
            LOOPS[0], Label("visible_revisit", "visual", "reviewed"), "video_end", result
        )
        self.assertEqual(row["status"], "unavailable")
        self.assertEqual(row["distance_m"], "")
        self.assertIn("Last localized frame 4", row["note"])


class InputTests(unittest.TestCase):
    def test_label_frames_must_match(self) -> None:
        spec = LOOPS[0]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "revisits.csv"
            path.write_text(
                _HEADER
                + f"{spec.recording},visible_revisit,return_to_start,0,654,visual,reviewed\n"
            )
            self.assertEqual(read_labels(path, spec).review_state, "reviewed")
            path.write_text(
                _HEADER
                + f"{spec.recording},visible_revisit,return_to_start,0,650,visual,reviewed\n"
            )
            with self.assertRaises(FeatureError):
                read_labels(path, spec)

    def test_unlocated_label_has_no_frames(self) -> None:
        spec = next(item for item in LOOPS if item.revisit_frame is None)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "revisits.csv"
            path.write_text(
                _HEADER + f"{spec.recording},assumed_loop,unlocated,,,project_assumption,needs\n"
            )
            self.assertEqual(read_labels(path, spec).loop_status, "assumed_loop")

    def test_trajectory_without_rotation_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "trajectory.csv"
            path.write_text("frame,timestamp_ns,x_m,y_m,z_m,source_frame\n0,0,0,0,0,\n")
            with self.assertRaises(FeatureError):
                read_trajectory(path)


if __name__ == "__main__":
    unittest.main()
