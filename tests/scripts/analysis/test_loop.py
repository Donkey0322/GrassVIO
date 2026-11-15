# Tests call helpers that the production module keeps private.
# pyright: reportPrivateUsage=false
"""Relative pose read from a chained trajectory, and the label check."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from channels.geometry import euler_rotation
from channels.rgbd.method.errors import FeatureError
from extract.frames import Frame
from extract.repo import repo_root
from scripts.analysis.rgbd.trajectory.loop import (
    Attempt,
    Label,
    LoopSpec,
    Pose,
    Recording,
    discover_loops,
    measure,
    read_labels,
    read_trajectory,
    summary_row,
    write_marked_plot,
    write_position_overlay,
)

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
            LoopSpec("20261026_172644", "return_to_start", 654, "visual_revisit", "note"),
            Label("visible_revisit", "visual", "reviewed"),
            "video_end",
            result,
        )
        self.assertEqual(row["status"], "unavailable")
        self.assertEqual(row["distance_m"], "")
        self.assertIn("Last localized frame 4", row["note"])


class InputTests(unittest.TestCase):
    def test_label_frames_must_match(self) -> None:
        spec = LoopSpec("20261026_172644", "return_to_start", 654, "visual_revisit", "note")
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
        spec = LoopSpec("20261030_174702", "unlocated", None, "assumed_loop_unlocated", "note")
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


class OverlayTests(unittest.TestCase):
    def test_missing_initialization_does_not_draw_a_zero_imu_path(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            frames = tuple(_frames(3))
            poses = (
                _pose(0, (0.0, 0.0, 0.0)),
                _pose(1, (0.2, 0.0, 0.1)),
                _pose(2, (0.4, 0.1, 0.2)),
            )
            end = measure(list(frames), list(poses), [], 0, 2)
            recording = Recording(
                LoopSpec("rec", "return_to_start", 2, "visual_revisit", "note"),
                Label("visible_revisit", "visual", "reviewed"),
                root,
                frames,
                poses,
                None,
                end,
                None,
                False,
                imu_positions=np.zeros((3, 3)),
                position_overlay_available=False,
                position_overlay_reason="position_overlay_available = false. already moving.",
            )
            stale = root / "trajectory_comparison.svg"
            stale.write_text("<svg>IMU position estimate</svg>", encoding="utf-8")
            marked = write_marked_plot(recording)
            overlay = write_position_overlay(recording)
            marked_text = marked.read_text(encoding="utf-8")
            reason = (root / "overlay.txt").read_text(encoding="utf-8")
        self.assertIsNone(overlay)
        self.assertFalse(stale.is_file())
        self.assertIn("IMU position overlay unavailable", marked_text)
        self.assertNotIn("IMU position estimate", marked_text)
        self.assertIn("Labeled revisit, frame 2", marked_text)
        self.assertIn("Last frame 2", marked_text)
        self.assertTrue(reason.startswith("position_overlay_available = false"))


class DiscoveryTests(unittest.TestCase):
    def test_current_labels_match_the_three_loops(self) -> None:
        path = repo_root() / "data" / "recording_labels" / "revisits.csv"
        specs = discover_loops(path)
        self.assertEqual(
            [spec.recording for spec in specs],
            ["20261026_172644", "20261030_174702", "20261030_174818"],
        )
        by_id = {spec.recording: spec for spec in specs}
        self.assertEqual(by_id["20261026_172644"].revisit_frame, 654)
        self.assertEqual(by_id["20261030_174818"].revisit_frame, 552)
        self.assertIsNone(by_id["20261030_174702"].revisit_frame)
        self.assertIn("not a return to the start", by_id["20261030_174702"].note)
        self.assertEqual(by_id["20261030_174702"].category, "assumed_loop_unlocated")

    def test_a_new_label_changes_the_frame_without_editing_code(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "revisits.csv"
            path.write_text(
                "recording,loop_status,revisit_type,first_frame,second_frame,"
                "first_s,second_s,evidence,evidence_source,review_state\n"
                "newbag,visible_revisit,return_to_start,0,42,0,1,note,visual,reviewed\n"
                "newbag,visible_revisit,mid_route,10,80,0,2,note,visual,reviewed\n",
                encoding="utf-8",
            )
            specs = discover_loops(path)
        self.assertEqual(len(specs), 1)
        self.assertEqual(specs[0].recording, "newbag")
        self.assertEqual(specs[0].revisit_frame, 42)
        kinds = [target.kind for target in specs[0].targets]
        self.assertEqual(kinds, ["return_to_start", "mid_route"])
        self.assertEqual(specs[0].targets[1].frame, 80)
        self.assertIn("not a return to the start", specs[0].targets[1].note)

    def test_a_bad_frame_is_an_error(self) -> None:
        from channels.rgbd.method.errors import FeatureError

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "revisits.csv"
            path.write_text(
                "recording,loop_status,revisit_type,first_frame,second_frame,"
                "first_s,second_s,evidence,evidence_source,review_state\n"
                "newbag,visible_revisit,return_to_start,0,soon,0,1,note,visual,reviewed\n",
                encoding="utf-8",
            )
            with self.assertRaises(FeatureError) as raised:
                discover_loops(path)
        self.assertIn("not integers", str(raised.exception))


class InitialVelocityFlagTests(unittest.TestCase):
    def test_conflicting_flags_are_rejected(self) -> None:
        from scripts.analysis.rgbd.trajectory.loop import main

        code = main(
            [
                "--assume-zero-initial-velocity",
                "--initial-velocity",
                "rgbd",
                "--bag",
                "20261026_172644",
            ]
        )
        self.assertEqual(code, 2)

    def test_assume_zero_selects_the_zero_mode(self) -> None:
        from argparse import Namespace

        from scripts.analysis.rgbd.trajectory.loop import _initial_velocity_mode

        mode, error = _initial_velocity_mode(
            Namespace(assume_zero_initial_velocity=True, initial_velocity=None)
        )
        self.assertEqual((mode, error), ("zero", None))
        mode, error = _initial_velocity_mode(
            Namespace(assume_zero_initial_velocity=False, initial_velocity=None)
        )
        self.assertEqual((mode, error), (None, None))

    def test_a_missing_rgb_pair_is_not_replaced_with_zero(self) -> None:
        from scripts.analysis.visual_inertial.initial_velocity import estimate_rgbd_initial_velocity

        with self.assertRaises(FeatureError) as raised:
            estimate_rgbd_initial_velocity(Path("."), [], [], [])
        self.assertIn("not replaced with zero", str(raised.exception))


if __name__ == "__main__":
    unittest.main()
