"""Coverage, timestamp pairing, score seeds, and cache identity."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from features.experiment_runner import planned, slugs
from features.motion_support import assess_motion
from features.real_wind_scores import ReviewedPoint, _by_start, _fingerprint, _matches
from features.time_pair import depth_pairing_summary, imu_rows_by_interval, load_stamp_table
from features.wind_trajectory import (
    CHAIN_SCHEMA,
    ClipSpec,
    ReferencePolicy,
    TakeSpec,
    _reusable,
)


def _reading(stamp: int) -> dict[str, object]:
    return {
        "timestamp_ns": stamp,
        "angular_velocity": (0.0, 0.0, 0.0),
        "linear_acceleration": (0.0, 0.0, 9.8),
    }


class MotionContractTests(unittest.TestCase):
    def test_an_interval_before_the_first_sample_is_not_a_scoring_motion(self) -> None:
        readings = (_reading(100), _reading(110))
        contract = assess_motion(readings, readings, 10, 40)  # type: ignore[arg-type]
        self.assertFalse(contract.scoring)
        self.assertEqual(contract.reason, "before_imu")
        self.assertIsNone(contract.prediction())
        self.assertEqual(contract.gyro_inside, 0)

    def test_a_sample_inside_the_interval_can_score_without_bracketing_rotation(self) -> None:
        readings = (_reading(15), _reading(16))
        contract = assess_motion(readings, readings, 10, 40)  # type: ignore[arg-type]
        self.assertTrue(contract.scoring)
        self.assertFalse(contract.evaluation_rotation)
        self.assertEqual(contract.reason, "gyro_does_not_bracket_interval")
        self.assertIsNotNone(contract.prediction())


class TimestampPairingTests(unittest.TestCase):
    def test_imu_rows_follow_timestamps_when_file_order_differs(self) -> None:
        rows = [
            {"t0_ns": "30", "t1_ns": "40", "gyro_samples": "0"},
            {"t0_ns": "10", "t1_ns": "20", "gyro_samples": "4"},
        ]
        indexed = imu_rows_by_interval(rows)
        self.assertEqual(indexed[(10, 20)]["gyro_samples"], "4")
        self.assertIsNone(indexed.get((0, 1)))

    def test_recorded_depth_is_closer_by_timestamp_than_by_row(self) -> None:
        dataset = Path(__file__).resolve().parents[1] / "out" / "source" / "20260926_155419"
        rgb = dataset / "rgb_timestamps.csv"
        depth = dataset / "depth_timestamps.csv"
        if not rgb.is_file() or not depth.is_file():
            self.skipTest("extract 20260926_155419 is not on this machine")
        summary = depth_pairing_summary(load_stamp_table(rgb), load_stamp_table(depth))
        self.assertGreater(float(summary["same_index_median_ms"]), 33.0)
        self.assertLess(float(summary["same_index_median_ms"]), 33.7)
        self.assertLess(float(summary["nearest_median_ms"]), 0.1)
        self.assertEqual(summary["nearest_within_max_gap"], summary["rgb_frames"])


class ScoreSeedTests(unittest.TestCase):
    def test_two_track_starts_are_separate_seeds(self) -> None:
        points = [
            ReviewedPoint("rec", "A", 10, 11, 1, 0, "static", "yes"),
            ReviewedPoint("rec", "B", 30, 31, 1, 20, "moving", "yes"),
        ]
        grouped = _by_start(points)
        self.assertEqual(set(grouped), {("rec", 0), ("rec", 20)})
        self.assertEqual(grouped[("rec", 20)][0].point_id, "B")

    def test_an_existing_scores_file_without_a_manifest_is_not_reused(self) -> None:
        point = ReviewedPoint("rec", "A", 10, 11, 1, 0, "static", "yes")
        fingerprint = _fingerprint([point])
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "scores.csv").write_text("point_id\nA\n", encoding="utf-8")
            self.assertFalse(_matches(root, fingerprint))
            (root / "scores.csv").write_text("ok\n", encoding="utf-8")
            (root / "manifest.json").write_text(json.dumps(fingerprint), encoding="utf-8")
            self.assertTrue(_matches(root, fingerprint))


class CacheIdentityTests(unittest.TestCase):
    def test_a_chain_without_the_reference_schema_is_not_reused(self) -> None:
        take = TakeSpec("rec", (ClipSpec("rec", 1, 3, "per_condition", "stable", "visible_wind"),))
        policy = ReferencePolicy(False, None, None, False, "gyro", "translation")
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ("trajectory.csv", "steps.csv", "summary.csv"):
                (root / name).write_text("mode\noff\n", encoding="utf-8")
            self.assertFalse(_reusable(root, take, 11, policy))
            (root / "comparison_settings.json").write_text(
                json.dumps(
                    {
                        "schema": CHAIN_SCHEMA,
                        "recording": "rec",
                        "start_frame": 1,
                        "end_frame": 3,
                        "seed": 11,
                        "reference": {
                            "calibrated": False,
                            "stationary_start": None,
                            "stationary_end": None,
                            "translation": False,
                        },
                    }
                ),
                encoding="utf-8",
            )
            self.assertTrue(_reusable(root, take, 11, policy))
            changed = ReferencePolicy(True, 0, 0, True, "gyro", "translation")
            self.assertFalse(_reusable(root, take, 11, changed))


class RunnerSelectionTests(unittest.TestCase):
    def test_only_and_force_select_one_command(self) -> None:
        self.assertIn("wind-trajectory-comparison", slugs())
        rows = planned(only=["wind-trajectory-comparison"], force=True)
        self.assertEqual(len(rows), 1)
        self.assertIn("--force", rows[0][1])
        self.assertIn("features.wind_trajectory", rows[0][1])

    def test_report_only_does_not_launch_the_five_experiments(self) -> None:
        rows = planned(report_only=True, out="out/experiments/current")
        self.assertEqual(len(rows), 1)
        self.assertIn("features.experiment_index", rows[0][1])
        joined = " ".join(rows[0][1])
        self.assertNotIn("features.study", joined)


class PairTableTests(unittest.TestCase):
    def test_a_missing_rotation_reference_stays_blank_instead_of_zero(self) -> None:
        from features.selection_figures import poses_from_trajectory, write_mode_summary

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with (root / "trajectory.csv").open("w", newline="") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=[
                        "mode",
                        "frame",
                        "timestamp_ns",
                        "x_m",
                        "y_m",
                        "z_m",
                        *(f"r{r}{c}" for r in range(3) for c in range(3)),
                    ],
                )
                writer.writeheader()
                for frame, stamp in ((0, 0), (1, 100)):
                    rotation = [1, 0, 0, 0, 1, 0, 0, 0, 1]
                    writer.writerow(
                        {
                            "mode": "off",
                            "frame": frame,
                            "timestamp_ns": stamp,
                            "x_m": 0,
                            "y_m": 0,
                            "z_m": frame,
                            **{f"r{r}{c}": rotation[r * 3 + c] for r in range(3) for c in range(3)},
                        }
                    )
            with (root / "steps.csv").open("w", newline="") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=[
                        "mode",
                        "source_frame",
                        "target_frame",
                        "source_timestamp_ns",
                        "target_timestamp_ns",
                        "success",
                        "reason",
                        "candidates",
                        "scorable",
                        "kept_scored",
                        "inliers",
                        "imu_position_difference_m",
                        "imu_rotation_difference_deg",
                    ],
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "mode": "off",
                        "source_frame": 0,
                        "target_frame": 1,
                        "source_timestamp_ns": 0,
                        "target_timestamp_ns": 100,
                        "success": "yes",
                        "reason": "",
                        "candidates": 4,
                        "scorable": 4,
                        "kept_scored": 4,
                        "inliers": 4,
                        "imu_position_difference_m": "unavailable",
                        "imu_rotation_difference_deg": "",
                    }
                )
            poses_from_trajectory(root / "trajectory.csv", root / "steps.csv", root)
            with (root / "pair_poses.csv").open(newline="") as handle:
                row = next(csv.DictReader(handle))
            self.assertEqual(row["reference_translation"], "unavailable")
            self.assertEqual(row["translation_gap_m"], "unavailable")
            self.assertNotEqual(row["tz_m"], "")
            self.assertEqual(row["provenance"], "trajectory_composition")
            write_mode_summary(root / "pair_poses.csv", root)
            with (root / "mode_summary.csv").open(newline="") as handle:
                summary = next(csv.DictReader(handle))
            self.assertEqual(summary["mode"], "off")
            self.assertEqual(summary["median_rotation_gap_deg"], "")


if __name__ == "__main__":
    unittest.main()
