"""Regression coverage for ORB-SLAM3 export, denominators, and map boundaries."""

# NumPy and OpenCV expose partially unknown stubs.
# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false
# pyright: reportUnknownVariableType=false

from __future__ import annotations

import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from scripts.analysis.orbslam3.export import (
    GrassCamera,
    export,
    grass_pairs,
    grass_settings,
    quantize_depth,
    seconds_text,
    tum_pairs,
)
from scripts.analysis.orbslam3.report import Sample, loss_intervals, map_events, pose_chunks, report


class ExportTests(unittest.TestCase):
    def test_metric_quantization_and_timestamp_format(self) -> None:
        np.testing.assert_array_equal(
            quantize_depth(np.array([[0, 1, 0.30049, 0.30051]])),
            np.array([[0, 1000, 300, 301]], dtype=np.uint16),
        )
        with self.assertRaisesRegex(ValueError, "uint16"):
            quantize_depth(np.array([66.0]))
        self.assertEqual(seconds_text(1_000_000_001), "1.000000001")
        self.assertEqual(seconds_text(-755), "-0.000000755")

    def test_grass_pairing_keeps_unmatched_and_missing_source_rows(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            dataset = root / "recording"
            out = root / "prepared"
            (dataset / "rgb").mkdir(parents=True)
            (dataset / "depth").mkdir()
            origin = 1795091497352847412
            (dataset / "rgb_timestamps.csv").write_text(
                "index,filename,global_timestamp_ns\n"
                f"20,20.png,{origin}\n"
                f"22,22.png,{origin + 100_000_000}\n"
                f"23,23.png,{origin + 200_000_000}\n"
            )
            (dataset / "depth_timestamps.csv").write_text(
                "index,filename,global_timestamp_ns\n"
                f"31,31.png,{origin - 30_000}\n"
                f"33,33.png,{origin + 200_000_000}\n"
            )
            self.assertTrue(
                cv2.imwrite(str(dataset / "rgb" / "20.png"), np.zeros((480, 640, 3), np.uint8))
            )
            self.assertTrue(
                cv2.imwrite(str(dataset / "depth" / "31.png"), np.full((480, 640), 1000, np.uint16))
            )
            sha = {
                p: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in dataset.rglob("*")
                if p.is_file()
            }
            camera = GrassCamera(0.001, 30, 0.094951523, 386.0, 385.0)
            result = export(
                dataset,
                out,
                grass_pairs(dataset, 40_000_000),
                grass_settings(camera),
                camera,
                40_000_000,
            )
            self.assertEqual(result["source_rgb"], 3)
            self.assertEqual(result["timestamp_pairs"], 2)
            self.assertEqual(result["exported"], 1)
            self.assertEqual(result["skip_counts"], {"no_depth_pair": 1, "missing_image": 1})
            self.assertEqual(
                (out / "associations.txt").read_text(),
                "0.000000000 rgb/000000.png -0.000030000 depth/000000.png\n",
            )
            values = cv2.imread(str(out / "depth" / "000000.png"), cv2.IMREAD_UNCHANGED)
            assert values is not None
            self.assertEqual(values.dtype, np.uint16)
            self.assertTrue(np.any(values == 0))
            self.assertAlmostEqual(float(np.median(values[values > 0])) / 1000, 1.0, places=2)
            self.assertEqual({p: hashlib.sha256(p.read_bytes()).hexdigest() for p in sha}, sha)
            with self.assertRaisesRegex(ValueError, "separate"):
                export(
                    dataset,
                    dataset / "out",
                    grass_pairs(dataset, 40_000_000),
                    grass_settings(camera),
                    camera,
                    40_000_000,
                )

    def test_tum_association_uses_each_depth_at_most_once(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "rgb.txt").write_text(
                "1300000000.010000 rgb/0.png\n1300000000.025000 rgb/1.png\n"
            )
            (root / "depth.txt").write_text("1300000000.019000 depth/0.png\n")
            first, second = tum_pairs(root, 20_000_000)
            self.assertIsNone(first.depth)
            self.assertEqual(second.gap_ns, 6_000_000)


def _state(frame: int, state: str | None, map_id: int | None, resets: int | None = 0) -> Sample:
    return Sample(
        frame,
        frame * 100_000_000,
        True,
        frame if state else None,
        "",
        state=state,
        map_id=map_id,
        resets=resets,
        position=(float(frame), 0.0, 0.0) if state == "OK" else None,
    )


class ReportTests(unittest.TestCase):
    def test_segments_break_across_loss_missing_frames_map_switch_and_reset(self) -> None:
        rows = [
            _state(0, "OK", 0),
            _state(1, "OK", 0),
            _state(2, "LOST", 0),
            _state(3, "OK", 0, 1),
            _state(4, "OK", 0, 1),
            _state(5, "OK", 1, 1),
            _state(7, "OK", 1, 1),
            _state(8, None, None),
            _state(9, "LOST", 1, 1),
            _state(11, "OK", 1, 1),
        ]
        self.assertEqual(
            [[s.frame for s in c] for c in pose_chunks(rows)], [[0, 1], [3, 4], [5], [7], [11]]
        )
        first, second = loss_intervals(rows)
        self.assertEqual(first["recovery_frame"], 3)
        self.assertEqual(first["time_to_recovery_s"], 0.1)
        self.assertIs(first["resumed_same_observed_map_generation"], False)
        self.assertIsNone(second["recovery_frame"])
        self.assertEqual(
            [(e["frame"], e["event"]) for e in map_events(rows)],
            [
                (0, "first_observation_of_map"),
                (3, "active_map_reset_applied"),
                (5, "first_observation_of_map"),
                (5, "active_map_changed"),
            ],
        )

    def test_summary_coverage_uses_states_and_separate_pose_count(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            (out / "export_manifest.json").write_text(
                json.dumps({"dataset": "20261106_085224", "time_origin_ns": 10_000})
            )
            (out / "run_manifest.json").write_text('{"status": "run_failed"}')
            (out / "frame_mapping.csv").write_text(
                "source_frame,timestamp_ns,depth_timestamp_ns,input_index,skip_reason\n"
                "94,10000,10000,0,\n95,11000,11000,1,\n96,12000,,,no_depth_pair\n"
                "97,13000,13000,2,\n98,14000,14000,3,\n"
            )
            with (out / "tracker.csv").open("w") as file:
                writer = csv.writer(file)
                writer.writerow(
                    (
                        "input_index",
                        "source_frame",
                        "timestamp_ns",
                        "state",
                        "state_name",
                        "track_ms",
                        "pose_valid",
                        "map_id",
                        "active_map_resets",
                        "x_m",
                        "y_m",
                        "z_m",
                    )
                )
                writer.writerows(
                    [
                        [0, 94, 10000, 1, "NOT_INITIALIZED", 1, 0, 0, 0, "", "", ""],
                        [1, 95, 11000, 2, "OK", 1, 1, 0, 0, 0, 0, 0],
                        [2, 97, 13000, 3, "RECENTLY_LOST", 1, 0, 0, 0, "", "", ""],
                    ]
                )
            (out / "CameraTrajectory.txt").write_text("0.000003 0 0 0 0 0 0 1\n")
            result = report(out, out)
            counts = result["overall"]
            self.assertEqual(
                (
                    counts["source_rgb"],
                    counts["timestamp_paired"],
                    counts["submitted"],
                    counts["not_submitted"],
                ),
                (5, 4, 3, 2),
            )
            self.assertEqual(counts["ok_over_submitted"], 1 / 3)
            self.assertEqual(counts["ok_over_source_rgb"], 1 / 5)
            self.assertEqual(counts["final_pose_count"], 1)
            wind = result["segments"][1]
            self.assertEqual((wind["not_submitted"], wind["recently_lost"]), (2, 1))
            self.assertTrue((out / "tracking_timeline.png").is_file())
            self.assertTrue((out / "internal/online_native_map_trajectory.png").is_file())
            self.assertIn("world_trajectory_blocker", result)
