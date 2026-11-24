# Third-party stubs type OpenCV and NumPy values as Unknown.
# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false, reportUnknownVariableType=false
"""Trajectory evaluation keeps step rows when the accumulated path has stopped."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path
from typing import cast

import cv2
import numpy as np

from channels.calibration import COLOR
from channels.rgbd.method.types import MatchPair
from channels.rgbd.reliability.matches import MatchCues, filter_scored_matches, fuse_match_cues
from channels.rgbd.reliability.scoring import ReliabilityWeights
from channels.rgbd.trajectory.evaluation import RelativeStep, accumulate
from extract.repo import repo_root
from scripts.analysis.rgbd.reliability.trajectory import (
    SolvedStep,
    build_case_rows,
    cue_cache_key,
    main,
    match_cache_key,
    pose_cache_key,
    summarize_case,
)


def _step(translation_x: float = 0.0) -> RelativeStep:
    return RelativeStep(True, np.eye(3), np.array([translation_x, 0.0, 0.0]))


def _solved(step: RelativeStep) -> SolvedStep:
    return SolvedStep(step, 3, 3, 0.4, 4, 3, 1, 4, 3, 1, 3, 0.5, 40.0)


class TrajectoryTableTests(unittest.TestCase):
    def test_a_later_pair_remains_after_the_path_stops(self) -> None:
        truth = [_step(0.1), _step(0.1), _step(0.1)]
        frames = accumulate(truth)
        unfiltered = [
            _solved(_step(0.1)),
            _solved(RelativeStep(False, None, None)),
            _solved(_step(0.2)),
        ]
        filtered = [_solved(_step(0.1)) for _ in truth]
        pairs, trajectory = build_case_rows({}, frames, truth, unfiltered, filtered, 33_333_333)
        later = [row for row in pairs if row["method"] == "unfiltered" and row["pair_index"] == "2"]
        self.assertEqual(later[0]["success"], "yes")
        self.assertNotEqual(later[0]["tx_m"], "")
        stopped = [
            row for row in trajectory if row["method"] == "unfiltered" and row["frame"] == "2"
        ]
        self.assertEqual(stopped[0]["reached"], "no")
        self.assertEqual(stopped[0]["x_m"], "")
        summary = summarize_case({}, frames, unfiltered, filtered, 1e-6)
        self.assertEqual(summary["outcome"], "incomplete")
        self.assertEqual(summary["unfiltered_end_position_m"], "")
        self.assertEqual(summary["position_delta_m"], "")
        self.assertNotEqual(summary["filtered_end_position_m"], "")

    def test_weights_change_selection_and_cache_keys_change_with_their_inputs(self) -> None:
        matches = [
            {"index_a": 0, "index_b": 0, "x_a": 1.0, "y_a": 1.0, "x_b": 2.0, "y_b": 2.0},
            {"index_a": 1, "index_b": 1, "x_a": 3.0, "y_a": 3.0, "x_b": 4.0, "y_b": 4.0},
            {"index_a": 2, "index_b": 2, "x_a": 5.0, "y_a": 5.0, "x_b": 6.0, "y_b": 6.0},
        ]
        cues = (
            MatchCues(0, 1.0, 1.0, 1.0, 1.0, 0.2, 0.9, True),
            MatchCues(1, 1.0, 1.0, 1.0, 1.0, 0.9, 0.2, True),
            MatchCues(2, None, None, None, None, None, None, False),
        )
        prefer_deformation = ReliabilityWeights(0.0, 10.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        prefer_spatial = ReliabilityWeights(10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        typed_matches = cast("list[MatchPair]", matches)
        first = filter_scored_matches(
            typed_matches, fuse_match_cues(cues, prefer_deformation), "spatial", 0.5
        )
        second = filter_scored_matches(
            typed_matches, fuse_match_cues(cues, prefer_spatial), "spatial", 0.5
        )
        self.assertEqual(len(matches), 3)
        self.assertIn(id(matches[2]), {id(pair) for pair in first.kept})
        self.assertIn(id(matches[2]), {id(pair) for pair in second.kept})
        self.assertNotEqual([id(pair) for pair in first.kept], [id(pair) for pair in second.kept])
        image = np.zeros((4, 4), dtype=np.uint8)
        changed = image.copy()
        changed[0, 0] = 1
        mask = np.ones((4, 4), dtype=bool)
        match_key = match_cache_key(image, image, mask, mask)
        self.assertNotEqual(match_key, match_cache_key(changed, image, mask, mask))
        depth = np.ones((4, 4), dtype=np.float64)
        cue = cue_cache_key(match_key, depth, np.eye(3), np.zeros(3), 80.0, 4, (4.0, 4.0, 4.0, 4.0))
        self.assertNotEqual(
            cue,
            cue_cache_key(
                match_key,
                depth,
                np.eye(3),
                np.array([0.1, 0.0, 0.0]),
                80.0,
                4,
                (4.0, 4.0, 4.0, 4.0),
            ),
        )
        pose = pose_cache_key(match_key, depth, (0, 1, 2), 11, np.eye(3))
        self.assertNotEqual(pose, pose_cache_key(match_key, depth, (0, 1), 11, np.eye(3)))
        self.assertNotEqual(pose, pose_cache_key(match_key, depth, (0, 1, 2), 33, np.eye(3)))

    def test_cold_start_smoke_uses_only_the_temp_tree_and_tracked_weights(self) -> None:
        root = repo_root()
        weights = root / "data" / "experiments" / "reliability_trajectory_weights.json"
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            source = base / "extract" / "rec"
            (source / "rgb").mkdir(parents=True)
            image = np.zeros((COLOR.height, COLOR.width, 3), dtype=np.uint8)
            for row in range(0, COLOR.height, 12):
                for column in range(0, COLOR.width, 12):
                    if ((row // 12) + (column // 12)) % 2 == 0:
                        image[row : row + 12, column : column + 12] = (20, 180, 60)
            self.assertTrue(cv2.imwrite(str(source / "rgb" / "000000.png"), image))
            (source / "rgb_timestamps.csv").write_text(
                "index,filename,timestamp_ns,global_timestamp_ns\n0,000000.png,0,0\n",
                encoding="utf-8",
            )
            sources = base / "sources.csv"
            sources.write_text(
                "experiment,recording,frame,role\nreliability_trajectory,rec,0,texture\n",
                encoding="utf-8",
            )
            config: dict[str, object] = {
                "schema_version": 1,
                "sources_experiment": "reliability_trajectory",
                "weights": str(weights),
                "provenance": {"note": "unit cold start", "selected_alpha": 0.5},
                "frame_interval_ns": 33333333,
                "border_px": 8,
                "minimum_valid_fraction": 0.6,
                "dynamic_motion_px": 0.5,
                "tie_tolerance": 1e-6,
                "primary_retention": 0.9,
                "metric_version": "trajectory-evaluation-1",
                "gentle_arc": {"radius_m": 0.25, "arc_deg": 45.0, "yaw_deg": 8.0},
                "presentation": {
                    "motions": ["stationary"],
                    "winds": ["none"],
                    "biases_deg": [0.0],
                    "retention": 1.0,
                },
                "smoke": {
                    "frames": 2,
                    "motion_profiles": ["stationary"],
                    "wind_profiles": ["none"],
                    "prediction_bias_deg": [0.0],
                    "simulation_seeds": [11],
                    "pnp_seeds": [11],
                    "retentions": [1.0, 0.9],
                    "first_source_only": True,
                },
            }
            config_path = base / "config.json"
            config_path.write_text(json.dumps(config), encoding="utf-8")
            analysis = base / "analysis"
            simulation = base / "simulation"
            code = main(
                [
                    "--profile",
                    "smoke",
                    "--config",
                    str(config_path),
                    "--sources",
                    str(sources),
                    "--weights",
                    str(weights),
                    "--out",
                    str(analysis),
                    "--simulation-root",
                    str(simulation),
                    "--source-root",
                    str(base / "extract"),
                    "--data",
                    str(base / "data"),
                    "--jobs",
                    "1",
                ]
            )
            self.assertEqual(code, 0)
            self.assertFalse(str(analysis).startswith(str(root / "out")))
            frozen = (analysis / "weights.frozen.json").read_bytes()
            self.assertEqual(frozen, weights.read_bytes())
            with (analysis / "pairs.csv").open(encoding="utf-8") as handle:
                pairs = list(csv.DictReader(handle))
            methods = {row["method"] for row in pairs}
            self.assertEqual(methods, {"ground_truth", "unfiltered", "filtered"})
            full = [row for row in pairs if row["retention"].startswith("1")]
            unfiltered = [row for row in full if row["method"] == "unfiltered"]
            filtered = [row for row in full if row["method"] == "filtered"]
            self.assertEqual([row["r00"] for row in unfiltered], [row["r00"] for row in filtered])
            self.assertEqual([row["tx_m"] for row in unfiltered], [row["tx_m"] for row in filtered])
            match_files = list(simulation.rglob("cache/matches/*.npz"))
            self.assertEqual(len(match_files), 1)
            match_mtime = match_files[0].stat().st_mtime_ns
            pose_files = {path.name for path in simulation.rglob("cache/poses/*.npz")}
            smoke = config["smoke"]
            if not isinstance(smoke, dict):
                raise AssertionError("smoke profile")
            smoke["retentions"] = [0.5]
            config_path.write_text(json.dumps(config), encoding="utf-8")
            second = main(
                [
                    "--profile",
                    "smoke",
                    "--config",
                    str(config_path),
                    "--sources",
                    str(sources),
                    "--weights",
                    str(weights),
                    "--out",
                    str(base / "analysis_retention"),
                    "--simulation-root",
                    str(simulation),
                    "--source-root",
                    str(base / "extract"),
                    "--data",
                    str(base / "data"),
                    "--jobs",
                    "1",
                ]
            )
            self.assertEqual(second, 0)
            self.assertEqual(match_files[0].stat().st_mtime_ns, match_mtime)
            self.assertTrue(pose_files)
            report = (analysis / "report.md").read_text(encoding="utf-8")
            self.assertIn("not an improvement", report)
            self.assertIn("position error only", report)
            self.assertIn("Frame 0 is excluded", report)
            self.assertIn("not the endpoint error", report)
            self.assertIn("Orientation error is reported separately", report)
            self.assertIn("Ground truth", report)


if __name__ == "__main__":
    unittest.main()
