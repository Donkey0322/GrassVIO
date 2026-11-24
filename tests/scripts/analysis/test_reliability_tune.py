# Third-party stubs type OpenCV, NumPy, Matplotlib, or SciPy values as Unknown.
# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false, reportUnknownVariableType=false
"""The weight choice uses train and validation only, and a smoke run can resume."""

from __future__ import annotations

import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from typing import cast

import cv2
import numpy as np

from channels.calibration import COLOR
from channels.rgbd.method.errors import FeatureError
from channels.rgbd.reliability.config import load_weight_artifact
from scripts.analysis.rgbd.reliability.tune import (
    Attempt,
    alpha_grid,
    assigned_sources,
    choose_weights,
    cue_cache_key,
    label_cache_key,
    load_experiment,
    main,
    match_cache_key,
)


def _attempt(
    pair: str,
    success: bool,
    rotation: float | None,
    center: float | None,
    *,
    wind: str = "none",
    bias: float = 0.0,
) -> Attempt:
    return Attempt("stationary", wind, bias, pair, 11, success, rotation, center)


class SelectionTests(unittest.TestCase):
    def test_the_grid_contains_the_current_ratio(self) -> None:
        values = alpha_grid(0.05, 5 / 9, True)
        self.assertEqual(len(values), 22)
        self.assertIn(0.0, values)
        self.assertIn(1.0, values)
        self.assertTrue(any(abs(item - 5 / 9) < 1e-12 for item in values))

    def test_a_candidate_cannot_win_by_dropping_failures(self) -> None:
        off = [_attempt("a", True, 1.0, 0.01), _attempt("b", True, 1.0, 0.01)]
        dropped = [_attempt("a", True, 0.0, 0.0)]
        complete = [
            _attempt("a", True, 0.2, 0.002),
            _attempt("b", True, 0.2, 0.002),
        ]
        choice = choose_weights(
            {0.0: dropped, 1.0: complete},
            off,
            {0.0: dropped, 1.0: complete},
            off,
            current_alpha=5 / 9,
            shortlist=2,
            rotation_norm_deg=0.1,
            position_norm_m=0.005,
            failure_loss=10.0,
            tie_tolerance=1e-6,
        )
        self.assertEqual(choice.status, "selected")
        self.assertAlmostEqual(choice.alpha, 1.0)
        self.assertFalse(choice.train[0].alpha == 0.0 and choice.train[0].eligible)

    def test_validation_chooses_and_there_is_no_test_argument(self) -> None:
        easy = [_attempt("a", True, 0.0, 0.0)]
        hard = [_attempt("a", True, 1.0, 0.01)]
        choice = choose_weights(
            {0.0: easy, 1.0: hard},
            easy,
            {0.0: hard, 1.0: easy},
            easy,
            current_alpha=5 / 9,
            shortlist=2,
            rotation_norm_deg=0.1,
            position_norm_m=0.005,
            failure_loss=10.0,
            tie_tolerance=1e-6,
        )
        self.assertAlmostEqual(choice.alpha, 1.0)
        self.assertFalse(hasattr(choose_weights, "test"))

    def test_overlapping_recordings_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            config = root / "config.json"
            manifest = root / "sources.csv"
            config.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "sources_experiment": "reliability_tuning",
                        "splits": {
                            "train": ["rec_a"],
                            "validation": ["rec_a"],
                            "test": ["rec_b"],
                        },
                        "frames": 2,
                        "border_px": 8,
                        "retain_fraction": 0.9,
                        "weight_sum": 4.5,
                        "current_alpha": "5/9",
                        "alpha_step": 1.0,
                        "include_current_ratio": True,
                        "failure_loss": 10,
                        "rotation_norm_deg": 0.1,
                        "position_norm_m": 0.005,
                        "tie_tolerance": 1e-6,
                        "shortlist": 1,
                        "correspondence_tolerance_px": 3,
                        "dynamic_motion_px": 0.5,
                        "pnp_seeds": [11],
                        "simulation_seeds": [11],
                        "random_seeds": [11],
                        "prediction_bias_deg": [0],
                        "motion_profiles": ["stationary"],
                        "wind_profiles": ["none"],
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(FeatureError):
                load_experiment(config, "full")
            manifest.write_text(
                "experiment,recording,frame,role\n"
                "reliability_tuning,rec_a,0,source\n"
                "reliability_tuning,rec_b,0,source\n"
                "reliability_tuning,rec_c,0,source\n",
                encoding="utf-8",
            )
            fixed = json.loads(config.read_text(encoding="utf-8"))
            fixed["splits"] = {
                "train": ["rec_a"],
                "validation": ["rec_b"],
                "test": ["rec_c"],
            }
            config.write_text(json.dumps(fixed), encoding="utf-8")
            experiment = load_experiment(config, "full")
            assigned_sources(experiment, manifest)

    def test_cache_keys_follow_the_changed_input(self) -> None:
        self.assertNotEqual(match_cache_key(b"one"), match_cache_key(b"two"))
        self.assertNotEqual(label_cache_key("same", 3.0, 0.5), label_cache_key("same", 3.0, 1.0))
        eye = np.eye(3)
        other = np.eye(3)
        other[0, 0] = 0.0
        axis = np.array([1.0, 0.0, 0.0])
        translation = np.zeros(3)
        self.assertNotEqual(
            cue_cache_key("match", 0.0, axis, eye, translation),
            cue_cache_key("match", 1.0, axis, eye, translation),
        )
        self.assertNotEqual(
            cue_cache_key("match", 0.0, axis, eye, translation),
            cue_cache_key("match", 0.0, axis, other, translation),
        )

    def test_smoke_run_selects_and_then_reuses_completed_trials(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            extracts = root / "extract"
            manifest = root / "sources.csv"
            config = root / "config.json"
            analysis = root / "analysis"
            simulation = root / "simulation"
            _write_sources(extracts, manifest)
            config.write_text(json.dumps(_tiny_config()), encoding="utf-8")
            argv = [
                "--config",
                str(config),
                "--profile",
                "smoke",
                "--source-root",
                str(extracts),
                "--data",
                str(manifest),
                "--out",
                str(analysis),
                "--simulation-out",
                str(simulation),
                "--jobs",
                "1",
            ]
            self.assertEqual(main(argv), 0)
            artifact = load_weight_artifact(analysis / "selected_weights.json")
            self.assertIn(artifact.selection_status, ("selected", "no_eligible_candidate"))
            self.assertEqual(artifact.profile, "smoke")
            trial_time = (analysis / "trials.csv").stat().st_mtime_ns
            match_file = next((analysis / "matches").glob("*.npz"))
            match_time = match_file.stat().st_mtime_ns
            self.assertEqual(main(argv), 0)
            self.assertEqual((analysis / "trials.csv").stat().st_mtime_ns, trial_time)
            self.assertEqual(match_file.stat().st_mtime_ns, match_time)
            texture = extracts / "rec_a" / "rgb" / "000000.png"
            image = cv2.imread(str(texture), cv2.IMREAD_COLOR)
            if image is None:
                raise RuntimeError("could not read the texture")
            image[30, 30] = (255, 0, 0)
            if not cv2.imwrite(str(texture), image):
                raise RuntimeError("could not rewrite the texture")
            self.assertEqual(main(argv), 0)
            self.assertGreater((analysis / "trials.csv").stat().st_mtime_ns, trial_time)

    def test_retain_fraction_changes_trial_identity_and_keeps_match_caches(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            extracts = root / "extract"
            manifest = root / "sources.csv"
            config_path = root / "config.json"
            analysis = root / "analysis"
            simulation = root / "simulation"
            _write_sources(extracts, manifest)
            document = _tiny_config()
            config_path.write_text(json.dumps(document), encoding="utf-8")
            argv = [
                "--config",
                str(config_path),
                "--profile",
                "smoke",
                "--source-root",
                str(extracts),
                "--data",
                str(manifest),
                "--out",
                str(analysis),
                "--simulation-out",
                str(simulation),
                "--jobs",
                "1",
            ]
            self.assertEqual(main(argv), 0)
            self.assertEqual(
                load_weight_artifact(analysis / "selected_weights.json").retain_fraction, 0.9
            )
            trial_time = (analysis / "trials.csv").stat().st_mtime_ns
            match_file = next((analysis / "matches").glob("*.npz"))
            match_time = match_file.stat().st_mtime_ns
            cue_file = next((analysis / "cues").glob("*.npz"))
            cue_time = cue_file.stat().st_mtime_ns
            document["retain_fraction"] = 0.5
            config_path.write_text(json.dumps(document), encoding="utf-8")
            captured = io.StringIO()
            with redirect_stdout(captured):
                self.assertEqual(main(argv), 0)
            text = captured.getvalue()
            self.assertIn("reused trials: 0", text)
            self.assertNotIn("reusing trials", text)
            self.assertGreater((analysis / "trials.csv").stat().st_mtime_ns, trial_time)
            self.assertEqual(match_file.stat().st_mtime_ns, match_time)
            self.assertEqual(cue_file.stat().st_mtime_ns, cue_time)
            self.assertEqual(
                load_weight_artifact(analysis / "selected_weights.json").retain_fraction, 0.5
            )

    def test_a_changed_schedule_keeps_only_the_current_trials(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            extracts = root / "extract"
            manifest = root / "sources.csv"
            config_path = root / "config.json"
            analysis = root / "analysis"
            simulation = root / "simulation"
            _write_sources(extracts, manifest)
            document = _tiny_config()
            argv = [
                "--config",
                str(config_path),
                "--profile",
                "smoke",
                "--source-root",
                str(extracts),
                "--data",
                str(manifest),
                "--out",
                str(analysis),
                "--simulation-out",
                str(simulation),
                "--jobs",
                "1",
            ]

            def run() -> None:
                config_path.write_text(json.dumps(document), encoding="utf-8")
                with redirect_stdout(io.StringIO()):
                    self.assertEqual(main(argv), 0)

            run()
            self.assertEqual(_summary_attempts(analysis / "summary.csv", "test", "off"), 1)
            match_file = next((analysis / "matches").glob("*.npz"))
            match_time = match_file.stat().st_mtime_ns
            cue_file = next((analysis / "cues").glob("*.npz"))
            cue_time = cue_file.stat().st_mtime_ns
            smoke = cast("dict[str, object]", document["smoke"])
            smoke["pnp_seeds"] = [33]
            run()
            self.assertEqual(_summary_attempts(analysis / "summary.csv", "test", "off"), 1)
            self.assertEqual(_trial_values(analysis / "trials.csv", "pnp_seed"), {"33"})
            self.assertEqual(match_file.stat().st_mtime_ns, match_time)
            self.assertEqual(cue_file.stat().st_mtime_ns, cue_time)
            smoke["prediction_bias_deg"] = [1]
            run()
            self.assertEqual(_summary_attempts(analysis / "summary.csv", "test", "off"), 1)
            self.assertEqual(_trial_values(analysis / "trials.csv", "prediction_bias_deg"), {"1"})
            document["splits"] = {
                "train": ["rec_c"],
                "validation": ["rec_b"],
                "test": ["rec_a"],
            }
            run()
            self.assertEqual(_summary_attempts(analysis / "summary.csv", "test", "off"), 1)
            test_rows = [
                row for row in _csv_rows(analysis / "trials.csv") if row["split"] == "test"
            ]
            self.assertEqual({row["recording"] for row in test_rows}, {"rec_a"})
            document["include_current_ratio"] = False
            run()
            alphas = {
                float(row["alpha"])
                for row in _csv_rows(analysis / "summary.csv")
                if row["split"] == "train" and row["method"] == "candidate"
            }
            self.assertTrue(alphas)
            self.assertTrue(all(min(abs(alpha - 0.0), abs(alpha - 1.0)) < 1e-9 for alpha in alphas))
            self.assertEqual(_summary_attempts(analysis / "summary.csv", "test", "off"), 1)


def _csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _summary_attempts(path: Path, split: str, method: str) -> int:
    matched = [row for row in _csv_rows(path) if row["split"] == split and row["method"] == method]
    if len(matched) != 1:
        raise AssertionError(f"{split} {method} appears {len(matched)} times")
    return int(matched[0]["attempts"])


def _trial_values(path: Path, column: str) -> set[str]:
    return {row[column] for row in _csv_rows(path)}


def _write_sources(extracts: Path, manifest: Path) -> None:
    manifest.write_text(
        "experiment,recording,frame,role\n"
        "reliability_tuning,rec_a,0,source\n"
        "reliability_tuning,rec_b,0,source\n"
        "reliability_tuning,rec_c,0,source\n",
        encoding="utf-8",
    )
    for index, recording in enumerate(("rec_a", "rec_b", "rec_c")):
        path = extracts / recording / "rgb"
        path.mkdir(parents=True)
        image = np.zeros((COLOR.height, COLOR.width, 3), dtype=np.uint8)
        image[::12, :, 1] = 180
        image[:, ::12, 0] = 140
        image[40 + 20 * index : 80 + 20 * index, 40:200] = (20, 200, 40)
        if not cv2.imwrite(str(path / "000000.png"), image):
            raise RuntimeError("could not write the synthetic texture")


def _tiny_config() -> dict[str, object]:
    return {
        "schema_version": 1,
        "sources_experiment": "reliability_tuning",
        "splits": {
            "train": ["rec_a"],
            "validation": ["rec_b"],
            "test": ["rec_c"],
        },
        "frames": 2,
        "border_px": 8,
        "retain_fraction": 0.9,
        "weight_sum": 4.5,
        "current_alpha": "5/9",
        "alpha_step": 1.0,
        "include_current_ratio": True,
        "failure_loss": 10,
        "rotation_norm_deg": 0.1,
        "position_norm_m": 0.005,
        "tie_tolerance": 1e-6,
        "shortlist": 1,
        "correspondence_tolerance_px": 3,
        "dynamic_motion_px": 0.5,
        "pnp_seeds": [11],
        "simulation_seeds": [11],
        "random_seeds": [11],
        "prediction_bias_deg": [0],
        "motion_profiles": ["stationary"],
        "wind_profiles": ["none"],
        "smoke": {
            "frames": 2,
            "motion_profiles": ["stationary"],
            "wind_profiles": ["none"],
            "simulation_seeds": [11],
            "pnp_seeds": [11],
            "random_seeds": [11],
            "prediction_bias_deg": [0],
        },
    }


if __name__ == "__main__":
    unittest.main()
