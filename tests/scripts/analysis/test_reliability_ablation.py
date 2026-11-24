"""Residual-fusion ablation guards and the repaired diagnostic fingerprint."""

# Tests call private diagnose helpers and build small tables.
# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false
# pyright: reportUnknownVariableType=false, reportPrivateUsage=false
# pyright: reportArgumentType=false

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from channels.rgbd.method.errors import FeatureError
from extract.repo import repo_root
from scripts.analysis.rgbd.reliability.ablate import _require_unseen, main
from scripts.analysis.rgbd.reliability.diagnose import (
    _contrast_examples,
    _diagnostic_schedule,
    _reusable_summary,
)
from scripts.plot.reliability_diagnostics import _ratio


class DiagnosticRepairTest(unittest.TestCase):
    def test_motion_tolerance_changes_the_schedule(self) -> None:
        config = json.loads(
            (repo_root() / "data/experiments/reliability_loop.json").read_text(encoding="utf-8")
        )
        sources = [{"recording": "a", "frame": 1, "sha256": "abc"}]
        original = _diagnostic_schedule("development", sources, "weights", config)
        changed = dict(config)
        changed["dynamic_motion_px"] = float(config["dynamic_motion_px"]) + 1.0
        self.assertNotEqual(
            original,
            _diagnostic_schedule("development", sources, "weights", changed),
        )

    def test_truncated_points_are_not_reused(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            destination = Path(temporary)
            points = destination / "points.npz"
            np.savez_compressed(
                points,
                pair_index=np.array([0], dtype=np.int32),
                residual_only=np.array([0.7], dtype=np.float64),
                fused=np.array([0.7], dtype=np.float64),
            )
            summary = {"coverage": {"candidates": 1}, "pairs": []}
            (destination / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
            (destination / "done.json").write_text(
                json.dumps(
                    {
                        "schedule_hash": "schedule",
                        "status": "complete",
                        "points_bytes": points.stat().st_size,
                        "points_rows": 1,
                    }
                ),
                encoding="utf-8",
            )
            self.assertIsNotNone(_reusable_summary(destination, "schedule"))
            points.write_bytes(points.read_bytes()[:20])
            self.assertIsNone(_reusable_summary(destination, "schedule"))

    def test_float32_scores_are_not_reused(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            destination = Path(temporary)
            points = destination / "points.npz"
            np.savez_compressed(
                points,
                pair_index=np.array([0], dtype=np.int32),
                residual_only=np.array([0.7], dtype=np.float32),
                fused=np.array([0.7], dtype=np.float32),
            )
            (destination / "summary.json").write_text(
                json.dumps({"coverage": {"candidates": 1}, "pairs": []}),
                encoding="utf-8",
            )
            (destination / "done.json").write_text(
                json.dumps(
                    {
                        "schedule_hash": "schedule",
                        "status": "complete",
                        "points_bytes": points.stat().st_size,
                        "points_rows": 1,
                    }
                ),
                encoding="utf-8",
            )
            self.assertIsNone(_reusable_summary(destination, "schedule"))

    def test_contrast_uses_each_scores_retention_threshold(self) -> None:
        static = []
        for index in range(10):
            static.append(
                {
                    "sequence_id": "seq",
                    "pair_index": 0,
                    "prior_deg": 0.0,
                    "candidate_index": index,
                    "category": "static-correct",
                    "residual_only": 0.99,
                    "fused": 0.99,
                }
            )
        unfair = {
            "sequence_id": "seq",
            "pair_index": 0,
            "prior_deg": 0.0,
            "candidate_index": 20,
            "category": "dynamic-correct",
            "residual_only": 0.65,
            "fused": 0.75,
        }
        fair = {
            "sequence_id": "seq",
            "pair_index": 0,
            "prior_deg": 0.0,
            "candidate_index": 21,
            "category": "dynamic-correct",
            "residual_only": 0.85,
            "fused": 0.995,
        }
        chosen = _contrast_examples([*static, unfair, fair])
        self.assertEqual(len(chosen), 1)
        self.assertEqual(chosen[0]["candidate_index"], 21)
        self.assertEqual(chosen[0]["contrast_definition"], "per-pair static retention >= 0.90")
        self.assertGreater(float(chosen[0]["residual_threshold"]), 0.70)
        self.assertGreater(float(chosen[0]["fused_threshold"]), 0.70)


class AblationGuardTest(unittest.TestCase):
    def test_dry_run_does_not_write(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary) / "ablation"
            code = main(
                [
                    "--dry-run",
                    "--out",
                    str(out),
                    "--config",
                    "data/experiments/reliability_ablation.json",
                ]
            )
            self.assertEqual(code, 0)
            self.assertFalse(out.exists())

    def test_observed_sources_cannot_be_evaluation(self) -> None:
        ablation = {
            "sources": {
                "development": [{"recording": "new", "frame": 1}],
                "evaluation": [{"recording": "20260926_102608b", "frame": 20}],
            }
        }
        with self.assertRaises(FeatureError):
            _require_unseen(ablation, repo_root() / "data/experiments/sources.csv")


class UnavailableRejectionTest(unittest.TestCase):
    def test_empty_dynamic_class_is_unavailable(self) -> None:
        rows = [{"residual_dynamic_rejected": "0", "residual_dynamic_total": "0"}]
        self.assertIsNone(_ratio(rows, "residual_dynamic_rejected", "residual_dynamic_total"))
        present = [
            {"residual_dynamic_rejected": "1", "residual_dynamic_total": "4"},
            {"residual_dynamic_rejected": "1", "residual_dynamic_total": "4"},
        ]
        self.assertEqual(
            _ratio(present, "residual_dynamic_rejected", "residual_dynamic_total"),
            0.25,
        )
