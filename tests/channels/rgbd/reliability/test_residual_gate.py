"""Residual-vector identity and the clean 90% gate."""

# NumPy reductions are typed as partially unknown.
# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false
# pyright: reportUnknownVariableType=false

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from channels.rgbd.reliability.residual_gate import (
    add_offsets,
    gate_decision,
    magnitudes,
    projection_residual,
    retention_threshold,
    shared_threshold,
)
from scripts.analysis.rgbd.reliability.residual_gate import main


class ResidualIdentityTests(unittest.TestCase):
    def test_same_and_opposite_directions(self) -> None:
        original = np.array([[8.0, 0.0]])
        same = add_offsets(original, (0,), np.array([[6.0, 0.0]]))
        opposite = add_offsets(original, (0,), np.array([[-6.0, 0.0]]))
        self.assertAlmostEqual(float(magnitudes(same)[0]), 14.0)
        self.assertAlmostEqual(float(magnitudes(opposite)[0]), 2.0)

    def test_projection_adds_the_offset(self) -> None:
        camera = np.array([[400.0, 0.0, 320.0], [0.0, 400.0, 240.0], [0.0, 0.0, 1.0]])
        source = np.array([[320.0, 240.0], [300.0, 200.0]])
        depth = np.array([2.0, 2.5])
        target = source + np.array([[8.0, 0.0], [1.0, -2.0]])
        original = projection_residual(source, target, depth, np.eye(3), np.zeros(3), camera)
        offsets = np.array([[6.0, 0.0], [-6.0, 0.0]])
        added = add_offsets(original, (0, 1), offsets)
        recomputed = projection_residual(
            source, target + offsets, depth, np.eye(3), np.zeros(3), camera
        )
        self.assertTrue(np.allclose(added, recomputed, equal_nan=True))
        self.assertAlmostEqual(float(magnitudes(added)[0]), 14.0)

    def test_missing_depth_stays_unscorable(self) -> None:
        camera = np.eye(3)
        residual = projection_residual(
            np.array([[10.0, 10.0]]),
            np.array([[12.0, 10.0]]),
            np.array([np.nan]),
            np.eye(3),
            np.zeros(3),
            camera,
        )
        kept, finite = gate_decision(magnitudes(residual), 1.0)
        self.assertFalse(bool(finite[0]))
        self.assertFalse(bool(kept[0]))


class GateCalibrationTests(unittest.TestCase):
    def test_ties_stay_together(self) -> None:
        values = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 2.0])
        calibrated = retention_threshold(values)
        self.assertEqual(calibrated.minimum_keep, 9)
        self.assertEqual(calibrated.threshold_px, 2.0)
        self.assertEqual(calibrated.kept, 10)
        self.assertGreater(calibrated.retention, 0.90)

    def test_shared_threshold_is_the_maximum(self) -> None:
        tight = retention_threshold(np.full(10, 0.2))
        loose = retention_threshold(np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=float))
        shared = shared_threshold([tight, loose])
        self.assertEqual(shared, loose.threshold_px)
        kept, finite = gate_decision(np.full(10, 0.2), shared)
        self.assertEqual(int(kept.sum()), int(finite.sum()))
        self.assertGreaterEqual(int(kept.sum()) / int(finite.sum()), 0.90)

    def test_nonfinite_is_not_a_rejection(self) -> None:
        kept, finite = gate_decision(np.array([0.1, np.nan, 5.0]), 1.0)
        self.assertEqual(kept.tolist(), [True, False, False])
        self.assertEqual(finite.tolist(), [True, False, True])


class DryRunTests(unittest.TestCase):
    def test_dry_run_writes_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            destination = Path(tmp) / "residual-gate"
            code = main(["--dry-run", "--out", str(destination)])
            self.assertEqual(code, 0)
            self.assertFalse(destination.exists())
