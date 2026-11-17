"""Tests for the IMU drift onset detector."""

# Tests call the production module's private detection helper.
# pyright: reportPrivateUsage=false

from __future__ import annotations

import unittest

import numpy as np

from scripts.analysis.imu.drift import _contiguous_runs, _detect_onset


class DetectOnsetTest(unittest.TestCase):
    def test_sustained_crossing_is_detected(self) -> None:
        errors = np.asarray([0.0] * 20 + [0.5] * 5, dtype=float)
        onset, baseline, effective = _detect_onset(errors, 0.03, 5, 20)
        self.assertEqual(onset, 20)
        self.assertAlmostEqual(baseline, 0.0, places=9)
        self.assertAlmostEqual(effective, 0.03, places=9)

    def test_brief_crossing_is_not_confirmed(self) -> None:
        errors = np.asarray([0.0] * 20 + [0.5, 0.5, 0.0, 0.0, 0.0], dtype=float)
        onset, _, _ = _detect_onset(errors, 0.03, 5, 20)
        self.assertIsNone(onset)

    def test_below_threshold_has_no_onset(self) -> None:
        errors = np.asarray([0.0] * 20 + [0.01] * 5, dtype=float)
        onset, _, _ = _detect_onset(errors, 0.03, 5, 20)
        self.assertIsNone(onset)


class ContiguousRunsTest(unittest.TestCase):
    def test_finds_contiguous_true_blocks(self) -> None:
        mask = np.asarray([False, True, True, False, True, False, True, True])
        self.assertEqual(_contiguous_runs(mask), [(1, 3), (4, 5), (6, 8)])


if __name__ == "__main__":
    unittest.main()
