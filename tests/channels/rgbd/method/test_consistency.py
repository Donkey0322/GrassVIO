"""Pairs that share one shift are kept; pairs that jump are not."""

from __future__ import annotations

import unittest

from channels.rgbd.method.consistency import agree_on_shift
from channels.rgbd.method.sequence import PairScore, summarize
from channels.rgbd.method.types import MatchPair


def _score(matches: int, followed: int, jumped: int, dx: float) -> PairScore:
    return PairScore(0, 1, 33_000_000, 100, 100, matches, followed, jumped, dx, 0.0)


def _pair(index: int, dx: float, dy: float) -> MatchPair:
    return {
        "index_a": index,
        "index_b": index,
        "x_a": 100.0,
        "y_a": 80.0,
        "x_b": 100.0 + dx,
        "y_b": 80.0 + dy,
    }


class ShiftAgreementTest(unittest.TestCase):
    def test_median_shift_keeps_the_cluster(self) -> None:
        matches = [_pair(index, -15.0, 0.5) for index in range(10)]
        matches.extend(_pair(index, 40.0, -30.0) for index in range(10, 13))
        agreement = agree_on_shift(matches, tolerance_px=5.0)
        self.assertAlmostEqual(agreement.dx, -15.0)
        self.assertAlmostEqual(agreement.dy, 0.5)
        self.assertEqual(len(agreement.followed), 10)
        self.assertEqual(len(agreement.jumped), 3)

    def test_summary_uses_the_middle_pair(self) -> None:
        scores = [
            _score(matches=10, followed=10, jumped=0, dx=0.0),
            _score(matches=20, followed=10, jumped=10, dx=4.0),
            _score(matches=30, followed=30, jumped=0, dx=8.0),
        ]
        summary = summarize(scores)
        self.assertEqual(summary.pairs, 3)
        self.assertEqual(summary.median_matches, 20.0)
        self.assertEqual(summary.median_followed, 10.0)
        self.assertEqual(summary.median_jumped, 0.0)
        self.assertEqual(summary.median_followed_fraction, 1.0)
        self.assertEqual(summary.median_dx, 4.0)

    def test_empty_matches_have_no_shift(self) -> None:
        agreement = agree_on_shift([])
        self.assertEqual(agreement.dx, 0.0)
        self.assertEqual(agreement.dy, 0.0)
        self.assertEqual(agreement.followed, ())
        self.assertEqual(agreement.jumped, ())


if __name__ == "__main__":
    unittest.main()
