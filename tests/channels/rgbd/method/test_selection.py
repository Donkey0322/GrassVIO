"""Descriptor-ratio and RANSAC feature selection."""

from __future__ import annotations

import unittest

from channels.rgbd.method.selection import select_matches
from channels.rgbd.method.types import MatchPair


def _pair(
    index: int,
    x: float,
    y: float,
    target_x: float,
    target_y: float,
    ratio: float,
) -> MatchPair:
    return {
        "index_a": index,
        "index_b": index,
        "x_a": x,
        "y_a": y,
        "x_b": target_x,
        "y_b": target_y,
        "distance": ratio * 10.0,
        "second_distance": 10.0,
        "ratio": ratio,
        "margin": 10.0 - ratio * 10.0,
    }


class FeatureSelectionTest(unittest.TestCase):
    def test_ratio_and_ransac_remove_different_bad_pairs(self) -> None:
        locations = (
            (10.0, 10.0),
            (30.0, 10.0),
            (50.0, 10.0),
            (10.0, 30.0),
            (30.0, 30.0),
            (50.0, 30.0),
            (10.0, 50.0),
            (50.0, 50.0),
        )
        matches = [
            _pair(index, x, y, x + 5.0, y - 2.0, 0.5) for index, (x, y) in enumerate(locations)
        ]
        matches.append(_pair(8, 30.0, 50.0, 35.0, 48.0, 0.95))
        matches.append(_pair(9, 70.0, 60.0, 5.0, 5.0, 0.5))

        result = select_matches(matches, ratio_threshold=0.8, reprojection_threshold_px=1.0)

        self.assertTrue(result.homography_found)
        self.assertEqual(len(result.ratio_rejected), 1)
        self.assertEqual(result.ratio_rejected[0]["index_a"], 8)
        self.assertEqual(len(result.geometric_rejected), 1)
        self.assertEqual(result.geometric_rejected[0]["index_a"], 9)
        self.assertEqual(len(result.selected), 8)

    def test_fewer_than_four_candidates_cannot_fit_geometry(self) -> None:
        matches = [
            _pair(index, float(index), 0.0, float(index + 1), 0.0, 0.5) for index in range(3)
        ]
        result = select_matches(matches)
        self.assertFalse(result.homography_found)
        self.assertEqual(result.selected, ())


if __name__ == "__main__":
    unittest.main()
