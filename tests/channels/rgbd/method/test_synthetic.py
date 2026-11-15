"""Ground-truth scoring for known image transformations."""

from __future__ import annotations

import unittest

import numpy as np

from channels.rgbd.method.score import evaluate_result, transform_point
from channels.rgbd.method.types import MatchResult
from scripts.analysis.rgbd.method.synthetic import affine_matrix


class SyntheticGroundTruthTest(unittest.TestCase):
    def test_translation_moves_a_point_by_the_known_amount(self) -> None:
        matrix = affine_matrix(640, 480, translation_px=12.0, rotation_deg=0.0)
        x, y = transform_point(matrix, 100.0, 80.0)
        self.assertAlmostEqual(x, 112.0)
        self.assertAlmostEqual(y, 80.0)

    def test_rotation_keeps_the_image_center_fixed(self) -> None:
        matrix = affine_matrix(641, 481, translation_px=0.0, rotation_deg=20.0)
        x, y = transform_point(matrix, 320.0, 240.0)
        self.assertAlmostEqual(x, 320.0)
        self.assertAlmostEqual(y, 240.0)

    def test_scoring_uses_transformed_ground_truth(self) -> None:
        matrix = affine_matrix(100, 100, translation_px=5.0, rotation_deg=0.0)
        result: MatchResult = {
            "points_a": [{"x": 10.0, "y": 10.0}, {"x": 20.0, "y": 20.0}],
            "points_b": [{"x": 15.0, "y": 10.0}, {"x": 90.0, "y": 90.0}],
            "matches": [
                {
                    "index_a": 0,
                    "index_b": 0,
                    "x_a": 10.0,
                    "y_a": 10.0,
                    "x_b": 15.0,
                    "y_b": 10.0,
                },
                {
                    "index_a": 1,
                    "index_b": 1,
                    "x_a": 20.0,
                    "y_a": 20.0,
                    "x_b": 90.0,
                    "y_b": 90.0,
                },
            ],
        }
        visible, repeated, retention, correct, wrong, precision, median_error = evaluate_result(
            result, matrix, width=100, height=100, tolerance_px=3.0
        )
        self.assertEqual(visible, 2)
        self.assertEqual(repeated, 1)
        self.assertEqual(retention, 0.5)
        self.assertEqual(correct, 1)
        self.assertEqual(wrong, 1)
        self.assertEqual(precision, 0.5)
        self.assertGreater(median_error, 40.0)

    def test_point_outside_target_is_not_correct(self) -> None:
        matrix = np.array([[1.0, 0.0, 20.0], [0.0, 1.0, 0.0]], dtype=np.float64)
        result: MatchResult = {
            "points_a": [{"x": 90.0, "y": 40.0}],
            "points_b": [{"x": 99.0, "y": 40.0}],
            "matches": [
                {
                    "index_a": 0,
                    "index_b": 0,
                    "x_a": 90.0,
                    "y_a": 40.0,
                    "x_b": 99.0,
                    "y_b": 40.0,
                }
            ],
        }
        visible, _, _, correct, wrong, _, _ = evaluate_result(
            result, matrix, width=100, height=100, tolerance_px=20.0
        )
        self.assertEqual(visible, 0)
        self.assertEqual(correct, 0)
        self.assertEqual(wrong, 1)


if __name__ == "__main__":
    unittest.main()
