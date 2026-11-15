"""Two-frame PnP odometry recovers a known motion on a planar scene."""

from __future__ import annotations

import unittest

import numpy as np

from channels.calibration import COLOR
from channels.geometry import euler_rotation
from channels.rgbd.method.types import MatchPair
from channels.rgbd.pose.pnp import estimate_pose, pose_error


def _matches(
    rotation: np.ndarray,
    translation: np.ndarray,
    camera_matrix: np.ndarray,
    count: int = 80,
) -> list[MatchPair]:
    rng = np.random.default_rng(3)
    pairs: list[MatchPair] = []
    for index in range(count):
        u = float(rng.uniform(80, 560))
        v = float(rng.uniform(80, 400))
        ray = np.linalg.inv(camera_matrix) @ np.array([u, v, 1.0])
        point_a = 1.0 * ray
        point_b = rotation @ point_a + translation
        projected = camera_matrix @ point_b
        pairs.append(
            {
                "index_a": index,
                "index_b": index,
                "x_a": u,
                "y_a": v,
                "x_b": float(projected[0] / projected[2]),
                "y_b": float(projected[1] / projected[2]),
            }
        )
    return pairs


class PoseFromDepthTests(unittest.TestCase):
    def setUp(self) -> None:
        self.k = COLOR.matrix()
        self.rotation = euler_rotation((2.0, -3.0, 5.0))
        self.translation = np.array([0.04, -0.02, 0.06])
        self.depth = np.full((480, 640), 1000, dtype=np.uint16)

    def test_recovers_known_motion(self) -> None:
        pairs = _matches(self.rotation, self.translation, self.k)
        estimate = estimate_pose(tuple(pairs), self.depth, self.k)
        self.assertTrue(estimate.ok)
        error = pose_error(estimate, self.rotation, self.translation)
        assert error is not None
        self.assertLess(error.rotation_deg, 0.05)
        self.assertLess(error.translation_m, 0.002)

    def test_gross_outliers_are_rejected(self) -> None:
        pairs = _matches(self.rotation, self.translation, self.k)
        for pair in pairs[:15]:
            pair["x_b"] += 120.0
            pair["y_b"] -= 90.0
        estimate = estimate_pose(tuple(pairs), self.depth, self.k)
        error = pose_error(estimate, self.rotation, self.translation)
        assert error is not None
        self.assertLess(error.rotation_deg, 0.2)
        self.assertLessEqual(estimate.inliers, 65)

    def test_zero_depth_is_missing_not_distance(self) -> None:
        pairs = _matches(self.rotation, self.translation, self.k)
        estimate = estimate_pose(tuple(pairs), np.zeros_like(self.depth), self.k)
        self.assertFalse(estimate.ok)
        self.assertEqual(estimate.with_depth, 0)
        self.assertIsNone(pose_error(estimate, self.rotation, self.translation))

    def test_pure_rotation_has_no_translation_direction(self) -> None:
        zero = np.zeros(3)
        pairs = _matches(self.rotation, zero, self.k)
        estimate = estimate_pose(tuple(pairs), self.depth, self.k)
        error = pose_error(estimate, self.rotation, zero)
        assert error is not None
        self.assertIsNone(error.direction_deg)
        self.assertLess(error.translation_m, 0.01)

    def test_too_few_matches_fail(self) -> None:
        pairs = _matches(self.rotation, self.translation, self.k, count=4)
        self.assertFalse(estimate_pose(tuple(pairs), self.depth, self.k).ok)


if __name__ == "__main__":
    unittest.main()
