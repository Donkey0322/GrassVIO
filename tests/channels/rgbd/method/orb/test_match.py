"""ORB pairs a shifted copy of the same picture."""

from __future__ import annotations

import unittest

import numpy as np

from channels.rgbd.method.errors import FeatureError
from channels.rgbd.method.orb import Orb
from channels.rgbd.method.registry import match_method


def _picture(shift_x: int) -> tuple[np.ndarray, np.ndarray]:
    """Two overlapping crops. A mark at x in the first crop is at x - shift_x in the second."""
    width = 400
    height = 240
    canvas = np.full((height, width), 20, dtype=np.uint8)
    spots = (
        (30, 30),
        (90, 40),
        (160, 25),
        (230, 50),
        (300, 35),
        (40, 110),
        (120, 130),
        (200, 100),
        (280, 140),
        (50, 180),
        (150, 170),
        (250, 190),
    )
    for seed, (x, y) in enumerate(spots):
        rng = np.random.default_rng(100 + seed)
        patch = (rng.integers(0, 4, size=(36, 36)) * 70).astype(np.uint8)
        canvas[y : y + 36, x : x + 36] = patch
    return canvas[:, : width - shift_x], canvas[:, shift_x:]


class OrbShiftTest(unittest.TestCase):
    def test_pairs_follow_the_shift(self) -> None:
        shift_x = 15
        image_a, image_b = _picture(shift_x)
        result = Orb().match(image_a, image_b)
        followed = [
            pair
            for pair in result["matches"]
            if abs((pair["x_b"] - pair["x_a"]) + shift_x) <= 2
            and abs(pair["y_b"] - pair["y_a"]) <= 2
        ]
        self.assertGreaterEqual(len(followed), 8)

    def test_unknown_method_is_rejected(self) -> None:
        image_a, image_b = _picture(15)
        with self.assertRaises(FeatureError):
            match_method("not-a-method", image_a, image_b)


if __name__ == "__main__":
    unittest.main()
