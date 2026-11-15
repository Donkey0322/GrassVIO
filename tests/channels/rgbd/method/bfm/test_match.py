# Third-party stubs type OpenCV, NumPy, Matplotlib, or SciPy values as Unknown.
# pyright: reportUnknownMemberType=false
"""BFM pairs a shifted copy of the same picture, and ignores in-plane rotation."""

from __future__ import annotations

import unittest

import numpy as np

from channels.rgbd.method.bfm import Bfm
from channels.rgbd.method.bfm.moments import magnitudes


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


class BfmShiftTest(unittest.TestCase):
    def test_pairs_follow_the_shift(self) -> None:
        shift_x = 15
        image_a, image_b = _picture(shift_x)
        result = Bfm().match(image_a, image_b)
        followed = [
            pair
            for pair in result["matches"]
            if abs((pair["x_b"] - pair["x_a"]) + shift_x) <= 2
            and abs(pair["y_b"] - pair["y_a"]) <= 2
        ]
        self.assertGreaterEqual(len(followed), 8)

    def test_quarter_turn_keeps_the_magnitude(self) -> None:
        rng = np.random.default_rng(0)
        patch = rng.integers(0, 256, size=(32, 32), dtype=np.uint8)
        before = magnitudes(patch, order=5)
        after = magnitudes(np.rot90(patch), order=5)
        self.assertLess(float(np.max(np.abs(before - after))), 1e-5)

    def test_circular_patch_has_no_low_angular_frequency(self) -> None:
        size = 32
        order = 4
        yy, xx = np.mgrid[0:size, 0:size]
        center = (size - 1) / 2.0
        radius = np.sqrt((xx - center) ** 2 + (yy - center) ** 2)
        patch = (radius <= 8.0).astype(np.float64)
        moment = magnitudes(patch, order).reshape(order, order + 1)
        self.assertGreater(float(moment[:, 0].max()), 0.0)
        self.assertLess(float(moment[:, 1:4].max()), 1e-6)


if __name__ == "__main__":
    unittest.main()
