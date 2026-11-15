# Third-party stubs type OpenCV, NumPy, Matplotlib, or SciPy values as Unknown.
# pyright: reportUnknownMemberType=false
"""Wind on one half of a still frame scores below the half that stays put."""

from __future__ import annotations

import unittest

import numpy as np

from channels.calibration import COLOR
from channels.rgbd.simulation.deformation import score_still_wind


def _lawn() -> np.ndarray:
    image = np.full((480, 640), 40, dtype=np.uint8)
    rng = np.random.default_rng(1)
    image = np.clip(image.astype(np.int16) + rng.integers(0, 30, size=image.shape), 0, 255).astype(
        np.uint8
    )
    for y in range(24, 456, 16):
        for x in range(24, 616, 16):
            image[y : y + 3, x : x + 3] = 230
    return image


class StillWindTests(unittest.TestCase):
    def test_wind_side_scores_below_the_still_side(self) -> None:
        result = score_still_wind(_lawn(), COLOR.matrix(), split_x=320)
        still = result.still.reliability
        wind = result.wind.reliability
        assert still is not None and wind is not None
        self.assertGreater(result.still.count, 10)
        self.assertGreater(result.wind.count, 10)
        self.assertGreater(still, 0.8)
        self.assertLess(wind, still - 0.15)


if __name__ == "__main__":
    unittest.main()
