# Third-party stubs type OpenCV, NumPy, Matplotlib, or SciPy values as Unknown.
# pyright: reportUnknownMemberType=false
"""Shared depth alignment stays on the color camera and in millimeters."""

from __future__ import annotations

import unittest

import numpy as np

from channels.calibration import COLOR
from channels.rgbd.pose.depth_alignment import align_depth_to_color, depth_meters_on_color


class DepthAlignTests(unittest.TestCase):
    def setUp(self) -> None:
        self.depth = np.zeros((COLOR.height, COLOR.width), dtype=np.uint16)
        self.depth[200:280, 280:360] = 1000

    def test_aligned_depth_stays_near_one_meter_in_millimeters(self) -> None:
        aligned = align_depth_to_color(self.depth)
        self.assertEqual(aligned.shape, (COLOR.height, COLOR.width))
        positive = aligned[aligned > 0]
        self.assertGreater(positive.size, 0)
        self.assertGreater(float(np.median(positive)), 900.0)
        self.assertLess(float(np.median(positive)), 1100.0)

    def test_depth_units_scale_the_aligned_meters_once(self) -> None:
        original = self.depth.copy()
        meters = depth_meters_on_color(self.depth, 0.001)
        np.testing.assert_array_equal(self.depth, original)
        np.testing.assert_allclose(meters, align_depth_to_color(self.depth) * 0.001)
        unaligned = self.depth.astype(np.float64) * 0.001
        self.assertFalse(np.allclose(meters, unaligned))
        half = depth_meters_on_color(self.depth, 0.0005)
        positive = half[half > 0]
        self.assertGreater(float(np.median(positive)), 0.45)
        self.assertLess(float(np.median(positive)), 0.55)
        with self.assertRaisesRegex(ValueError, "depth_units"):
            depth_meters_on_color(self.depth, 0.0)

    def test_empty_depth_stays_empty(self) -> None:
        aligned = align_depth_to_color(np.zeros((COLOR.height, COLOR.width), dtype=np.uint16))
        self.assertEqual(int(np.count_nonzero(aligned)), 0)


if __name__ == "__main__":
    unittest.main()
