# Third-party stubs type OpenCV and NumPy values as Unknown.
# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false, reportUnknownVariableType=false
"""Open sequences keep the signed wind cycle and a known camera path."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from channels.calibration import COLOR
from channels.rgbd.pose.depth_alignment import align_depth_to_color
from channels.rgbd.simulation.loop_route import render_unaligned_depth_mm
from channels.rgbd.simulation.sequence import load_sequence, render_sequence, texture_hash
from channels.rgbd.simulation.wind_motion import (
    MOTION_PROFILES,
    WIND_PROFILES,
    expected_pixel,
    realize_field,
    sequence_views,
    view_homography,
)


def _texture() -> np.ndarray:
    image = np.zeros((COLOR.height, COLOR.width, 3), dtype=np.uint8)
    for row in range(0, COLOR.height, 16):
        for column in range(0, COLOR.width, 16):
            if ((row // 16) + (column // 16)) % 2 == 0:
                image[row : row + 16, column : column + 16] = (30, 140, 70)
    return image


class SequenceTests(unittest.TestCase):
    def test_signed_wind_returns_to_the_same_phase_and_keeps_correspondence(self) -> None:
        field = realize_field(WIND_PROFILES["strong"], 11, (COLOR.height, COLOR.width))
        self.assertAlmostEqual(field.envelope(0), 0.0, places=8)
        self.assertGreater(field.envelope(2), 0.5)
        self.assertLess(field.envelope(6), -0.5)
        self.assertAlmostEqual(field.envelope(8), field.envelope(0), places=8)
        self.assertAlmostEqual(field.envelope(32), field.envelope(0), places=8)
        center = np.array(field.center_xy, dtype=np.float64)
        positive = field.displacement(center[0], center[1], 2)
        negative = field.displacement(center[0], center[1], 6)
        np.testing.assert_allclose(negative, -np.asarray(positive), atol=1e-8)
        views = sequence_views(MOTION_PROFILES["translation"], 9)
        camera = COLOR.matrix()
        origin = view_homography(views[0], views[0], camera)
        later = view_homography(views[0], views[6], camera)
        pixel = expected_pixel(
            origin,
            later,
            field,
            0,
            6,
            COLOR.width / 2.0,
            COLOR.height / 2.0,
            width=COLOR.width,
            height=COLOR.height,
        )
        self.assertIsNotNone(pixel)

    def test_render_writes_truth_and_reloads_the_same_coverage(self) -> None:
        texture = _texture()
        with tempfile.TemporaryDirectory() as temporary:
            destination = Path(temporary) / "sequence"
            rendered = render_sequence(
                texture_bgr=texture,
                recording="rec",
                source_frame=0,
                motion="stationary",
                wind="none",
                simulation_seed=11,
                frames=2,
                destination=destination,
                texture_hash=texture_hash(texture),
            )
            self.assertGreaterEqual(rendered.minimum_valid_fraction, 0.60)
            loaded = load_sequence(destination)
            self.assertEqual(len(loaded.views), 2)
            self.assertTrue((destination / "truth" / "relative_poses.csv").is_file())
            raw = render_unaligned_depth_mm(
                rendered.views[0].center,
                rendered.views[0].r_wc,
                np.ones((COLOR.height, COLOR.width), dtype=bool),
            )
            once = align_depth_to_color(raw)
            twice = align_depth_to_color(once)
            overlap = (once > 0.0) & (twice > 0.0)
            self.assertGreater(int(np.count_nonzero(overlap)), 1000)
            self.assertGreater(float(np.median(np.abs(once[overlap] - twice[overlap]))), 1.0)


if __name__ == "__main__":
    unittest.main()
