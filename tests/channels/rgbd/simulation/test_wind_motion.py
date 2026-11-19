# Third-party stubs type OpenCV, NumPy, Matplotlib, or SciPy values as Unknown.
# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false, reportUnknownVariableType=false
"""Planar wind stays on the material, and a still scene keeps its known pose."""

from __future__ import annotations

import unittest

import numpy as np

from channels.calibration import COLOR, DEPTH_SCALE
from channels.geometry import relative_transform, rotation_angle_deg
from channels.rgbd.pose.depth_alignment import align_depth_to_color
from channels.rgbd.simulation.loop_route import render_unaligned_depth_mm
from channels.rgbd.simulation.render import plane_depth_m
from channels.rgbd.simulation.wind_motion import (
    MOTION_PROFILES,
    PERIOD_FRAMES,
    WIND_PROFILES,
    WindProfile,
    expected_pixel,
    inverse_material,
    material_coordinate,
    material_shift_px,
    realize_field,
    render_view,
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


class WindMotionTests(unittest.TestCase):
    def test_zero_motion_and_zero_wind_keep_the_texture_and_identity(self) -> None:
        texture = _texture()
        views = sequence_views(MOTION_PROFILES["stationary"], 2)
        field = realize_field(WIND_PROFILES["none"], 11, texture.shape[:2])
        rendered = render_view(texture, views[0], views[1], field)
        self.assertTrue(np.array_equal(rendered.image[20:-20, 20:-20], texture[20:-20, 20:-20]))
        rotation, translation = relative_transform(
            views[0].center, views[0].r_wc, views[1].center, views[1].r_wc
        )
        self.assertLess(rotation_angle_deg(rotation), 1e-8)
        self.assertLess(float(np.linalg.norm(translation)), 1e-8)
        self.assertFalse(bool(rendered.visible[:8, :].any()))

    def test_moving_camera_static_material_follows_the_homography(self) -> None:
        views = sequence_views(MOTION_PROFILES["translation"], 2)
        field = realize_field(WIND_PROFILES["none"], 11, (COLOR.height, COLOR.width))
        camera = COLOR.matrix()
        source = view_homography(views[0], views[0], camera)
        destination = view_homography(views[0], views[1], camera)
        expected = expected_pixel(
            source,
            destination,
            field,
            0,
            1,
            320.0,
            240.0,
            width=COLOR.width,
            height=COLOR.height,
            border_px=0,
        )
        mapped = destination @ np.linalg.inv(source) @ np.array([320.0, 240.0, 1.0])
        self.assertIsNotNone(expected)
        assert expected is not None
        self.assertAlmostEqual(expected[0], float(mapped[0] / mapped[2]), places=4)
        self.assertAlmostEqual(expected[1], float(mapped[1] / mapped[2]), places=4)
        rotation, translation = relative_transform(
            views[0].center, views[0].r_wc, views[1].center, views[1].r_wc
        )
        self.assertGreater(float(np.linalg.norm(translation)), 1e-4)
        self.assertLess(rotation_angle_deg(rotation), 1e-8)

    def test_forward_and_inverse_agree_and_the_exterior_stays_still(self) -> None:
        field = realize_field(WIND_PROFILES["strong"], 11, (COLOR.height, COLOR.width))
        self.assertGreater(field.radius_px, 0.0)
        center_x, center_y = field.center_xy
        sample_x, sample_y = center_x, center_y
        material_x, material_y = material_coordinate(field, 2, sample_x, sample_y)
        recovered = inverse_material(field, 2, material_x, material_y)
        self.assertIsNotNone(recovered)
        assert recovered is not None
        self.assertAlmostEqual(recovered[0], sample_x, places=3)
        self.assertAlmostEqual(recovered[1], sample_y, places=3)
        outside = field.displacement(
            np.array([1.0], dtype=np.float64),
            np.array([1.0], dtype=np.float64),
            2,
        )
        self.assertEqual(float(outside[0][0]), 0.0)
        self.assertEqual(float(outside[1][0]), 0.0)

    def test_unaligned_depth_uses_the_existing_millimeter_convention(self) -> None:
        views = sequence_views(MOTION_PROFILES["stationary"], 2)
        mask = np.ones((COLOR.height, COLOR.width), dtype=bool)
        raw = render_unaligned_depth_mm(views[0].center, views[0].r_wc, mask)
        positive = raw[raw > 0]
        self.assertGreater(int(positive.size), 1000)
        self.assertAlmostEqual(float(np.median(positive)) * DEPTH_SCALE, 1.0, delta=0.03)
        aligned = align_depth_to_color(raw)
        color_depth = plane_depth_m(COLOR.matrix(), views[0].center, views[0].r_wc, mask.shape)
        both = (aligned > 0) & np.isfinite(color_depth)
        error = np.abs(aligned[both] * DEPTH_SCALE - color_depth[both])
        self.assertLess(float(np.median(error)), 0.01)

    def test_frame_zero_to_one_has_already_moved(self) -> None:
        views = sequence_views(MOTION_PROFILES["stationary"], 2)
        field = realize_field(WIND_PROFILES["coherent"], 11, (COLOR.height, COLOR.width))
        camera = COLOR.matrix()
        source = view_homography(views[0], views[0], camera)
        destination = view_homography(views[0], views[1], camera)
        center_x, center_y = field.center_xy
        rest = field.displacement(
            np.array([center_x], dtype=np.float64),
            np.array([center_y], dtype=np.float64),
            0,
        )
        self.assertAlmostEqual(float(np.hypot(rest[0][0], rest[1][0])), 0.0, places=6)
        shift, visible = material_shift_px(
            source,
            destination,
            field,
            0,
            1,
            center_x,
            center_y,
            width=COLOR.width,
            height=COLOR.height,
            border_px=8,
        )
        self.assertTrue(visible)
        self.assertIsNotNone(shift)
        assert shift is not None
        self.assertGreater(shift, 0.5)
        missing, seen = material_shift_px(
            source,
            destination,
            field,
            0,
            1,
            1.0,
            1.0,
            width=COLOR.width,
            height=COLOR.height,
            border_px=8,
        )
        self.assertFalse(seen)
        self.assertIsNone(missing)

    def test_negative_half_cycle_reverses_across_one_period(self) -> None:
        with self.assertRaises(ValueError):
            WindProfile("bad", -1.0, 64.0, 0.5, False)
        count = PERIOD_FRAMES + 1
        views = sequence_views(MOTION_PROFILES["stationary"], count)
        texture = _texture()
        field = realize_field(WIND_PROFILES["strong"], 11, texture.shape[:2])
        rendered = [render_view(texture, views[0], view, field) for view in views]
        self.assertEqual(len(rendered), count)
        self.assertTrue(np.array_equal(rendered[0].image, rendered[PERIOD_FRAMES].image))
        self.assertFalse(np.array_equal(rendered[2].image, rendered[6].image))
        center_x, center_y = field.center_xy
        moved = False
        sample_x = center_x
        sample_y = center_y
        for x_value in np.linspace(center_x - 30.0, center_x + 30.0, 7):
            for y_value in np.linspace(center_y - 30.0, center_y + 30.0, 7):
                positive = field.displacement(
                    np.array([x_value], dtype=np.float64),
                    np.array([y_value], dtype=np.float64),
                    2,
                )
                negative = field.displacement(
                    np.array([x_value], dtype=np.float64),
                    np.array([y_value], dtype=np.float64),
                    6,
                )
                self.assertAlmostEqual(float(positive[0][0]), -float(negative[0][0]), places=5)
                self.assertAlmostEqual(float(positive[1][0]), -float(negative[1][0]), places=5)
                magnitude = float(np.hypot(positive[0][0], positive[1][0]))
                if magnitude > 1.0:
                    moved = True
                    sample_x = float(x_value)
                    sample_y = float(y_value)
        self.assertTrue(moved)
        camera = COLOR.matrix()
        origin = view_homography(views[0], views[0], camera)
        closing = view_homography(views[0], views[PERIOD_FRAMES], camera)
        returned = expected_pixel(
            origin,
            closing,
            field,
            0,
            PERIOD_FRAMES,
            sample_x,
            sample_y,
            width=COLOR.width,
            height=COLOR.height,
            border_px=0,
        )
        self.assertIsNotNone(returned)
        assert returned is not None
        self.assertAlmostEqual(returned[0], sample_x, places=3)
        self.assertAlmostEqual(returned[1], sample_y, places=3)
        positive_pixel = expected_pixel(
            origin,
            view_homography(views[0], views[2], camera),
            field,
            0,
            2,
            sample_x,
            sample_y,
            width=COLOR.width,
            height=COLOR.height,
            border_px=0,
        )
        negative_pixel = expected_pixel(
            origin,
            view_homography(views[0], views[6], camera),
            field,
            0,
            6,
            sample_x,
            sample_y,
            width=COLOR.width,
            height=COLOR.height,
            border_px=0,
        )
        self.assertIsNotNone(positive_pixel)
        self.assertIsNotNone(negative_pixel)
        assert positive_pixel is not None and negative_pixel is not None
        dot = (positive_pixel[0] - sample_x) * (negative_pixel[0] - sample_x) + (
            positive_pixel[1] - sample_y
        ) * (negative_pixel[1] - sample_y)
        self.assertLess(dot, 0.0)

    def test_coherent_interior_points_share_one_displacement(self) -> None:
        field = realize_field(WIND_PROFILES["coherent"], 11, (COLOR.height, COLOR.width))
        self.assertGreaterEqual(field.interior_radius_px, 80.0)
        center_x, center_y = field.center_xy
        first = field.displacement(
            np.array([center_x], dtype=np.float64),
            np.array([center_y], dtype=np.float64),
            2,
        )
        second = field.displacement(
            np.array([center_x + 80.0], dtype=np.float64),
            np.array([center_y], dtype=np.float64),
            2,
        )
        self.assertAlmostEqual(float(first[0][0]), float(second[0][0]), places=6)
        self.assertAlmostEqual(float(first[1][0]), float(second[1][0]), places=6)
        self.assertGreater(float(np.hypot(first[0][0], first[1][0])), 1.0)
        outside = field.displacement(
            np.array([center_x + field.radius_px + 5.0], dtype=np.float64),
            np.array([center_y], dtype=np.float64),
            2,
        )
        self.assertEqual(float(outside[0][0]), 0.0)
        self.assertEqual(float(outside[1][0]), 0.0)
        rim_x = center_x + 0.5 * (field.interior_radius_px + field.radius_px)
        rim = field.displacement(
            np.array([rim_x], dtype=np.float64),
            np.array([center_y], dtype=np.float64),
            2,
        )
        rim_magnitude = float(np.hypot(rim[0][0], rim[1][0]))
        full_magnitude = float(np.hypot(first[0][0], first[1][0]))
        self.assertGreater(rim_magnitude, 0.0)
        self.assertLess(rim_magnitude, full_magnitude)


if __name__ == "__main__":
    unittest.main()
