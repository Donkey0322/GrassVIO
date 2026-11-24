"""Synthetic checks for the documented camera-0 to world frame converter."""

# Third-party stubs type NumPy array operations as partially unknown.
# pyright: reportUnknownMemberType=false

from __future__ import annotations

import unittest

import numpy as np

from channels.camera_world import (
    DEFAULT_GRASS_HEIGHT_M,
    CameraToWorldConverter,
    convert_camera_pose_to_world,
    estimate_grass_depth_m,
    world_axes_from_gravity,
)


class CameraToWorldConverterTest(unittest.TestCase):
    def setUp(self) -> None:
        # A 45-degree downward pitch in OpenCV camera coordinates.
        half_sqrt_two = np.sqrt(0.5)
        self.gravity_camera = np.array([0.0, half_sqrt_two, half_sqrt_two])
        self.grass_depth_m = 1.0
        self.converter = CameraToWorldConverter(
            gravity_camera=self.gravity_camera,
            grass_depth_m=self.grass_depth_m,
        )

    def test_world_axes_use_gravity_and_camera_heading(self) -> None:
        half_sqrt_two = np.sqrt(0.5)
        x_world, y_world, z_world = world_axes_from_gravity(self.gravity_camera)

        np.testing.assert_allclose(x_world, [0.0, -half_sqrt_two, half_sqrt_two])
        np.testing.assert_allclose(y_world, [-1.0, 0.0, 0.0])
        np.testing.assert_allclose(z_world, [0.0, -half_sqrt_two, -half_sqrt_two])

        rotation = self.converter.rotation_world_from_camera
        np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-12)
        self.assertAlmostEqual(float(np.linalg.det(rotation)), 1.0, places=12)
        np.testing.assert_allclose(
            rotation @ self.gravity_camera,
            [0.0, 0.0, -1.0],
            atol=1e-12,
        )

    def test_origin_and_optical_axis_hit_follow_the_documented_geometry(self) -> None:
        half_sqrt_two = np.sqrt(0.5)
        camera_center = self.converter.camera_to_world(np.zeros(3))
        np.testing.assert_allclose(
            camera_center,
            [0.0, 0.0, half_sqrt_two + DEFAULT_GRASS_HEIGHT_M],
        )

        grass_hit = self.converter.camera_to_world(self.grass_depth_m * np.array([0.0, 0.0, 1.0]))
        np.testing.assert_allclose(grass_hit, [half_sqrt_two, 0.0, 0.1])

    def test_camera_world_round_trip_preserves_single_and_batch_points(self) -> None:
        single = np.array([0.2, -0.1, 0.6])
        world_single = self.converter.camera_to_world(single)
        self.assertEqual(world_single.shape, (3,))
        np.testing.assert_allclose(
            self.converter.world_to_camera(world_single),
            single,
            atol=1e-12,
        )

        batch = np.array(
            [
                [0.0, 0.0, 0.5],
                [0.2, -0.1, 0.6],
                [-0.3, 0.4, 1.2],
            ]
        )
        world_batch = self.converter.camera_to_world(batch)
        self.assertEqual(world_batch.shape, batch.shape)
        np.testing.assert_allclose(
            self.converter.world_to_camera(world_batch),
            batch,
            atol=1e-12,
        )

    def test_homogeneous_transforms_are_inverses(self) -> None:
        transform_wc = self.converter.transform_camera_to_world
        transform_cw = self.converter.transform_world_to_camera
        np.testing.assert_allclose(transform_cw @ transform_wc, np.eye(4), atol=1e-12)

        camera_point = np.array([0.1, -0.2, 0.7])
        homogeneous = np.append(camera_point, 1.0)
        world = (transform_wc @ homogeneous)[:3]
        np.testing.assert_allclose(
            world,
            self.converter.camera_to_world(camera_point),
            atol=1e-12,
        )

    def test_feature_depths_estimate_the_grass_depth_and_gravity_is_normalized(self) -> None:
        converter = CameraToWorldConverter.from_feature_depths(
            gravity_camera=np.array([0.0, 2.0, 2.0]),
            feature_depths_m=[0.4, 0.5, 0.6],
            grass_height_m=0.1,
        )
        self.assertAlmostEqual(converter.grass_depth_m, 0.5)
        np.testing.assert_allclose(
            converter.gravity_camera,
            [0.0, np.sqrt(0.5), np.sqrt(0.5)],
        )
        self.assertAlmostEqual(estimate_grass_depth_m([1.0, 3.0]), 2.0)

    def test_invalid_geometry_and_shapes_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "nadir"):
            CameraToWorldConverter([0.0, 0.0, 1.0], 1.0)
        with self.assertRaisesRegex(ValueError, "grass_depth_m"):
            CameraToWorldConverter([0.0, np.sqrt(0.5), np.sqrt(0.5)], 0.0)
        with self.assertRaisesRegex(ValueError, "non-empty"):
            estimate_grass_depth_m([])
        with self.assertRaisesRegex(ValueError, "strictly positive"):
            estimate_grass_depth_m([0.5, 0.0])
        with self.assertRaisesRegex(ValueError, "shape"):
            self.converter.camera_to_world(np.zeros((3, 2)))

    def test_pose_in_another_world_is_registered_at_the_reference_camera(self) -> None:
        yaw = np.deg2rad(30.0)
        source_rotation = np.array(
            [
                [np.cos(yaw), -np.sin(yaw), 0.0],
                [np.sin(yaw), np.cos(yaw), 0.0],
                [0.0, 0.0, 1.0],
            ]
        )
        reference_position = np.array([4.0, -2.0, 1.5])
        reference_rotation = source_rotation.copy()

        anchor_position, anchor_rotation = convert_camera_pose_to_world(
            self.converter,
            reference_position,
            reference_rotation,
            reference_position_source_world_m=reference_position,
            reference_rotation_source_world_from_camera=reference_rotation,
        )
        np.testing.assert_allclose(
            anchor_position,
            self.converter.translation_world_from_camera,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            anchor_rotation,
            self.converter.rotation_world_from_camera,
            atol=1e-12,
        )

        source_position = reference_position + np.array([0.3, 0.4, -0.2])
        source_rotation = reference_rotation @ np.diag([1.0, -1.0, -1.0])
        world_position, world_rotation = convert_camera_pose_to_world(
            self.converter,
            source_position,
            source_rotation,
            reference_position_source_world_m=reference_position,
            reference_rotation_source_world_from_camera=reference_rotation,
        )
        source_displacement = source_position - reference_position
        world_displacement = world_position - anchor_position
        self.assertAlmostEqual(
            float(np.linalg.norm(source_displacement)),
            float(np.linalg.norm(world_displacement)),
        )
        np.testing.assert_allclose(world_rotation @ world_rotation.T, np.eye(3), atol=1e-12)
        self.assertAlmostEqual(float(np.linalg.det(world_rotation)), 1.0, places=12)


if __name__ == "__main__":
    unittest.main()
