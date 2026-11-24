# Third-party stubs type NumPy reductions as Unknown.
# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false
"""Camera-center chaining and the shared gravity frame."""

from __future__ import annotations

import math
import unittest

import numpy as np

from channels.geometry import rot_z
from channels.trajectory.gravity_frame import (
    adjacent_distances,
    apply_world_rotation,
    chain_camera_centers,
    downward_from_specific_force,
    rotation_is_proper,
    world_rotation_from_down,
)


class ChainTests(unittest.TestCase):
    def test_two_steps_use_the_camera_center_not_the_translation_sum(self) -> None:
        rotations = [np.eye(3), rot_z(90.0)]
        translations = [np.array([1.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0])]
        _, _, centers = chain_camera_centers(rotations, translations)
        self.assertTrue(np.allclose(centers[0], 0.0))
        self.assertTrue(np.allclose(centers[1], [-1.0, 0.0, 0.0]))
        self.assertTrue(np.allclose(centers[2], [-1.0, 1.0, 0.0]))
        summed = translations[0] + translations[1]
        self.assertFalse(np.allclose(centers[2], summed))


class WorldFrameTests(unittest.TestCase):
    def test_specific_force_points_up_and_the_frame_is_right_handed(self) -> None:
        down = downward_from_specific_force(np.array([0.2, -0.4, 9.7]))
        self.assertLess(float(np.dot(down, np.array([0.2, -0.4, 9.7]))), 0.0)
        rotation, yaw = world_rotation_from_down(down)
        self.assertEqual(yaw, "camera_right")
        self.assertTrue(rotation_is_proper(rotation))
        self.assertTrue(np.allclose(rotation @ down, [0.0, 0.0, -1.0], atol=1e-8))

    def test_vertical_camera_right_uses_the_recorded_forward_axis(self) -> None:
        down = np.array([1.0, 0.0, 0.0])
        rotation, yaw = world_rotation_from_down(down)
        self.assertEqual(yaw, "camera_forward")
        self.assertTrue(rotation_is_proper(rotation))
        self.assertTrue(np.isfinite(rotation).all())

    def test_two_parallel_axes_are_rejected(self) -> None:
        down = np.array([1.0, 0.0, 0.0])
        with self.assertRaises(ValueError):
            world_rotation_from_down(
                down,
                camera_right=np.array([1.0, 0.0, 0.0]),
                camera_forward=np.array([1.0, 0.0, 0.0]),
            )

    def test_distances_are_unchanged_and_one_rotation_serves_every_path(self) -> None:
        down = np.array([0.3, 0.1, 0.9])
        rotation, _yaw = world_rotation_from_down(down)
        first = [np.zeros(3), np.array([1.0, 2.0, -0.5]), np.array([1.2, 2.4, -0.2])]
        second = [np.zeros(3), np.array([-0.4, 0.7, 1.5])]
        moved_first = apply_world_rotation(first, rotation)
        moved_second = apply_world_rotation(second, rotation)
        self.assertTrue(np.allclose(adjacent_distances(first), adjacent_distances(moved_first)))
        self.assertTrue(np.allclose(adjacent_distances(second), adjacent_distances(moved_second)))
        self.assertAlmostEqual(
            float(np.linalg.norm(moved_first[-1] - moved_first[0])),
            float(np.linalg.norm(first[-1] - first[0])),
        )
        self.assertTrue(np.allclose(moved_first[0], 0.0))
        self.assertTrue(np.allclose(moved_second[0], 0.0))
        self.assertLess(abs(float(np.linalg.det(rotation)) - 1.0), 1e-8)
        self.assertTrue(math.isfinite(float(moved_first[-1][2])))


if __name__ == "__main__":
    unittest.main()
