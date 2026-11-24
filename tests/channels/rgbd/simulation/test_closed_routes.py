"""Closed-route truth, depth alignment, and legacy non-return controls."""

# NumPy ufunc return types are only partly known.
# pyright: reportUnknownMemberType=false

from __future__ import annotations

import unittest

import numpy as np

from channels.geometry import camera_center, camera_pose_world, relative_transform
from channels.rgbd.simulation.closed_routes import (
    color_plane_error_m,
    endpoint_residual,
    legacy_control_views,
    path_length_m,
    smooth_closed_views,
    smooth_progress,
    square_control_views,
)
from channels.rgbd.simulation.loop_route import CameraView
from channels.rgbd.trajectory.evaluation import (
    accumulate,
    composed_truth,
    truth_relative,
    truth_trajectory,
)


class ClosedRouteTests(unittest.TestCase):
    def test_primary_and_square_return_and_open_controls_do_not(self) -> None:
        primary = smooth_closed_views()
        self.assertEqual(len(primary), 121)
        position, rotation = endpoint_residual(primary)
        self.assertLess(position, 1e-9)
        self.assertLess(rotation, 1e-6)
        self.assertAlmostEqual(path_length_m(primary), 0.628, delta=0.002)
        self.assertEqual(smooth_progress(0, 120), 0.0)
        self.assertEqual(smooth_progress(120, 120), 1.0)
        square = square_control_views()
        self.assertEqual(len(square), 121)
        square_position, square_rotation = endpoint_residual(square)
        self.assertLess(square_position, 1e-12)
        self.assertLess(square_rotation, 1e-8)
        step = float(np.linalg.norm(square[1].center - square[0].center))
        self.assertAlmostEqual(step, 0.004)
        self.assertTrue(all(view.rpy_degrees == (0.0, 0.0, 0.0) for view in square))
        near_position, near_rotation = endpoint_residual(legacy_control_views("near"))
        open_position, _open_rotation = endpoint_residual(legacy_control_views("open"))
        exact_position, exact_rotation = endpoint_residual(legacy_control_views("exact"))
        self.assertGreater(near_position, 0.015)
        self.assertGreater(near_rotation, 1.0)
        self.assertGreater(open_position, 0.15)
        self.assertLess(exact_position, 1e-12)
        self.assertLess(exact_rotation, 1e-8)

    def test_multi_lap_continues_without_resetting_the_pose_index(self) -> None:
        views = smooth_closed_views(laps=3)
        self.assertEqual(len(views), 361)
        for boundary in (120, 240, 360):
            self.assertLess(float(np.linalg.norm(views[boundary].center - views[0].center)), 1e-9)
        self.assertLess(float(np.linalg.norm(views[121].center - views[1].center)), 1e-9)
        self.assertNotEqual(views[121].index, views[1].index)
        absolute = truth_trajectory(views)
        chained = composed_truth(views)
        self.assertEqual(len(absolute), len(chained))
        for left, right in zip(absolute, chained, strict=True):
            self.assertIsNotNone(left.center)
            self.assertIsNotNone(right.center)
            assert left.center is not None and right.center is not None
            self.assertLess(float(np.linalg.norm(left.center - right.center)), 1e-8)

    def test_pure_rotation_does_not_move_the_camera_center(self) -> None:
        start_center, start_rotation = camera_pose_world((0.0, 0.0, 1.0), (0.0, 0.0, 0.0))
        end_center, end_rotation = camera_pose_world((0.0, 0.0, 1.0), (0.0, 0.0, 8.0))
        rotation, translation = relative_transform(
            start_center, start_rotation, end_center, end_rotation
        )
        center = camera_center(rotation, translation)
        self.assertLess(float(np.linalg.norm(center)), 1e-12)
        steps = [
            truth_relative(
                CameraView(0, start_center, (0.0, 0.0, 0.0), start_rotation),
                CameraView(1, end_center, (0.0, 0.0, 8.0), end_rotation),
            )
        ]
        frames = accumulate(steps)
        assert frames[1].center is not None
        self.assertLess(float(np.linalg.norm(frames[1].center)), 1e-12)

    def test_aligned_depth_lies_on_the_ground_plane(self) -> None:
        view = smooth_closed_views()[0]
        self.assertLess(color_plane_error_m(view), 0.002)


if __name__ == "__main__":
    unittest.main()
