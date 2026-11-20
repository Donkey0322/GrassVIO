# Third-party stubs type NumPy values as Unknown.
# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false, reportUnknownVariableType=false
"""Step errors stay distinct from the accumulated path."""

from __future__ import annotations

import math
import unittest

import numpy as np

from channels.geometry import camera_center, compose_pose
from channels.rgbd.simulation.sequence import gentle_arc_views
from channels.rgbd.simulation.wind_motion import MOTION_PROFILES, sequence_views
from channels.rgbd.trajectory.evaluation import (
    RelativeStep,
    accumulate,
    assert_truth_consistent,
    completed,
    pair_errors,
    rotation_magnitude_deg,
    truth_relative,
    truth_trajectory,
)


def _rot_x(degrees: float) -> np.ndarray:
    angle = math.radians(degrees)
    cosine, sine = math.cos(angle), math.sin(angle)
    return np.array([[1.0, 0.0, 0.0], [0.0, cosine, -sine], [0.0, sine, cosine]], dtype=np.float64)


def _rot_z(degrees: float) -> np.ndarray:
    angle = math.radians(degrees)
    cosine, sine = math.cos(angle), math.sin(angle)
    return np.array([[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


class EvaluationTests(unittest.TestCase):
    def test_noncommuting_rotation_and_translation_use_the_camera_center(self) -> None:
        rotation_a0 = _rot_x(90.0)
        translation_a0 = np.array([0.0, 1.0, 0.0])
        rotation_ba = _rot_z(90.0)
        translation_ba = np.array([1.0, 0.0, 0.0])
        frames = accumulate(
            [
                RelativeStep(True, rotation_a0, translation_a0),
                RelativeStep(True, rotation_ba, translation_ba),
            ]
        )
        expected_rotation, expected_translation = compose_pose(
            rotation_ba, translation_ba, rotation_a0, translation_a0
        )
        expected_center = camera_center(expected_rotation, expected_translation)
        self.assertIsNotNone(frames[2].center)
        self.assertIsNotNone(frames[2].translation)
        self.assertIsNotNone(frames[2].rotation)
        assert frames[2].center is not None
        assert frames[2].translation is not None
        assert frames[2].rotation is not None
        np.testing.assert_allclose(frames[2].center, expected_center, atol=1e-12)
        reversed_translation = translation_a0 + translation_ba
        self.assertGreater(
            float(np.linalg.norm(reversed_translation - frames[2].translation)),
            0.1,
        )
        reversed_rotation = rotation_a0 @ rotation_ba
        self.assertGreater(float(np.linalg.norm(reversed_rotation - frames[2].rotation)), 0.1)

    def test_absolute_truth_matches_the_composed_path(self) -> None:
        views = gentle_arc_views(9)
        assert_truth_consistent(views)
        rotation_views = sequence_views(MOTION_PROFILES["rotation"], 6)
        assert_truth_consistent(rotation_views)
        centers = [frame.center for frame in truth_trajectory(rotation_views)]
        for center in centers:
            self.assertIsNotNone(center)
            assert center is not None
            np.testing.assert_allclose(center, np.zeros(3), atol=1e-10)

    def test_stationary_increments_are_zero(self) -> None:
        views = sequence_views(MOTION_PROFILES["stationary"], 4)
        for previous, current in zip(views, views[1:], strict=False):
            step = truth_relative(previous, current)
            angle = rotation_magnitude_deg(step)
            self.assertIsNotNone(angle)
            self.assertIsNotNone(step.rotation)
            self.assertIsNotNone(step.translation)
            self.assertAlmostEqual(angle if angle is not None else -1.0, 0.0, places=8)
            assert step.rotation is not None and step.translation is not None
            displacement = camera_center(step.rotation, step.translation)
            np.testing.assert_allclose(displacement, np.zeros(3), atol=1e-12)

    def test_gentle_arc_is_open_and_matches_its_endpoints(self) -> None:
        views = gentle_arc_views(33)
        np.testing.assert_allclose(views[0].center, np.array([0.0, 0.0, 1.0]), atol=1e-12)
        expected = np.array(
            [0.25 * math.sin(math.pi / 4.0), 0.25 * (1.0 - math.cos(math.pi / 4.0)), 1.0]
        )
        np.testing.assert_allclose(views[-1].center, expected, atol=1e-12)
        self.assertGreater(float(np.linalg.norm(views[-1].center - views[0].center)), 0.1)
        self.assertAlmostEqual(views[-1].rpy_degrees[2], 8.0, places=8)

    def test_same_unsigned_angle_about_another_axis_is_an_error(self) -> None:
        truth = RelativeStep(True, _rot_z(10.0), np.zeros(3))
        estimate = RelativeStep(True, _rot_x(10.0), np.zeros(3))
        self.assertAlmostEqual(
            rotation_magnitude_deg(truth) or 0.0,
            rotation_magnitude_deg(estimate) or 0.0,
            places=8,
        )
        angle, shift = pair_errors(estimate, truth)
        self.assertIsNotNone(angle)
        self.assertGreater(angle or 0.0, 1.0)
        self.assertIsNotNone(shift)
        self.assertAlmostEqual(shift if shift is not None else -1.0, 0.0, places=8)

    def test_a_failed_pair_stops_the_path_without_zero_fill(self) -> None:
        ok = RelativeStep(True, np.eye(3), np.array([0.1, 0.0, 0.0]))
        failed = RelativeStep(False, None, None)
        frames = accumulate([ok, failed, ok])
        self.assertTrue(frames[1].reached)
        self.assertFalse(frames[2].reached)
        self.assertFalse(frames[3].reached)
        self.assertIsNone(frames[2].center)
        self.assertIsNone(frames[3].translation)
        self.assertFalse(completed(frames, 4))


if __name__ == "__main__":
    unittest.main()
