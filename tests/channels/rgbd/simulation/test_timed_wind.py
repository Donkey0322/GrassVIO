"""Unsynchronized wind time and the center-preserving rotation prior."""

# NumPy ufunc return types are only partly known.
# pyright: reportUnknownMemberType=false

from __future__ import annotations

import math
import unittest

import numpy as np

from channels.geometry import camera_center
from channels.rgbd.simulation.deformation import support_radius_px
from channels.rgbd.simulation.wind_motion import (
    WindField,
    WindProfile,
    center_preserving_prior,
    classify_correspondence,
    deformation_sample,
    prediction_motion,
    realize_field,
    realize_timed_field,
    temporal_clock,
)


class TimedWindTests(unittest.TestCase):
    def test_legacy_period_keeps_the_negative_half_cycle(self) -> None:
        field = WindField("strong", 6.0, 96.0, 0.35, False, (10.0, 10.0), 0.2, 0.3, 40.0, 8)
        self.assertAlmostEqual(field.envelope(0), 0.0)
        self.assertAlmostEqual(field.envelope(2), 1.0)
        self.assertAlmostEqual(field.envelope(6), -1.0)
        self.assertIsNone(field.period_s)

    def test_timed_clock_is_independent_of_route_length_and_coherence(self) -> None:
        period, phase = temporal_clock(11)
        self.assertGreaterEqual(period, 0.29)
        self.assertLessEqual(period, 0.73)
        self.assertGreaterEqual(phase, 0.0)
        self.assertLess(phase, 2.0 * math.pi)
        self.assertEqual(temporal_clock(11), (period, phase))
        shape = (480, 640)
        local = realize_timed_field(
            WindProfile("local_low_area", 6.0, 96.0, 0.35, False), 11, shape
        )
        coherent = realize_timed_field(
            WindProfile("coherent_low_area", 6.0, 0.0, 0.35, True), 11, shape
        )
        self.assertEqual(local.center_xy, coherent.center_xy)
        self.assertEqual(local.direction_rad, coherent.direction_rad)
        self.assertEqual(local.period_s, coherent.period_s)
        self.assertEqual(local.temporal_phase, coherent.temporal_phase)
        self.assertNotEqual(local.phase, local.temporal_phase)
        spatial = realize_field(WindProfile("local_low_area", 6.0, 96.0, 0.35, False), 11, shape)
        self.assertEqual(local.center_xy, spatial.center_xy)
        assert local.period_s is not None
        self.assertNotEqual(local.envelope(120), local.envelope(0))
        samples = [local.envelope(frame) for frame in range(40)]
        self.assertTrue(any(value < 0.0 for value in samples))
        self.assertTrue(any(value > 0.0 for value in samples))

    def test_deformation_round_trip_does_not_fold(self) -> None:
        field = realize_timed_field(
            WindProfile("local_low_area", 6.0, 96.0, 0.35, False), 11, (480, 640)
        )
        radius = support_radius_px(640, 480, 0.35)
        points = [
            (field.center_xy[0], field.center_xy[1]),
            (field.center_xy[0] + radius * 0.25, field.center_xy[1]),
            (field.center_xy[0], field.center_xy[1] + radius * 0.25),
        ]
        folded, error, unsupported = deformation_sample(field, 3, points)
        self.assertFalse(folded)
        self.assertEqual(unsupported, 0)
        self.assertIsNotNone(error)
        assert error is not None
        self.assertLess(error, 1e-3)

    def test_center_preserving_prior_is_not_the_old_translation(self) -> None:
        rotation = np.eye(3)
        translation = np.array([0.0, 0.0, 0.01])
        axis = np.array([0.0, 1.0, 0.0])
        old_rotation, old_translation = prediction_motion(rotation, translation, 1.0, axis)
        new_rotation, new_translation = center_preserving_prior(rotation, translation, 1.0, axis)
        self.assertTrue(np.allclose(old_rotation, new_rotation))
        self.assertFalse(np.allclose(old_translation, new_translation))
        true_center = camera_center(rotation, translation)
        predicted_center = camera_center(new_rotation, new_translation)
        self.assertLess(float(np.linalg.norm(predicted_center - true_center)), 1e-12)
        zero_rotation, zero_translation = center_preserving_prior(rotation, translation, 0.0, axis)
        self.assertTrue(np.allclose(zero_rotation, rotation))
        self.assertTrue(np.allclose(zero_translation, translation))

    def test_correspondence_labels_are_separate_from_selection(self) -> None:
        field = WindField("none", 0.0, 96.0, 0.0, False, (0.0, 0.0), 0.0, 0.0, 0.0)
        identity = np.eye(3)
        correct = classify_correspondence(
            identity, identity, field, 0, 1, 20.0, 30.0, 20.0, 30.0, width=80, height=60
        )
        wrong = classify_correspondence(
            identity, identity, field, 0, 1, 20.0, 30.0, 26.0, 30.0, width=80, height=60
        )
        self.assertEqual(correct.category, "static-correct")
        self.assertTrue(correct.static_correct)
        self.assertEqual(wrong.category, "mismatched")
        self.assertTrue(wrong.mismatched)
        self.assertFalse(wrong.within_sensitivity)


if __name__ == "__main__":
    unittest.main()
