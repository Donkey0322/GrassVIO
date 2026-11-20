"""Route metrics stay separate for position, orientation, and the endpoint."""

from __future__ import annotations

import unittest

import numpy as np

from channels.geometry import rotation_angle_deg
from channels.rgbd.trajectory.evaluation import (
    AccumulatedFrame,
    RelativeStep,
    accumulate,
    pair_errors,
    rotation_magnitude_deg,
    terminal_errors,
    traveled_distance_m,
    window_errors,
    within_engineering_tolerance,
)


def _frame(index: int, x_m: float, reached: bool = True) -> AccumulatedFrame:
    rotation = np.eye(3)
    translation = np.array([-x_m, 0.0, 0.0])
    center = np.array([x_m, 0.0, 0.0])
    if not reached:
        return AccumulatedFrame(index, False, None, None, None)
    return AccumulatedFrame(index, True, rotation, translation, center)


class LoopMetricTests(unittest.TestCase):
    def test_a_return_with_a_large_middle_error_is_not_accurate(self) -> None:
        truth = tuple(_frame(index, 0.0) for index in range(5))
        estimate = (
            _frame(0, 0.0),
            _frame(1, 0.05),
            _frame(2, 0.08),
            _frame(3, 0.04),
            _frame(4, 0.0),
        )
        terminal_position, _terminal_angle = terminal_errors(estimate, truth)
        self.assertIsNotNone(terminal_position)
        assert terminal_position is not None
        self.assertLess(terminal_position, 1e-12)
        self.assertFalse(within_engineering_tolerance(0.05, 0.0, terminal_position, 0.0, True))

    def test_same_rotation_magnitude_with_the_wrong_sign_is_an_error(self) -> None:
        angle = np.deg2rad(10.0)
        positive = _z_rotation(angle)
        negative = _z_rotation(-angle)
        truth = RelativeStep(True, positive, np.zeros(3))
        estimate = RelativeStep(True, negative, np.zeros(3))
        self.assertAlmostEqual(rotation_magnitude_deg(truth) or -1.0, 10.0, places=6)
        self.assertAlmostEqual(rotation_magnitude_deg(estimate) or -1.0, 10.0, places=6)
        matrix_error, _shift = pair_errors(estimate, truth)
        self.assertIsNotNone(matrix_error)
        assert matrix_error is not None
        self.assertAlmostEqual(matrix_error, 20.0, places=5)
        self.assertGreater(matrix_error, 1.0)
        self.assertAlmostEqual(rotation_angle_deg(negative @ positive.T), 20.0, places=5)

    def test_a_failed_step_does_not_count_as_a_complete_accurate_path(self) -> None:
        truth_steps = [RelativeStep(True, np.eye(3), np.array([0.01, 0.0, 0.0])) for _ in range(3)]
        estimate_steps = [
            RelativeStep(True, np.eye(3), np.array([0.01, 0.0, 0.0])),
            RelativeStep(False, None, None),
            RelativeStep(True, np.eye(3), np.array([0.01, 0.0, 0.0])),
        ]
        truth = accumulate(truth_steps)
        estimate = accumulate(estimate_steps)
        self.assertFalse(estimate[2].reached)
        self.assertIsNone(estimate[2].center)
        position, angle = terminal_errors(estimate, truth)
        self.assertIsNone(position)
        self.assertIsNone(angle)
        self.assertFalse(within_engineering_tolerance(0.0, 0.0, 0.0, 0.0, False))
        distance = traveled_distance_m(estimate)
        self.assertIsNotNone(distance)
        assert distance is not None
        self.assertLess(distance, traveled_distance_m(truth) or 0.0)

    def test_window_error_uses_the_relative_pose_not_the_magnitude_gap(self) -> None:
        truth = tuple(_frame(index, 0.01 * index) for index in range(6))
        estimate = tuple(_frame(index, 0.01 * index) for index in range(6))
        angles, shifts = window_errors(estimate, truth, 5)
        self.assertEqual(len(angles), 1)
        self.assertAlmostEqual(angles[0], 0.0)
        self.assertAlmostEqual(shifts[0], 0.0)


def _z_rotation(angle: float) -> np.ndarray:
    cosine, sine = np.cos(angle), np.sin(angle)
    return np.array([[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]])


if __name__ == "__main__":
    unittest.main()
