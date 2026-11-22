"""Trapezoidal gyro attitude and rest-period detection."""

# Numpy stubs leave some reductions partially unknown.
# pyright: reportUnknownMemberType=false

from __future__ import annotations

import math
import unittest

import numpy as np

from channels.imu.strapdown import (
    calibration_period,
    exp_so3,
    rest_periods,
    trapezoid_attitude,
    trapezoid_rotation,
)


def _rot_z(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


class TrapezoidTest(unittest.TestCase):
    def test_linear_rate_with_edges_between_samples_is_exact(self) -> None:
        # omega_z(t) = 0.2 + 0.6 t, sampled every 10 ms; the interval edges fall
        # between samples, where a held edge sample would be wrong.
        stamps = np.arange(0, 2_000_000_001, 10_000_000, dtype=np.float64)
        rate = 0.2 + 0.6 * stamps / 1e9
        omega = np.column_stack([np.zeros_like(rate), np.zeros_like(rate), rate])
        t0, t1 = 0.123e9, 1.777e9
        expected = 0.2 * (t1 - t0) / 1e9 + 0.3 * ((t1 / 1e9) ** 2 - (t0 / 1e9) ** 2)
        rotation = trapezoid_rotation(stamps, omega, t0, t1)
        np.testing.assert_allclose(rotation, _rot_z(expected), atol=1e-12)

    def test_reverse_order_is_transpose(self) -> None:
        stamps = np.arange(0, 1_000_000_001, 5_000_000, dtype=np.float64)
        omega = np.tile([0.3, -0.1, 0.2], (len(stamps), 1))
        forward = trapezoid_rotation(stamps, omega, 0.1e9, 0.9e9)
        np.testing.assert_allclose(trapezoid_rotation(stamps, omega, 0.9e9, 0.1e9), forward.T)

    def test_constant_rate_composes_on_so3(self) -> None:
        stamps = np.arange(0, 1_000_000_001, 5_000_000, dtype=np.float64)
        omega = np.tile([0.4, -0.7, 0.5], (len(stamps), 1))
        track = trapezoid_attitude(stamps, omega, 0.0, 1e9)
        np.testing.assert_allclose(track.final, exp_so3(np.array([0.4, -0.7, 0.5])), atol=1e-12)
        np.testing.assert_allclose(
            track.at(0.5e9), exp_so3(np.array([0.2, -0.35, 0.25])), atol=1e-12
        )


def _streams(
    pattern: list[tuple[float, bool]],
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Gyro (200 Hz) and accel (100 Hz) for consecutive (duration, still) segments."""
    rng = np.random.default_rng(seed)
    total = sum(duration for duration, _ in pattern)
    g_ns = np.arange(0, int(total * 1e9), 5_000_000, dtype=np.int64)
    a_ns = np.arange(0, int(total * 1e9), 10_000_000, dtype=np.int64)
    gyro = rng.normal(0.0, 0.002, (len(g_ns), 3)) + [0.001, 0.004, -0.0015]
    accel = rng.normal(0.0, 0.01, (len(a_ns), 3)) + [0.0, 0.0, 9.81]
    start = 0.0
    for duration, still in pattern:
        if not still:
            g_mask = (g_ns >= start * 1e9) & (g_ns < (start + duration) * 1e9)
            a_mask = (a_ns >= start * 1e9) & (a_ns < (start + duration) * 1e9)
            gyro[g_mask] += 0.5 * np.sin(np.arange(g_mask.sum()) / 20.0)[:, None]
            accel[a_mask] += 1.0 * np.sin(np.arange(a_mask.sum()) / 7.0)[:, None]
        start += duration
    return g_ns, gyro, a_ns, accel


class RestTest(unittest.TestCase):
    def test_finds_whole_rest_periods(self) -> None:
        g_ns, gyro, a_ns, accel = _streams([(3.0, True), (2.0, False), (4.0, True)])
        periods = rest_periods(g_ns, gyro, a_ns, accel)
        self.assertEqual(len(periods), 2)
        # Each period loses about half a detection window at a motion boundary.
        self.assertAlmostEqual(periods[0].duration_s, 2.9, delta=0.15)
        self.assertAlmostEqual(periods[1].duration_s, 3.9, delta=0.15)

    def test_start_at_rest_uses_that_period(self) -> None:
        g_ns, gyro, a_ns, accel = _streams([(3.0, True), (2.0, False), (4.0, True)])
        periods = rest_periods(g_ns, gyro, a_ns, accel)
        period, at_rest = calibration_period(periods, 1.0e9)
        self.assertTrue(at_rest)
        self.assertIs(period, periods[0])

    def test_moving_start_uses_the_longest_period(self) -> None:
        g_ns, gyro, a_ns, accel = _streams([(2.0, False), (1.0, True), (1.0, False), (3.0, True)])
        periods = rest_periods(g_ns, gyro, a_ns, accel)
        period, at_rest = calibration_period(periods, 0.5e9)
        self.assertFalse(at_rest)
        assert period is not None
        self.assertAlmostEqual(period.duration_s, 2.9, delta=0.15)

    def test_no_rest_in_continuous_motion(self) -> None:
        g_ns, gyro, a_ns, accel = _streams([(5.0, False)])
        self.assertEqual(rest_periods(g_ns, gyro, a_ns, accel), [])


if __name__ == "__main__":
    unittest.main()
