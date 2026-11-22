"""Tests for the IMU drift detector and the raw IMU screen."""

# Numpy stubs and summary rows typed as ``dict[str, object]``.
# pyright: reportArgumentType=false, reportUnknownArgumentType=false, reportUnknownMemberType=false

from __future__ import annotations

import math
import unittest

import numpy as np

from scripts.analysis.imu.drift import (
    GRAVITY_MAGNITUDE,
    ImuStreams,
    NoiseModel,
    bias_shift_events,
    contiguous_runs,
    detect_onset,
    frame_rate_centers,
    growth_exponent,
    growth_fit,
    gyro_rotation,
    log_so3,
    spike_candidates,
    static_intervals,
    tilt_error_deg,
    visual_velocity,
)


def _rot_z(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _rot_x(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


class DetectOnsetTest(unittest.TestCase):
    def test_sustained_crossing_is_detected(self) -> None:
        errors = np.asarray([0.0] * 20 + [0.5] * 5)
        self.assertEqual(detect_onset(errors, 0.03, 5), 20)

    def test_brief_crossing_is_not_confirmed(self) -> None:
        errors = np.asarray([0.0] * 20 + [0.5, 0.5, 0.0, 0.0, 0.0])
        self.assertIsNone(detect_onset(errors, 0.03, 5))

    def test_time_varying_threshold(self) -> None:
        errors = np.full(10, 1.0)
        thresholds = np.asarray([2.0] * 4 + [0.5] * 6)
        self.assertEqual(detect_onset(errors, thresholds, 3), 4)


class NoiseModelTest(unittest.TestCase):
    def test_single_terms_match_closed_form(self) -> None:
        t = np.asarray([0.0, 1.0, 2.0])
        steps = np.zeros(3)
        white = NoiseModel(0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, "test").sigma(t, steps)
        np.testing.assert_allclose(white, 0.01 * np.sqrt(t**3 / 3.0))
        gyro_bias = NoiseModel(0.0, 0.0, 0.0, 1e-3, 0.0, 0.0, 0.0, "test").sigma(t, steps)
        np.testing.assert_allclose(gyro_bias, GRAVITY_MAGNITUDE * 1e-3 * t**3 / 6.0)
        visual = NoiseModel(0.0, 0.0, 0.0, 0.0, 0.0, 0.002, 0.0, "test").sigma(t, np.arange(3.0))
        np.testing.assert_allclose(visual, 0.002 * np.sqrt(np.arange(3.0)))

    def test_gyro_bias_term_is_anchored_at_calibration(self) -> None:
        t = np.asarray([0.5, 3.0])
        model = NoiseModel(0.0, 0.0, 0.0, 1e-3, 0.0, 0.0, 3.0, "test")
        expected = GRAVITY_MAGNITUDE * 1e-3 * np.abs(t**3 / 6.0 - 3.0 * t**2 / 2.0)
        np.testing.assert_allclose(model.sigma(t, np.zeros(2)), expected)

    def test_arw_matches_closed_form_from_start(self) -> None:
        t = np.linspace(0.5, 4.0, 8)
        model = NoiseModel(0.0, 2e-4, 0.0, 0.0, 0.0, 0.0, 0.0, "test")
        expected = GRAVITY_MAGNITUDE**2 * 2e-4**2 * t**5 / 20.0
        np.testing.assert_allclose(model.arw_variance(t), expected, rtol=0.02)

    def test_arw_grows_with_distance_from_calibration(self) -> None:
        t = np.asarray([1.0])
        early = NoiseModel(0.0, 2e-4, 0.0, 0.0, 0.0, 0.0, 0.0, "test").arw_variance(t)
        late = NoiseModel(0.0, 2e-4, 0.0, 0.0, 0.0, 0.0, 5.0, "test").arw_variance(t)
        self.assertGreater(float(late[0]), float(early[0]))

    def test_envelope_grows(self) -> None:
        model = NoiseModel(1e-3, 2e-4, 1e-3, 2e-4, 0.01, 0.001, 0.0, "test")
        sigma = model.sigma(np.linspace(0, 5, 50), np.arange(50.0))
        self.assertTrue(np.all(np.diff(sigma) > 0))


class GrowthTest(unittest.TestCase):
    def test_fit_recovers_constant_errors(self) -> None:
        t = np.linspace(0.0, 4.0, 120)
        v = np.array([0.01, 0.0, 0.0])
        a = np.array([0.0, 0.05, 0.0])
        j = np.array([0.0, 0.0, 0.002])
        errors = np.outer(t, v) + np.outer(t**2 / 2, a) + np.outer(t**3 / 6, j)
        fit = growth_fit(t, errors)
        self.assertAlmostEqual(fit["velocity_error_m_s"], 0.01, places=6)
        self.assertAlmostEqual(fit["acceleration_error_m_s2"], 0.05, places=6)
        self.assertAlmostEqual(
            fit["implied_gyro_bias_deg_s"], math.degrees(0.002 / GRAVITY_MAGNITUDE), places=6
        )

    def test_quadratic_growth_exponent(self) -> None:
        t = np.linspace(0.1, 5.0, 60)
        exponent = growth_exponent(t, 0.02 * t**2, 0.0)
        self.assertIsNotNone(exponent)
        self.assertAlmostEqual(float(exponent or 0.0), 2.0, places=6)


class VisualVelocityTest(unittest.TestCase):
    def test_slope_points_along_motion(self) -> None:
        t = np.arange(10) / 30.0
        centers = np.outer(t, [0.3, -0.1, 0.0]) + 0.05
        velocity, sigma, used = visual_velocity(t, centers, 0.2)
        np.testing.assert_allclose(velocity, [0.3, -0.1, 0.0], atol=1e-12)
        self.assertLess(sigma, 1e-9)
        self.assertEqual(used, 7)


class GyroRotationTest(unittest.TestCase):
    def test_constant_rate_and_reverse(self) -> None:
        stamps = np.arange(0, 1_000_000_001, 5_000_000, dtype=np.float64)
        omega = np.tile([0.0, 0.0, 0.5], (len(stamps), 1))
        forward = gyro_rotation(stamps, omega, 0.0, 1e9)
        np.testing.assert_allclose(forward, _rot_z(0.5), atol=1e-9)
        np.testing.assert_allclose(gyro_rotation(stamps, omega, 1e9, 0.0), forward.T, atol=1e-9)


class LogSo3Test(unittest.TestCase):
    def test_round_trip_axis_angle(self) -> None:
        np.testing.assert_allclose(log_so3(_rot_z(0.3)), [0.0, 0.0, 0.3], atol=1e-12)
        np.testing.assert_allclose(log_so3(_rot_x(-0.02)), [-0.02, 0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(log_so3(np.eye(3)), np.zeros(3), atol=1e-15)


class FrameRateTest(unittest.TestCase):
    def test_static_specific_force_stays_put(self) -> None:
        gravity = np.array([0.0, 0.0, -GRAVITY_MAGNITUDE])
        stamps = np.arange(31) * 33_333_333.0
        forces = np.tile(-gravity, (30, 1))
        attitudes = [np.eye(3)] * 31
        centers = frame_rate_centers(attitudes, forces, stamps, gravity, np.zeros(3))
        self.assertLess(float(np.abs(centers).max()), 1e-9)

    def test_tilted_attitude_leaks_gravity(self) -> None:
        gravity = np.array([0.0, 0.0, -GRAVITY_MAGNITUDE])
        stamps = np.arange(31) * 33_333_333.0
        forces = np.tile(-gravity, (30, 1))
        tilted = [_rot_x(math.radians(1.0))] * 31
        centers = frame_rate_centers(tilted, forces, stamps, gravity, np.zeros(3))
        expected = 0.5 * GRAVITY_MAGNITUDE * math.sin(math.radians(1.0)) * 1.0**2
        self.assertAlmostEqual(float(np.linalg.norm(centers[-1])), expected, delta=0.01)

    def test_tilt_ignores_yaw(self) -> None:
        gravity = np.array([0.0, 0.0, -GRAVITY_MAGNITUDE])
        self.assertAlmostEqual(tilt_error_deg(np.eye(3), _rot_z(0.3), gravity), 0.0, places=6)
        self.assertAlmostEqual(
            tilt_error_deg(np.eye(3), _rot_x(math.radians(2.0)), gravity), 2.0, places=6
        )


class ContiguousRunsTest(unittest.TestCase):
    def test_finds_contiguous_true_blocks(self) -> None:
        mask = np.asarray([False, True, True, False, True, False, True, True])
        self.assertEqual(contiguous_runs(mask), [(1, 3), (4, 5), (6, 8)])


def _two_still_periods(step: float, seed: int = 0) -> ImuStreams:
    """2 s still, 1 s rotating, 2 s still; the gyro x bias moves by ``step``."""
    rng = np.random.default_rng(seed)
    gyro_ns = np.arange(0, 5_000_000_000, 5_000_000, dtype=np.int64)
    t = gyro_ns / 1e9
    gyro = rng.normal(0.0, 0.003, (len(t), 3))
    moving = (t >= 2.0) & (t < 3.0)
    gyro[moving, 2] += 1.0
    gyro[t >= 3.0, 0] += step
    accel_ns = np.arange(0, 5_000_000_000, 10_000_000, dtype=np.int64)
    accel = rng.normal(0.0, 0.01, (len(accel_ns), 3)) + [0.0, 0.0, GRAVITY_MAGNITUDE]
    return ImuStreams(gyro_ns, gyro, accel_ns, accel)


class BiasShiftTest(unittest.TestCase):
    def _events(self, streams: ImuStreams) -> list[dict[str, object]]:
        intervals = static_intervals(streams, 0.5)
        self.assertEqual(len(intervals), 2)
        signals = {
            ("gyro", axis): (streams.gyro_ns, streams.gyro[:, i]) for i, axis in enumerate("xyz")
        }
        signals[("accel", "norm")] = (streams.accel_ns, np.linalg.norm(streams.accel, axis=1))
        events, _ = bias_shift_events(
            signals, intervals, 0, 0.1, 5.0, {"gyro": 0.005, "accel": 0.02}
        )
        return events

    def test_step_between_still_periods_is_found(self) -> None:
        events = self._events(_two_still_periods(0.01))
        self.assertEqual([(e["stream"], e["axis"]) for e in events], [("gyro", "x")])
        self.assertAlmostEqual(float(events[0]["residual"]), 0.01, delta=0.002)
        self.assertLessEqual(float(events[0]["bracket_start_t_s"]), 2.0)
        self.assertGreaterEqual(float(events[0]["bracket_end_t_s"]), 3.0)

    def test_no_step_no_event(self) -> None:
        self.assertEqual(self._events(_two_still_periods(0.0)), [])


class SpikeTest(unittest.TestCase):
    def test_single_sample_is_isolated(self) -> None:
        values = np.random.default_rng(1).normal(0.0, 0.01, 400)
        values[200] += 1.0
        found = spike_candidates(values, 8.0, 0.1)
        self.assertEqual([item[0] for item in found], [200])
        self.assertTrue(found[0][3])

    def test_wide_impulse_is_not_isolated(self) -> None:
        values = np.random.default_rng(2).normal(0.0, 0.01, 400)
        values[199:202] += [0.8, 1.0, 0.8]
        found = spike_candidates(values, 8.0, 0.1)
        self.assertTrue(found)
        self.assertFalse(any(item[3] for item in found))


if __name__ == "__main__":
    unittest.main()
