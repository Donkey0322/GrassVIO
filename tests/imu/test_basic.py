"""The basic dead-reckoning method recovers known motions."""

from __future__ import annotations

import unittest

import numpy as np

from imu.basic import Basic
from imu.types import ImuReading


def _reading(
    timestamp_ns: int,
    angular_velocity: tuple[float, float, float],
    linear_acceleration: tuple[float, float, float],
) -> ImuReading:
    return {
        "timestamp_ns": timestamp_ns,
        "angular_velocity": angular_velocity,
        "linear_acceleration": linear_acceleration,
    }


class BasicTest(unittest.TestCase):
    def setUp(self) -> None:
        self.t0 = 1_000_000_000
        self.duration_s = 1.0
        self.rate_hz = 1000
        self.dt_ns = 1_000_000
        self.gravity = np.array([0.0, 0.0, -9.80665])
        self.static_force = -self.gravity

    def _gravity_window(self) -> list[ImuReading]:
        readings: list[ImuReading] = []
        for index in range(500):
            stamp = self.t0 - 500_000_000 + index * self.dt_ns
            readings.append(_reading(stamp, (0.0, 0.0, 0.0), tuple(self.static_force)))
        return readings

    def test_pure_translation(self) -> None:
        accel = self._gravity_window()
        gyro: list[ImuReading] = []
        acceleration = np.array([1.0, 0.0, 0.0])
        for index in range(self.rate_hz + 1):
            stamp = self.t0 + index * self.dt_ns
            force = acceleration - self.gravity
            accel.append(_reading(stamp, (0.0, 0.0, 0.0), tuple(force)))
            gyro.append(_reading(stamp, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)))
        result = Basic().estimate(gyro, accel, self.t0, self.t0 + 1_000_000_000)
        np.testing.assert_allclose(result["r10"], np.eye(3), atol=1e-12)
        # 0.5 * a * t^2 in +x, so the frame-0 origin sits at -0.5 in frame 1.
        np.testing.assert_allclose(result["t10"], [-0.5, 0.0, 0.0], atol=1e-6)

    def test_pure_rotation(self) -> None:
        omega = np.array([0.0, 0.0, 0.5])
        accel = self._gravity_window()
        gyro: list[ImuReading] = []
        for index in range(self.rate_hz + 1):
            stamp = self.t0 + index * self.dt_ns
            elapsed = (stamp - self.t0) / 1e9
            rotation = self._rodrigues(omega * elapsed)
            # No linear acceleration: f_b = -R^T gravity.
            force = -rotation.T @ self.gravity
            accel.append(_reading(stamp, (0.0, 0.0, 0.0), tuple(force)))
            gyro.append(_reading(stamp, tuple(omega), (0.0, 0.0, 0.0)))
        result = Basic().estimate(gyro, accel, self.t0, self.t0 + 1_000_000_000)
        np.testing.assert_allclose(result["r10"], self._rodrigues(omega), atol=1e-6)
        np.testing.assert_allclose(result["t10"], [0.0, 0.0, 0.0], atol=1e-6)

    @staticmethod
    def _rodrigues(rotation_vector: np.ndarray) -> np.ndarray:
        angle = float(np.linalg.norm(rotation_vector))
        if angle < 1e-12:
            return np.eye(3)
        axis = np.asarray(rotation_vector, dtype=float) / angle
        kx = np.array(
            [
                [0.0, -axis[2], axis[1]],
                [axis[2], 0.0, -axis[0]],
                [-axis[1], axis[0], 0.0],
            ]
        )
        return np.eye(3) + np.sin(angle) * kx + (1.0 - np.cos(angle)) * (kx @ kx)


if __name__ == "__main__":
    unittest.main()

