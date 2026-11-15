# Third-party stubs type OpenCV, NumPy, Matplotlib, or SciPy values as Unknown.
# pyright: reportUnknownMemberType=false
"""The basic dead-reckoning method recovers known motions."""

from __future__ import annotations

import unittest

import cv2
import numpy as np

from channels.imu.method.basic import Basic
from channels.imu.method.registry import imu_motion_method
from channels.imu.types import ImuMotionResult, ImuReading


def _vec3(values: tuple[float, ...]) -> tuple[float, float, float]:
    x, y, z = values
    return (float(x), float(y), float(z))


def _reading(
    timestamp_ns: int,
    angular_velocity: tuple[float, ...],
    linear_acceleration: tuple[float, ...],
) -> ImuReading:
    return {
        "timestamp_ns": timestamp_ns,
        "angular_velocity": _vec3(angular_velocity),
        "linear_acceleration": _vec3(linear_acceleration),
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

    def test_registry_keeps_initial_velocity_local_to_one_sequence(self) -> None:
        method = imu_motion_method("basic")
        assert isinstance(method, Basic)
        method.set_initial_velocity(np.array([0.2, 0.0, 0.0]))
        accel = self._gravity_window()
        first = method.estimate([], accel, self.t0, self.t0 + self.dt_ns)
        second = method.estimate([], accel, self.t0 + self.dt_ns, self.t0 + 2 * self.dt_ns)
        fresh = imu_motion_method("basic").estimate([], accel, self.t0, self.t0 + self.dt_ns)

        np.testing.assert_allclose(first["t10"], [-0.0002, 0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(second["t10"], first["t10"], atol=1e-12)
        np.testing.assert_allclose(fresh["t10"], np.zeros(3), atol=1e-12)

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
        # Integrated gyro maps body to start. The pose export is the transpose.
        self._assert_pose(result, -omega, np.zeros(3))

    def test_signed_rotation_perpendicular_to_gravity(self) -> None:
        """A rotation about x must keep its sign. The old export fails this test."""
        omega = np.array([0.4, 0.0, 0.0])
        accel = self._gravity_window()
        gyro: list[ImuReading] = []
        for index in range(self.rate_hz + 1):
            stamp = self.t0 + index * self.dt_ns
            elapsed = (stamp - self.t0) / 1e9
            rotation = self._rodrigues(omega * elapsed)
            force = -rotation.T @ self.gravity
            accel.append(_reading(stamp, (0.0, 0.0, 0.0), tuple(float(v) for v in force)))
            gyro.append(_reading(stamp, tuple(float(v) for v in omega), (0.0, 0.0, 0.0)))
        result = Basic().estimate(gyro, accel, self.t0, self.t0 + 1_000_000_000)
        self._assert_pose(result, -omega, np.zeros(3))

    def test_combined_rotation_and_known_camera_center(self) -> None:
        omega = np.array([0.3, 0.0, 0.0])
        acceleration = np.array([0.0, 0.2, 0.0])
        duration = 1.0
        accel = self._gravity_window()
        gyro: list[ImuReading] = []
        for index in range(self.rate_hz + 1):
            stamp = self.t0 + index * self.dt_ns
            elapsed = (stamp - self.t0) / 1e9
            rotation = self._rodrigues(omega * elapsed)
            force = rotation.T @ (acceleration - self.gravity)
            accel.append(_reading(stamp, (0.0, 0.0, 0.0), tuple(float(v) for v in force)))
            gyro.append(_reading(stamp, tuple(float(v) for v in omega), (0.0, 0.0, 0.0)))
        result = Basic().estimate(gyro, accel, self.t0, self.t0 + int(duration * 1e9))
        position = 0.5 * acceleration * duration**2
        self._assert_pose(result, -omega * duration, -self._rodrigues(-omega * duration) @ position)
        rotation = np.asarray(result["r10"], dtype=float)
        translation = np.asarray(result["t10"], dtype=float)
        center = -rotation.T @ translation
        np.testing.assert_allclose(center, position, atol=1e-4)

    def _assert_pose(
        self,
        result: ImuMotionResult,
        rotation_vector: np.ndarray,
        translation: np.ndarray,
    ) -> None:
        rotation = np.asarray(result["r10"], dtype=float)
        found, _ = cv2.Rodrigues(rotation)
        np.testing.assert_allclose(rotation, self._rodrigues(rotation_vector), atol=1e-5)
        np.testing.assert_allclose(found.ravel(), rotation_vector, atol=1e-5)
        np.testing.assert_allclose(np.asarray(result["t10"], dtype=float), translation, atol=1e-4)

    def test_accel_bias_is_compensated(self) -> None:
        bias = np.array([0.05, -0.02, 0.01])
        accel: list[ImuReading] = []
        gyro: list[ImuReading] = []
        acceleration = np.array([1.0, 0.0, 0.0])
        for index in range(500):
            stamp = self.t0 - 500_000_000 + index * self.dt_ns
            force = -self.gravity + bias
            accel.append(_reading(stamp, (0.0, 0.0, 0.0), tuple(force)))
        for index in range(self.rate_hz + 1):
            stamp = self.t0 + index * self.dt_ns
            force = acceleration - self.gravity + bias
            accel.append(_reading(stamp, (0.0, 0.0, 0.0), tuple(force)))
            gyro.append(_reading(stamp, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)))
        result = Basic().estimate(gyro, accel, self.t0, self.t0 + 1_000_000_000)
        np.testing.assert_allclose(result["r10"], np.eye(3), atol=1e-12)
        np.testing.assert_allclose(result["t10"], [-0.5, 0.0, 0.0], atol=1e-6)
        # The estimate absorbs the bias into gravity/accel bias so that the
        # corrected specific force is -gravity at rest, with |gravity| = g.
        gravity = np.asarray(result["gravity"], dtype=float)
        np.testing.assert_allclose(np.linalg.norm(gravity), 9.80665, atol=1e-6)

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
