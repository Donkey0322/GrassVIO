# Call sites pass plain fixture rows or tuples where the signature names a narrower record.
# pyright: reportArgumentType=false
"""Constant world velocity while turning about gravity.

Chaining a known pose list does not exercise the gyro integral or the
carried-velocity frame. Both Basic and the visual-inertial alignment reintegration have to
recover the signed relative rotation and the camera center of every frame.
"""

from __future__ import annotations

import unittest

import cv2
import numpy as np

from channels.imu.alignment.fit import reintegrate
from channels.imu.method.basic import Basic
from channels.imu.types import ImuReading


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


def _chain(poses: list[tuple[np.ndarray, np.ndarray]]) -> list[np.ndarray]:
    rotation = np.eye(3)
    translation = np.zeros(3)
    centers = [np.zeros(3)]
    for relative_rotation, relative_translation in poses:
        rotation = relative_rotation @ rotation
        translation = relative_rotation @ translation + relative_translation
        centers.append(-rotation.T @ translation)
    return centers


class TurningVelocityTests(unittest.TestCase):
    def test_gravity_axis_turn_keeps_a_fixed_velocity(self) -> None:
        gravity = np.array([0.0, 0.0, -9.80665])
        omega = np.array([0.0, 0.0, 0.5])
        speed = np.array([0.2, 0.0, 0.0])
        t0 = 1_000_000_000
        dt_s = 0.2
        steps = 4
        rate_hz = 1000
        sample_ns = 1_000_000_000 // rate_hz
        frames = [t0 + int(index * dt_s * 1e9) for index in range(steps + 1)]
        specific_force = tuple(float(value) for value in -gravity)
        gyro: list[ImuReading] = []
        accel: list[ImuReading] = []
        for index in range(500):
            stamp = t0 - 500_000_000 + index * sample_ns
            gyro.append(_reading(stamp, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)))
            accel.append(_reading(stamp, (0.0, 0.0, 0.0), specific_force))
        for stamp in range(t0, frames[-1] + 1, sample_ns):
            gyro.append(
                _reading(
                    stamp,
                    (float(omega[0]), float(omega[1]), float(omega[2])),
                    (0.0, 0.0, 0.0),
                )
            )
            accel.append(_reading(stamp, (0.0, 0.0, 0.0), specific_force))

        method = Basic()
        method.set_initial_velocity(speed)
        basic_poses: list[tuple[np.ndarray, np.ndarray]] = []
        for start, end in zip(frames[:-1], frames[1:], strict=True):
            result = method.estimate(gyro, accel, start, end)
            basic_poses.append(
                (np.asarray(result["r10"], dtype=float), np.asarray(result["t10"], dtype=float))
            )

        gyro_stamps = np.asarray([row["timestamp_ns"] for row in gyro], dtype=float)
        gyro_omega = np.asarray([row["angular_velocity"] for row in gyro], dtype=float)
        accel_stamps = np.asarray([row["timestamp_ns"] for row in accel], dtype=float)
        accel_force = np.asarray([row["linear_acceleration"] for row in accel], dtype=float)
        integrated = reintegrate(
            gyro_stamps,
            gyro_omega,
            accel_stamps,
            accel_force,
            np.asarray(frames, dtype=float),
            gravity,
            np.zeros(3),
            np.zeros(3),
            speed,
        )
        expected_rotation = -omega * dt_s
        for basic_pose, integrated_pose in zip(basic_poses, integrated, strict=True):
            for rotation, _translation in (basic_pose, integrated_pose):
                vector, _ = cv2.Rodrigues(rotation)
                flat = np.asarray(vector, dtype=float).ravel()
                np.testing.assert_allclose(flat, expected_rotation, atol=1e-5)
                self.assertLess(float(flat[2]), 0.0)
            np.testing.assert_allclose(basic_pose[0], integrated_pose[0], atol=1e-5)
            np.testing.assert_allclose(basic_pose[1], integrated_pose[1], atol=1e-4)

        for label, poses in (("basic", basic_poses), ("reintegrate", integrated)):
            centers = _chain(poses)
            for index, center in enumerate(centers):
                expected = speed * index * dt_s
                np.testing.assert_allclose(center, expected, atol=1e-4, err_msg=label)
