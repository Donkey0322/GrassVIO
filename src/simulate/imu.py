"""Synthesize gyroscope and accelerometer streams for a known camera motion."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

GRAVITY_WORLD = np.array([0.0, 0.0, -9.80665])


@dataclass(frozen=True)
class ImuSample:
    timestamp_ns: int
    values: tuple[float, float, float]


@dataclass(frozen=True)
class ImuSegment:
    gyro: list[ImuSample]
    accel: list[ImuSample]


def synthesize_imu(
    c0: np.ndarray,
    r_wc0: np.ndarray,
    c1: np.ndarray,
    r_wc1: np.ndarray,
    duration: float,
    gyro_rate: float,
    accel_rate: float,
    start_seconds: float,
) -> ImuSegment:
    """Return constant-motion IMU samples for the interval ``[start, start+duration]``.

    The IMU frame is taken to be aligned with the camera frame. Gyro output is
    the constant angular velocity that rotates pose 0 into pose 1 over the
    interval. The motion is assumed to be at constant velocity, so accelerometer
    output is the constant specific force at the interval start: gravity only,
    expressed in the camera frame.
    """
    if duration <= 0.0:
        raise ValueError("duration must be positive")
    r10 = r_wc1.T @ r_wc0
    rotation_vector = cv2.Rodrigues(r10)[0].ravel()
    omega = (
        float(rotation_vector[0] / duration),
        float(rotation_vector[1] / duration),
        float(rotation_vector[2] / duration),
    )

    specific_force = r_wc0.T @ (-GRAVITY_WORLD)
    accel = (
        float(specific_force[0]),
        float(specific_force[1]),
        float(specific_force[2]),
    )

    def samples(rate: float, values: tuple[float, float, float]) -> list[ImuSample]:
        count = max(1, int(round(duration * rate)))
        result: list[ImuSample] = []
        for index in range(count):
            t = start_seconds + (index + 0.5) / rate
            result.append(ImuSample(int(round(t * 1e9)), values))
        return result

    return ImuSegment(samples(gyro_rate, omega), samples(accel_rate, accel))
