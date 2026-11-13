"""Typed records shared by every IMU motion method."""

from __future__ import annotations

from typing import TypedDict


class ImuReading(TypedDict):
    """One IMU sample with a timestamp in integer nanoseconds.

    A gyro reading carries ``angular_velocity`` and leaves
    ``linear_acceleration`` as ``(0.0, 0.0, 0.0)``; an accelerometer reading
    does the opposite. Units are rad/s and m/s^2 respectively.
    """

    timestamp_ns: int
    angular_velocity: tuple[float, float, float]
    linear_acceleration: tuple[float, float, float]


class ImuMotionResult(TypedDict):
    """Relative motion for one frame interval.

    ``r10`` and ``t10`` follow the vision convention ``P1 = R10 P0 + t10``,
    with ``t10`` expressed in the ending (frame-1) coordinate system.
    """

    r10: list[list[float]]
    t10: list[float]
    duration_s: float
    gyro_samples: int
    accel_samples: int
    gravity: list[float]
    gyro_bias: list[float]
    accel_bias: list[float]

