"""Reference ``Basic`` inter-frame motion method.

Implements the overview 1.2.4 recipe documented in ``src/imu/IMU_MOTION.md``:

* rotation from gyroscope integration (Rodrigues),
* gravity initialization from a static accelerometer window,
* translation from gravity-compensated, frame-0-rotated double integration.
"""

from __future__ import annotations

import bisect
from collections.abc import Sequence

import numpy as np

from ..interface import ImuMotionMethod
from ..types import ImuMotionResult, ImuReading

GRAVITY_WINDOW_S = 0.5


def _exp_so3(rotation_vector: np.ndarray) -> np.ndarray:
    """Map a rotation vector to a rotation matrix with Rodrigues' formula."""
    vector = np.asarray(rotation_vector, dtype=float)
    angle = float(np.linalg.norm(vector))
    if angle < 1e-12:
        return np.eye(3)
    axis = vector / angle
    skew = np.array(
        [
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ]
    )
    return np.eye(3) + np.sin(angle) * skew + (1.0 - np.cos(angle)) * (skew @ skew)


def _interpolate(
    stamps: list[int],
    values: list[np.ndarray],
    stamp_ns: float,
) -> np.ndarray:
    """Linearly interpolate a vector-valued signal at ``stamp_ns``."""
    if not stamps:
        raise ValueError("cannot interpolate an empty signal")
    if stamp_ns <= stamps[0]:
        return values[0].copy()
    if stamp_ns >= stamps[-1]:
        return values[-1].copy()
    index = bisect.bisect_right(stamps, stamp_ns) - 1
    left = stamps[index]
    right = stamps[index + 1]
    fraction = (stamp_ns - left) / (right - left)
    return values[index] + fraction * (values[index + 1] - values[index])


class Basic(ImuMotionMethod):
    """Estimate ``R10, t10`` by gyro integration and gravity-compensated
    double integration of the accelerometer."""

    @property
    def name(self) -> str:
        return "basic"

    def estimate(
        self,
        gyro: Sequence[ImuReading],
        accel: Sequence[ImuReading],
        t0_ns: int,
        t1_ns: int,
    ) -> ImuMotionResult:
        # Inputs arrive sorted by timestamp_ns (see ``ImuMotionMethod``).
        gyro_stamps = [r["timestamp_ns"] for r in gyro]
        accel_stamps = [r["timestamp_ns"] for r in accel]
        gyro_left = bisect.bisect_left(gyro_stamps, t0_ns)
        gyro_right = bisect.bisect_right(gyro_stamps, t1_ns)
        accel_left = bisect.bisect_left(accel_stamps, t0_ns)
        accel_right = bisect.bisect_right(accel_stamps, t1_ns)
        gyro_sel = list(gyro[gyro_left:gyro_right])
        accel_sel = list(accel[accel_left:accel_right])

        gyro_bias, accel_bias, gravity = self._bias_vectors(
            gyro, gyro_stamps, accel, accel_stamps, t0_ns
        )
        r10 = _exp_so3(
            self._integrate_rotation(gyro, gyro_stamps, t0_ns, t1_ns, gyro_bias)
        )

        # Cumulative rotation vectors at the gyro sample times in [t0, t1].
        theta_stamps = [t0_ns]
        theta_values = [np.zeros(3)]
        theta = np.zeros(3)
        previous_time = float(t0_ns)
        if gyro_left < len(gyro):
            previous_omega = (
                np.asarray(gyro[gyro_left]["angular_velocity"], dtype=float) - gyro_bias
            )
        else:
            previous_omega = np.zeros(3)
        for reading in gyro_sel:
            stamp = float(reading["timestamp_ns"])
            omega = np.asarray(reading["angular_velocity"], dtype=float) - gyro_bias
            theta = theta + 0.5 * (previous_omega + omega) * ((stamp - previous_time) / 1e9)
            theta_stamps.append(int(stamp))
            theta_values.append(theta.copy())
            previous_time = stamp
            previous_omega = omega

        # Integrate translation over [t0, t1] with midpoint sampling.
        velocity = np.zeros(3)
        position = np.zeros(3)
        times = [t0_ns] + [r["timestamp_ns"] for r in accel_sel] + [t1_ns]
        for start, end in zip(times[:-1], times[1:]):
            if end <= start:
                continue
            midpoint = 0.5 * (start + end)
            force = self._linear_acceleration_at(accel, accel_stamps, midpoint) - accel_bias
            r0k = self._rotation_at(theta_stamps, theta_values, midpoint)
            acceleration = r0k @ force + gravity
            dt = (end - start) / 1e9
            new_velocity = velocity + acceleration * dt
            position = position + 0.5 * (velocity + new_velocity) * dt
            velocity = new_velocity

        t10 = -r10 @ position
        return {
            "r10": r10.tolist(),
            "t10": t10.tolist(),
            "duration_s": (t1_ns - t0_ns) / 1e9,
            "gyro_samples": len(gyro_sel),
            "accel_samples": len(accel_sel),
            "gravity": gravity.tolist(),
            "gyro_bias": gyro_bias.tolist(),
            "accel_bias": accel_bias.tolist(),
        }

    @staticmethod
    def _bias_vectors(
        gyro: Sequence[ImuReading],
        gyro_stamps: list[int],
        accel: Sequence[ImuReading],
        accel_stamps: list[int],
        t0_ns: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Estimate gyro/accel bias and body-frame gravity from a static window."""
        start = t0_ns - int(GRAVITY_WINDOW_S * 1e9)
        gyro_left = bisect.bisect_left(gyro_stamps, start)
        gyro_right = bisect.bisect_left(gyro_stamps, t0_ns)
        gyro_window = list(gyro[gyro_left:gyro_right])
        if gyro_window:
            gyro_bias = np.mean(
                [np.asarray(r["angular_velocity"], dtype=float) for r in gyro_window],
                axis=0,
            )
        else:
            gyro_bias = np.zeros(3)

        accel_left = bisect.bisect_left(accel_stamps, start)
        accel_right = bisect.bisect_left(accel_stamps, t0_ns)
        accel_window = list(accel[accel_left:accel_right])
        if not accel_window:
            accel_window = list(accel[:10])
        if not accel_window:
            return gyro_bias, np.zeros(3), np.array([0.0, 0.0, -9.80665])
        mean_force = np.mean(
            [np.asarray(r["linear_acceleration"], dtype=float) for r in accel_window],
            axis=0,
        )
        norm = float(np.linalg.norm(mean_force))
        if norm < 1e-6:
            gravity = np.array([0.0, 0.0, -9.80665])
        else:
            # The magnitude of gravity is known; only its body-frame direction
            # comes from the static window. This keeps accelerometer bias out
            # of the gravity estimate instead of absorbing it.
            gravity = -mean_force / norm * 9.80665
        accel_bias = mean_force + gravity
        return gyro_bias, accel_bias, gravity

    @staticmethod
    def _integrate_rotation(
        gyro: Sequence[ImuReading],
        gyro_stamps: list[int],
        t0_ns: int,
        t1_ns: int,
        gyro_bias: np.ndarray,
    ) -> np.ndarray:
        """Trapezoidal integral of angular velocity over ``[t0, t1]``."""
        if not gyro_stamps:
            return np.zeros(3)
        left_index = bisect.bisect_left(gyro_stamps, t0_ns)
        right_index = bisect.bisect_right(gyro_stamps, t1_ns)
        times = [float(t0_ns)]
        # Sample-and-hold at the interval edges: use the nearest samples that
        # lie inside [t0, t1] so a constant-velocity segment is recovered
        # exactly rather than blended with the neighbouring segments.
        if left_index < len(gyro):
            values = [
                np.asarray(gyro[left_index]["angular_velocity"], dtype=float) - gyro_bias
            ]
        else:
            values = [
                np.asarray(gyro[-1]["angular_velocity"], dtype=float) - gyro_bias
            ]
        for reading in gyro:
            stamp = reading["timestamp_ns"]
            if t0_ns < stamp < t1_ns:
                times.append(float(stamp))
                values.append(
                    np.asarray(reading["angular_velocity"], dtype=float) - gyro_bias
                )
        times.append(float(t1_ns))
        if right_index > 0:
            values.append(
                np.asarray(gyro[right_index - 1]["angular_velocity"], dtype=float)
                - gyro_bias
            )
        else:
            values.append(
                np.asarray(gyro[0]["angular_velocity"], dtype=float) - gyro_bias
            )
        total = np.zeros(3)
        for start, end, left, right in zip(
            times[:-1], times[1:], values[:-1], values[1:]
        ):
            total = total + 0.5 * (left + right) * ((end - start) / 1e9)
        return total

    @staticmethod
    def _linear_acceleration_at(
        accel: Sequence[ImuReading],
        accel_stamps: list[int],
        stamp_ns: float,
    ) -> np.ndarray:
        if not accel_stamps:
            return np.zeros(3)
        if stamp_ns <= accel_stamps[0]:
            return np.asarray(accel[0]["linear_acceleration"], dtype=float)
        if stamp_ns >= accel_stamps[-1]:
            return np.asarray(accel[-1]["linear_acceleration"], dtype=float)
        index = bisect.bisect_right(accel_stamps, stamp_ns) - 1
        left_stamp = accel_stamps[index]
        right_stamp = accel_stamps[index + 1]
        fraction = (stamp_ns - left_stamp) / (right_stamp - left_stamp)
        left = np.asarray(accel[index]["linear_acceleration"], dtype=float)
        right = np.asarray(accel[index + 1]["linear_acceleration"], dtype=float)
        return left + fraction * (right - left)

    @staticmethod
    def _rotation_at(
        theta_stamps: list[int],
        theta_values: list[np.ndarray],
        stamp_ns: float,
    ) -> np.ndarray:
        return _exp_so3(_interpolate(theta_stamps, theta_values, stamp_ns))
