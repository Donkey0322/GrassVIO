# Numpy reductions are partially unknown under the installed stubs.
# pyright: reportUnknownMemberType=false

"""Reference ``Basic`` inter-frame motion method.

Implements the overview 1.2.4 recipe documented in ``src/imu/IMU_MOTION.md``:

* rotation from trapezoidal gyroscope integration composed on SO(3),
* gyro/accelerometer bias and gravity estimated once per sequence from the
  whole rest period at (or nearest) the sequence start, not a fixed window,
* translation from gravity-compensated, frame-0-rotated double integration.

The estimator keeps attitude, velocity, and position state across consecutive
frame pairs, so the translation includes the carried velocity term ``v * T``
instead of restarting from zero each pair. The state resets whenever the new
``t0`` is not the previous pair's ``t1``.
"""

from __future__ import annotations

import bisect
import math
from collections.abc import Sequence

import numpy as np

from channels.imu.method.interface import ImuMotionMethod
from channels.imu.strapdown import (
    calibration_period,
    rest_periods,
    trapezoid_attitude,
    trapezoid_rotation,
)
from channels.imu.types import ImuMotionResult, ImuReading

GRAVITY_MAGNITUDE = 9.80665
STATIC_GYRO_RAD_S = math.radians(3.0)


class Basic(ImuMotionMethod):
    """Estimate ``R10, t10`` with carried state and static-window bias estimation."""

    def __init__(self) -> None:
        self._last_t1: int | None = None
        self._seq_rotation = np.eye(3)
        self._seq_velocity = np.zeros(3)
        self._seq_position = np.zeros(3)
        self._gyro_bias = np.zeros(3)
        self._accel_bias = np.zeros(3)
        self._gravity = np.array([0.0, 0.0, -GRAVITY_MAGNITUDE])
        self._omega_buffer: list[tuple[int, np.ndarray]] = []
        self._force_buffer: list[tuple[int, np.ndarray]] = []
        self._static_observations: list[tuple[np.ndarray, np.ndarray]] = []
        self._initial_velocity = np.zeros(3)

    @property
    def name(self) -> str:
        return "basic"

    def set_initial_velocity(self, velocity: np.ndarray) -> None:
        """Seed the carried velocity (IMU frame, m/s) at the next sequence start."""
        self._initial_velocity = np.asarray(velocity, dtype=float).ravel()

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

        # Re-initialize when a new sequence starts (non-contiguous pair).
        if self._last_t1 is None or t0_ns != self._last_t1:
            self._gyro_bias, self._accel_bias, self._gravity = self._bias_vectors(
                gyro, gyro_stamps, accel, accel_stamps, t0_ns
            )
            self._seq_rotation = np.eye(3)
            self._seq_velocity = self._initial_velocity.copy()
            self._seq_position = np.zeros(3)
            self._static_observations = []

        # Zero-velocity update: when the recent window is static, refresh the
        # biases and reset the carried velocity so stationary stretches do not
        # accumulate phantom motion from residual bias.
        self._omega_buffer.extend(
            (r["timestamp_ns"], np.asarray(r["angular_velocity"], dtype=float)) for r in gyro_sel
        )
        self._force_buffer.extend(
            (r["timestamp_ns"], np.asarray(r["linear_acceleration"], dtype=float))
            for r in accel_sel
        )
        cutoff = t1_ns - int(0.5e9)
        self._omega_buffer = [item for item in self._omega_buffer if item[0] >= cutoff]
        self._force_buffer = [item for item in self._force_buffer if item[0] >= cutoff]
        static = self._is_static()
        if static:
            self._gyro_bias = 0.8 * self._gyro_bias + 0.2 * np.mean(
                [value for _, value in self._omega_buffer], axis=0
            )
            self._seq_velocity = np.zeros(3)
            rotation = self._seq_rotation.copy()
            mean_force = np.mean([value for _, value in self._force_buffer], axis=0)
            self._static_observations.append((rotation, mean_force))
            self._static_observations = self._static_observations[-8:]
            if len(self._static_observations) < 2:
                # One observation only: update the accelerometer bias with the
                # body-frame gravity direction at this attitude.
                self._accel_bias = 0.8 * self._accel_bias + 0.2 * (
                    mean_force + rotation.T @ self._gravity
                )
            else:
                self._calibrate_from_static()

        if gyro_stamps:
            omega_all = (
                np.asarray([r["angular_velocity"] for r in gyro], dtype=float) - self._gyro_bias
            )
        else:
            # No gyro at all: hold the attitude (zero rate) over the pair.
            gyro_stamps = [t0_ns, t1_ns]
            omega_all = np.zeros((2, 3))
        track = trapezoid_attitude(np.asarray(gyro_stamps, dtype=float), omega_all, t0_ns, t1_ns)
        r_start_from_body = track.final
        r_seq0 = self._seq_rotation
        r_seq1 = r_seq0 @ r_start_from_body
        gravity_local = r_seq0.T @ self._gravity
        velocity = r_seq0.T @ self._seq_velocity
        position = np.zeros(3)

        # Integrate translation over [t0, t1] with the carried initial velocity.
        times = [t0_ns] + [r["timestamp_ns"] for r in accel_sel] + [t1_ns]
        for start, end in zip(times[:-1], times[1:], strict=True):
            if end <= start:
                continue
            midpoint = 0.5 * (start + end)
            force = self._linear_acceleration_at(accel, accel_stamps, midpoint) - self._accel_bias
            r0k = track.at(midpoint)
            acceleration = r0k @ force + gravity_local
            dt = (end - start) / 1e9
            new_velocity = velocity + acceleration * dt
            # Trapezoid in velocity: v_old dt + 1/2 a dt^2.
            position = position + 0.5 * (velocity + new_velocity) * dt
            velocity = new_velocity

        # ``position`` is the IMU-origin displacement in the start frame.
        # ``P1 = R10 @ P0 + t10`` needs the opposite gyro direction.
        r10 = r_start_from_body.T
        t10 = -r10 @ position

        # velocity and position are in the pair-start frame. r_seq0 maps
        # that frame into the sequence frame; r_seq1 would rotate this
        # interval a second time. The exported r10 stays the transpose.
        self._seq_velocity = r_seq0 @ velocity
        self._seq_position = self._seq_position + r_seq0 @ position
        self._seq_rotation = r_seq1
        self._last_t1 = t1_ns

        return {
            "r10": r10.tolist(),
            "t10": t10.tolist(),
            "duration_s": (t1_ns - t0_ns) / 1e9,
            "gyro_samples": len(gyro_sel),
            "accel_samples": len(accel_sel),
            "gravity": self._gravity.tolist(),
            "gyro_bias": self._gyro_bias.tolist(),
            "accel_bias": self._accel_bias.tolist(),
        }

    def _is_static(self) -> bool:
        """True when the recent 0.5 s window looks like a stationary camera."""
        if len(self._omega_buffer) < 20 or len(self._force_buffer) < 10:
            return False
        omega = np.asarray([value for _, value in self._omega_buffer]) - self._gyro_bias
        force = np.asarray([value for _, value in self._force_buffer]) - self._accel_bias
        still = float(np.mean(np.linalg.norm(omega, axis=1))) < 0.02
        quiet = float(force.std(axis=0).max()) < 0.05
        gravity_like = abs(float(np.linalg.norm(force.mean(axis=0))) - GRAVITY_MAGNITUDE) < 0.02
        return still and quiet and gravity_like

    def _calibrate_from_static(self) -> None:
        """Joint least squares over static periods for gravity and accel bias.

        Each static period observes ``f_k = -R_k^T g_seq + b_a`` in the body
        frame. With two or more periods at different attitudes, the sequence-
        frame gravity ``g_seq`` and the bias ``b_a`` are both observable
        (this also absorbs the accelerometer scale into ``g_seq``'s magnitude).
        """
        rotations = [rotation for rotation, _ in self._static_observations]
        max_angle = 0.0
        for left_index in range(len(rotations)):
            for right_index in range(left_index + 1, len(rotations)):
                delta = rotations[left_index] @ rotations[right_index].T
                cosine = float(np.clip((np.trace(delta) - 1.0) / 2.0, -1.0, 1.0))
                max_angle = max(max_angle, math.acos(cosine))
        if max_angle < math.radians(3.0):
            # Nearly identical attitudes leave gravity and bias unobservable;
            # fall back to the single-window bias update.
            rotation, force = self._static_observations[-1]
            self._accel_bias = 0.8 * self._accel_bias + 0.2 * (force + rotation.T @ self._gravity)
            return
        count = len(self._static_observations)
        design = np.zeros((3 * count, 6))
        target = np.zeros(3 * count)
        for index, (rotation, force) in enumerate(self._static_observations):
            rows = slice(3 * index, 3 * index + 3)
            design[rows, :3] = rotation.T
            design[rows, 3:] = -np.eye(3)
            target[rows] = -force
        solution, _, _, _ = np.linalg.lstsq(design, target, rcond=None)
        self._gravity = solution[:3]
        self._accel_bias = solution[3:]

    @staticmethod
    def _bias_vectors(
        gyro: Sequence[ImuReading],
        gyro_stamps: list[int],
        accel: Sequence[ImuReading],
        accel_stamps: list[int],
        t0_ns: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Gyro/accel bias and gravity (body axes at ``t0``) from the rest period.

        The whole rest period containing ``t0`` is used, else the longest one,
        else the quietest one-second window. Gravity measured in that window
        is carried to ``t0`` with the trapezoidal gyro track.
        """
        if not accel_stamps:
            return np.zeros(3), np.zeros(3), np.array([0.0, 0.0, -GRAVITY_MAGNITUDE])
        g_ns = np.asarray(gyro_stamps, dtype=np.int64)
        a_ns = np.asarray(accel_stamps, dtype=np.int64)
        omega = np.asarray([r["angular_velocity"] for r in gyro], dtype=float)
        force = np.asarray([r["linear_acceleration"] for r in accel], dtype=float)
        omega = omega.reshape(-1, 3)
        period, at_rest = calibration_period(
            rest_periods(g_ns, omega, a_ns, force), t0_ns, before_only=True
        )
        if period is not None:
            # Starting at rest: use the rest period up to t0 (causal); the
            # sample-wise test cannot tell rest from constant acceleration.
            end = min(float(period.end_ns), float(t0_ns)) if at_rest else float(period.end_ns)
            if end <= float(period.start_ns):
                end = float(period.end_ns)
            window = (float(period.start_ns), end)
            still = True
        else:
            at_rest = False
            quiet = Basic._quietest_window(gyro_stamps, gyro)
            if quiet is None:
                window = (
                    float(accel_stamps[0]),
                    float(accel_stamps[min(9, len(accel_stamps) - 1)]),
                )
                still = False
            else:
                window = (quiet[0], quiet[1])
                still = quiet[2] <= STATIC_GYRO_RAD_S
        g_mask = (g_ns >= window[0]) & (g_ns <= window[1])
        a_mask = (a_ns >= window[0]) & (a_ns <= window[1])
        gyro_bias = omega[g_mask].mean(axis=0) if still and g_mask.any() else np.zeros(3)
        mean_force = force[a_mask].mean(axis=0) if a_mask.any() else force[:10].mean(axis=0)
        norm = float(np.linalg.norm(mean_force))
        if norm < 1e-6:
            return gyro_bias, np.zeros(3), np.array([0.0, 0.0, -GRAVITY_MAGNITUDE])
        # The magnitude of gravity is known; only its body-frame direction
        # comes from the rest window. This keeps accelerometer bias out of the
        # gravity estimate instead of absorbing it.
        gravity_window = -mean_force / norm * GRAVITY_MAGNITUDE
        accel_bias = mean_force + gravity_window
        middle = 0.5 * (window[0] + window[1])
        if at_rest or g_ns.size < 2:
            # At rest through t0 the body axes at t0 are the rest axes.
            return gyro_bias, accel_bias, gravity_window
        carry = trapezoid_rotation(g_ns.astype(float), omega - gyro_bias, float(t0_ns), middle)
        return gyro_bias, accel_bias, carry @ gravity_window

    @staticmethod
    def _quietest_window(
        gyro_stamps: list[int],
        gyro: Sequence[ImuReading],
    ) -> tuple[float, float, float] | None:
        """One-second window with the smallest mean angular-velocity magnitude."""
        if len(gyro_stamps) < 20:
            return None
        norms = np.asarray([np.linalg.norm(r["angular_velocity"]) for r in gyro], dtype=float)
        window = 1_000_000_000
        first = gyro_stamps[0]
        last = gyro_stamps[-1]
        best: tuple[float, float, float] | None = None
        start = first
        while start + window <= last:
            left = bisect.bisect_left(gyro_stamps, start)
            right = bisect.bisect_left(gyro_stamps, start + window)
            if right - left >= 20:
                mean = float(norms[left:right].mean())
                if best is None or mean < best[2]:
                    best = (start, start + window, mean)
            start += 200_000_000
        return best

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
