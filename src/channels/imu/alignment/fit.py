# Third-party stubs type OpenCV, NumPy, Matplotlib, or SciPy values as Unknown.
# pyright: reportUnknownArgumentType=false, reportUnknownMemberType=false
"""Batch visual-inertial alignment (VINS-style initialization).

A pure-IMU strapdown cannot recover absolute translation on handheld recordings
without a still period: the gravity direction, the accelerometer bias, the
initial velocity, and the gyroscope bias are unobservable from IMU data alone.
This module solves those parameters against the visual per-pair poses instead:
minimize, over the whole sequence, the residual between the IMU-integrated
per-pair motion and the visual (RGB-D) per-pair motion.

The visual poses use ``P1 = R10 P0 + t10`` in the color frame, the same
convention as the IMU side. Outputs are gravity (IMU frame), accel/gyro bias,
and initial velocity, plus the re-integrated per-pair motion.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from channels.calibration import motion_imu_to_color
from channels.imu.strapdown import (
    calibration_period,
    rest_periods,
    trapezoid_attitude,
    trapezoid_rotation,
)

GRAVITY_MAGNITUDE = 9.80665


@dataclass(frozen=True)
class AlignParams:
    gravity: np.ndarray
    accel_bias: np.ndarray
    gyro_bias: np.ndarray
    initial_velocity: np.ndarray


def _log_so3(rotation: np.ndarray) -> np.ndarray:
    cosine = float(np.clip((np.trace(rotation) - 1.0) / 2.0, -1.0, 1.0))
    angle = np.arccos(cosine)
    if angle < 1e-9:
        return np.zeros(3)
    skew = (rotation - rotation.T) / (2.0 * np.sin(angle))
    return angle * np.array([skew[2, 1], skew[0, 2], skew[1, 0]])


def _interp(stamps: np.ndarray, values: np.ndarray, stamp_ns: float) -> np.ndarray:
    if stamp_ns <= stamps[0]:
        return values[0].copy()
    if stamp_ns >= stamps[-1]:
        return values[-1].copy()
    index = int(np.searchsorted(stamps, stamp_ns)) - 1
    left, right = stamps[index], stamps[index + 1]
    fraction = 0.0 if right == left else (stamp_ns - left) / (right - left)
    return values[index] + fraction * (values[index + 1] - values[index])


def _forward(
    gyro_stamps: np.ndarray,
    gyro_omega: np.ndarray,
    accel_stamps: np.ndarray,
    accel_force: np.ndarray,
    frame_stamps: np.ndarray,
    gravity: np.ndarray,
    accel_bias: np.ndarray,
    gyro_bias: np.ndarray,
    initial_velocity: np.ndarray,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Re-integrate the sequence; returns per-pair (R10, t10) in the IMU frame.

    Attitude is the trapezoidal gyro track composed on SO(3)
    (``channels.imu.strapdown``), accumulated body-to-start,
    ``r_seq <- r_seq @ R_pair``. The exported pose follows
    ``P_next = R10 @ P_prev + t10``, so ``R10 = R_pair.T`` and
    ``t10 = -R10 @ position``. Each accelerometer segment advances
    ``v += a dt`` and ``p += (v_old + v_new) / 2 * dt = v_old dt + 1/2 a dt^2``.
    Velocity is integrated in the pair-start frame and mapped back with that
    same ``r_seq``; the updated attitude would rotate it a second time.
    """
    omega = gyro_omega - gyro_bias
    force = accel_force - accel_bias
    r_seq = np.eye(3)
    v_seq = initial_velocity.copy()
    output: list[tuple[np.ndarray, np.ndarray]] = []
    for start, end in zip(frame_stamps[:-1], frame_stamps[1:]):  # noqa: B905
        track = trapezoid_attitude(gyro_stamps, omega, start, end)
        r_start_from_body = track.final
        r1 = r_seq @ r_start_from_body
        gravity_local = r_seq.T @ gravity
        velocity = r_seq.T @ v_seq
        position = np.zeros(3)

        times = (
            [start] + accel_stamps[(accel_stamps > start) & (accel_stamps < end)].tolist() + [end]
        )
        for left, right in zip(times[:-1], times[1:]):  # noqa: B905
            if right <= left:
                continue
            midpoint = 0.5 * (left + right)
            specific_force = _interp(accel_stamps, force, midpoint)
            r0k = track.at(midpoint)
            acceleration = r0k @ specific_force + gravity_local
            dt = (right - left) / 1e9
            new_velocity = velocity + acceleration * dt
            position = position + 0.5 * (velocity + new_velocity) * dt
            velocity = new_velocity

        r10 = r_start_from_body.T
        t10 = -r10 @ position
        output.append((r10, t10))
        v_seq = r_seq @ velocity
        r_seq = r1
    return output


def reintegrate(
    gyro_stamps: np.ndarray,
    gyro_omega: np.ndarray,
    accel_stamps: np.ndarray,
    accel_force: np.ndarray,
    frame_stamps: np.ndarray,
    gravity: np.ndarray,
    accel_bias: np.ndarray,
    gyro_bias: np.ndarray,
    initial_velocity: np.ndarray,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Re-integrate one fitted parameter set. Poses stay in the IMU frame."""
    return _forward(
        gyro_stamps,
        gyro_omega,
        accel_stamps,
        accel_force,
        frame_stamps,
        gravity,
        accel_bias,
        gyro_bias,
        initial_velocity,
    )


def _pack(
    gravity: np.ndarray,
    accel_bias: np.ndarray,
    gyro_bias: np.ndarray,
    initial_velocity: np.ndarray,
) -> np.ndarray:
    return np.concatenate([gravity, accel_bias, gyro_bias, initial_velocity])


def _unpack(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    return x[0:3], x[3:6], x[6:9], x[9:12]


QUIET_WINDOW_NS = 1_000_000_000
QUIET_STEP_NS = 200_000_000


def quietest_window(
    gyro_stamps: np.ndarray,
    gyro_omega: np.ndarray,
    window_ns: int = QUIET_WINDOW_NS,
    step_ns: int = QUIET_STEP_NS,
) -> tuple[float, float]:
    """Return ``(start_ns, mean |omega|)`` of the window with the least rotation."""
    norms = np.linalg.norm(gyro_omega, axis=1)
    best_start, best_mean = float(gyro_stamps[0]), float("inf")
    start = float(gyro_stamps[0])
    while start + window_ns <= gyro_stamps[-1]:
        left = int(np.searchsorted(gyro_stamps, start))
        right = int(np.searchsorted(gyro_stamps, start + window_ns))
        if right - left >= 20:
            mean = float(norms[left:right].mean())
            if mean < best_mean:
                best_start, best_mean = start, mean
        start += step_ns
    return best_start, best_mean


def initial_guess(
    gyro_stamps: np.ndarray,
    gyro_omega: np.ndarray,
    accel_stamps: np.ndarray,
    accel_force: np.ndarray,
    visual_v0: np.ndarray,
    start_ns: float | None = None,
) -> AlignParams:
    """Static initialisation from the rest period, plus the RGB-D velocity.

    The calibration window is the whole rest period (``strapdown.rest_periods``)
    containing ``start_ns``, else the longest rest period, else the quietest
    one-second window. Gravity is measured in that window's body axes and
    carried to ``start_ns`` with the trapezoidal gyro track. A sequence that
    starts at rest gets zero initial velocity; otherwise ``visual_v0``.
    """
    periods = rest_periods(gyro_stamps, gyro_omega, accel_stamps, accel_force)
    anchor = float(gyro_stamps[0]) if start_ns is None else float(start_ns)
    period, at_rest = calibration_period(periods, anchor)
    if period is not None:
        window_start, window_end = float(period.start_ns), float(period.end_ns)
        still = True
    else:
        window_start, best_mean = quietest_window(gyro_stamps, gyro_omega)
        window_end = window_start + QUIET_WINDOW_NS
        still = best_mean <= math.radians(3.0)
        at_rest = False
    g_mask = (gyro_stamps >= window_start) & (gyro_stamps <= window_end)
    a_mask = (accel_stamps >= window_start) & (accel_stamps <= window_end)
    # A moving "quietest" window's mean rate is motion, not bias: start from
    # zero and let the optimizer find the bias.
    gyro_bias = gyro_omega[g_mask].mean(axis=0) if still else np.zeros(3)
    mean_force = accel_force[a_mask].mean(axis=0)
    norm = float(np.linalg.norm(mean_force))
    if norm < 1e-6:
        gravity = np.array([0.0, 0.0, -GRAVITY_MAGNITUDE])
    else:
        gravity = -mean_force / norm * GRAVITY_MAGNITUDE
    accel_bias = mean_force + gravity
    velocity = np.asarray(visual_v0, dtype=float).reshape(3)
    if start_ns is not None:
        if at_rest:
            # At rest through the start: same body axes, zero velocity.
            velocity = np.zeros(3)
        else:
            middle = 0.5 * (window_start + window_end)
            carry = trapezoid_rotation(gyro_stamps, gyro_omega - gyro_bias, float(start_ns), middle)
            gravity = carry @ gravity
    return AlignParams(gravity, accel_bias, gyro_bias, velocity)


def align(
    gyro_stamps: np.ndarray,
    gyro_omega: np.ndarray,
    accel_stamps: np.ndarray,
    accel_force: np.ndarray,
    frame_stamps: np.ndarray,
    visual_pairs: list[tuple[int, np.ndarray, np.ndarray]],
    guess: AlignParams,
    weight_rotation: float = 100.0,
    weight_translation: float = 100.0,
    weight_gravity: float = 1.0e4,
    weight_gyro_prior: float = 50.0,
    weight_accel_prior: float = 1.0,
    weight_gravity_prior: float = 0.1,
    weight_velocity_prior: float = 0.5,
    iterations: int = 15,
) -> AlignParams:
    """Levenberg-Marquardt fit of the strapdown parameters to the visual poses."""

    def residual(x: np.ndarray) -> np.ndarray:
        gravity, accel_bias, gyro_bias, initial_velocity = _unpack(x)
        prediction = _forward(
            gyro_stamps,
            gyro_omega,
            accel_stamps,
            accel_force,
            frame_stamps,
            gravity,
            accel_bias,
            gyro_bias,
            initial_velocity,
        )
        rotation_part: list[np.ndarray] = []
        translation_part: list[np.ndarray] = []
        for pair_index, r_vo, t_vo in visual_pairs:
            r_pred, t_pred = prediction[pair_index]
            r_pred, t_pred = motion_imu_to_color(r_pred, t_pred)
            rotation_part.append(_log_so3(r_pred.T @ r_vo) * weight_rotation)
            translation_part.append((t_pred - np.asarray(t_vo)) * weight_translation)
        residual_vector = np.concatenate(rotation_part + translation_part)
        magnitude = float(np.linalg.norm(gravity)) - GRAVITY_MAGNITUDE
        prior = np.concatenate(
            [
                (gravity - guess.gravity) * weight_gravity_prior,
                (accel_bias - guess.accel_bias) * weight_accel_prior,
                (gyro_bias - guess.gyro_bias) * weight_gyro_prior,
                (initial_velocity - guess.initial_velocity) * weight_velocity_prior,
            ]
        )
        return np.append(
            np.concatenate([residual_vector, prior]),
            magnitude * weight_gravity,
        )

    x = _pack(guess.gravity, guess.accel_bias, guess.gyro_bias, guess.initial_velocity)
    damping = 1e-3
    steps = np.array([1e-6, 1e-6, 1e-8, 1e-6])  # g, b_a, b_g, v0
    for _ in range(iterations):
        r = residual(x)
        cost = float(r @ r)
        jacobian = np.zeros((len(r), len(x)))
        for column in range(len(x)):
            block = column // 3
            h = steps[block]
            x_plus = x.copy()
            x_plus[column] += h
            x_minus = x.copy()
            x_minus[column] -= h
            jacobian[:, column] = (residual(x_plus) - residual(x_minus)) / (2 * h)
        gradient = jacobian.T @ r
        hessian = jacobian.T @ jacobian
        while True:
            try:
                delta = np.linalg.solve(
                    hessian + damping * np.eye(len(x)),
                    -gradient,
                )
            except np.linalg.LinAlgError:
                damping *= 10
                continue
            candidate = x + delta
            candidate_cost = float(residual(candidate) @ residual(candidate))
            if candidate_cost < cost:
                x = candidate
                damping = max(damping * 0.3, 1e-9)
                break
            damping *= 10
            if damping > 1e8:
                break
    gravity, accel_bias, gyro_bias, initial_velocity = _unpack(x)
    return AlignParams(gravity, accel_bias, gyro_bias, initial_velocity)
