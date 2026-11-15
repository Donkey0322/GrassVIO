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

GRAVITY_MAGNITUDE = 9.80665


@dataclass(frozen=True)
class AlignParams:
    gravity: np.ndarray
    accel_bias: np.ndarray
    gyro_bias: np.ndarray
    initial_velocity: np.ndarray


def _exp_so3(rotation_vector: np.ndarray) -> np.ndarray:
    angle = float(np.linalg.norm(rotation_vector))
    if angle < 1e-12:
        return np.eye(3)
    axis = rotation_vector / angle
    skew = np.array(
        [
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ]
    )
    return np.eye(3) + np.sin(angle) * skew + (1.0 - np.cos(angle)) * (skew @ skew)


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


def _integrate_rotation(
    gyro_stamps: np.ndarray,
    omega: np.ndarray,
    t0_ns: float,
    t1_ns: float,
) -> np.ndarray:
    """Trapezoidal integral with sample-and-hold at the interval edges."""
    if len(gyro_stamps) == 0:
        return np.zeros(3)
    left = int(np.searchsorted(gyro_stamps, t0_ns))
    right = int(np.searchsorted(gyro_stamps, t1_ns))
    times = [t0_ns]
    values = [omega[min(left, len(gyro_stamps) - 1)]]
    mask = (gyro_stamps > t0_ns) & (gyro_stamps < t1_ns)
    times.extend(gyro_stamps[mask].tolist())
    values.extend(list(omega[mask]))
    times.append(t1_ns)
    values.append(omega[max(right - 1, 0)])
    total = np.zeros(3)
    for start, end, value_a, value_b in zip(times[:-1], times[1:], values[:-1], values[1:]):  # noqa: B905
        total = total + 0.5 * (value_a + value_b) * ((end - start) / 1e9)
    return total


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

    Attitude is accumulated body-to-start, ``r_seq <- r_seq @ exp(delta)``.
    The exported pose follows ``P_next = R10 @ P_prev + t10``, so
    ``R10 = exp(delta).T`` and ``t10 = -R10 @ position``. Velocity is
    integrated in the pair-start frame and mapped back with that same
    ``r_seq``; the updated attitude would rotate it a second time.
    """
    omega = gyro_omega - gyro_bias
    force = accel_force - accel_bias
    r_seq = np.eye(3)
    v_seq = initial_velocity.copy()
    output: list[tuple[np.ndarray, np.ndarray]] = []
    for start, end in zip(frame_stamps[:-1], frame_stamps[1:]):  # noqa: B905
        delta = _integrate_rotation(gyro_stamps, omega, start, end)
        r_start_from_body = _exp_so3(delta)
        r1 = r_seq @ r_start_from_body
        gravity_local = r_seq.T @ gravity
        velocity = r_seq.T @ v_seq
        position = np.zeros(3)

        theta_stamps = [start]
        theta_values = [np.zeros(3)]
        theta = np.zeros(3)
        previous_time = start
        previous_omega = _interp(gyro_stamps, omega, start)
        inside = (gyro_stamps > start) & (gyro_stamps < end)
        for stamp, value in zip(gyro_stamps[inside], omega[inside]):  # noqa: B905
            theta = theta + 0.5 * (previous_omega + value) * ((stamp - previous_time) / 1e9)
            theta_stamps.append(stamp)
            theta_values.append(theta.copy())
            previous_time = stamp
            previous_omega = value

        times = (
            [start] + accel_stamps[(accel_stamps > start) & (accel_stamps < end)].tolist() + [end]
        )
        for left, right in zip(times[:-1], times[1:]):  # noqa: B905
            if right <= left:
                continue
            midpoint = 0.5 * (left + right)
            specific_force = _interp(accel_stamps, force, midpoint)
            r0k = _exp_so3(
                _interp(
                    np.asarray(theta_stamps),
                    np.asarray(theta_values),
                    midpoint,
                )
            )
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


def initial_guess(
    gyro_stamps: np.ndarray,
    gyro_omega: np.ndarray,
    accel_stamps: np.ndarray,
    accel_force: np.ndarray,
    visual_v0: np.ndarray,
) -> AlignParams:
    """Quietest-window heuristics, plus the visual first-pair velocity."""
    norms = np.linalg.norm(gyro_omega, axis=1)
    window = 1_000_000_000
    best_start, best_mean = gyro_stamps[0], float("inf")
    start = gyro_stamps[0]
    while start + window <= gyro_stamps[-1]:
        left = int(np.searchsorted(gyro_stamps, start))
        right = int(np.searchsorted(gyro_stamps, start + window))
        if right - left >= 20:
            mean = float(norms[left:right].mean())
            if mean < best_mean:
                best_start, best_mean = start, mean
        start += 200_000_000
    g_mask = (gyro_stamps >= best_start) & (gyro_stamps < best_start + window)
    a_mask = (accel_stamps >= best_start) & (accel_stamps < best_start + window)
    if best_mean <= math.radians(3.0):
        gyro_bias = gyro_omega[g_mask].mean(axis=0)
    else:
        # The "quietest" window is still rotating; its mean is motion, not
        # bias. Start from zero and let the optimizer find the bias.
        gyro_bias = np.zeros(3)
    mean_force = accel_force[a_mask].mean(axis=0)
    norm = float(np.linalg.norm(mean_force))
    if norm < 1e-6:
        gravity = np.array([0.0, 0.0, -GRAVITY_MAGNITUDE])
    else:
        gravity = -mean_force / norm * GRAVITY_MAGNITUDE
    accel_bias = mean_force + gravity
    return AlignParams(gravity, accel_bias, gyro_bias, visual_v0)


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
