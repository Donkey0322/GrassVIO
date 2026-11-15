"""Continuous IMU dead reckoning from one chosen stationary interval.

The per-pair ``basic`` prediction used to score matches resets velocity at
every frame. This integrator does not. Gyro bias and the initial specific
force come from the stationary interval. Position starts at zero on the first
requested stamp. Velocity starts at zero there unless an initial velocity is
supplied, and later stamps keep that velocity.
"""

# Numpy interpolation and reduction overloads are partially unknown.
# pyright: reportUnknownMemberType=false

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from channels.calibration import motion_imu_to_color
from channels.imu.types import ImuReading


@dataclass(frozen=True)
class ImuPose:
    """Color-camera pose of one stamp in the first requested camera frame.

    ``P_now = rotation @ P_start + translation``, in meters.
    """

    rotation: np.ndarray
    translation: np.ndarray


@dataclass(frozen=True)
class ImuBias:
    """Gyro bias and mean specific force on ``[start_ns, end_ns)``."""

    gyro_bias_rad_s: np.ndarray
    specific_force_m_s2: np.ndarray
    gyro_samples: int
    accel_samples: int


def integrate_trajectory(
    gyro: Sequence[ImuReading],
    accel: Sequence[ImuReading],
    stamps: Sequence[int],
    stationary_start_ns: int,
) -> dict[int, ImuPose]:
    """Integrate orientation, velocity, and position through every stamp.

    ``stamps`` are RGB ``global_timestamp_ns`` values. The stationary interval
    is ``[stationary_start_ns, stamps[0])``. Its mean gyro reading is the bias,
    and its mean specific force is gravity plus the accelerometer offset in the
    initial body axes. Velocity and position are zero at ``stamps[0]``.
    """
    if len(stamps) < 2 or any(
        left >= right for left, right in zip(stamps[:-1], stamps[1:], strict=True)
    ):
        raise ValueError("need at least two strictly increasing RGB timestamps")
    origin = stamps[0]
    if stationary_start_ns >= origin:
        raise ValueError("the stationary interval must start before the first RGB timestamp")
    prepared = _prepare(gyro, accel, stationary_start_ns, origin, stamps[-1])
    bias = _bias(prepared, stationary_start_ns - origin)
    return _integrate(prepared, bias, stamps)


def estimate_bias(
    gyro: Sequence[ImuReading],
    accel: Sequence[ImuReading],
    start_ns: int,
    end_ns: int,
) -> ImuBias:
    """Mean gyro and mean specific force on ``[start_ns, end_ns)``."""
    if start_ns >= end_ns:
        raise ValueError("the stationary interval must be non-empty")
    prepared = _prepare(gyro, accel, start_ns, end_ns, end_ns)
    return _bias(prepared, start_ns - end_ns)


def integrate_orientation(
    gyro: Sequence[ImuReading],
    stamps: Sequence[int],
    bias_rad_s: np.ndarray | None = None,
) -> dict[int, np.ndarray]:
    """Color-camera rotation of each stamp in the first stamp's camera.

    Gyro bias is subtracted only when ``bias_rad_s`` is given. With ``None``
    the reference is uncalibrated and the bias is zero. Translation is not
    estimated. Gyro samples must cover ``[stamps[0], stamps[-1]]``.
    """
    _check_stamps(stamps)
    origin = stamps[0]
    placeholder: list[ImuReading] = []
    for row in gyro:
        placeholder.append(
            {
                "timestamp_ns": row["timestamp_ns"],
                "angular_velocity": (0.0, 0.0, 0.0),
                "linear_acceleration": (0.0, 0.0, 0.0),
            }
        )
    prepared = _prepare(gyro, placeholder, origin, origin, stamps[-1])
    if bias_rad_s is None:
        bias_vec = np.zeros(3, dtype=np.float64)
    else:
        bias_vec = np.asarray(bias_rad_s, dtype=np.float64).reshape(3)
        if bias_vec.shape != (3,) or not np.all(np.isfinite(bias_vec)):
            raise ValueError("gyro bias must be three finite numbers")
    bias = ImuBias(bias_vec, np.zeros(3, dtype=np.float64), 0, 0)
    poses = _integrate(prepared, bias, stamps)
    return {stamp: np.asarray(poses[stamp].rotation, dtype=np.float64).copy() for stamp in stamps}


def integrate_from_rest(
    gyro: Sequence[ImuReading],
    accel: Sequence[ImuReading],
    stamps: Sequence[int],
    bias: ImuBias,
    initial_velocity_m_s: np.ndarray | None = None,
) -> dict[int, ImuPose]:
    """Integrate from ``stamps[0]``.

    Position starts at zero. Velocity starts at ``initial_velocity_m_s`` in the
    IMU frame at ``stamps[0]``, or at zero when that argument is omitted. The
    vector is applied once; later samples carry the integrated velocity.
    ``bias`` is used as given and is not estimated from ``stamps``.
    """
    _check_stamps(stamps)
    prepared = _prepare(gyro, accel, stamps[0], stamps[0], stamps[-1])
    return _integrate(prepared, bias, stamps, initial_velocity_m_s)


def pose_in_frame(origin: ImuPose, pose: ImuPose) -> ImuPose:
    """Express ``pose`` in the camera frame that ``origin`` describes."""
    rotation = pose.rotation @ origin.rotation.T
    translation = pose.translation - rotation @ origin.translation
    return ImuPose(
        np.asarray(rotation, dtype=np.float64),
        np.asarray(translation, dtype=np.float64).reshape(3),
    )


def camera_center_m(pose: ImuPose) -> np.ndarray:
    """Camera origin, in meters, in the frame of ``pose``."""
    rotation = np.asarray(pose.rotation, dtype=np.float64)
    translation = np.asarray(pose.translation, dtype=np.float64).reshape(3)
    return -rotation.T @ translation


def center_displacement_m(previous: ImuPose, current: ImuPose) -> float:
    """Distance the camera center moved between two poses in one common frame."""
    return float(np.linalg.norm(camera_center_m(current) - camera_center_m(previous)))


def integrate_interval(
    gyro: Sequence[ImuReading],
    accel: Sequence[ImuReading],
    start_ns: int,
    end_ns: int,
    bias: ImuBias,
) -> ImuPose:
    """Pose of ``end_ns`` in the color camera that was at ``start_ns``.

    Velocity starts at zero. ``bias`` is not re-estimated from this interval.
    """
    if start_ns >= end_ns:
        raise ValueError("the integration interval must be non-empty")
    prepared = _prepare(gyro, accel, start_ns, start_ns, end_ns)
    poses = _integrate(prepared, bias, (start_ns, end_ns))
    return poses[end_ns]


@dataclass(frozen=True)
class _Signals:
    gyro_times: np.ndarray
    accel_times: np.ndarray
    omega: np.ndarray
    force: np.ndarray


def _check_stamps(stamps: Sequence[int]) -> None:
    if len(stamps) < 2 or any(
        left >= right for left, right in zip(stamps[:-1], stamps[1:], strict=True)
    ):
        raise ValueError("need at least two strictly increasing RGB timestamps")


def _prepare(
    gyro: Sequence[ImuReading],
    accel: Sequence[ImuReading],
    cover_start_ns: int,
    origin_ns: int,
    cover_end_ns: int,
) -> _Signals:
    gyro_rows = sorted(gyro, key=lambda row: row["timestamp_ns"])
    accel_rows = sorted(accel, key=lambda row: row["timestamp_ns"])
    gyro_times = np.array([row["timestamp_ns"] - origin_ns for row in gyro_rows], dtype=np.int64)
    accel_times = np.array([row["timestamp_ns"] - origin_ns for row in accel_rows], dtype=np.int64)
    omega = np.array([row["angular_velocity"] for row in gyro_rows], dtype=np.float64)
    force = np.array([row["linear_acceleration"] for row in accel_rows], dtype=np.float64)
    start = cover_start_ns - origin_ns
    end = cover_end_ns - origin_ns
    for name, times, values in (("gyro", gyro_times, omega), ("accel", accel_times, force)):
        if (
            len(times) < 2
            or times[0] > start
            or times[-1] < end
            or np.any(np.diff(times) <= 0)
            or not np.all(np.isfinite(values))
        ):
            raise ValueError(f"{name} samples must be finite, ordered and cover both windows")
    return _Signals(gyro_times, accel_times, omega, force)


def _bias(signals: _Signals, window_start: int) -> ImuBias:
    gyro_rest = (signals.gyro_times >= window_start) & (signals.gyro_times < 0)
    accel_rest = (signals.accel_times >= window_start) & (signals.accel_times < 0)
    if np.count_nonzero(gyro_rest) < 2 or np.count_nonzero(accel_rest) < 2:
        raise ValueError("the stationary interval needs at least two samples per IMU stream")
    gyro_bias = np.asarray(signals.omega[gyro_rest].mean(axis=0), dtype=np.float64)
    rest_force = np.asarray(signals.force[accel_rest].mean(axis=0), dtype=np.float64)
    return ImuBias(
        gyro_bias,
        rest_force,
        int(np.count_nonzero(gyro_rest)),
        int(np.count_nonzero(accel_rest)),
    )


def _initial_velocity(value: np.ndarray | None) -> np.ndarray:
    if value is None:
        return np.zeros(3, dtype=np.float64)
    try:
        velocity = np.asarray(value, dtype=np.float64).reshape(3)
    except ValueError as exc:
        raise ValueError("initial velocity must be three finite numbers in m/s") from exc
    if not np.all(np.isfinite(velocity)):
        raise ValueError("initial velocity must be three finite numbers in m/s")
    return velocity


def _integrate(
    signals: _Signals,
    bias: ImuBias,
    stamps: Sequence[int],
    initial_velocity_m_s: np.ndarray | None = None,
) -> dict[int, ImuPose]:
    origin = stamps[0]
    relative = [stamp - origin for stamp in stamps]
    duration = relative[-1]
    frame_times = dict(zip(relative, stamps, strict=True))
    sample_times = np.concatenate(
        (signals.gyro_times, signals.accel_times, np.asarray(relative, dtype=np.int64))
    )
    times = np.unique(sample_times[(sample_times >= 0) & (sample_times <= duration)])
    midpoints = (times[:-1] + times[1:]) * 0.5
    gyro_bias = bias.gyro_bias_rad_s
    rest_force = bias.specific_force_m_s2
    angular_rates = _interpolate(midpoints, signals.gyro_times, signals.omega) - gyro_bias
    forces = _interpolate(midpoints, signals.accel_times, signals.force)

    # body_to_start maps the current IMU axes into the axes at ``origin``.
    # Gyro rate is expressed in the current body axes, so the update is on the right.
    body_to_start = np.eye(3, dtype=np.float64)
    velocity = _initial_velocity(initial_velocity_m_s)
    position = np.zeros(3, dtype=np.float64)
    poses = {origin: _color_pose(body_to_start, position)}
    intervals = zip(times[1:], np.diff(times), angular_rates, forces, strict=True)
    for end_time, dt_ns, rate, specific_force in intervals:
        dt = float(dt_ns) / 1e9
        half_rotation = _exp_so3(rate * (dt / 2.0))
        acceleration = body_to_start @ half_rotation @ specific_force - rest_force
        position = position + velocity * dt + 0.5 * acceleration * dt * dt
        velocity = velocity + acceleration * dt
        body_to_start = body_to_start @ half_rotation @ half_rotation
        stamp = frame_times.get(int(end_time))
        if stamp is not None:
            poses[stamp] = _color_pose(body_to_start, position)
    if any(stamp not in poses for stamp in stamps):
        raise ValueError("integration did not land on every requested timestamp")
    return poses


def _interpolate(times: np.ndarray, samples: np.ndarray, values: np.ndarray) -> np.ndarray:
    return np.column_stack([np.interp(times, samples, values[:, axis]) for axis in range(3)])


def _color_pose(body_to_start: np.ndarray, position: np.ndarray) -> ImuPose:
    start_to_body = body_to_start.T
    rotation, translation = motion_imu_to_color(start_to_body, -start_to_body @ position)
    return ImuPose(
        np.asarray(rotation, dtype=np.float64),
        np.asarray(translation, dtype=np.float64).reshape(3),
    )


def _exp_so3(rotation_vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(rotation_vector, dtype=np.float64)
    angle = float(np.linalg.norm(vector))
    if angle < 1e-12:
        return np.eye(3, dtype=np.float64)
    axis = vector / angle
    skew = np.array(
        [
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ],
        dtype=np.float64,
    )
    return np.eye(3) + np.sin(angle) * skew + (1.0 - np.cos(angle)) * (skew @ skew)
