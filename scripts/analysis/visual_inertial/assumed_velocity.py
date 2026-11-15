"""Opt-in IMU position reference that starts from zero velocity once.

A reviewed stationary interval remains the preferred reference. This module is
used only when that interval is absent and the caller passes the flag. Velocity
is zero at the earliest RGB timestamp covered by both the gyroscope and the
accelerometer, then carried forward. Later clips are re-expressed in their
first common camera frame; the integral is not restarted.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from channels.imu.integration.trajectory import ImuBias, ImuPose, integrate_from_rest, pose_in_frame
from channels.imu.method.basic import GRAVITY_WINDOW_S
from channels.imu.types import ImuReading
from channels.rgbd.pose.pnp import format_float64
from channels.rgbd.trajectory.odometry import camera_center
from extract.frames import Frame

ASSUMED_METHOD = "assumed_zero_initial_velocity"
ASSUMED_IMU_LEGEND = "IMU estimate (assumed zero initial velocity)"
ASSUMED_DIR = "assumed_zero_velocity"


@dataclass(frozen=True)
class ZeroVelocityInit:
    """One recording integral. ``poses`` are in the initialization camera frame."""

    frame: int
    timestamp_ns: int
    gravity_start_ns: int
    gravity_end_ns: int
    accel_samples: int
    specific_force_m_s2: np.ndarray
    poses: dict[int, ImuPose]
    initial_velocity_m_s: np.ndarray
    text: str


def uses_assumed_zero(has_reviewed_rest: bool, assume: bool) -> bool:
    """Reviewed rest wins. The assumed path is off unless the flag is set."""
    return assume and not has_reviewed_rest


def assumed_output(default: Path, explicit: Path | None, partial: bool, assume: bool) -> Path:
    """Keep an assumed run beside the existing results unless ``--out`` is set."""
    if explicit is not None:
        return explicit
    base = default / ASSUMED_DIR if assume else default
    if partial:
        return base / "selected"
    return base


def earliest_covered_frame(
    frames: Sequence[Frame],
    gyro: Sequence[ImuReading],
    accel: Sequence[ImuReading],
) -> Frame | None:
    """First RGB frame whose timestamp lies inside both IMU streams."""
    return _earliest_covered_frame(frames, gyro, accel)


def integrate_assumed_zero(
    frames: Sequence[Frame],
    gyro: Sequence[ImuReading],
    accel: Sequence[ImuReading],
    *,
    enabled: bool,
) -> tuple[ZeroVelocityInit | None, str]:
    """Integrate from one zero-velocity RGB frame, or refuse when the flag is off."""
    if not enabled:
        return None, "Assumed zero initial velocity was not requested."
    return _integrate_carried(frames, gyro, accel, None)


def integrate_carried(
    frames: Sequence[Frame],
    gyro: Sequence[ImuReading],
    accel: Sequence[ImuReading],
    *,
    initial_velocity_m_s: np.ndarray,
) -> tuple[ZeroVelocityInit | None, str]:
    """Same coverage, gravity, and bias as the zero-velocity path, with one velocity.

    The vector is in the IMU frame at the first covered RGB timestamp. It is set
    once. Later velocity is whatever the integral produces.
    """
    try:
        velocity = np.asarray(initial_velocity_m_s, dtype=np.float64).reshape(3)
    except ValueError:
        return None, "Initial velocity must be three finite numbers in m/s."
    if not all(math.isfinite(float(item)) for item in velocity):
        return None, "Initial velocity must be three finite numbers in m/s."
    return _integrate_carried(frames, gyro, accel, velocity)


def _integrate_carried(
    frames: Sequence[Frame],
    gyro: Sequence[ImuReading],
    accel: Sequence[ImuReading],
    initial_velocity_m_s: np.ndarray | None,
) -> tuple[ZeroVelocityInit | None, str]:
    init = _earliest_covered_frame(frames, gyro, accel)
    if init is None:
        return None, (
            "No RGB timestamp is covered by both the gyroscope and the accelerometer, "
            "so the assumed position path is unavailable."
        )
    gravity = _heuristic_gravity(accel, init.global_timestamp_ns)
    if gravity is None:
        return None, (
            f"Frame {init.index} is the first RGB frame with gyro and accelerometer coverage, "
            f"but the following {GRAVITY_WINDOW_S:g} s does not contain two accelerometer "
            "samples, so the assumed position path is unavailable."
        )
    force, sample_count, gravity_end = gravity
    stamps = _covered_stamps(frames, gyro, accel, init.global_timestamp_ns)
    if len(stamps) < 2:
        return None, (
            f"Frame {init.index} is covered, but a second covered RGB frame is missing, "
            "so the assumed position path is unavailable."
        )
    bias = ImuBias(np.zeros(3, dtype=np.float64), force, 0, sample_count)
    try:
        poses = integrate_from_rest(gyro, accel, stamps, bias, initial_velocity_m_s)
    except ValueError as exc:
        label = (
            "Assumed IMU integration failed"
            if initial_velocity_m_s is None
            else ("IMU integration failed")
        )
        return None, f"{label}: {exc}"
    if initial_velocity_m_s is None:
        stored = np.zeros(3, dtype=np.float64)
        text = _init_text(init, sample_count, gravity_end, force)
    else:
        stored = np.asarray(initial_velocity_m_s, dtype=np.float64).reshape(3)
        text = _carried_text(init, sample_count, gravity_end, force, stored)
    return (
        ZeroVelocityInit(
            init.index,
            init.global_timestamp_ns,
            init.global_timestamp_ns,
            gravity_end,
            sample_count,
            force,
            poses,
            stored,
            text,
        ),
        text,
    )


def carried_pose(init: ZeroVelocityInit, origin_ns: int, stamp_ns: int) -> ImuPose:
    """Pose of ``stamp_ns`` in the camera at ``origin_ns``, without a new rest."""
    return pose_in_frame(init.poses[origin_ns], init.poses[stamp_ns])


def express_centers(
    indexed: Sequence[tuple[int, int, np.ndarray, np.ndarray]],
    poses: dict[int, ImuPose],
) -> tuple[int, np.ndarray, tuple[int, ...], np.ndarray] | None:
    """Re-express VO and IMU in the first camera that has both.

    ``indexed`` is ``(frame, timestamp_ns, rotation, translation)`` in time order.
    Translation follows ``P = R @ point + t``. The returned VO centers align with
    ``indexed``. IMU centers include only timestamps present in ``poses``.
    """
    shared = [item for item in indexed if item[1] in poses]
    if not shared:
        return None
    origin_frame, origin_ns, origin_rotation, origin_translation = shared[0]
    visual_origin = ImuPose(origin_rotation, origin_translation)
    imu_origin = poses[origin_ns]
    visual = np.array(
        [
            _center(pose_in_frame(visual_origin, ImuPose(rotation, translation)))
            for _, _, rotation, translation in indexed
        ],
        dtype=np.float64,
    )
    imu_frames: list[int] = []
    imu_centers: list[np.ndarray] = []
    for frame, stamp, _, _ in indexed:
        if stamp not in poses:
            continue
        imu_frames.append(frame)
        imu_centers.append(_center(pose_in_frame(imu_origin, poses[stamp])))
    if len(imu_frames) < 2:
        return None
    return origin_frame, visual, tuple(imu_frames), np.array(imu_centers, dtype=np.float64)


def position_gap_m(visual: np.ndarray, imu: np.ndarray) -> float:
    """Distance between two estimates. This is not a ground-truth error."""
    delta = np.asarray(visual, dtype=np.float64) - np.asarray(imu, dtype=np.float64)
    return float(np.sqrt(np.sum(delta * delta)))


def _earliest_covered_frame(
    frames: Sequence[Frame],
    gyro: Sequence[ImuReading],
    accel: Sequence[ImuReading],
) -> Frame | None:
    gyro_span = _span(gyro)
    accel_span = _span(accel)
    if gyro_span is None or accel_span is None:
        return None
    for frame in frames:
        if _inside(frame.global_timestamp_ns, gyro_span) and _inside(
            frame.global_timestamp_ns, accel_span
        ):
            return frame
    return None


def _covered_stamps(
    frames: Sequence[Frame],
    gyro: Sequence[ImuReading],
    accel: Sequence[ImuReading],
    first_ns: int,
) -> list[int]:
    gyro_span = _span(gyro)
    accel_span = _span(accel)
    if gyro_span is None or accel_span is None:
        return []
    last = min(gyro_span[1], accel_span[1])
    stamps = [
        frame.global_timestamp_ns
        for frame in frames
        if first_ns <= frame.global_timestamp_ns <= last
        and _inside(frame.global_timestamp_ns, gyro_span)
        and _inside(frame.global_timestamp_ns, accel_span)
    ]
    ordered = sorted(set(stamps))
    if not ordered or ordered[0] != first_ns:
        return []
    return ordered


def _heuristic_gravity(
    accel: Sequence[ImuReading], start_ns: int
) -> tuple[np.ndarray, int, int] | None:
    end_ns = start_ns + int(GRAVITY_WINDOW_S * 1e9)
    chosen = [row for row in accel if start_ns <= row["timestamp_ns"] < end_ns]
    if len(chosen) < 2:
        return None
    stacked = np.array([row["linear_acceleration"] for row in chosen], dtype=np.float64)
    return np.asarray(stacked.mean(axis=0), dtype=np.float64), len(chosen), end_ns


def _carried_text(
    frame: Frame,
    samples: int,
    gravity_end_ns: int,
    force: np.ndarray,
    velocity: np.ndarray,
) -> str:
    force_text = ", ".join(format_float64(float(item)) for item in force)
    velocity_text = ", ".join(format_float64(float(item)) for item in velocity)
    return (
        "position_overlay_available = true. "
        f"Initialization: initial velocity at frame {frame.index}, "
        f"timestamp {frame.global_timestamp_ns}. "
        f"The velocity vector in the initialization IMU frame is [{velocity_text}] m/s. "
        "It is the average velocity of the first inter-frame interval, used as the "
        "velocity at the start of that interval. This approximates the starting velocity. "
        "The vector is set once and then integrated continuously. It is not reset at a "
        "clip start or a wind boundary. "
        "Gyro bias is [0, 0, 0] rad/s because no reviewed stationary interval supplied one. "
        f"Initial specific force is the mean of {samples} accelerometer samples from "
        f"{frame.global_timestamp_ns} to {gravity_end_ns} "
        f"({GRAVITY_WINDOW_S:g} s after initialization): [{force_text}] m/s^2. "
        "The camera is not known to be still in that window, so this gravity estimate "
        "is a heuristic. Camera–IMU rotation uses imu.calibration.COLOR_TO_IMU. "
        "The plotted IMU and RGB-D positions share the first common camera frame. "
        "No rotation, translation, or scale is fit between them. "
        "The position gap is the distance between those two estimates under these "
        "assumptions. It is not a ground-truth error."
    )


def _init_text(frame: Frame, samples: int, gravity_end_ns: int, force: np.ndarray) -> str:
    force_text = ", ".join(format_float64(float(item)) for item in force)
    return (
        "position_overlay_available = true. "
        f"Initialization: assumed zero initial velocity at frame {frame.index}, "
        f"timestamp {frame.global_timestamp_ns}. "
        "Velocity is zero only at that earliest RGB timestamp with both gyro and "
        "accelerometer coverage. It is then integrated continuously and carried into "
        "later clips. It is not reset at a clip start or a wind boundary. "
        "Gyro bias is [0, 0, 0] rad/s because no reviewed stationary interval supplied one. "
        f"Initial specific force is the mean of {samples} accelerometer samples from "
        f"{frame.global_timestamp_ns} to {gravity_end_ns} "
        f"({GRAVITY_WINDOW_S:g} s after initialization): [{force_text}] m/s^2. "
        "The camera is not known to be still in that window, so this gravity estimate "
        "is a heuristic. Camera–IMU rotation uses imu.calibration.COLOR_TO_IMU. "
        "The plotted IMU and RGB-D positions share the first common camera frame. "
        "No rotation, translation, or scale is fit between them. "
        "The position gap is the distance between those two estimates under these "
        "assumptions. It is not a ground-truth error."
    )


def _span(readings: Sequence[ImuReading]) -> tuple[int, int] | None:
    if len(readings) < 2:
        return None
    times = [row["timestamp_ns"] for row in readings]
    return min(times), max(times)


def _inside(stamp: int, span: tuple[int, int]) -> bool:
    return span[0] <= stamp <= span[1]


def _center(pose: ImuPose) -> np.ndarray:
    return camera_center(pose.rotation, pose.translation)
