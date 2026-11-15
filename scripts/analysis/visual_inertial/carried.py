"""Adjacent-frame motion from the continuous IMU integrator.

Translation uses one reviewed stationary interval in the same recording.
Gyro bias and gravity come from that interval, velocity is zero once while
the camera is still, and velocity is carried through the evaluated frames.
The per-pair Basic prediction is a separate scorer and is not used here.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from channels.imu.integration.trajectory import (
    ImuPose,
    center_displacement_m,
    integrate_orientation,
)
from channels.imu.types import ImuReading
from channels.rgbd.method.errors import FeatureError
from channels.rgbd.pose.pnp import rotation_angle_deg
from channels.rgbd.trajectory.odometry import load_recording_imu
from extract.frames import Frame
from scripts.analysis.support.segments import SegmentRow, reference_policy
from scripts.analysis.visual_inertial.reference import carried_poses


@dataclass(frozen=True)
class AdjacentStep:
    """IMU motion from frame ``source_index`` to the next RGB frame."""

    source_index: int
    rotation_deg: float | None
    translation_mm: float | None


@dataclass(frozen=True)
class ClipMotion:
    """Continuous IMU reference for one evaluated frame range."""

    recording: str
    start_frame: int
    end_frame: int
    translation_available: bool
    stationary_start: int | None
    stationary_end: int | None
    velocity_source: str
    gyro_source: str
    coverage: str
    steps: tuple[AdjacentStep, ...]


def moving_no_wind_clips(rows: Sequence[SegmentRow]) -> tuple[SegmentRow, ...]:
    """Reviewed moving-camera intervals whose wind label is ``no_visible_wind``."""
    return tuple(
        row
        for row in rows
        if row.review_state == "reviewed"
        and row.camera_motion == "moving"
        and row.wind == "no_visible_wind"
    )


def continuous_state(
    dataset: Path,
    frames: Sequence[Frame],
    segments: Sequence[SegmentRow],
) -> tuple[dict[int, np.ndarray] | None, dict[int, ImuPose] | None, str]:
    """Orientation at each frame, and camera poses when a reviewed rest exists.

    Translation stays ``None`` without a reviewed stationary interval before
    ``frames``. The returned text is the coverage or initialization reason.
    Rotation is still integrated on the gyro samples that cover the clip.
    """
    if len(frames) < 2:
        raise FeatureError(f"{dataset.name} needs at least two RGB frames")
    policy = reference_policy(segments, dataset.name, frames[0].index)
    readings = load_recording_imu(dataset)
    poses: dict[int, ImuPose] | None = None
    coverage = ""
    if readings is None:
        coverage = "gyro.csv or accel.csv is missing"
    elif policy.translation and policy.stationary_start is not None:
        assert policy.stationary_end is not None
        try:
            poses, _bias = carried_poses(
                dataset,
                frames,
                policy.stationary_start,
                policy.stationary_end,
                readings,
            )
        except (ValueError, FeatureError) as exc:
            coverage = str(exc)
    rotations, rotation_note = _rotations(readings, frames, poses, coverage)
    if rotation_note:
        coverage = f"{coverage} {rotation_note}".strip() if coverage else rotation_note
    return rotations, poses, coverage


def clip_motion(
    dataset: Path,
    frames: Sequence[Frame],
    segments: Sequence[SegmentRow],
) -> ClipMotion:
    """IMU rotation and camera-center step for each adjacent pair in ``frames``.

    ``frames`` are one evaluated clip, in index order. A missing stationary
    interval or an IMU stream that does not cover that interval leaves
    translation empty. Rotation still uses the continuous gyro when the gyro
    covers the clip.
    """
    if len(frames) < 2:
        raise FeatureError(f"{dataset.name} needs at least two RGB frames")
    recording = dataset.name
    policy = reference_policy(segments, recording, frames[0].index)
    rotations, poses, coverage = continuous_state(dataset, frames, segments)
    steps = tuple(
        _step(left, right, rotations, poses)
        for left, right in zip(frames[:-1], frames[1:], strict=True)
    )
    return ClipMotion(
        recording,
        frames[0].index,
        frames[-1].index,
        poses is not None,
        policy.stationary_start,
        policy.stationary_end,
        policy.translation_reason,
        policy.gyro_reason,
        coverage,
        steps,
    )


def _rotations(
    readings: tuple[tuple[ImuReading, ...], tuple[ImuReading, ...]] | None,
    frames: Sequence[Frame],
    poses: dict[int, ImuPose] | None,
    coverage: str,
) -> tuple[dict[int, np.ndarray] | None, str]:
    if poses is not None:
        return {stamp: pose.rotation for stamp, pose in poses.items()}, ""
    if readings is None or coverage == "gyro.csv or accel.csv is missing":
        return None, coverage
    stamps = [frame.global_timestamp_ns for frame in frames]
    try:
        return integrate_orientation(readings[0], stamps), ""
    except ValueError as exc:
        covered = _covered_stamps(readings[0], stamps)
        if len(covered) < 2:
            return None, str(exc)
        try:
            partial = integrate_orientation(readings[0], covered)
        except ValueError as again:
            return None, str(again)
        return partial, (
            "Gyro does not cover every RGB timestamp. "
            "Orientation is integrated from the first covered frame."
        )


def _covered_stamps(gyro: tuple[ImuReading, ...], stamps: list[int]) -> list[int]:
    first = min(row["timestamp_ns"] for row in gyro)
    last = max(row["timestamp_ns"] for row in gyro)
    return [stamp for stamp in stamps if first <= stamp <= last]


def _step(
    left: Frame,
    right: Frame,
    rotations: dict[int, np.ndarray] | None,
    poses: dict[int, ImuPose] | None,
) -> AdjacentStep:
    rotation_deg: float | None = None
    if (
        rotations is not None
        and left.global_timestamp_ns in rotations
        and right.global_timestamp_ns in rotations
    ):
        before = rotations[left.global_timestamp_ns]
        after = rotations[right.global_timestamp_ns]
        rotation_deg = rotation_angle_deg(after @ before.T)
    translation_mm: float | None = None
    if poses is not None:
        translation_mm = (
            center_displacement_m(
                poses[left.global_timestamp_ns],
                poses[right.global_timestamp_ns],
            )
            * 1000.0
        )
    return AdjacentStep(left.index, rotation_deg, translation_mm)
