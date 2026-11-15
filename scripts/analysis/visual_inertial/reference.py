"""Carry a reviewed stationary IMU state into a later clip.

This is the evaluation reference. It is not the per-pair prediction used to
score landmarks.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from channels.imu.integration.trajectory import (
    ImuBias,
    ImuPose,
    estimate_bias,
    integrate_from_rest,
    pose_in_frame,
)
from channels.imu.types import ImuReading
from channels.rgbd.method.errors import FeatureError
from channels.rgbd.trajectory.odometry import read_frames
from extract.frames import Frame


def carried_poses(
    dataset: Path,
    frames: Sequence[Frame],
    stationary_start: int,
    stationary_end: int,
    readings: tuple[tuple[ImuReading, ...], tuple[ImuReading, ...]],
) -> tuple[dict[int, ImuPose], ImuBias]:
    """Poses of ``frames`` in the clip-start color camera, after a reviewed rest.

    Velocity is zero on the stationary interval and is not reset at the clip.
    """
    rgb = read_frames(dataset / "rgb_timestamps.csv")
    by_index = {frame.index: frame for frame in rgb}
    start = by_index[stationary_start]
    following = [frame for frame in rgb if frame.index > stationary_end]
    if not following:
        raise FeatureError(f"stationary frame {stationary_end} has no following RGB frame")
    exclusive = following[0].global_timestamp_ns
    bias = estimate_bias(*readings, start.global_timestamp_ns, exclusive)
    clip_stamps = [frame.global_timestamp_ns for frame in frames]
    if start.global_timestamp_ns >= clip_stamps[0]:
        raise FeatureError("the stationary interval must start before the evaluated clip")
    poses = integrate_from_rest(
        *readings,
        [start.global_timestamp_ns, *clip_stamps],
        bias,
    )
    origin = poses[clip_stamps[0]]
    expressed = {stamp: pose_in_frame(origin, poses[stamp]) for stamp in clip_stamps}
    return expressed, bias
