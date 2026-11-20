"""Convert OpenVINS IMU poses into the common camera trajectory."""

from __future__ import annotations

import bisect
import csv
import json
from collections.abc import Sequence
from pathlib import Path
from typing import cast

import numpy as np

from channels.calibration import COLOR_TO_IMU
from channels.trajectory.io import rotation_from_quaternion_xyzw
from channels.trajectory.types import TrajectoryPoint


class OpenVinsTrajectoryError(ValueError):
    """An OpenVINS pose cannot be mapped to the recorded timeline."""


def manifest_time_origin_ns(dataset: Path) -> int:
    """Read the replay time origin written by the dataset exporter."""
    path = dataset / "manifest.json"
    if not path.is_file():
        raise OpenVinsTrajectoryError(f"missing OpenVINS manifest: {path}")
    try:
        parsed: object = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise OpenVinsTrajectoryError(f"invalid OpenVINS manifest: {path}") from error
    if not isinstance(parsed, dict):
        raise OpenVinsTrajectoryError(f"manifest root is not an object: {path}")
    root = cast("dict[str, object]", parsed)
    origin = root.get("time_origin_ns")
    if not isinstance(origin, int):
        raise OpenVinsTrajectoryError(f"manifest has no integer time_origin_ns: {path}")
    return origin


def image_timestamps_ns(dataset: Path) -> list[int]:
    """Read absolute RealSense timestamps for frame association."""
    path = dataset / "images.csv"
    if not path.is_file():
        raise OpenVinsTrajectoryError(f"missing image table: {path}")
    origin = manifest_time_origin_ns(dataset)
    stamps: list[int] = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            try:
                stamps.append(int(row["timestamp_ns"]) + origin)
            except (KeyError, ValueError) as error:
                raise OpenVinsTrajectoryError(f"invalid image timestamp in {path}") from error
    if not stamps:
        raise OpenVinsTrajectoryError(f"image table is empty: {path}")
    return stamps


def nearest_frame(timestamp_ns: int, frames: Sequence[int], tolerance_ns: int) -> int | None:
    """Return the image index nearest an OpenVINS pose time."""
    if not frames:
        return None
    index = bisect.bisect_left(frames, timestamp_ns)
    candidates = [candidate for candidate in (index - 1, index) if 0 <= candidate < len(frames)]
    nearest = min(candidates, key=lambda candidate: abs(frames[candidate] - timestamp_ns))
    if abs(frames[nearest] - timestamp_ns) > tolerance_ns:
        return None
    return nearest


def imu_trajectory_point(
    timestamp_ns: int,
    position_m: Sequence[float],
    quaternion_xyzw: Sequence[float],
    *,
    frame: int | None = None,
) -> TrajectoryPoint:
    """Represent the IMU body pose without applying camera extrinsics."""
    position = np.asarray(position_m, dtype=np.float64).reshape(3)
    rotation = rotation_from_quaternion_xyzw(quaternion_xyzw)
    return TrajectoryPoint(
        timestamp_ns=timestamp_ns,
        position_m=position,
        rotation_world_from_body=rotation,
        source="openvins_imu",
        frame=frame,
    )


def camera_trajectory_point(
    timestamp_ns: int,
    position_m: Sequence[float],
    quaternion_xyzw: Sequence[float],
    *,
    frame: int | None = None,
) -> TrajectoryPoint:
    """Convert a published world-from-IMU pose into world-from-camera.

    OpenVINS publishes the IMU pose as a Hamilton quaternion in the standard
    ROS body-to-world sense. ``COLOR_TO_IMU`` is ``T_I_C``.
    """
    position_i = np.asarray(position_m, dtype=np.float64).reshape(3)
    rotation_g_i = rotation_from_quaternion_xyzw(quaternion_xyzw)
    rotation_i_c = COLOR_TO_IMU[:3, :3]
    translation_i_c = COLOR_TO_IMU[:3, 3]
    rotation_g_c = rotation_g_i @ rotation_i_c
    position_c = position_i + rotation_g_i @ translation_i_c
    return TrajectoryPoint(
        timestamp_ns=timestamp_ns,
        position_m=position_c,
        rotation_world_from_body=rotation_g_c,
        source="openvins_camera",
        frame=frame,
    )
