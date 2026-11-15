"""One RGB-D initial velocity shared by the motion comparison and loop drift.

The velocity is the average IMU-center velocity of the first covered RGB pair.
It approximates the velocity at the start of that interval. A failed pose is
reported and is not replaced with zero.
"""

# imread is not fully typed in the OpenCV stubs.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false, reportArgumentType=false

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from channels.calibration import motion_color_to_imu
from channels.imu.types import ImuReading
from channels.rgbd.method.errors import FeatureError
from channels.rgbd.pose.depth_alignment import align_depth_to_color
from channels.rgbd.pose.pairs import pose_frames
from channels.rgbd.pose.pnp import RANSAC_PX, format_float64
from extract.frames import Frame, read_gray
from extract.timestamps import depth_row_for_rgb, load_stamp_table
from scripts.analysis.visual_inertial.assumed_velocity import earliest_covered_frame

RGBD_METHOD = "rgbd_initial_velocity"
RGBD_IMU_LEGEND = "IMU estimate (RGB-D initial velocity)"


@dataclass(frozen=True)
class RgbdVelocity:
    """Initial velocity in the IMU frame at ``source_frame``."""

    velocity_m_s: np.ndarray
    source_frame: int
    target_frame: int
    dt_s: float
    text: str


def estimate_rgbd_initial_velocity(
    dataset: Path,
    frames: Sequence[Frame],
    gyro: Sequence[ImuReading],
    accel: Sequence[ImuReading],
) -> RgbdVelocity:
    """SIFT pose of the first gyro-and-accel RGB frame and the next RGB frame."""
    init = earliest_covered_frame(frames, gyro, accel)
    if init is None:
        raise FeatureError(
            "No RGB timestamp is covered by both the gyroscope and the accelerometer, "
            "so an RGB-D initial velocity cannot be integrated. "
            "RGB-D initial velocity was not replaced with zero."
        )
    successor = next((frame for frame in frames if frame.index > init.index), None)
    if successor is None:
        raise FeatureError(
            f"Frame {init.index} has IMU coverage, but there is no later RGB frame "
            "for an RGB-D initial velocity. "
            "RGB-D initial velocity was not replaced with zero."
        )
    depth, skip = _aligned_depth(dataset, init.global_timestamp_ns)
    if depth is None:
        raise FeatureError(
            f"SIFT pose for frames {init.index}→{successor.index} failed ({skip}). "
            "RGB-D initial velocity was not replaced with zero."
        )
    _matches, estimate = pose_frames(
        "sift",
        read_gray(dataset / "rgb" / init.filename),
        read_gray(dataset / "rgb" / successor.filename),
        depth,
        ransac_px=RANSAC_PX,
    )
    if estimate.rotation is None or estimate.translation is None:
        raise FeatureError(
            f"SIFT pose for frames {init.index}→{successor.index} failed "
            f"(matches={estimate.matches}, with_depth={estimate.with_depth}, "
            f"inliers={estimate.inliers}). "
            "RGB-D initial velocity was not replaced with zero."
        )
    dt = (successor.global_timestamp_ns - init.global_timestamp_ns) / 1e9
    if dt <= 0:
        raise FeatureError(
            f"Frames {init.index}→{successor.index} have a non-positive timestamp gap. "
            "RGB-D initial velocity was not replaced with zero."
        )
    rotation = np.asarray(estimate.rotation, dtype=np.float64)
    translation = np.asarray(estimate.translation, dtype=np.float64).reshape(3)
    camera_displacement = -rotation.T @ translation
    r_imu, t_imu = motion_color_to_imu(rotation, translation)
    imu_displacement = -r_imu.T @ t_imu
    speed = imu_displacement / dt
    text = (
        f"SIFT, timestamp-paired depth, RGB alignment, and {RANSAC_PX:g} px RANSAC "
        f"estimated frames {init.index}→{successor.index}. "
        "The pose convention is P_b = R_ba @ P_a + t_ba. "
        "The camera-center displacement is -R_ba.T @ t_ba. "
        "COLOR_TO_IMU converts that relative camera pose into the IMU frame, and the "
        "IMU-center displacement initializes the integral, so the camera–IMU mounting "
        "offset is not treated as IMU translation during rotation. "
        f"The interval is {format_float64(dt)} s. "
        f"Camera-center displacement is [{_vector(camera_displacement)}] m. "
        f"IMU-center displacement is [{_vector(imu_displacement)}] m. "
        "Dividing the IMU-center displacement by this interval gives the average "
        "velocity, and that average approximates the velocity at the start."
    )
    return RgbdVelocity(
        np.asarray(speed, dtype=np.float64).reshape(3),
        init.index,
        successor.index,
        dt,
        text,
    )


def _aligned_depth(dataset: Path, stamp_ns: int) -> tuple[np.ndarray | None, str]:
    table = dataset / "depth_timestamps.csv"
    if not table.is_file():
        return None, "depth_gap"
    partner = depth_row_for_rgb(load_stamp_table(table), stamp_ns)
    if partner is None:
        return None, "depth_gap"
    path = dataset / "depth" / partner[0]["filename"]
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        return None, "missing_depth"
    return align_depth_to_color(raw), ""


def _vector(value: np.ndarray) -> str:
    return ", ".join(format_float64(float(item)) for item in np.asarray(value).reshape(3))
