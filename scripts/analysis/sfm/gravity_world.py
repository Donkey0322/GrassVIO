"""Place one recording's metric SfM poses in that recording's gravity frame.

The origin is the anchor camera. World X is that camera's horizontal heading,
Y is left, and Z is up. Ground height is not measured, so z = 0 is not the
ground. This is not ``grassvio-world-frame-v1`` and it is not a shared origin
with any other recording.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

from channels.calibration import IMU_TO_COLOR
from channels.camera_world import world_axes_from_gravity
from channels.imu.alignment.fit import initial_guess
from channels.imu.io import load_imu_csv
from channels.imu.strapdown import rest_at, rest_periods
from channels.trajectory.gravity_frame import angle_deg, rotation_is_proper, unit_vector

FRAME_ID = "recording-gravity-frame-v1"
AXES = "x heading, y left, z up; right-handed; origin at the anchor camera"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--reconstruction", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    written = export_gravity_world(args.dataset, args.reconstruction, args.out)
    print(
        f"wrote {written['csv']} anchor f{written['anchor_frame']} "
        f"rest={written['anchor_inside_rest']} views={written['registered']}"
    )
    return 0


def export_gravity_world(dataset: Path, reconstruction_path: Path, output: Path) -> dict[str, Any]:
    payload = json.loads(reconstruction_path.read_text())
    if payload.get("recording") != dataset.name:
        raise ValueError(f"{reconstruction_path} is not {dataset.name}")
    if payload.get("metric_scale", {}).get("usable") is not True:
        raise ValueError(f"{dataset.name}: metric scale is not usable")
    frames = [int(frame) for frame in payload["registered_frames"]]
    stamps = [int(stamp) for stamp in payload["timestamps_ns"]]
    poses = [np.asarray(pose, dtype=np.float64) for pose in payload["poses_camera_to_world"]]
    if not (len(frames) == len(stamps) == len(poses)):
        raise ValueError("registered frames, timestamps, and poses differ in length")
    rgb = _rgb_stamps(dataset / "rgb_timestamps.csv")
    for frame, stamp in zip(frames, stamps, strict=True):
        if rgb.get(frame) != stamp:
            raise ValueError(f"f{frame} timestamp {stamp} does not match rgb {rgb.get(frame)}")
    gravity = _gravity(dataset, frames, stamps)
    anchor_index = frames.index(gravity["anchor_frame"])
    anchor_pose = poses[anchor_index]
    rotation_wc = _rotation_from_down(np.asarray(gravity["down_color"], dtype=np.float64))
    mapped_down = rotation_wc @ np.asarray(gravity["down_color"], dtype=np.float64)
    if float(np.linalg.norm(mapped_down - np.array([0.0, 0.0, -1.0]))) > 1e-8:
        raise ValueError("the world rotation does not put gravity on -Z")
    centers = []
    anchor_center = anchor_pose[:3, 3]
    anchor_rotation = anchor_pose[:3, :3]
    sfm_to_camera = anchor_rotation.T
    for pose in poses:
        delta = pose[:3, 3] - anchor_center
        centers.append(rotation_wc @ sfm_to_camera @ delta)
    anchor_world = centers[anchor_index]
    if float(np.linalg.norm(anchor_world)) > 1e-8:
        raise ValueError("the anchor camera is not at the origin")
    output.mkdir(parents=True, exist_ok=True)
    csv_path = output / "sfm_gravity.csv"
    _write_csv(csv_path, dataset.name, frames, stamps, centers, rotation_wc)
    document = {
        "format": FRAME_ID,
        "recording": dataset.name,
        "axes": AXES,
        "position_unit": "m",
        "origin": "anchor camera center",
        "ground_z0": False,
        "shared_origin_with_other_recordings": False,
        "yaw": "horizontal heading of the anchor camera; not aligned to another recording",
        "anchor_frame": gravity["anchor_frame"],
        "anchor_timestamp_ns": str(gravity["anchor_timestamp_ns"]),
        "anchor_inside_rest": gravity["anchor_inside_rest"],
        "gravity": gravity,
        "scale": {
            "pose_units": payload.get("pose_units"),
            "usable": True,
            "coefficient_m_per_unit": payload["metric_scale"].get("scale_m_per_unit"),
            "source": payload["metric_scale"].get("source"),
            "applied_again": False,
        },
        "registered": len(frames),
        "first_frame": frames[0],
        "last_frame": frames[-1],
        "reconstruction": str(reconstruction_path),
        "csv": str(csv_path),
    }
    (output / "gravity_frame.json").write_text(json.dumps(document, indent=2) + "\n")
    return document


def _rgb_stamps(path: Path) -> dict[int, int]:
    stamps: dict[int, int] = {}
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            stamps[int(row["index"])] = int(row["global_timestamp_ns"])
    return stamps


def _gravity(dataset: Path, frames: list[int], stamps: list[int]) -> dict[str, Any]:
    gyro = load_imu_csv(dataset / "gyro.csv", "gyro")
    accel = load_imu_csv(dataset / "accel.csv", "accel")
    gyro_stamps = np.array([row["timestamp_ns"] for row in gyro], dtype=np.float64)
    gyro_rate = np.array([row["angular_velocity"] for row in gyro], dtype=np.float64)
    accel_stamps = np.array([row["timestamp_ns"] for row in accel], dtype=np.float64)
    accel_force = np.array([row["linear_acceleration"] for row in accel], dtype=np.float64)
    periods = rest_periods(
        gyro_stamps.astype(np.int64),
        gyro_rate,
        accel_stamps.astype(np.int64),
        accel_force,
    )
    origin = min(_rgb_stamps(dataset / "rgb_timestamps.csv").values())
    chosen: tuple[int, int, Any] | None = None
    for frame, stamp in zip(frames, stamps, strict=True):
        period = rest_at(periods, float(stamp))
        if period is not None:
            chosen = (frame, stamp, period)
            break
    if chosen is None:
        frame, stamp = frames[0], stamps[0]
        period = None
        transported = True
    else:
        frame, stamp, period = chosen
        transported = False
    guess = initial_guess(
        gyro_stamps,
        gyro_rate,
        accel_stamps,
        accel_force,
        np.zeros(3),
        start_ns=float(stamp),
    )
    down_imu = unit_vector(np.asarray(guess.gravity, dtype=np.float64))
    down_color = unit_vector(np.asarray(IMU_TO_COLOR, dtype=np.float64)[:3, :3] @ down_imu)
    inside = period is not None and period.start_ns <= stamp <= period.end_ns
    gap_s = None if period is None else (stamp - period.start_ns) / 1e9
    if period is None:
        window = (None, None)
        half_deg = None
        magnitude = float(np.linalg.norm(guess.gravity))
    else:
        mask = (accel_stamps >= period.start_ns) & (accel_stamps <= period.end_ns)
        specific = accel_force[mask]
        half = max(1, len(specific) // 2)
        half_deg = angle_deg(specific[:half].mean(axis=0), specific[half:].mean(axis=0))
        magnitude = float(np.linalg.norm(specific.mean(axis=0)))
        window = (
            (period.start_ns - origin) / 1e9,
            (period.end_ns - origin) / 1e9,
        )
    return {
        "source": "imu-transported" if transported else "imu-rest",
        "depends_on_rgbd": False,
        "anchor_frame": frame,
        "anchor_timestamp_ns": str(stamp),
        "anchor_inside_rest": inside,
        "rest_match_tolerance_s": 0.15,
        "anchor_minus_rest_start_s": gap_s,
        "same_body_axes": not transported,
        "rest_periods": len(periods),
        "selected_period_s_from_frame0": window,
        "half_period_direction_deg": half_deg,
        "accel_magnitude_m_s2": magnitude,
        "specific_force_sign": "down = -specific_force / norm",
        "extrinsic": "IMU_TO_COLOR rotation only",
        "down_imu": down_imu.tolist(),
        "down_color": down_color.tolist(),
        "known_ground_truth": False,
    }


def _rotation_from_down(down_color: np.ndarray) -> np.ndarray:
    axes = world_axes_from_gravity(down_color)
    rotation = np.stack(axes, axis=0)
    if not rotation_is_proper(rotation):
        raise ValueError("gravity axes are not a proper rotation")
    return rotation


def _write_csv(
    path: Path,
    recording: str,
    frames: list[int],
    stamps: list[int],
    centers: list[np.ndarray],
    rotation: np.ndarray,
) -> None:
    fields = ["recording", "frame", "timestamp_ns", "x_m", "y_m", "z_m", "coordinate_frame"]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for frame, stamp, center in zip(frames, stamps, centers, strict=True):
            writer.writerow(
                {
                    "recording": recording,
                    "frame": frame,
                    "timestamp_ns": str(stamp),
                    "x_m": f"{float(center[0]):.9f}",
                    "y_m": f"{float(center[1]):.9f}",
                    "z_m": f"{float(center[2]):.9f}",
                    "coordinate_frame": FRAME_ID,
                }
            )
    if not math.isfinite(float(rotation[2, 2])):
        raise ValueError("rotation is not finite")


if __name__ == "__main__":
    raise SystemExit(main())
