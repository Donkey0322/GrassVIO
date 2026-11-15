"""Load extracted gyro, accelerometer, and RGB timestamp tables."""

from __future__ import annotations

import csv
from pathlib import Path

from channels.imu.types import ImuReading

IMU_VECTOR_FIELDS = {
    "gyro": ("angular_velocity_x", "angular_velocity_y", "angular_velocity_z"),
    "accel": ("linear_acceleration_x", "linear_acceleration_y", "linear_acceleration_z"),
}


def _timestamp_ns(row: dict[str, str]) -> int | None:
    for column in ("global_timestamp_ns", "header_stamp_ns", "timestamp_ns"):
        text = row.get(column, "")
        if text:
            return int(text)
    return None


def load_imu_csv(path: Path, kind: str) -> list[ImuReading]:
    """Read ``gyro.csv`` or ``accel.csv`` into timestamp-sorted readings."""
    if kind not in IMU_VECTOR_FIELDS:
        raise ValueError(f"unknown IMU kind {kind!r}; expected 'gyro' or 'accel'")
    fields = IMU_VECTOR_FIELDS[kind]
    readings: list[ImuReading] = []
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            stamp = _timestamp_ns(row)
            if stamp is None:
                continue
            vector = (
                float(row[fields[0]]),
                float(row[fields[1]]),
                float(row[fields[2]]),
            )
            if kind == "gyro":
                reading: ImuReading = {
                    "timestamp_ns": stamp,
                    "angular_velocity": vector,
                    "linear_acceleration": (0.0, 0.0, 0.0),
                }
            else:
                reading = {
                    "timestamp_ns": stamp,
                    "angular_velocity": (0.0, 0.0, 0.0),
                    "linear_acceleration": vector,
                }
            readings.append(reading)
    return readings


def load_frame_timestamps(path: Path) -> list[int]:
    """Read one timestamp per frame from an extracted timestamp CSV."""
    stamps: list[int] = []
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            stamp = _timestamp_ns(row)
            if stamp is not None:
                stamps.append(stamp)
    return stamps
