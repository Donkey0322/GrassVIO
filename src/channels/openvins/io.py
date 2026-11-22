"""Read extracted GrassVIO data and form one OpenVINS IMU stream."""

from __future__ import annotations

import bisect
import csv
from collections.abc import Sequence
from pathlib import Path
from typing import Literal, cast

from channels.openvins.types import CameraFrame, MergedImu, TimedVector, Vector3

ImuPolicy = Literal["linear", "nearest"]


class OpenVinsDataError(ValueError):
    """An extracted recording cannot be converted without guessing."""


def timestamp_ns(row: dict[str, str]) -> int:
    """Read the first available timestamp, preferring RealSense global time."""
    for column in ("global_timestamp_ns", "header_stamp_ns", "timestamp_ns"):
        text = row.get(column, "")
        if text:
            try:
                return int(text)
            except ValueError as error:
                raise OpenVinsDataError(f"invalid {column} value {text!r}") from error
    raise OpenVinsDataError("row has no global_timestamp_ns, header_stamp_ns, or timestamp_ns")


def load_timed_vectors(path: Path, columns: tuple[str, str, str]) -> list[TimedVector]:
    """Load a gyro or accelerometer CSV."""
    if not path.is_file():
        raise OpenVinsDataError(f"missing sensor table: {path}")
    readings: list[TimedVector] = []
    with path.open(newline="", encoding="utf-8") as handle:
        for line_number, row in enumerate(csv.DictReader(handle), start=2):
            stamp = timestamp_ns(row)
            try:
                values = tuple(float(row[column]) for column in columns)
            except (KeyError, ValueError) as error:
                raise OpenVinsDataError(f"{path}:{line_number}: invalid sensor vector") from error
            if len(values) != 3:
                raise AssertionError("three sensor columns must produce three values")
            readings.append(
                TimedVector(
                    stamp,
                    (float(values[0]), float(values[1]), float(values[2])),
                )
            )
    if not readings:
        raise OpenVinsDataError(f"sensor table is empty: {path}")
    readings.sort(key=lambda reading: reading.timestamp_ns)
    _require_unique_timestamps(readings, path)
    return readings


def load_camera_frames(extract: Path) -> list[CameraFrame]:
    """Load all RGB images from an existing GrassVIO extract."""
    table = extract / "rgb_timestamps.csv"
    if not table.is_file():
        raise OpenVinsDataError(f"missing RGB timestamp table: {table}")
    frames: list[CameraFrame] = []
    with table.open(newline="", encoding="utf-8") as handle:
        for line_number, row in enumerate(csv.DictReader(handle), start=2):
            filename = row.get("filename", "")
            index_text = row.get("index", "")
            if not filename or not index_text:
                raise OpenVinsDataError(f"{table}:{line_number}: missing index or filename")
            try:
                source_index = int(index_text)
            except ValueError as error:
                raise OpenVinsDataError(
                    f"{table}:{line_number}: invalid frame index {index_text!r}"
                ) from error
            image = (extract / "rgb" / filename).resolve()
            if not image.is_file():
                raise OpenVinsDataError(f"missing RGB image: {image}")
            frames.append(CameraFrame(timestamp_ns(row), image, source_index))
    if not frames:
        raise OpenVinsDataError(f"no RGB frames in {table}")
    frames.sort(key=lambda frame: (frame.timestamp_ns, frame.source_index))
    if len({frame.timestamp_ns for frame in frames}) != len(frames):
        raise OpenVinsDataError(f"duplicate camera timestamps in {table}")
    return frames


def load_calibrations(extract: Path) -> dict[str, str]:
    """Load key/value strings stored as static topics by the extractor."""
    import json

    path = extract / "metadata.json"
    if not path.is_file():
        return {}
    try:
        parsed: object = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise OpenVinsDataError(f"invalid metadata JSON: {path}") from error
    if not isinstance(parsed, dict):
        raise OpenVinsDataError(f"metadata root is not an object: {path}")
    root = cast("dict[str, object]", parsed)
    static_value = root.get("static_topics")
    if not isinstance(static_value, dict):
        return {}
    static = cast("dict[str, object]", static_value)
    values: dict[str, str] = {}
    for name, payload_value in static.items():
        if not isinstance(payload_value, dict):
            continue
        payload = cast("dict[str, object]", payload_value)
        value = payload.get("value")
        if isinstance(value, str) and "=" in value and ";" in value:
            values[name] = value
    return values


def merge_imu(
    gyro: Sequence[TimedVector],
    accel: Sequence[TimedVector],
    *,
    policy: ImuPolicy = "linear",
) -> list[MergedImu]:
    """Merge separate RealSense topics on their common RealSense time range.

    The output timestamps are the union of both inputs inside their overlap.
    Existing samples are retained, and the missing vector is interpolated.
    """
    if policy not in ("linear", "nearest"):
        raise OpenVinsDataError(f"unknown IMU merge policy: {policy}")
    if not gyro or not accel:
        raise OpenVinsDataError("gyro and accelerometer streams must both be non-empty")
    _require_sorted(gyro, "gyro")
    _require_sorted(accel, "accelerometer")
    start = max(gyro[0].timestamp_ns, accel[0].timestamp_ns)
    stop = min(gyro[-1].timestamp_ns, accel[-1].timestamp_ns)
    if start > stop:
        raise OpenVinsDataError(f"gyro and accelerometer streams do not overlap ({start} > {stop})")
    stamps = {sample.timestamp_ns for sample in gyro if start <= sample.timestamp_ns <= stop}
    stamps.update(sample.timestamp_ns for sample in accel if start <= sample.timestamp_ns <= stop)
    gyro_samples = list(gyro)
    gyro_stamps = [sample.timestamp_ns for sample in gyro_samples]
    accel_samples = list(accel)
    accel_stamps = [sample.timestamp_ns for sample in accel_samples]
    merged: list[MergedImu] = []
    for stamp in sorted(stamps):
        merged.append(
            MergedImu(
                stamp,
                _vector_at(gyro_samples, gyro_stamps, stamp, policy, "gyro"),
                _vector_at(accel_samples, accel_stamps, stamp, policy, "accelerometer"),
            )
        )
    return merged


def timestamp_text(timestamp_ns: int) -> str:
    """Format integer nanoseconds as exact decimal seconds."""
    sign = "-" if timestamp_ns < 0 else ""
    seconds, nanos = divmod(abs(timestamp_ns), 1_000_000_000)
    return f"{sign}{seconds}.{nanos:09d}"


def write_imu_csv(path: Path, samples: Sequence[MergedImu], origin_ns: int) -> None:
    """Write a normalized IMU table for replay and ROS-free consumers."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            (
                "timestamp",
                "timestamp_ns",
                "angular_velocity_x",
                "angular_velocity_y",
                "angular_velocity_z",
                "linear_acceleration_x",
                "linear_acceleration_y",
                "linear_acceleration_z",
            )
        )
        for sample in samples:
            relative_ns = sample.timestamp_ns - origin_ns
            writer.writerow(
                (
                    timestamp_text(relative_ns),
                    relative_ns,
                    *(format(value, ".17g") for value in sample.angular_velocity),
                    *(format(value, ".17g") for value in sample.linear_acceleration),
                )
            )


def write_image_csv(
    path: Path,
    frames: Sequence[CameraFrame],
    origin_ns: int,
    *,
    path_root: Path | None = None,
) -> None:
    """Write image timestamps and portable paths for the replay adapter."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("timestamp", "timestamp_ns", "path", "source_index"))
        for frame in frames:
            relative_ns = frame.timestamp_ns - origin_ns
            image_path = frame.image
            if path_root is not None:
                try:
                    image_path = image_path.relative_to(path_root)
                except ValueError:
                    pass
            writer.writerow(
                (
                    timestamp_text(relative_ns),
                    relative_ns,
                    image_path.as_posix(),
                    frame.source_index,
                )
            )


def _vector_at(
    samples: Sequence[TimedVector],
    stamps: Sequence[int],
    timestamp_ns: int,
    policy: ImuPolicy,
    name: str,
) -> Vector3:
    index = bisect.bisect_left(stamps, timestamp_ns)
    if index < len(samples) and stamps[index] == timestamp_ns:
        return samples[index].values
    if policy == "nearest":
        if index == 0:
            return samples[0].values
        if index == len(samples):
            return samples[-1].values
        before = samples[index - 1]
        after = samples[index]
        if timestamp_ns - before.timestamp_ns < after.timestamp_ns - timestamp_ns:
            return before.values
        return after.values
    if index == 0 or index == len(samples):
        raise OpenVinsDataError(
            f"{name} cannot interpolate timestamp {timestamp_ns}; "
            "the sample is outside the merged overlap"
        )
    before = samples[index - 1]
    after = samples[index]
    fraction = (timestamp_ns - before.timestamp_ns) / (after.timestamp_ns - before.timestamp_ns)
    return (
        before.values[0] + fraction * (after.values[0] - before.values[0]),
        before.values[1] + fraction * (after.values[1] - before.values[1]),
        before.values[2] + fraction * (after.values[2] - before.values[2]),
    )


def _require_sorted(samples: Sequence[TimedVector], name: str) -> None:
    stamps = [sample.timestamp_ns for sample in samples]
    if any(before >= after for before, after in zip(stamps[:-1], stamps[1:], strict=True)):
        raise OpenVinsDataError(f"{name} timestamps must be strictly increasing")


def _require_unique_timestamps(samples: Sequence[TimedVector], path: Path) -> None:
    stamps = [sample.timestamp_ns for sample in samples]
    if any(before == after for before, after in zip(stamps[:-1], stamps[1:], strict=True)):
        raise OpenVinsDataError(f"duplicate sensor timestamps in {path}")
