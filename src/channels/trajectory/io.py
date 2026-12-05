"""Read and write the backend trajectory interchange format."""

# Third-party stubs type NumPy reductions as partially unknown.
# pyright: reportUnknownArgumentType=false, reportUnknownMemberType=false

from __future__ import annotations

import csv
import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from channels.trajectory.types import TrajectoryPoint

MATRIX_FIELDS = tuple(f"r{row}{column}" for row in range(3) for column in range(3))
WORLD_POSITION_FIELDS = ("world_x_m", "world_y_m", "world_z_m")
WORLD_MATRIX_FIELDS = tuple(f"world_from_camera_{name}" for name in MATRIX_FIELDS)
TRAJECTORY_FIELDS = (
    "frame",
    "timestamp_ns",
    "x_m",
    "y_m",
    "z_m",
    "qx",
    "qy",
    "qz",
    "qw",
    *MATRIX_FIELDS,
    "source_frame",
    "source",
)


class TrajectoryDataError(ValueError):
    """A trajectory file cannot be interpreted without guessing."""


def write_trajectory(
    path: Path,
    points: Sequence[TrajectoryPoint],
    *,
    coordinate_frame: str | None = None,
) -> None:
    """Write one deterministic body-to-world pose table."""
    _validate_points(points)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        fields = TRAJECTORY_FIELDS
        if coordinate_frame is not None:
            fields = (*fields[:2], *WORLD_POSITION_FIELDS, *fields[5:], "coordinate_frame")
        writer.writerow(fields)
        for point in points:
            position = np.asarray(point.position_m, dtype=np.float64).reshape(3)
            rotation = np.asarray(point.rotation_world_from_body, dtype=np.float64)
            quaternion = quaternion_xyzw(rotation)
            frame = "" if point.frame is None else str(point.frame)
            source_frame = "" if point.source_frame is None else str(point.source_frame)
            writer.writerow(
                (
                    frame,
                    point.timestamp_ns,
                    *(format(float(value), ".17g") for value in position),
                    *(format(float(value), ".17g") for value in quaternion),
                    *(format(float(value), ".17g") for value in rotation.reshape(9)),
                    source_frame,
                    point.source,
                    *(() if coordinate_frame is None else (coordinate_frame,)),
                )
            )


def trajectory_coordinate_frame(path: Path) -> str | None:
    """Return an explicit world contract declared by a typed trajectory CSV."""
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if not all(column in (reader.fieldnames or ()) for column in WORLD_POSITION_FIELDS):
            return None
        frames = {row.get("coordinate_frame", "") for row in reader}
    if len(frames) != 1 or "" in frames:
        raise TrajectoryDataError(f"{path}: world positions require one coordinate_frame")
    return frames.pop()


def read_trajectory(path: Path) -> list[TrajectoryPoint]:
    """Read the common trajectory format used by later plotting tools."""
    if not path.is_file():
        raise TrajectoryDataError(f"trajectory table does not exist: {path}")
    points: list[TrajectoryPoint] = []
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise TrajectoryDataError(f"trajectory table has no header: {path}")
        in_world = all(field in reader.fieldnames for field in WORLD_POSITION_FIELDS)
        xyz = WORLD_POSITION_FIELDS if in_world else ("x_m", "y_m", "z_m")
        matrix = (
            WORLD_MATRIX_FIELDS if WORLD_MATRIX_FIELDS[0] in reader.fieldnames else MATRIX_FIELDS
        )
        needed = ("frame", "timestamp_ns", "source_frame", "source", *xyz, *matrix)
        missing = [field for field in needed if field not in reader.fieldnames]
        if missing:
            raise TrajectoryDataError(f"{path} is missing fields: {', '.join(missing)}")
        for line_number, row in enumerate(reader, start=2):
            try:
                timestamp = int(row["timestamp_ns"])
                position = np.array(
                    [float(row[key]) for key in xyz],
                    dtype=np.float64,
                )
                rotation = np.array(
                    [
                        [float(row[matrix[row_index * 3 + column]]) for column in range(3)]
                        for row_index in range(3)
                    ],
                    dtype=np.float64,
                )
            except (KeyError, ValueError) as error:
                raise TrajectoryDataError(
                    f"{path}:{line_number}: invalid trajectory row"
                ) from error
            frame = _optional_int(row.get("frame", ""))
            source_frame = _optional_int(row.get("source_frame", ""))
            source = row.get("source", "")
            points.append(
                TrajectoryPoint(
                    timestamp,
                    position,
                    rotation,
                    source,
                    frame,
                    source_frame,
                )
            )
    _validate_points(points)
    return points


def write_tum(path: Path, points: Sequence[TrajectoryPoint], origin_ns: int) -> None:
    """Write TUM-style ``timestamp tx ty tz qx qy qz qw`` rows."""
    _validate_points(points)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for point in points:
            relative = point.timestamp_ns - origin_ns
            quaternion = quaternion_xyzw(point.rotation_world_from_body)
            values = (
                _seconds_text(relative),
                *(format(float(value), ".17g") for value in point.position_m),
                *(format(float(value), ".17g") for value in quaternion),
            )
            handle.write(" ".join(values) + "\n")


def quaternion_xyzw(rotation: np.ndarray) -> np.ndarray:
    """Return a unit quaternion in ROS and TUM ``x,y,z,w`` order."""
    matrix = np.asarray(rotation, dtype=np.float64)
    if matrix.shape != (3, 3):
        raise ValueError("rotation must be 3x3")
    trace = float(np.trace(matrix))
    if trace > 0:
        scale = math.sqrt(trace + 1.0) * 2.0
        qw = 0.25 * scale
        qx = (matrix[2, 1] - matrix[1, 2]) / scale
        qy = (matrix[0, 2] - matrix[2, 0]) / scale
        qz = (matrix[1, 0] - matrix[0, 1]) / scale
    elif matrix[0, 0] > matrix[1, 1] and matrix[0, 0] > matrix[2, 2]:
        scale = math.sqrt(1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2]) * 2.0
        qw = (matrix[2, 1] - matrix[1, 2]) / scale
        qx = 0.25 * scale
        qy = (matrix[0, 1] + matrix[1, 0]) / scale
        qz = (matrix[0, 2] + matrix[2, 0]) / scale
    elif matrix[1, 1] > matrix[2, 2]:
        scale = math.sqrt(1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2]) * 2.0
        qw = (matrix[0, 2] - matrix[2, 0]) / scale
        qx = (matrix[0, 1] + matrix[1, 0]) / scale
        qy = 0.25 * scale
        qz = (matrix[1, 2] + matrix[2, 1]) / scale
    else:
        scale = math.sqrt(1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1]) * 2.0
        qw = (matrix[1, 0] - matrix[0, 1]) / scale
        qx = (matrix[0, 2] + matrix[2, 0]) / scale
        qy = (matrix[1, 2] + matrix[2, 1]) / scale
        qz = 0.25 * scale
    quaternion = np.array([qx, qy, qz, qw], dtype=np.float64)
    return quaternion / np.linalg.norm(quaternion)


def rotation_from_quaternion_xyzw(quaternion: Sequence[float]) -> np.ndarray:
    """Build a rotation matrix from a ROS-order quaternion."""
    values = np.asarray(quaternion, dtype=np.float64).reshape(4)
    norm = float(np.linalg.norm(values))
    if norm < 1e-12:
        raise ValueError("quaternion norm is zero")
    x, y, z, w = values / norm
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _validate_points(points: Sequence[TrajectoryPoint]) -> None:
    previous = -1
    for point in points:
        if point.timestamp_ns <= previous:
            raise TrajectoryDataError("trajectory timestamps must be strictly increasing")
        previous = point.timestamp_ns
        position = np.asarray(point.position_m, dtype=np.float64)
        rotation = np.asarray(point.rotation_world_from_body, dtype=np.float64)
        if position.shape != (3,):
            raise TrajectoryDataError("trajectory positions must have length 3")
        if rotation.shape != (3, 3):
            raise TrajectoryDataError("trajectory rotations must be 3x3")
        if not np.all(np.isfinite(position)) or not np.all(np.isfinite(rotation)):
            raise TrajectoryDataError("trajectory poses must be finite")


def _optional_int(value: str | None) -> int | None:
    if value is None or value == "":
        return None
    return int(value)


def _seconds_text(timestamp_ns: int) -> str:
    sign = "-" if timestamp_ns < 0 else ""
    seconds, nanos = divmod(abs(timestamp_ns), 1_000_000_000)
    return f"{sign}{seconds}.{nanos:09d}"
