"""Convert the existing RGB-D trajectory table into the common format."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from channels.trajectory.io import TrajectoryDataError
from channels.trajectory.types import TrajectoryPoint

RAW_ROTATION_FIELDS = tuple(f"r{row}{column}" for row in range(3) for column in range(3))


def load_visual_trajectory(path: Path) -> list[TrajectoryPoint]:
    """Read ``trajectory.csv`` from the RGB-D odometry backend.

    The RGB-D table stores ``P_body = R_world_to_body P_world + t`` and
    ``position`` as the camera center in the first camera frame. The common
    format stores the inverse rotation and the same body center.
    """
    if not path.is_file():
        raise TrajectoryDataError(f"visual trajectory does not exist: {path}")
    points: list[TrajectoryPoint] = []
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise TrajectoryDataError(f"visual trajectory has no header: {path}")
        missing = [
            field
            for field in ("frame", "timestamp_ns", "x_m", "y_m", "z_m", *RAW_ROTATION_FIELDS)
            if field not in reader.fieldnames
        ]
        if missing:
            raise TrajectoryDataError(f"{path} is missing fields: {', '.join(missing)}")
        for line_number, row in enumerate(reader, start=2):
            try:
                frame = int(row["frame"])
                timestamp = int(row["timestamp_ns"])
                position = np.array(
                    [float(row["x_m"]), float(row["y_m"]), float(row["z_m"])],
                    dtype=np.float64,
                )
                world_to_body = np.array(
                    [
                        [float(row[f"r{row_index}{column}"]) for column in range(3)]
                        for row_index in range(3)
                    ],
                    dtype=np.float64,
                )
            except (KeyError, ValueError) as error:
                raise TrajectoryDataError(
                    f"{path}:{line_number}: invalid RGB-D trajectory row"
                ) from error
            source_text = row.get("source_frame", "")
            source_frame = int(source_text) if source_text else None
            points.append(
                TrajectoryPoint(
                    timestamp_ns=timestamp,
                    position_m=position,
                    rotation_world_from_body=world_to_body.T,
                    source="visual_rgbd",
                    frame=frame,
                    source_frame=source_frame,
                )
            )
    if not points:
        raise TrajectoryDataError(f"visual trajectory is empty: {path}")
    return points
