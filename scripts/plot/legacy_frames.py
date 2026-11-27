"""Verify a saved reference-camera path against a GrassVIO ground-frame sidecar."""

# NumPy stubs expose partially unknown linear algebra types.
# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from extract.frames import read_frames
from scripts.plot.trajectory_frames import RigidTransform, invariants

PositionSeries = list[tuple[int, int, np.ndarray]]


def convert_reference_camera(
    frame_path: Path,
    source: Path,
    destination: Path,
    recording: str,
    series: dict[str, PositionSeries],
    camera_poses: dict[int, np.ndarray],
) -> dict[str, PositionSeries]:
    if frame_path.resolve() == (destination / "world_frame.json").resolve():
        raise ValueError(f"{destination}: world output would overwrite the source frame metadata")
    metadata = json.loads(frame_path.read_text(encoding="utf-8"))
    if (
        metadata.get("format") != "grassvio-world-frame-v1"
        or metadata.get("recording") != recording
    ):
        raise ValueError(f"{frame_path}: expected GrassVIO world metadata for {recording}")
    reference = metadata["reference"]
    frame, timestamp = int(reference["frame"]), int(reference["timestamp_ns"])
    if frame not in camera_poses:
        raise ValueError(f"{source}: no verified reference camera pose for world anchor f{frame}")
    stamp_path = metadata.get("source_stamp_table")
    if not stamp_path:
        raise ValueError(f"{frame_path}: missing verified source frame/timestamp table")
    stamp_path = Path(stamp_path)
    if stamp_path.parent.name != recording:
        raise ValueError(f"{stamp_path}: recording does not match {recording}")
    stamps = {(row.index, row.global_timestamp_ns) for row in read_frames(stamp_path)}
    if any((f, t) not in stamps for points in series.values() for f, t, _ in points):
        raise ValueError(f"{source}: frame timestamps disagree with {stamp_path}")
    first = next(iter(series.values()))
    matches = [position for f, t, position in first if (f, t) == (frame, timestamp)]
    if len(matches) != 1:
        raise ValueError(
            f"{source}: no unique source position for world anchor f{frame}/{timestamp}"
        )
    r_anchor = np.asarray(metadata["rotation_world_from_camera"], dtype=np.float64)
    t_anchor = np.asarray(metadata["translation_world_from_camera_m"], dtype=np.float64)
    RigidTransform(r_anchor, t_anchor)
    source_pose = RigidTransform(camera_poses[frame], matches[0])
    r = r_anchor @ source_pose.rotation.T
    transform = RigidTransform(r, t_anchor - r @ source_pose.translation)
    result = {
        name: [(f, t, transform.apply(point)) for f, t, point in points]
        for name, points in series.items()
    }
    validation = invariants(
        {name: {(f, t): point for f, t, point in points} for name, points in series.items()},
        {name: {(f, t): point for f, t, point in points} for name, points in result.items()},
    )
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / "trajectory_grassvio_world.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(("source", "frame", "timestamp_ns", "world_x_m", "world_y_m", "world_z_m"))
        for name, points in result.items():
            writer.writerows((name, f, t, *point.tolist()) for f, t, point in points)
    metadata.update(
        source_trajectory=str(source.resolve()),
        source_frame_metadata=str(frame_path.resolve()),
        source_to_world=transform.metadata(),
        alignment="all displayed curves registered through the saved RGB-D anchor pose",
        validation=validation,
    )
    (destination / "world_frame.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return result
