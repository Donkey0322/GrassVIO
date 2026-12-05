"""Build a single ground transform for recorded comparisons from saved analysis tables."""

# NumPy stubs expose partially unknown linear algebra types.
# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np

from channels.camera_world import DEFAULT_GRASS_HEIGHT_M
from extract.frames import read_frames
from scripts.analysis.world_frame import GravityAnchor, build_ground_frame
from scripts.plot.trajectory_frames import WORLD_COLUMNS, XYZ, RigidTransform, invariants


def add_frame_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--frame", choices=("grassvio-world",), default="grassvio-world")
    parser.add_argument("--image-root", type=Path, help="Recording stream directory or its parent")
    parser.add_argument("--grass-depth-m", type=float, help="Explicit grass-top optical depth")
    parser.add_argument("--grass-height-m", type=float, default=DEFAULT_GRASS_HEIGHT_M)
    parser.add_argument(
        "--allow-fitted-gravity", action="store_true", help="Use verified RGB-D-fitted gravity"
    )


def publish_comparison(source: Path, destination: Path, *, dual: bool) -> None:
    """Use verified legacy inputs to publish canonical world positions."""
    filename = "world_trajectory.csv" if dual else "trajectory.csv"
    old_trajectory = source / filename
    old_sidecar = source / "world_frame.json"
    manifest = json.loads((source / "manifest.json").read_text())
    gravity = manifest["gravity"] if dual else json.loads(old_sidecar.read_text())
    with old_trajectory.open(newline="") as stream:
        legacy = list(csv.DictReader(stream))
    if legacy and legacy[0].get("coordinate_frame") == "grassvio-world-frame-v1":
        return
    destination.mkdir(parents=True, exist_ok=True)
    internal = destination / "internal"
    internal.mkdir(exist_ok=True)
    legacy_table = internal / "trajectory_camera_origin.csv"
    shutil.copy2(old_trajectory, legacy_table)
    if old_sidecar.is_file():
        shutil.copy2(old_sidecar, internal / "world_frame_camera_origin.json")
    rows = convert_comparison(
        legacy,
        source,
        destination,
        manifest,
        gravity,
        dual=dual,
        allow_fitted_gravity=True,
        wind_segments=tuple(tuple(pair) for pair in manifest.get("wind_segments", [])),
    )
    metadata_path = destination / "world_frame.json"
    metadata = json.loads(metadata_path.read_text())
    if not dual:
        metadata["gravity_provenance"]["source_file"] = "internal/world_frame_camera_origin.json"
    metadata["source_trajectory"] = "internal/trajectory_camera_origin.csv"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    columns = ("source", "frame", "timestamp_ns", *WORLD_COLUMNS, "coordinate_frame")
    extra = ("position_meaning", "in_common_support", "in_wind_segment")
    columns += tuple(name for name in extra if name in rows[0])
    with (destination / filename).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(columns), extrasaction="ignore")
        writer.writeheader()
        writer.writerows({**row, "coordinate_frame": metadata["format"]} for row in rows)
    (destination / "trajectory_grassvio_world.csv").unlink()


def convert_comparison(
    rows: list[dict[str, str]],
    source: Path,
    destination: Path,
    manifest: dict[str, Any],
    gravity_metadata: dict[str, Any],
    *,
    dual: bool,
    image_root: Path | None = None,
    grass_depth_m: float | None = None,
    grass_height_m: float = DEFAULT_GRASS_HEIGHT_M,
    allow_fitted_gravity: bool = False,
    wind_segments: tuple[tuple[int, int], ...] = (),
) -> list[dict[str, str]]:
    recording = str(manifest["recording"])
    dataset = Path(str(manifest["dataset"]))
    if dataset.name != recording:
        raise ValueError(f"{source}: recording, manifest, and dataset identities disagree")
    declared_recording = gravity_metadata.get("recording", recording)
    if declared_recording != recording:
        raise ValueError(f"{source}: gravity metadata belongs to {declared_recording}")
    if not rows:
        raise ValueError(f"{source}: trajectory table is empty")
    frame = int(gravity_metadata["anchor_frame"])
    if dual:
        if int(manifest["anchor_frame"]) != frame:
            raise ValueError(f"{source}: gravity and trajectory anchors disagree")
        gravity_source = str(gravity_metadata["source"])
        transported = (
            gravity_source == "imu-rest"
            and str(gravity_metadata.get("transport", "")).startswith("same body axes")
        ) or gravity_metadata.get("gravity_transported_to_anchor") is True
        old_rotation = manifest.get("rotation_world_from_anchor", manifest.get("rotation_wc2"))
        prefixes = ("center_anchor", "center_c2") if frame == 2 else ("center_anchor",)
    else:
        if gravity_metadata.get("frame") != "gravity":
            raise ValueError(f"{source / 'world_frame.json'}: this run has camera-frame fallback")
        gravity_source = str(gravity_metadata["gravity_source"])
        transported = (
            gravity_metadata.get("gravity_transported_to_anchor") is True
            or gravity_source == "imu_rest_period"
        )
        old_rotation = gravity_metadata.get("R_WC")
        prefixes = ("camera",)
    fitted = gravity_source in {"rgbd_fitted_imu", "rgbd-fitted-imu"}
    if not transported or not (fitted or gravity_source in {"imu-rest", "imu_rest_period"}):
        raise ValueError(f"{source}: no verified gravity at anchor frame {frame}")
    if fitted and (not allow_fitted_gravity or gravity_metadata.get("depends_on_rgbd") is not True):
        raise ValueError(f"{source}: RGB-D-fitted gravity requires --allow-fitted-gravity")

    anchor_stamps = {int(row["timestamp_ns"]) for row in rows if int(row["frame"]) == frame}
    if len(anchor_stamps) != 1:
        raise ValueError(f"{source}: missing or ambiguous trajectory anchor timestamp at f{frame}")
    timestamp = next(iter(anchor_stamps))
    for metadata in (manifest, gravity_metadata):
        if int(metadata.get("anchor_timestamp_ns", timestamp)) != timestamp:
            raise ValueError(f"{source}: anchor timestamp does not match the trajectory")
    rest_ns = gravity_metadata.get("rest_period_ns")
    if gravity_source == "imu_rest_period" and (
        rest_ns is None or not int(rest_ns[0]) <= timestamp <= int(rest_ns[1])
    ):
        raise ValueError(f"{source}: anchor timestamp is outside the saved rest period")
    stream = image_root or dataset
    if stream.name != recording:
        stream = stream / recording
    stamps = read_frames(stream / "rgb_timestamps.csv")
    keys = {(item.index, item.global_timestamp_ns) for item in stamps}
    anchor = GravityAnchor(
        frame,
        timestamp,
        np.asarray(gravity_metadata["down_color"], dtype=np.float64),
        {
            "source": gravity_source,
            "depends_on_rgbd": fitted,
            "source_file": str(
                (source / ("manifest.json" if dual else "world_frame.json")).resolve()
            ),
            "fit_parameters": str((source / "fit_parameters.json").resolve()) if fitted else None,
            "transport": gravity_metadata.get("transport", gravity_metadata.get("note")),
            "stored_metadata": gravity_metadata if dual else None,
        },
    )
    converter, metadata = build_ground_frame(
        dataset,
        anchor,
        grass_height_m=grass_height_m,
        grass_depth_override_m=grass_depth_m,
        image_root=stream if grass_depth_m is None else None,
    )
    rotation = np.asarray(old_rotation, dtype=np.float64)
    legacy = RigidTransform(rotation, np.zeros(3))
    if not np.allclose(rotation @ anchor.gravity_camera, [0, 0, -1], atol=1e-6):
        raise ValueError(f"{source}: saved rotation does not map anchor gravity to world down")
    inverse = legacy.inverse()
    before: dict[str, dict[tuple[int, int], np.ndarray]] = {}
    after: dict[str, dict[tuple[int, int], np.ndarray]] = {}
    output: list[dict[str, str]] = []

    candidate_columns = [tuple(f"{prefix}_{axis}_m" for axis in XYZ) for prefix in prefixes]
    columns = next((group for group in candidate_columns if all(c in rows[0] for c in group)), None)
    if columns is None and any(c in rows[0] for group in candidate_columns for c in group):
        raise ValueError(f"{source}: incomplete anchor-camera XYZ columns")
    for row in rows:
        name = row["source"]
        key = (int(row["frame"]), int(row["timestamp_ns"]))
        if key not in keys or key in before.setdefault(name, {}):
            raise ValueError(f"{source}: invalid or duplicate {name} frame/timestamp {key}")
        previous = np.array([float(row[c]) for c in WORLD_COLUMNS])
        if columns is None:
            original = inverse.apply(previous)
        else:
            original = np.array([float(row[c]) for c in columns])
            if not np.allclose(legacy.apply(original), previous, atol=3e-9, rtol=0):
                raise ValueError(
                    f"{source}: anchor XYZ disagrees with saved rotation for {name} {key}"
                )
        converted = converter.camera_to_world(original)
        before[name][key] = previous
        after.setdefault(name, {})[key] = converted
        output.append(
            {**row, **dict(zip(WORLD_COLUMNS, map(str, converted.tolist()), strict=True))}
        )
    for name, points in before.items():
        position = points.get((frame, timestamp))
        if position is None or not np.allclose(position, 0, atol=1e-8, rtol=0):
            raise ValueError(
                f"{source}: {name} does not start at the common camera origin f{frame}"
            )
    validation = invariants(before, after)
    if wind_segments:
        wind_support = [
            {key for key in points if any(a <= key[0] <= b for a, b in wind_segments)}
            for points in before.values()
        ]
        wind_keys = wind_support[0].intersection(*wind_support[1:])
        if not wind_keys:
            raise ValueError(f"{source}: no common frames in the manifest wind segments")
        wind_anchor = min(wind_keys)
        wind_relative = [
            {
                name: {
                    key: point - points[wind_anchor]
                    for key, point in points.items()
                    if any(a <= key[0] <= b for a, b in wind_segments)
                }
                for name, points in trajectories.items()
            }
            for trajectories in (before, after)
        ]
        metadata["wind_segments"] = wind_segments
        metadata["wind_displacement_reference"] = {
            "frame": wind_anchor[0],
            "timestamp_ns": wind_anchor[1],
        }
        metadata["wind_displacement_validation"] = invariants(wind_relative[0], wind_relative[1])
    trajectory = source / ("world_trajectory.csv" if dual else "trajectory.csv")
    metadata.update(
        position_unit="m",
        alignment="all series use the saved common reference camera",
        source_trajectory=str(trajectory.resolve()),
        source_coordinates=columns or "inverse of verified legacy gravity rotation",
        source_stamp_table=str((stream / "rgb_timestamps.csv").resolve()),
        validation=validation,
        support_frames={
            name: sorted(frame for frame, _ in points) for name, points in before.items()
        },
        legacy_transform=legacy.metadata(),
    )
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / "trajectory_grassvio_world.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    (destination / "world_frame.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return output
