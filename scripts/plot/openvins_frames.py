"""Register already aligned OpenVINS comparisons through their shared visual pose."""

# NumPy stubs expose partially unknown linear algebra types.
# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false

from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from channels.camera_world import DEFAULT_GRASS_HEIGHT_M
from channels.trajectory.io import trajectory_coordinate_frame, write_trajectory
from channels.trajectory.types import TrajectoryPoint
from scripts.analysis.world_frame import build_ground_frame, read_gravity_anchor
from scripts.plot.trajectory_frames import XYZ, RigidTransform, invariants

LEGACY_LABEL = "Visual-aligned frame"
WORLD_LABEL = "GrassVIO world frame"


def add_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--frame", choices=("grassvio-world",), default="grassvio-world")
    parser.add_argument("--dataset", type=Path, help="Recording containing gravity_unit_vector.csv")
    parser.add_argument("--image-root", type=Path, help="Recording stream directory or its parent")
    parser.add_argument("--grass-depth-m", type=float, help="Explicit grass-top optical depth")
    parser.add_argument("--grass-height-m", type=float, default=DEFAULT_GRASS_HEIGHT_M)


def convert_aligned(
    args: argparse.Namespace,
    visual: list[TrajectoryPoint],
    aligned: dict[str, list[TrajectoryPoint]],
    visual_path: Path,
    comparisons: dict[str, Path],
    output: Path,
    *,
    aligned_paths: dict[str, Path] | None = None,
) -> dict[str, list[TrajectoryPoint]]:
    from extract.repo import repo_root
    from scripts.analysis.trajectory_world import source_frame

    dataset: Path | None = args.dataset
    if dataset is None:
        visual_meta = visual_path.parent / "trajectory_metadata.json"
        if visual_meta.is_file():
            dataset = Path(json.loads(visual_meta.read_text())["source_extract"])
        else:
            comparison = next(iter(comparisons.values()))
            recording = comparison.parent.name
            dataset = repo_root() / "out/extract" / recording
    if output.resolve() in {folder.resolve() for folder in comparisons.values()}:
        raise ValueError("--out must be separate from the source comparison directories")
    pose_paths = {
        "visual": visual_path,
        **{
            name: (aligned_paths or {}).get(name, folder / "openvins_camera_aligned.csv")
            for name, folder in comparisons.items()
        },
    }
    kinds = {trajectory_coordinate_frame(path) for path in pose_paths.values()}
    already_world = kinds == {"grassvio-world-frame-v1"}
    if already_world:
        frames = [
            json.loads((path.parent / "world_frame.json").read_text())
            for path in pose_paths.values()
        ]
        metadata = frames[0]
        for item in frames:
            if (
                any(
                    metadata[key] != item[key]
                    for key in (
                        "format",
                        "recording",
                        "reference",
                        "rotation_world_from_camera",
                        "translation_world_from_camera_m",
                    )
                )
                or item["recording"] != dataset.name
            ):
                raise ValueError("aligned world trajectories must share a physical reference")
        transform = RigidTransform(np.eye(3), np.zeros(3))
        r = transform.rotation
    elif kinds != {None}:
        raise ValueError(
            "the visual and aligned OpenVINS trajectories must share a coordinate schema"
        )
    elif (dataset / "gravity_unit_vector.csv").is_file():
        anchor = read_gravity_anchor(dataset)
        matches = [
            point
            for point in visual
            if point.frame == anchor.frame and point.timestamp_ns == anchor.timestamp_ns
        ]
        if len(matches) != 1:
            raise ValueError(f"{visual_path}: no unique visual pose for anchor f{anchor.frame}")
        pose = matches[0]
        converter, metadata = build_ground_frame(
            dataset,
            anchor,
            grass_height_m=args.grass_height_m,
            grass_depth_override_m=args.grass_depth_m,
            image_root=args.image_root,
        )
        r = converter.rotation_world_from_camera @ pose.rotation_world_from_body.T
        transform = RigidTransform(r, converter.camera_center_world_m - r @ pose.position_m)
    else:
        refs = {
            p.frame: (p.timestamp_ns, p.position_m, p.rotation_world_from_body)
            for p in visual
            if p.frame is not None
        }
        transform, metadata = source_frame(dataset, refs)
        r = transform.rotation
    original = {"visual": visual, **aligned}
    transformed = {
        name: [
            replace(
                point,
                position_m=transform.apply(point.position_m),
                rotation_world_from_body=r @ point.rotation_world_from_body,
            )
            for point in points
        ]
        for name, points in original.items()
    }
    validation = invariants(_indexed(original), _indexed(transformed))
    match_checks: dict[str, object] = {}
    match_rows: dict[str, list[dict[str, str]]] = {}
    source_matches: dict[str, str] = {}
    for name, folder in comparisons.items():
        pairs = (
            pose_paths[name].parent / f"{name}_time_matches_grassvio_world.csv"
            if already_world
            else folder / "time_matches.csv"
        )
        source_matches[name] = str(pairs.resolve())
        match_rows[name], match_checks[name] = _convert_matches(
            pairs, visual, aligned[name], transform, already_world=already_world
        )
    output.mkdir(parents=True, exist_ok=True)
    for name, points in transformed.items():
        write_trajectory(
            output / f"{name}_grassvio_world.csv",
            points,
            coordinate_frame="grassvio-world-frame-v1",
        )
    for name, rows in match_rows.items():
        with (output / f"{name}_time_matches_grassvio_world.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.DictWriter(handle, list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    metadata.update(
        source_trajectories={
            "visual": str(visual_path.resolve()),
            **{
                name: str(
                    (aligned_paths or {})
                    .get(name, folder / "openvins_camera_aligned.csv")
                    .resolve()
                )
                for name, folder in comparisons.items()
            },
        },
        source_time_matches=source_matches,
        alignment="existing visual alignment, registered by one saved visual camera anchor pose",
        source_to_world=transform.metadata(),
        validation=validation,
        saved_time_match_validation=match_checks,
    )
    (output / "world_frame.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return transformed


def _indexed(
    series: dict[str, list[TrajectoryPoint]],
) -> dict[str, dict[tuple[int, int], np.ndarray]]:
    return {
        name: {
            (
                point.frame if point.frame is not None else index,
                point.timestamp_ns,
            ): point.position_m
            for index, point in enumerate(points)
        }
        for name, points in series.items()
    }


def _convert_matches(
    path: Path,
    visual: list[TrajectoryPoint],
    aligned: list[TrajectoryPoint],
    transform: RigidTransform,
    *,
    already_world: bool = False,
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    visual_by_time = {point.timestamp_ns: point.position_m for point in visual}
    aligned_by_time = {point.timestamp_ns: point.position_m for point in aligned}
    rows: list[dict[str, str]] = []
    errors: list[float] = []
    new_errors: list[float] = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            points: list[np.ndarray] = []
            for prefix, stamp_col, table in (
                ("visual", "visual_timestamp_ns", visual_by_time),
                ("aligned_openvins", "openvins_timestamp_ns", aligned_by_time),
            ):
                columns = [f"{prefix}{'_world' if already_world else ''}_{axis}_m" for axis in XYZ]
                value = np.array([float(row[col]) for col in columns])
                reference = table.get(int(row[stamp_col]))
                if reference is None or not np.allclose(reference, value, atol=1e-8, rtol=0):
                    raise ValueError(
                        f"{path}: saved {prefix} match does not agree with its trajectory"
                    )
                new = transform.apply(value)
                points.append(new)
                for col, axis, coordinate in zip(columns, XYZ, new, strict=True):
                    row.pop(col)
                    row[f"{prefix}_world_{axis}_m"] = str(coordinate)
            row["coordinate_frame"] = "grassvio-world-frame-v1"
            errors.append(float(row["position_error_m"]))
            new_errors.append(float(np.linalg.norm(points[0] - points[1])))
            rows.append(row)
    if not rows or not np.allclose(new_errors, errors, atol=1e-8, rtol=0):
        raise ValueError(f"{path}: empty or inconsistent saved position errors")
    return rows, {
        "count": len(rows),
        "first_visual_timestamp_ns": int(rows[0]["visual_timestamp_ns"]),
        "last_visual_timestamp_ns": int(rows[-1]["visual_timestamp_ns"]),
        "rmse_before_m": float(np.sqrt(np.mean(np.square(errors)))),
        "rmse_after_m": float(np.sqrt(np.mean(np.square(new_errors)))),
        "max_distance_change_m": float(np.max(np.abs(np.subtract(new_errors, errors)))),
    }


def plot_positions_mm(points: Sequence[TrajectoryPoint]) -> np.ndarray:
    """Return positions with breaks at missing numbered frames, for Matplotlib."""
    chunks: list[np.ndarray] = []
    previous: int | None = None
    for point in points:
        if previous is not None and point.frame is not None and point.frame > previous + 1:
            chunks.append(np.full(3, np.nan))
        chunks.append(point.position_m)
        previous = point.frame
    return np.vstack(chunks) * 1000
