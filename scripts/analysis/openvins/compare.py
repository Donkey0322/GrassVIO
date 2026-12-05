"""Align and summarize OpenVINS and visual backend trajectories."""

# Third-party stubs type NumPy reductions as partially unknown.
# pyright: reportUnknownArgumentType=false, reportUnknownMemberType=false

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import cast

import numpy as np

from channels.camera_world import DEFAULT_GRASS_HEIGHT_M
from channels.trajectory.alignment import (
    TimedPair,
    TrajectoryAlignmentError,
    apply_alignment,
    match_by_time,
    rigid_alignment,
)
from channels.trajectory.io import (
    TrajectoryDataError,
    read_trajectory,
    trajectory_coordinate_frame,
    write_trajectory,
    write_tum,
)
from channels.trajectory.types import TrajectoryPoint
from extract.repo import repo_root
from scripts.analysis.trajectory_world import RECORDED_FORMAT

REPO = repo_root()
OPENVINS_FILE = "openvins_camera_trajectory.csv"
VISUAL_FILE = "visual_camera_trajectory.csv"


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Temporally pair OpenVINS and RGB-D visual camera trajectories, estimate "
            "a rigid world alignment, and write aligned backend data."
        )
    )
    parser.add_argument(
        "--openvins",
        type=Path,
        required=True,
        help=f"OpenVINS trajectory directory or {OPENVINS_FILE}",
    )
    parser.add_argument(
        "--visual",
        type=Path,
        required=True,
        help=f"Visual trajectory directory or {VISUAL_FILE}",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO / "out" / "analysis" / "openvins" / "comparison",
        help="Comparison output directory",
    )
    parser.add_argument(
        "--max-pair-gap-ms",
        type=float,
        default=50.0,
        help="Maximum timestamp difference for one visual/OpenVINS pair",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="Recording used to register a reference-camera fit into GrassVIO world",
    )
    return parser.parse_args(argv)


def _table_path(path: Path, filename: str) -> Path:
    return path / filename if path.is_dir() else path


def _path_length(points: list[TrajectoryPoint]) -> float:
    if len(points) < 2:
        return 0.0
    return float(
        sum(
            np.linalg.norm(right.position_m - left.position_m)
            for left, right in zip(points[:-1], points[1:], strict=True)
        )
    )


def _paired_path_length(pairs: Sequence[TimedPair], *, openvins: bool) -> float:
    positions = [
        (pair.openvins.position_m if openvins else pair.visual.position_m) for pair in pairs
    ]
    return float(
        sum(
            np.linalg.norm(right - left)
            for left, right in zip(positions[:-1], positions[1:], strict=True)
        )
    )


def _sidecar(path: Path) -> dict[str, object]:
    metadata = path.parent / "world_frame.json"
    if not metadata.is_file():
        raise TrajectoryDataError(f"{path}: missing world_frame.json")
    parsed = json.loads(metadata.read_text(encoding="utf-8"))
    if not isinstance(parsed, dict):
        raise TrajectoryDataError(f"{metadata}: world sidecar is not an object")
    return cast(dict[str, object], parsed)


def _dataset_for(visual_path: Path, explicit: Path | None) -> Path | None:
    if explicit is not None:
        return explicit.resolve()
    metadata = visual_path.parent / "trajectory_metadata.json"
    if not metadata.is_file():
        return None
    source = json.loads(metadata.read_text(encoding="utf-8")).get("source_extract")
    if not source:
        return None
    return Path(str(source)).resolve()


def _shared_world(
    openvins_path: Path,
    visual_path: Path,
    visual: Sequence[TrajectoryPoint],
    dataset: Path | None,
) -> dict[str, object]:
    left = _sidecar(openvins_path)
    right = _sidecar(visual_path)
    keys = (
        "format",
        "recording",
        "reference",
        "rotation_world_from_camera",
        "translation_world_from_camera_m",
    )
    if any(left.get(key) != right.get(key) for key in keys):
        raise TrajectoryDataError(
            "OpenVINS and visual world sidecars do not share one physical anchor"
        )
    if left.get("format") != RECORDED_FORMAT:
        raise TrajectoryDataError(f"comparison world format must be {RECORDED_FORMAT}")
    if dataset is not None and left.get("recording") != dataset.name:
        raise TrajectoryDataError(
            f"world sidecar recording {left.get('recording')} does not match {dataset.name}"
        )
    reference = right.get("reference")
    if not isinstance(reference, dict):
        raise TrajectoryDataError(f"{visual_path}: world sidecar has no reference pose")
    frame = int(reference["frame"])
    stamp = int(reference["timestamp_ns"])
    posed = [point for point in visual if point.frame is not None]
    if posed:
        matches = [point for point in posed if point.frame == frame]
        if len(matches) != 1 or matches[0].timestamp_ns != stamp:
            raise TrajectoryDataError(
                f"world anchor f{frame} timestamp {stamp} does not match the visual pose"
            )
    return right


def _register_legacy(
    dataset: Path,
    visual: list[TrajectoryPoint],
    aligned: list[TrajectoryPoint],
    visual_path: Path,
    internal: Path,
    output: Path,
) -> None:
    """Register the finished reference-camera fit without rewriting its inputs."""
    from scripts.plot.openvins_frames import convert_aligned

    options = argparse.Namespace(
        dataset=dataset,
        image_root=None,
        grass_depth_m=None,
        grass_height_m=DEFAULT_GRASS_HEIGHT_M,
        frame="grassvio-world",
    )
    convert_aligned(
        options,
        visual,
        {"openvins": aligned},
        visual_path,
        {"openvins": internal},
        output,
        aligned_paths={"openvins": internal / "openvins_camera_aligned.csv"},
    )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    openvins_path = _table_path(args.openvins.resolve(), OPENVINS_FILE)
    visual_path = _table_path(args.visual.resolve(), VISUAL_FILE)
    output = args.out.resolve()
    try:
        if output in {openvins_path.parent, visual_path.parent}:
            raise TrajectoryDataError(
                "--out must be separate from the OpenVINS and visual trajectory directories"
            )
        openvins_frame = trajectory_coordinate_frame(openvins_path)
        visual_frame = trajectory_coordinate_frame(visual_path)
        if openvins_frame != visual_frame or openvins_frame not in (None, RECORDED_FORMAT):
            raise TrajectoryDataError(
                "OpenVINS and visual trajectories must share a reference-camera schema "
                f"or {RECORDED_FORMAT}"
            )
        openvins = read_trajectory(openvins_path)
        visual = read_trajectory(visual_path)
        dataset = _dataset_for(visual_path, args.dataset)
        world_metadata = (
            _shared_world(openvins_path, visual_path, visual, dataset)
            if openvins_frame == RECORDED_FORMAT
            else None
        )
        pairs = match_by_time(
            visual,
            openvins,
            max_gap_ns=round(args.max_pair_gap_ms * 1_000_000),
        )
        transform = rigid_alignment(pairs)
        aligned = apply_alignment(openvins, transform)
        output.mkdir(parents=True, exist_ok=True)
        declared = RECORDED_FORMAT if world_metadata is not None else None
        fit_dir = output / "internal" if declared is None else output
        fit_dir.mkdir(parents=True, exist_ok=True)
        aligned_path = fit_dir / "openvins_camera_aligned.csv"
        aligned_tum = fit_dir / "openvins_camera_aligned.tum"
        matches_path = fit_dir / "time_matches.csv"
        write_trajectory(aligned_path, aligned, coordinate_frame=declared)
        write_tum(aligned_tum, aligned, min(point.timestamp_ns for point in visual))
        errors = _write_matches(
            matches_path,
            pairs,
            transform.rotation,
            transform.translation,
            world=declared is not None,
        )
        if declared is None:
            # Keep the historical comparison filenames as a read adapter.
            # They repeat the reference-camera fit and are not the public world product.
            write_trajectory(output / "openvins_camera_aligned.csv", aligned)
            write_tum(
                output / "openvins_camera_aligned.tum",
                aligned,
                min(point.timestamp_ns for point in visual),
            )
            _write_matches(
                output / "time_matches.csv",
                pairs,
                transform.rotation,
                transform.translation,
                world=False,
            )
        aligned_by_time = {point.timestamp_ns: point for point in aligned}
        aligned_pair_positions = [
            aligned_by_time[pair.openvins.timestamp_ns].position_m for pair in pairs
        ]
        paired_openvins_path = float(
            sum(
                np.linalg.norm(right - left)
                for left, right in zip(
                    aligned_pair_positions[:-1],
                    aligned_pair_positions[1:],
                    strict=True,
                )
            )
        )
        summary = {
            "format": "grassvio-trajectory-comparison-v1",
            "openvins": str(openvins_path),
            "visual": str(visual_path),
            "openvins_points": len(openvins),
            "visual_points": len(visual),
            "time_pairs": len(pairs),
            "max_pair_gap_ns": round(args.max_pair_gap_ms * 1_000_000),
            "alignment": "rigid_se3_no_scale_whole_sequence",
            "rotation": transform.rotation.tolist(),
            "translation_m": transform.translation.tolist(),
            "position_rmse_m": transform.position_rmse_m,
            "position_error_median_m": float(np.median(errors)),
            "position_error_max_m": float(np.max(errors)),
            "overlap_start_ns": pairs[0].visual.timestamp_ns,
            "overlap_end_ns": pairs[-1].visual.timestamp_ns,
            "visual_full_path_length_m": _path_length(visual),
            "openvins_aligned_full_path_length_m": _path_length(aligned),
            "paired_visual_path_length_m": _paired_path_length(pairs, openvins=False),
            "paired_openvins_path_length_m": paired_openvins_path,
            "aligned_openvins": str(aligned_path),
            "aligned_openvins_tum": str(aligned_tum),
            "time_matches": str(matches_path),
            "fit_basis": (
                RECORDED_FORMAT if declared is not None else "visual reference camera"
            ),
            "note": (
                "The overlap begins at the first OpenVINS pose. The whole-overlap rigid "
                "alignment is a visualization and consistency diagnostic, not an "
                "independent trajectory accuracy metric."
            ),
        }
        if declared is not None and world_metadata is not None:
            write_trajectory(
                output / "visual_grassvio_world.csv",
                visual,
                coordinate_frame=RECORDED_FORMAT,
            )
            write_trajectory(
                output / "openvins_grassvio_world.csv",
                aligned,
                coordinate_frame=RECORDED_FORMAT,
            )
            world_matches = output / "openvins_time_matches_grassvio_world.csv"
            _write_matches(
                world_matches,
                pairs,
                transform.rotation,
                transform.translation,
                world=True,
            )
            published = dict(world_metadata)
            published["comparison_alignment"] = "rigid_se3_no_scale_whole_sequence"
            published["source_to_world"] = "inputs were already in this GrassVIO world"
            (output / "world_frame.json").write_text(
                json.dumps(published, indent=2) + "\n",
                encoding="utf-8",
            )
            summary["coordinate_frame"] = RECORDED_FORMAT
            summary["public_visual"] = str(output / "visual_grassvio_world.csv")
            summary["public_openvins"] = str(output / "openvins_grassvio_world.csv")
            summary["public_time_matches"] = str(world_matches)
            summary["world_frame"] = str(output / "world_frame.json")
        elif dataset is not None:
            _register_legacy(dataset, visual, aligned, visual_path, fit_dir, output)
            summary["coordinate_frame"] = RECORDED_FORMAT
            summary["public_visual"] = str(output / "visual_grassvio_world.csv")
            summary["public_openvins"] = str(output / "openvins_grassvio_world.csv")
            summary["public_time_matches"] = str(
                output / "openvins_time_matches_grassvio_world.csv"
            )
            summary["world_frame"] = str(output / "world_frame.json")
            summary["legacy_fit"] = str(fit_dir)
        else:
            summary["coordinate_frame"] = None
            summary["public_world"] = None
            summary["world_blocker"] = (
                "no recording anchor: pass --dataset or a visual directory whose "
                "trajectory_metadata.json names source_extract"
            )
        (output / "alignment_summary.json").write_text(
            json.dumps(summary, indent=2) + "\n",
            encoding="utf-8",
        )
    except (TrajectoryAlignmentError, TrajectoryDataError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"time pairs: {len(pairs)}")
    print(f"position RMSE: {transform.position_rmse_m:.6f} m")
    print(f"aligned OpenVINS trajectory: {aligned_path}")
    return 0


def _write_matches(
    path: Path,
    pairs: Sequence[TimedPair],
    rotation: np.ndarray,
    translation: np.ndarray,
    *,
    world: bool = False,
) -> np.ndarray:
    errors: list[float] = []
    suffix = "_world" if world else ""
    header = [
        "visual_timestamp_ns",
        "openvins_timestamp_ns",
        "delta_ns",
        *(f"visual{suffix}_{axis}_m" for axis in "xyz"),
        *(f"openvins{suffix}_{axis}_m" for axis in "xyz"),
        *(f"aligned_openvins{suffix}_{axis}_m" for axis in "xyz"),
        "position_error_m",
    ]
    if world:
        header.append("coordinate_frame")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for pair in pairs:
            aligned = rotation @ pair.openvins.position_m + translation
            error = float(np.linalg.norm(aligned - pair.visual.position_m))
            if not math.isfinite(error):
                raise TrajectoryAlignmentError("comparison produced a non-finite error")
            errors.append(error)
            row = [
                pair.visual.timestamp_ns,
                pair.openvins.timestamp_ns,
                pair.delta_ns,
                *(format(float(value), ".17g") for value in pair.visual.position_m),
                *(format(float(value), ".17g") for value in pair.openvins.position_m),
                *(format(float(value), ".17g") for value in aligned),
                format(error, ".17g"),
            ]
            if world:
                row.append(RECORDED_FORMAT)
            writer.writerow(row)
    return np.asarray(errors, dtype=np.float64)


if __name__ == "__main__":
    raise SystemExit(main())
