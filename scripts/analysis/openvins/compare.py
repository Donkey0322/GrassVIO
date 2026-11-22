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

import numpy as np

from channels.trajectory.alignment import (
    TimedPair,
    TrajectoryAlignmentError,
    apply_alignment,
    match_by_time,
    rigid_alignment,
)
from channels.trajectory.io import TrajectoryDataError, read_trajectory, write_trajectory, write_tum
from channels.trajectory.types import TrajectoryPoint
from extract.repo import repo_root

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


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    openvins_path = _table_path(args.openvins.resolve(), OPENVINS_FILE)
    visual_path = _table_path(args.visual.resolve(), VISUAL_FILE)
    output = args.out.resolve()
    try:
        openvins = read_trajectory(openvins_path)
        visual = read_trajectory(visual_path)
        pairs = match_by_time(
            visual,
            openvins,
            max_gap_ns=round(args.max_pair_gap_ms * 1_000_000),
        )
        transform = rigid_alignment(pairs)
        aligned = apply_alignment(openvins, transform)
        output.mkdir(parents=True, exist_ok=True)
        aligned_path = output / "openvins_camera_aligned.csv"
        aligned_tum = output / "openvins_camera_aligned.tum"
        matches_path = output / "time_matches.csv"
        write_trajectory(aligned_path, aligned)
        write_tum(aligned_tum, aligned, min(point.timestamp_ns for point in visual))
        errors = _write_matches(matches_path, pairs, transform.rotation, transform.translation)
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
            "note": (
                "The overlap begins at the first OpenVINS pose. The whole-overlap rigid "
                "alignment is a visualization and consistency diagnostic, not an "
                "independent trajectory accuracy metric."
            ),
        }
        (output / "alignment_summary.json").write_text(
            json.dumps(summary, indent=2) + "\n",
            encoding="utf-8",
        )
    except (TrajectoryAlignmentError, TrajectoryDataError) as error:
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
) -> np.ndarray:
    errors: list[float] = []
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            (
                "visual_timestamp_ns",
                "openvins_timestamp_ns",
                "delta_ns",
                "visual_x_m",
                "visual_y_m",
                "visual_z_m",
                "openvins_x_m",
                "openvins_y_m",
                "openvins_z_m",
                "aligned_openvins_x_m",
                "aligned_openvins_y_m",
                "aligned_openvins_z_m",
                "position_error_m",
            )
        )
        for pair in pairs:
            aligned = rotation @ pair.openvins.position_m + translation
            error = float(np.linalg.norm(aligned - pair.visual.position_m))
            if not math.isfinite(error):
                raise TrajectoryAlignmentError("comparison produced a non-finite error")
            errors.append(error)
            writer.writerow(
                (
                    pair.visual.timestamp_ns,
                    pair.openvins.timestamp_ns,
                    pair.delta_ns,
                    *(format(float(value), ".17g") for value in pair.visual.position_m),
                    *(format(float(value), ".17g") for value in pair.openvins.position_m),
                    *(format(float(value), ".17g") for value in aligned),
                    format(error, ".17g"),
                )
            )
    return np.asarray(errors, dtype=np.float64)


if __name__ == "__main__":
    raise SystemExit(main())
