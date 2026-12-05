"""Command lines for per-pair Basic IMU motion and the continuous trajectory.

``python -m scripts.analysis.imu.estimate`` stays the older motion command in ``imu.main``.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from channels.rgbd.method.errors import FeatureError
from channels.rgbd.pose.pnp import format_float64
from channels.rgbd.trajectory.odometry import read_frames
from extract.recording import REPO, extract_ids, require_extract
from scripts.analysis.imu.estimate import estimate_pairs, write_csv
from scripts.analysis.visual_inertial.align import (
    ALIGNED_LEGEND,
    ALIGNED_NOTE,
    ensure_alignment,
    imu_chain,
)

PAIR_NOTE = (
    "Basic IMU motion for consecutive frame pairs. "
    "Velocity starts at zero for the recording and carries across pairs, "
    "with zero-velocity updates when Basic detects a static interval."
)


def pair_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=PAIR_NOTE)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--bag", action="append", default=None)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--input", type=Path, default=None)
    parser.add_argument("dataset", nargs="?", type=Path)
    parser.add_argument("--source", type=Path, default=REPO / "out" / "extract")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    if args.list:
        _print_names(extract_ids(args.source), args.source)
        return 0
    try:
        datasets = _datasets(args.dataset or args.input, args.bag, args.all, args.source)
    except (FileNotFoundError, ValueError) as exc:
        return _fail(str(exc))
    if not datasets:
        print(
            "No recording selected. Use --list, --bag ID, --all, or --input DIR.",
            file=sys.stderr,
        )
        return 2
    for dataset in datasets:
        output = _one_out(
            args.out, dataset, len(datasets), REPO / "out" / "analysis" / "imu" / "pairs"
        )
        output.mkdir(parents=True, exist_ok=True)
        table = output / "imu_motion.csv"
        try:
            estimates = estimate_pairs(dataset, "basic")
        except (OSError, ValueError) as exc:
            return _fail(str(exc))
        write_csv(table, estimates)
        (output / "assumptions.txt").write_text(PAIR_NOTE + "\n", encoding="utf-8")
        print("method: basic")
        print(f"assumption: {PAIR_NOTE}")
        print(f"frame pairs: {len(estimates)}")
        print(f"wrote: {table}")
    return 0


def trajectory_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "IMU trajectory from the whole-sequence SIFT visual-inertial alignment. "
            "The fit uses every RGB frame. --start-frame and --end-frame only crop "
            "the written rows, in the same coordinate frame."
        )
    )
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--bag", action="append", default=None)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--input", type=Path, default=None)
    parser.add_argument("dataset", nargs="?", type=Path)
    parser.add_argument("--source", type=Path, default=REPO / "out" / "extract")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--start-frame", type=int, default=None)
    parser.add_argument("--end-frame", type=int, default=None)
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    if args.list:
        _print_names(extract_ids(args.source), args.source)
        return 0
    if (args.start_frame is None) != (args.end_frame is None):
        return _fail("Pass both --start-frame and --end-frame, or neither.")
    try:
        datasets = _datasets(args.dataset or args.input, args.bag, args.all, args.source)
    except (FileNotFoundError, ValueError) as exc:
        return _fail(str(exc))
    if not datasets:
        print(
            "No recording selected. Use --list, --bag ID, --all, or --input DIR.",
            file=sys.stderr,
        )
        return 2
    for dataset in datasets:
        output = _one_out(
            args.out, dataset, len(datasets), REPO / "out" / "analysis" / "imu" / "trajectory"
        )
        try:
            table = write_trajectory(dataset, output, args.start_frame, args.end_frame)
        except FeatureError as exc:
            return _fail(str(exc))
        print(f"wrote: {table}")
    return 0


def write_trajectory(
    dataset: Path,
    output: Path,
    start_frame: int | None,
    end_frame: int | None,
) -> Path:
    """Write the aligned IMU trajectory. The fit always covers the whole recording."""
    frames = read_frames(dataset / "rgb_timestamps.csv")
    if start_frame is not None and end_frame is not None:
        frames = [frame for frame in frames if start_frame <= frame.index <= end_frame]
    if len(frames) < 2:
        raise FeatureError(f"{dataset.name} needs at least two RGB frames")
    table = ensure_alignment(dataset)
    origin, poses = imu_chain(table)
    by_frame = {pose.frame: pose for pose in poses}
    for frame in frames:
        pose = by_frame.get(frame.index)
        if pose is not None and pose.timestamp_ns != frame.global_timestamp_ns:
            raise FeatureError(
                f"{dataset.name} frame {frame.index} timestamp {frame.global_timestamp_ns} "
                f"does not match the aligned pose timestamp {pose.timestamp_ns}."
            )
    coordinate = f"color camera of frame {origin}"
    from scripts.analysis.trajectory_world import export_table, source_frame

    transform, metadata = source_frame(
        dataset, {pose.frame: (pose.timestamp_ns, pose.center_m, pose.rotation.T) for pose in poses}
    )
    path = output / "internal/trajectory_reference_camera.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = (
        "frame",
        "timestamp_ns",
        "rotation",
        *(f"r{row}{column}" for row in range(3) for column in range(3)),
        "position",
        "x_m",
        "y_m",
        "z_m",
        "coordinate_frame",
        "legend",
        "position_reason",
    )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for frame in frames:
            row = {name: "" for name in fields}
            row["frame"] = str(frame.index)
            row["timestamp_ns"] = str(frame.global_timestamp_ns)
            row["coordinate_frame"] = coordinate
            row["legend"] = ALIGNED_LEGEND
            pose = by_frame.get(frame.index)
            if pose is None:
                row["rotation"] = "unavailable"
                row["position"] = "unavailable"
                if frame.index < origin:
                    row["position_reason"] = (
                        f"Frame {frame.index} is before the alignment origin, frame {origin}."
                    )
                else:
                    row["position_reason"] = (
                        "The aligned IMU chain does not include this frame. "
                        "A missing pose ends the chain, and the gap is left blank."
                    )
            else:
                row["rotation"] = "available"
                row["position"] = "available"
                for r in range(3):
                    for c in range(3):
                        row[f"r{r}{c}"] = format_float64(float(pose.rotation[r, c]))
                row["x_m"] = format_float64(float(pose.center_m[0]))
                row["y_m"] = format_float64(float(pose.center_m[1]))
                row["z_m"] = format_float64(float(pose.center_m[2]))
            writer.writerow(row)
    result = output / "trajectory.csv"
    metadata["validation"] = export_table(
        path,
        result,
        transform,
        metadata,
        series_column="legend",
        rotations=True,
    )
    metadata["source_trajectory"] = path.relative_to(output).as_posix()
    (output / "world_frame.json").write_text(json.dumps(metadata, indent=2) + "\n")
    note = output / "assumptions.txt"
    kept = sum(frame.index in by_frame for frame in frames)
    note.write_text(
        "\n".join(
            [
                f"legend: {ALIGNED_LEGEND}",
                f"coordinate_frame: {metadata['format']}",
                f"alignment: {table.directory / 'aligned_pairs.csv'}",
                f"rows: {len(frames)}",
                f"posed_rows: {kept}",
                ALIGNED_NOTE,
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"coordinate frame: {coordinate}")
    print(f"legend: {ALIGNED_LEGEND}")
    print(f"posed rows: {kept}/{len(frames)}")
    return result


def _print_names(names: list[str], source: Path) -> None:
    if not names:
        print(f"No extracts in {source}")
        return
    for name in names:
        print(name)


def _datasets(
    given: Path | None,
    bags: list[str] | None,
    run_all: bool,
    source: Path,
) -> list[Path]:
    if run_all and (bags or given is not None):
        raise ValueError("Use either --all or one recording.")
    if given is not None:
        if not (given / "rgb_timestamps.csv").is_file():
            raise FileNotFoundError(f"No RGB timestamps in {given}")
        return [given]
    if run_all:
        names = extract_ids(source)
        if not names:
            raise FileNotFoundError(f"No extracts in {source}")
        return [source / name for name in names]
    if not bags:
        return []
    return [require_extract(source, name) for name in bags]


def _one_out(explicit: Path | None, dataset: Path, count: int, default_root: Path) -> Path:
    if explicit is None:
        return default_root / dataset.name
    if count > 1:
        return explicit / dataset.name
    return explicit


def _fail(message: str) -> int:
    print(f"error: {message}", file=sys.stderr)
    return 2
