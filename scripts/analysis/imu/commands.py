"""Command lines for per-pair Basic IMU motion and the continuous trajectory.

``python -m scripts.analysis.imu.estimate`` stays the older motion command in ``imu.main``.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections.abc import Sequence
from pathlib import Path

from channels.rgbd.method.errors import FeatureError
from channels.rgbd.pose.pnp import format_float64
from channels.rgbd.trajectory.odometry import camera_center, read_frames
from extract.recording import REPO, extract_ids, require_extract
from scripts.analysis.imu.estimate import estimate_pairs, write_csv
from scripts.analysis.support.segments import SegmentRow, read_segments, reference_policy
from scripts.analysis.visual_inertial.carried import continuous_state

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
            "Continuous IMU orientation, and position when a reviewed stationary start exists. "
            "Without that start the position column is unavailable and the reason is written. "
            "Rotation is still written for the timestamps the gyro covers."
        )
    )
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--bag", action="append", default=None)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--input", type=Path, default=None)
    parser.add_argument("dataset", nargs="?", type=Path)
    parser.add_argument("--source", type=Path, default=REPO / "out" / "extract")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument(
        "--labels", type=Path, default=REPO / "data" / "recording_labels" / "segments.csv"
    )
    parser.add_argument("--start-frame", type=int, default=None)
    parser.add_argument("--end-frame", type=int, default=None)
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    try:
        segments = read_segments(args.labels)
    except FeatureError as exc:
        return _fail(str(exc))
    if args.list:
        names = extract_ids(args.source)
        if not names:
            print(f"No extracts in {args.source}")
            return 0
        for name in names:
            policy = reference_policy(segments, name, 0)
            state = "position available" if policy.translation else "position unavailable"
            print(f"{name}  {state}")
        print(f"Labels: {args.labels}")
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
            table = write_trajectory(dataset, segments, output, args.start_frame, args.end_frame)
        except FeatureError as exc:
            return _fail(str(exc))
        print(f"wrote: {table}")
    return 0


def write_trajectory(
    dataset: Path,
    segments: Sequence[SegmentRow],
    output: Path,
    start_frame: int | None,
    end_frame: int | None,
) -> Path:
    frames = read_frames(dataset / "rgb_timestamps.csv")
    if start_frame is not None and end_frame is not None:
        frames = [frame for frame in frames if start_frame <= frame.index <= end_frame]
    if len(frames) < 2:
        raise FeatureError(f"{dataset.name} needs at least two RGB frames")
    policy = reference_policy(segments, dataset.name, frames[0].index)
    rotations, poses, coverage = continuous_state(dataset, frames, segments)
    output.mkdir(parents=True, exist_ok=True)
    path = output / "trajectory.csv"
    fields = (
        "frame",
        "timestamp_ns",
        "rotation",
        *(f"r{row}{column}" for row in range(3) for column in range(3)),
        "position",
        "x_m",
        "y_m",
        "z_m",
        "position_reason",
        "assumption",
    )
    position_state = "available" if poses is not None else "unavailable"
    reason = policy.translation_reason
    if coverage and poses is None:
        reason = f"{reason} {coverage}".strip()
    assumption = (
        "Continuous integration. Gyro bias and gravity come from a reviewed stationary "
        "interval when one exists; otherwise the bias is zero and position is not integrated. "
        "The per-pair Basic method is a separate output."
    )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for frame in frames:
            stamp = frame.global_timestamp_ns
            row = {name: "" for name in fields}
            row["frame"] = str(frame.index)
            row["timestamp_ns"] = str(stamp)
            row["position"] = position_state
            row["position_reason"] = "" if poses is not None else reason
            row["assumption"] = assumption
            rotation = None if rotations is None else rotations.get(stamp)
            if rotation is not None:
                row["rotation"] = "available"
                for r in range(3):
                    for c in range(3):
                        row[f"r{r}{c}"] = format_float64(float(rotation[r, c]))
            else:
                row["rotation"] = "unavailable"
            if poses is not None and stamp in poses:
                center = camera_center(poses[stamp].rotation, poses[stamp].translation)
                row["x_m"] = format_float64(float(center[0]))
                row["y_m"] = format_float64(float(center[1]))
                row["z_m"] = format_float64(float(center[2]))
            writer.writerow(row)
    note = output / "assumptions.txt"
    lines = [
        assumption,
        f"position: {position_state}",
        policy.gyro_reason,
        policy.translation_reason,
    ]
    if coverage:
        lines.append(coverage)
    note.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"position: {position_state}")
    if poses is None:
        print(f"position reason: {reason}")
    return path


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
