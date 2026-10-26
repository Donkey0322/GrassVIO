"""Command-line entry: estimate inter-frame motion for an extracted dataset."""

from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass
from pathlib import Path

from .errors import ImuError
from .io import load_frame_timestamps, load_imu_csv
from .registry import METHODS, imu_motion_method
from .types import ImuMotionResult

R10_FIELDS = [f"r10_{row}{col}" for row in range(3) for col in range(3)]
T10_FIELDS = ["t10_x", "t10_y", "t10_z"]
FIELD_NAMES = [
    "pair_index",
    "t0_ns",
    "t1_ns",
    *R10_FIELDS,
    *T10_FIELDS,
    "duration_s",
    "gyro_samples",
    "accel_samples",
]


@dataclass(frozen=True)
class MotionArgs:
    dataset: Path
    method: str
    out: Path


def estimate_pairs(
    dataset: Path,
    method_name: str,
) -> list[tuple[tuple[int, int], ImuMotionResult]]:
    gyro = load_imu_csv(dataset / "gyro.csv", "gyro")
    accel = load_imu_csv(dataset / "accel.csv", "accel")
    stamps = load_frame_timestamps(dataset / "rgb_timestamps.csv")
    if len(stamps) < 2:
        raise ImuError("rgb_timestamps.csv must contain at least two frames")
    method = imu_motion_method(method_name)
    estimates: list[tuple[tuple[int, int], ImuMotionResult]] = []
    for t0, t1 in zip(stamps, stamps[1:]):
        estimates.append(((t0, t1), method.estimate(gyro, accel, t0, t1)))
    return estimates


def _row(index: int, t0_ns: int, t1_ns: int, result: ImuMotionResult) -> dict[str, object]:
    r10 = result["r10"]
    t10 = result["t10"]
    row: dict[str, object] = {"pair_index": index, "t0_ns": t0_ns, "t1_ns": t1_ns}
    for r in range(3):
        for c in range(3):
            row[f"r10_{r}{c}"] = r10[r][c]
    row["t10_x"] = t10[0]
    row["t10_y"] = t10[1]
    row["t10_z"] = t10[2]
    row["duration_s"] = result["duration_s"]
    row["gyro_samples"] = result["gyro_samples"]
    row["accel_samples"] = result["accel_samples"]
    return row


def write_csv(path: Path, estimates: list[tuple[tuple[int, int], ImuMotionResult]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELD_NAMES)
        writer.writeheader()
        for index, ((t0, t1), result) in enumerate(estimates):
            writer.writerow(_row(index, t0, t1, result))


def parse_args(argv: list[str]) -> MotionArgs:
    parser = argparse.ArgumentParser(
        description="Estimate per-frame-pair IMU motion from an extracted dataset."
    )
    parser.add_argument("dataset", type=Path, help="Extracted dataset directory")
    parser.add_argument(
        "--method",
        default="basic",
        choices=sorted(METHODS),
        help="IMU motion method (default: basic).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("imu_motion.csv"),
        help="Output CSV (default: imu_motion.csv)",
    )
    namespace = parser.parse_args(argv)
    dataset = namespace.dataset
    method = namespace.method
    out = namespace.out
    if not isinstance(dataset, Path) or not isinstance(method, str) or not isinstance(out, Path):
        raise ImuError("invalid command-line arguments")
    return MotionArgs(dataset, method, out)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    try:
        estimates = estimate_pairs(args.dataset, args.method)
    except (ImuError, FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    write_csv(args.out, estimates)
    print(f"method: {args.method}")
    print(f"frame pairs: {len(estimates)}")
    print(f"wrote: {args.out}")
    return 0

