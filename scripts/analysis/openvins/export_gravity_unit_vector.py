"""Export the GrassVIO gravity unit vector used by each recording.

GrassVIO reports gravity in IMU axes at the first RGB frame used by the
alignment. This command propagates that constant physical direction to the
``common_anchor_frame`` used by the component CSV files, rotates it into the
RGB camera axes at that anchor, and writes one normalized gravity vector per
recording.

The output preserves GrassVIO's fitted gravity sign convention. Gravity alone
does not determine yaw; it only supplies the roll/pitch reference.
"""

# NumPy reductions have partial type information.
# pyright: reportUnknownArgumentType=false, reportUnknownMemberType=false

from __future__ import annotations

import argparse
import csv
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from channels.calibration import IMU_TO_COLOR
from channels.imu.alignment.fit import GRAVITY_MAGNITUDE
from channels.imu.io import load_imu_csv
from channels.imu.strapdown import trapezoid_rotation
from extract.frames import read_frames
from extract.repo import repo_root
from scripts.analysis.openvins.export_component_csvs import (
    DEFAULT_RECORDING_PREFIX,
    RAW_TRANSLATION_TEMPLATE,
)

OUTPUT_FILENAME = "gravity_unit_vector.csv"
COORDINATE_FRAME = "rgb_camera_at_common_anchor"
FIELDS = (
    "recording",
    "frame",
    "timestamp_ns",
    "coordinate_frame",
    "fit_start_frame",
    "fit_start_timestamp_ns",
    "gravity_unit_x",
    "gravity_unit_y",
    "gravity_unit_z",
)
NORM_TOLERANCE_M_S2 = 0.05


@dataclass(frozen=True)
class AlignmentGravity:
    """Gravity and gyro bias reported by one GrassVIO alignment."""

    gravity_imu_m_s2: np.ndarray
    gyro_bias_rad_s: np.ndarray


@dataclass(frozen=True)
class GravityUnitVector:
    """Normalized gravity in the RGB anchor frame."""

    recording: str
    anchor_frame: int
    anchor_timestamp_ns: int
    fit_start_frame: int
    fit_start_timestamp_ns: int
    unit_vector: np.ndarray


def _parse_vector(text: str) -> np.ndarray:
    values = np.asarray([float(item.strip()) for item in text.split(",")], dtype=np.float64)
    if values.shape != (3,) or not np.all(np.isfinite(values)):
        raise ValueError(f"expected a finite three-element vector, got {text!r}")
    return values


def read_alignment_gravity(path: Path) -> AlignmentGravity:
    """Read ``gravity_imu_m_s2`` and ``gyro_bias_rad_s`` from ``alignment.txt``."""
    if not path.is_file():
        raise FileNotFoundError(f"GrassVIO alignment note does not exist: {path}")
    values: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        key, separator, value = line.partition(":")
        if separator:
            values[key.strip()] = value.strip()
    missing = [
        key for key in ("gravity_imu_m_s2", "gyro_bias_rad_s") if key not in values
    ]
    if missing:
        raise ValueError(f"{path} is missing: {', '.join(missing)}")
    gravity = _parse_vector(values["gravity_imu_m_s2"])
    norm = float(np.linalg.norm(gravity))
    if abs(norm - GRAVITY_MAGNITUDE) > NORM_TOLERANCE_M_S2:
        raise ValueError(f"{path} gravity norm is {norm:.6f}, not {GRAVITY_MAGNITUDE}")
    return AlignmentGravity(
        gravity_imu_m_s2=gravity,
        gyro_bias_rad_s=_parse_vector(values["gyro_bias_rad_s"]),
    )


def read_component_anchor(dataset: Path) -> tuple[int, int]:
    """Read and validate the common anchor from a generated component CSV."""
    path = dataset / RAW_TRANSLATION_TEMPLATE.format(axis="x")
    if not path.is_file():
        raise FileNotFoundError(f"component table does not exist: {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        row = next(csv.DictReader(handle), None)
    if row is None:
        raise ValueError(f"component table is empty: {path}")
    try:
        frame = int(row["common_anchor_frame"])
        timestamp_ns = int(row["common_anchor_timestamp_ns"])
    except (KeyError, ValueError) as error:
        raise ValueError(f"{path} has no valid common anchor columns") from error
    return frame, timestamp_ns


def gravity_in_color_anchor(
    gravity_imu_start: np.ndarray,
    gyro_stamps_ns: np.ndarray,
    gyro_rate_rad_s: np.ndarray,
    gyro_bias_rad_s: np.ndarray,
    start_timestamp_ns: int,
    anchor_timestamp_ns: int,
) -> np.ndarray:
    """Rotate fitted gravity from fit-start IMU axes into RGB anchor axes."""
    gravity = np.asarray(gravity_imu_start, dtype=np.float64).reshape(3)
    orientation_start_to_anchor = trapezoid_rotation(
        np.asarray(gyro_stamps_ns, dtype=np.float64),
        np.asarray(gyro_rate_rad_s, dtype=np.float64) - gyro_bias_rad_s,
        float(start_timestamp_ns),
        float(anchor_timestamp_ns),
    )
    gravity_imu_anchor = orientation_start_to_anchor.T @ gravity
    gravity_color_anchor = (
        np.asarray(IMU_TO_COLOR, dtype=np.float64)[:3, :3] @ gravity_imu_anchor
    )
    norm = float(np.linalg.norm(gravity_color_anchor))
    if not math.isfinite(norm) or norm < 1e-12:
        raise ValueError("gravity vector became non-finite or zero")
    return gravity_color_anchor / norm


def extract_recording(
    dataset: Path,
    alignment_path: Path,
) -> GravityUnitVector:
    """Extract one recording's normalized gravity in its RGB component frame."""
    frames = read_frames(dataset / "rgb_timestamps.csv")
    by_index = {frame.index: frame for frame in frames}
    anchor_frame, anchor_timestamp_ns = read_component_anchor(dataset)
    anchor = by_index.get(anchor_frame)
    if anchor is None:
        raise ValueError(f"{dataset.name} does not contain frame {anchor_frame}")
    if anchor.global_timestamp_ns != anchor_timestamp_ns:
        raise ValueError(
            f"{dataset.name} anchor timestamp {anchor_timestamp_ns} does not match "
            f"frame {anchor_frame}: {anchor.global_timestamp_ns}"
        )

    alignment = read_alignment_gravity(alignment_path)
    gyro = load_imu_csv(dataset / "gyro.csv", "gyro")
    stamps = np.asarray([reading["timestamp_ns"] for reading in gyro], dtype=np.int64)
    rates = np.asarray(
        [reading["angular_velocity"] for reading in gyro],
        dtype=np.float64,
    ).reshape(-1, 3)
    start = frames[0]
    unit_vector = gravity_in_color_anchor(
        alignment.gravity_imu_m_s2,
        stamps,
        rates,
        alignment.gyro_bias_rad_s,
        start.global_timestamp_ns,
        anchor_timestamp_ns,
    )
    return GravityUnitVector(
        recording=dataset.name,
        anchor_frame=anchor_frame,
        anchor_timestamp_ns=anchor_timestamp_ns,
        fit_start_frame=start.index,
        fit_start_timestamp_ns=start.global_timestamp_ns,
        unit_vector=unit_vector,
    )


def write_gravity_unit_vector(path: Path, value: GravityUnitVector) -> None:
    """Write one deterministic one-row gravity vector CSV."""
    partial = path.with_suffix(".csv.partial")
    with partial.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(FIELDS)
        writer.writerow(
            (
                value.recording,
                value.anchor_frame,
                value.anchor_timestamp_ns,
                COORDINATE_FRAME,
                value.fit_start_frame,
                value.fit_start_timestamp_ns,
                *(format(float(item), ".17g") for item in value.unit_vector),
            )
        )
    partial.replace(path)


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=repo_root() / "dataset",
        help="Directory containing extracted recordings and component CSV files",
    )
    parser.add_argument(
        "--alignment-root",
        type=Path,
        default=repo_root() / "out" / "analysis" / "visual_inertial" / "alignment",
        help="Directory containing <recording>/alignment.txt",
    )
    parser.add_argument(
        "--recording-prefix",
        default=DEFAULT_RECORDING_PREFIX,
        help="Select recording folders starting with this text",
    )
    parser.add_argument(
        "--recording",
        action="append",
        default=None,
        help="Export only this recording folder name; repeatable",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    dataset_root = args.dataset_root.resolve()
    alignment_root = args.alignment_root.resolve()
    names = args.recording or sorted(
        path.name
        for path in dataset_root.iterdir()
        if path.is_dir() and path.name.startswith(args.recording_prefix)
    )
    if not names:
        print(f"error: no recordings match {args.recording_prefix}", file=sys.stderr)
        return 2
    try:
        for name in names:
            dataset = dataset_root / name
            if not dataset.is_dir():
                raise FileNotFoundError(f"recording directory does not exist: {dataset}")
            alignment_path = alignment_root / name / "alignment.txt"
            value = extract_recording(dataset, alignment_path)
            output = dataset / OUTPUT_FILENAME
            write_gravity_unit_vector(output, value)
            x, y, z = (float(item) for item in value.unit_vector)
            print(
                f"{name}: frame {value.anchor_frame}, "
                f"gravity_unit=({x:.9f}, {y:.9f}, {z:.9f})"
            )
    except (FileNotFoundError, OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
