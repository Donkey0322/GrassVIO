"""Export the GrassVIO gravity unit vector used by each recording.

This command estimates gravity from the vector mean of all accelerometer
samples in a detected resting period, propagates that constant physical
direction to the ``common_anchor_frame`` used by the component CSV files,
rotates it into the RGB camera axes at that anchor, and writes one normalized
gravity vector per recording.

The output preserves GrassVIO's fitted gravity sign convention. Gravity alone
does not determine yaw; it only supplies the roll/pitch reference.
"""

# NumPy reductions have partial type information.
# pyright: reportUnknownArgumentType=false, reportUnknownMemberType=false

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from channels.calibration import IMU_TO_COLOR
from channels.imu.alignment.fit import GRAVITY_MAGNITUDE
from channels.imu.io import load_imu_csv
from channels.imu.strapdown import RestPeriod, rest_at, rest_periods, trapezoid_rotation
from extract.frames import read_frames
from extract.repo import repo_root
from scripts.analysis.openvins.export_component_csvs import (
    ANCHOR_FILE,
    ANCHOR_FORMAT,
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
    "rest_start_timestamp_ns",
    "rest_end_timestamp_ns",
    "rest_center_timestamp_ns",
    "rest_duration_s",
    "rest_samples",
    "rest_selection",
    "gravity_unit_x",
    "gravity_unit_y",
    "gravity_unit_z",
    "gyro_bias_source",
)
NORM_TOLERANCE_M_S2 = 0.05


@dataclass(frozen=True)
class AlignmentGravity:
    """Gravity and gyro bias reported by one GrassVIO alignment."""

    gravity_imu_m_s2: np.ndarray
    gyro_bias_rad_s: np.ndarray


@dataclass(frozen=True)
class RestMean:
    """Averaged specific force over one detected resting period."""

    period: RestPeriod
    sample_count: int
    mean_force_imu_m_s2: np.ndarray
    selection: str


@dataclass(frozen=True)
class GravityUnitVector:
    """Normalized gravity in the RGB anchor frame."""

    recording: str
    anchor_frame: int
    anchor_timestamp_ns: int
    fit_start_frame: int
    fit_start_timestamp_ns: int
    rest_period: RestPeriod
    rest_center_timestamp_ns: int
    rest_sample_count: int
    rest_selection: str
    unit_vector: np.ndarray
    gyro_bias_source: str = ""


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
    missing = [key for key in ("gravity_imu_m_s2", "gyro_bias_rad_s") if key not in values]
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


def _anchor_from_component_csv(dataset: Path) -> tuple[int, int] | None:
    path = dataset / RAW_TRANSLATION_TEMPLATE.format(axis="x")
    if not path.is_file():
        return None
    with path.open(newline="", encoding="utf-8") as handle:
        row = next(csv.DictReader(handle), None)
    if row is None:
        raise ValueError(f"component table is empty: {path}")
    try:
        return int(row["common_anchor_frame"]), int(row["common_anchor_timestamp_ns"])
    except (KeyError, ValueError) as error:
        raise ValueError(f"{path} has no valid common anchor columns") from error


def read_component_anchor(dataset: Path) -> tuple[int, int]:
    """Read the common anchor from independent metadata or a legacy component CSV.

    The camera-frame gravity table keeps its own measurement definition. This
    function only identifies the shared frame and timestamp. A metadata stamp
    that disagrees with the component CSV or with ``rgb_timestamps.csv`` is rejected.
    """
    csv_anchor = _anchor_from_component_csv(dataset)
    metadata_path = dataset / ANCHOR_FILE
    if metadata_path.is_file():
        payload = json.loads(metadata_path.read_text(encoding="utf-8"))
        if payload.get("format") != ANCHOR_FORMAT:
            raise ValueError(f"{metadata_path} is not {ANCHOR_FORMAT}")
        recording = payload.get("recording")
        if recording not in (None, dataset.name):
            raise ValueError(f"{metadata_path} belongs to {recording}, not {dataset.name}")
        try:
            frame = int(payload["frame"])
            timestamp_ns = int(payload["timestamp_ns"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"{metadata_path} has no frame and timestamp") from error
        if csv_anchor is not None and csv_anchor != (frame, timestamp_ns):
            raise ValueError(f"{metadata_path} disagrees with the component CSV anchor")
    elif csv_anchor is not None:
        frame, timestamp_ns = csv_anchor
    else:
        raise FileNotFoundError(
            f"component anchor does not exist: {metadata_path} or "
            f"{dataset / RAW_TRANSLATION_TEMPLATE.format(axis='x')}"
        )
    stamps = dataset / "rgb_timestamps.csv"
    if stamps.is_file():
        match = next((item for item in read_frames(stamps) if item.index == frame), None)
        if match is None or match.global_timestamp_ns != timestamp_ns:
            found = None if match is None else match.global_timestamp_ns
            raise ValueError(
                f"{dataset.name}: anchor f{frame} timestamp {timestamp_ns} "
                f"does not match rgb_timestamps.csv ({found})"
            )
    return frame, timestamp_ns


def mean_gravity_during_rest(
    gyro_stamps_ns: np.ndarray,
    gyro_rate_rad_s: np.ndarray,
    accel_stamps_ns: np.ndarray,
    accel_force_imu_m_s2: np.ndarray,
    start_timestamp_ns: int,
    *,
    min_rest_s: float,
    fallback_min_rest_s: float,
) -> RestMean:
    """Average all accelerometer samples in the selected resting period."""
    if min_rest_s <= 0 or fallback_min_rest_s <= 0:
        raise ValueError("rest-period durations must be positive")
    periods = rest_periods(
        gyro_stamps_ns,
        gyro_rate_rad_s,
        accel_stamps_ns,
        accel_force_imu_m_s2,
        min_s=min_rest_s,
    )
    selected = rest_at(periods, start_timestamp_ns)
    selection = f"at_start_{min_rest_s:g}s"
    if selected is None and periods:
        selected = max(periods, key=lambda period: period.duration_s)
        selection = f"longest_{min_rest_s:g}s"
    if selected is None and fallback_min_rest_s < min_rest_s:
        periods = rest_periods(
            gyro_stamps_ns,
            gyro_rate_rad_s,
            accel_stamps_ns,
            accel_force_imu_m_s2,
            min_s=fallback_min_rest_s,
        )
        selected = rest_at(periods, start_timestamp_ns)
        selection = f"at_start_fallback_{fallback_min_rest_s:g}s"
        if selected is None and periods:
            selected = max(periods, key=lambda period: period.duration_s)
            selection = f"longest_fallback_{fallback_min_rest_s:g}s"
    if selected is None:
        raise ValueError("no resting period was detected for gravity extraction")

    mask = (accel_stamps_ns >= selected.start_ns) & (accel_stamps_ns <= selected.end_ns)
    samples = np.asarray(accel_force_imu_m_s2, dtype=np.float64)[mask]
    if len(samples) < 3:
        raise ValueError(
            f"resting period {selected.start_ns}..{selected.end_ns} has only "
            f"{len(samples)} accelerometer samples"
        )
    mean_force = samples.mean(axis=0)
    norm = float(np.linalg.norm(mean_force))
    if not math.isfinite(norm) or norm < 1e-6:
        raise ValueError("mean resting accelerometer vector is zero or non-finite")
    return RestMean(
        period=selected,
        sample_count=len(samples),
        mean_force_imu_m_s2=mean_force,
        selection=selection,
    )


def gravity_in_color_anchor(
    gravity_imu_start: np.ndarray,
    gyro_stamps_ns: np.ndarray,
    gyro_rate_rad_s: np.ndarray,
    gyro_bias_rad_s: np.ndarray,
    source_timestamp_ns: int,
    anchor_timestamp_ns: int,
) -> np.ndarray:
    """Rotate gravity from source IMU axes into RGB anchor axes."""
    gravity = np.asarray(gravity_imu_start, dtype=np.float64).reshape(3)
    orientation_start_to_anchor = trapezoid_rotation(
        np.asarray(gyro_stamps_ns, dtype=np.float64),
        np.asarray(gyro_rate_rad_s, dtype=np.float64) - gyro_bias_rad_s,
        float(source_timestamp_ns),
        float(anchor_timestamp_ns),
    )
    gravity_imu_anchor = orientation_start_to_anchor.T @ gravity
    gravity_color_anchor = np.asarray(IMU_TO_COLOR, dtype=np.float64)[:3, :3] @ gravity_imu_anchor
    norm = float(np.linalg.norm(gravity_color_anchor))
    if not math.isfinite(norm) or norm < 1e-12:
        raise ValueError("gravity vector became non-finite or zero")
    return gravity_color_anchor / norm


def extract_recording(
    dataset: Path,
    alignment_path: Path,
    *,
    min_rest_s: float,
    fallback_min_rest_s: float,
) -> GravityUnitVector:
    """Extract mean-rest gravity and express it in the RGB component frame."""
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
    accel = load_imu_csv(dataset / "accel.csv", "accel")
    gyro_stamps = np.asarray([reading["timestamp_ns"] for reading in gyro], dtype=np.int64)
    gyro_rates = np.asarray(
        [reading["angular_velocity"] for reading in gyro],
        dtype=np.float64,
    ).reshape(-1, 3)
    accel_stamps = np.asarray([reading["timestamp_ns"] for reading in accel], dtype=np.int64)
    accel_forces = np.asarray(
        [reading["linear_acceleration"] for reading in accel],
        dtype=np.float64,
    ).reshape(-1, 3)
    start = frames[0]
    rest = mean_gravity_during_rest(
        gyro_stamps,
        gyro_rates,
        accel_stamps,
        accel_forces,
        start.global_timestamp_ns,
        min_rest_s=min_rest_s,
        fallback_min_rest_s=fallback_min_rest_s,
    )
    gravity_imu_rest = -rest.mean_force_imu_m_s2 / float(np.linalg.norm(rest.mean_force_imu_m_s2))
    rest_center_timestamp_ns = round(0.5 * (rest.period.start_ns + rest.period.end_ns))
    unit_vector = gravity_in_color_anchor(
        gravity_imu_rest,
        gyro_stamps,
        gyro_rates,
        alignment.gyro_bias_rad_s,
        rest_center_timestamp_ns,
        anchor_timestamp_ns,
    )
    return GravityUnitVector(
        recording=dataset.name,
        anchor_frame=anchor_frame,
        anchor_timestamp_ns=anchor_timestamp_ns,
        fit_start_frame=start.index,
        fit_start_timestamp_ns=start.global_timestamp_ns,
        rest_period=rest.period,
        rest_center_timestamp_ns=rest_center_timestamp_ns,
        rest_sample_count=rest.sample_count,
        rest_selection=rest.selection,
        unit_vector=unit_vector,
        gyro_bias_source=str(alignment_path.resolve()),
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
                value.rest_period.start_ns,
                value.rest_period.end_ns,
                value.rest_center_timestamp_ns,
                format(value.rest_period.duration_s, ".9f"),
                value.rest_sample_count,
                value.rest_selection,
                *(format(float(item), ".17g") for item in value.unit_vector),
                value.gyro_bias_source,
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
    parser.add_argument(
        "--min-rest-s",
        type=float,
        default=0.3,
        help="Minimum detected resting duration in seconds",
    )
    parser.add_argument(
        "--fallback-min-rest-s",
        type=float,
        default=0.1,
        help="Shorter resting duration to try only when the primary detector finds none",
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
            value = extract_recording(
                dataset,
                alignment_path,
                min_rest_s=args.min_rest_s,
                fallback_min_rest_s=args.fallback_min_rest_s,
            )
            output = dataset / OUTPUT_FILENAME
            write_gravity_unit_vector(output, value)
            x, y, z = (float(item) for item in value.unit_vector)
            print(
                f"{name}: frame {value.anchor_frame}, "
                f"rest={value.rest_period.duration_s:.3f}s/"
                f"{value.rest_sample_count} samples, "
                f"gravity_unit=({x:.9f}, {y:.9f}, {z:.9f})"
            )
    except (FileNotFoundError, OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
