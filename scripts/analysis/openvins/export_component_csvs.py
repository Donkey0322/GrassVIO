"""Export one CSV per raw and compensated translation/rotation component.

Each selected recording receives six raw component tables and six compensated
component tables:

* raw IMU translation and rotation for x, y, and z;
* OpenVINS-compensated translation for x, y, and z;
* GrassVIO-compensated rotation for x, y, and z.

OpenVINS contributes translation only. GrassVIO visual-inertial alignment
contributes rotation only. Both are displacements from the common OpenVINS
anchor, expressed in the recording's GrassVIO world axes. OpenVINS remains
blank before initialization. ``component_anchor.json`` records that anchor
before the world tables are written. Chain-frame centers and rotations stay in
that anchor file; they are not world coordinates.
"""

# NumPy and SciPy stubs are partial, and the refit intentionally reuses the
# established alignment writer instead of duplicating that implementation.
# pyright: reportMissingTypeStubs=false, reportPrivateUsage=false
# pyright: reportUnknownArgumentType=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from channels.trajectory.alignment import apply_alignment, match_by_time, rigid_alignment
from channels.trajectory.io import TrajectoryDataError, read_trajectory
from channels.trajectory.types import TrajectoryPoint
from extract.repo import repo_root
from scripts.analysis.imu.drift import prepare_chains
from scripts.analysis.trajectory_world import RECORDED_FORMAT, source_frame
from scripts.analysis.visual_inertial.align import (
    AlignmentTable,
    ChainedPose,
    _write_alignment,
    default_alignment_dir,
    imu_chain,
    load_alignment,
)

AXES = ("x", "y", "z")
DEFAULT_RECORDING_PREFIX = "20261119"
MATCH_GAP_NS = 5_000_000

RAW_TRANSLATION_TEMPLATE = "imu_raw_translation_{axis}.csv"
RAW_ROTATION_TEMPLATE = "imu_raw_rotation_{axis}.csv"
OPENVINS_TRANSLATION_TEMPLATE = "openvins_compensated_translation_{axis}.csv"
GRASSVIO_ROTATION_TEMPLATE = "grassvio_compensated_rotation_{axis}.csv"

ANCHOR_FORMAT = "grassvio-component-anchor-v1"
ANCHOR_FILE = "component_anchor.json"
SIDECAR_FILE = "component_world_frame.json"
WORLD_METADATA_FIELDS = (
    "format",
    "recording",
    "reference",
    "rotation_world_from_camera",
    "translation_world_from_camera_m",
)

LEGACY_FILES = (
    "drift_axes.csv",
    "drift_axes.json",
    "drift_axes.md",
    "drift_axes.png",
    "drift_axes_openvins.csv",
    "drift_axes_openvins.json",
    "drift_axes_openvins.png",
    "drift_compensation.png",
)


@dataclass(frozen=True)
class PoseSeries:
    """One chained pose source sampled on common RGB frames."""

    frames: np.ndarray
    timestamps_ns: np.ndarray
    translation_m: np.ndarray
    rotation_matrix: np.ndarray


@dataclass(frozen=True)
class RecordingSeries:
    """Raw, OpenVINS translation, and GrassVIO rotation on common frames."""

    recording: str
    frames: np.ndarray
    timestamps_ns: np.ndarray
    times_s: np.ndarray
    raw_translation_m: np.ndarray
    raw_rotation_deg: np.ndarray
    openvins_translation_m: np.ndarray
    grassvio_rotation_deg: np.ndarray
    anchor_frame: int
    anchor_timestamp_ns: int
    openvins_points: int
    alignment_rmse_m: float
    anchor_poses: dict[str, dict[str, list[float]]]
    world_metadata: dict[str, object] | None = None


def map_world_vectors(vectors: np.ndarray, world_from_source: np.ndarray) -> np.ndarray:
    """Map row vectors by ``R v``. Rows that are not finite stay missing."""
    values = np.asarray(vectors, dtype=np.float64)
    mapped = np.full(values.shape, np.nan, dtype=np.float64)
    finite = np.isfinite(values).all(axis=1)
    if not np.any(finite):
        return mapped
    rotation = np.asarray(world_from_source, dtype=np.float64)
    mapped[finite] = values[finite] @ rotation.T
    return mapped


def anchor_relative_displacement(
    centers: np.ndarray,
    anchor_index: int,
    world_from_source: np.ndarray,
) -> np.ndarray:
    """World displacement of each center from the common anchor."""
    values = np.asarray(centers, dtype=np.float64)
    anchor = values[anchor_index]
    if not np.all(np.isfinite(anchor)):
        raise ValueError("the common anchor center is not finite")
    return map_world_vectors(values - anchor, world_from_source)


def relative_world_rotation_deg(
    rotations: np.ndarray,
    anchor_index: int,
    world_from_source: np.ndarray,
) -> np.ndarray:
    """World rotation-vector degrees of ``R_anchor.T @ R_i``.

    ``rotations[i]`` maps chain-origin points into camera ``i``. The relative
    matrix is formed in that chain basis, then its rotation vector is expressed
    in the recording's GrassVIO world axes. The anchor sample is zero.
    """
    values = np.asarray(rotations, dtype=np.float64)
    if not np.all(np.isfinite(values)):
        raise ValueError("a component rotation matrix is not finite")
    relative = np.einsum("ji,njk->nik", values[anchor_index], values)
    vectors = np.asarray(Rotation.from_matrix(relative).as_rotvec(degrees=True), dtype=np.float64)
    return map_world_vectors(vectors, world_from_source)


def _pose_series(poses: list[ChainedPose], frames: list[int]) -> PoseSeries:
    """Sample absolute chain centers. The chain origin is not subtracted here."""
    by_frame = {pose.frame: pose for pose in poses}
    ordered = [by_frame[frame] for frame in frames]
    translations = np.asarray([pose.center_m for pose in ordered], dtype=np.float64).reshape(-1, 3)
    rotations = np.asarray([pose.rotation for pose in ordered], dtype=np.float64).reshape(-1, 3, 3)
    timestamps = np.asarray([pose.timestamp_ns for pose in ordered], dtype=np.int64)
    return PoseSeries(
        frames=np.asarray(frames, dtype=np.int64),
        timestamps_ns=timestamps,
        translation_m=translations,
        rotation_matrix=rotations,
    )


def _pose_record(center: np.ndarray, rotation: np.ndarray) -> dict[str, list[float]]:
    return {
        "center_m": [float(value) for value in np.asarray(center, dtype=np.float64).reshape(3)],
        "rotation_row_major": [
            float(value) for value in np.asarray(rotation, dtype=np.float64).reshape(9)
        ],
    }


def _chain_world(dataset: Path, poses: list[ChainedPose]) -> tuple[np.ndarray, dict[str, object]]:
    """Register one chain through the recording's existing world anchor."""
    mapping = {
        pose.frame: (
            pose.timestamp_ns,
            np.asarray(pose.center_m, dtype=np.float64),
            np.asarray(pose.rotation, dtype=np.float64).T,
        )
        for pose in poses
    }
    transform, metadata = source_frame(dataset, mapping)
    return transform.rotation, metadata


def _same_world(left: dict[str, object], right: dict[str, object], label: str) -> None:
    if any(left.get(key) != right.get(key) for key in WORLD_METADATA_FIELDS):
        raise ValueError(f"{label} does not share the recording world anchor")


def write_component_anchor(dataset: Path, series: RecordingSeries) -> Path:
    """Write the common anchor independently of the twelve component tables."""
    payload = {
        "format": ANCHOR_FORMAT,
        "recording": series.recording,
        "frame": series.anchor_frame,
        "timestamp_ns": series.anchor_timestamp_ns,
        "pose_basis": "chain origin; centers use Rp+t and are not world coordinates",
        "poses": series.anchor_poses,
    }
    path = dataset / ANCHOR_FILE
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def _seed_and_refit_alignment(
    dataset: Path,
    temporary_root: Path,
) -> AlignmentTable:
    """Refit GrassVIO against current IMU while reusing cached SIFT poses."""
    source = default_alignment_dir(dataset.name) / "aligned_pairs.csv"
    if not source.is_file():
        raise FileNotFoundError(f"GrassVIO alignment cache does not exist: {source}")
    seeded = temporary_root / "aligned_pairs.csv"
    shutil.copy2(source, seeded)
    _write_alignment(dataset, temporary_root)
    return load_alignment(temporary_root / "aligned_pairs.csv")


def _nearest_index(timestamps: np.ndarray, timestamp_ns: int, max_gap_ns: int) -> int | None:
    insertion = int(np.searchsorted(timestamps, timestamp_ns))
    candidates = [
        index for index in (insertion - 1, insertion) if 0 <= index < len(timestamps)
    ]
    if not candidates:
        return None
    best = min(candidates, key=lambda index: abs(int(timestamps[index]) - timestamp_ns))
    if abs(int(timestamps[best]) - timestamp_ns) > max_gap_ns:
        return None
    return best


def _openvins_translation(
    raw: PoseSeries,
    visual: PoseSeries,
    openvins_path: Path,
    max_gap_ns: int,
) -> tuple[np.ndarray, int, float]:
    """Align OpenVINS position to RGB-D and leave unmatched times as NaN."""
    openvins = read_trajectory(openvins_path)
    visual_points = [
        TrajectoryPoint(
            timestamp_ns=int(visual.timestamps_ns[index]),
            position_m=visual.translation_m[index],
            rotation_world_from_body=visual.rotation_matrix[index],
            source="visual_rgbd",
            frame=int(visual.frames[index]),
        )
        for index in range(len(visual.frames))
    ]
    pairs = match_by_time(visual_points, openvins, max_gap_ns=max_gap_ns)
    if len(pairs) < 3:
        raise ValueError("fewer than three OpenVINS/RGB-D time pairs")
    transform = rigid_alignment(pairs)
    aligned = apply_alignment(openvins, transform)
    translations = np.full((len(visual.frames), 3), np.nan, dtype=np.float64)
    matches = 0
    for point in aligned:
        index = _nearest_index(visual.timestamps_ns, int(point.timestamp_ns), max_gap_ns)
        if index is None:
            continue
        translations[index] = np.asarray(point.position_m, dtype=np.float64)
        matches += 1
    return translations, matches, transform.position_rmse_m


def _load_recording(dataset: Path, max_gap_ns: int) -> RecordingSeries:
    record_root = repo_root() / "out" / "analysis" / "openvins" / dataset.name
    openvins_path = record_root / "runtime" / "openvins_camera_trajectory.csv"
    if not openvins_path.is_file():
        raise FileNotFoundError(f"OpenVINS camera trajectory does not exist: {openvins_path}")

    raw_chains = prepare_chains(dataset)
    with tempfile.TemporaryDirectory(prefix=f"grassvio-csv-{dataset.name}-") as temp:
        alignment = _seed_and_refit_alignment(dataset, Path(temp))
        aligned_start, aligned_poses = imu_chain(alignment)

    raw_by_frame = {pose.frame for pose in raw_chains.imu_chain}
    visual_by_frame = {pose.frame for pose in raw_chains.visual_chain}
    aligned_by_frame = {pose.frame for pose in aligned_poses}
    common = sorted(raw_by_frame & visual_by_frame & aligned_by_frame)
    if len(common) < 3:
        raise ValueError(f"{dataset.name} has fewer than three common motion frames")

    raw = _pose_series(raw_chains.imu_chain, common)
    visual = _pose_series(raw_chains.visual_chain, common)
    compensated = _pose_series(aligned_poses, common)
    times_s = (visual.timestamps_ns - visual.timestamps_ns[0]).astype(np.float64) / 1e9

    openvins_translation, openvins_points, alignment_rmse_m = _openvins_translation(
        raw,
        visual,
        openvins_path,
        max_gap_ns,
    )
    matched = np.flatnonzero(np.isfinite(openvins_translation[:, 0]))
    if matched.size == 0:
        raise ValueError(f"no OpenVINS samples match {dataset.name}")
    anchor_index = int(matched[0])
    anchor_poses = {
        "raw": _pose_record(raw.translation_m[anchor_index], raw.rotation_matrix[anchor_index]),
        "visual": _pose_record(
            visual.translation_m[anchor_index], visual.rotation_matrix[anchor_index]
        ),
        "grassvio": _pose_record(
            compensated.translation_m[anchor_index],
            compensated.rotation_matrix[anchor_index],
        ),
    }
    series = RecordingSeries(
        recording=dataset.name,
        frames=np.asarray(common, dtype=np.int64),
        timestamps_ns=visual.timestamps_ns,
        times_s=times_s,
        raw_translation_m=np.full_like(raw.translation_m, np.nan),
        raw_rotation_deg=np.full_like(raw.translation_m, np.nan),
        openvins_translation_m=np.full_like(openvins_translation, np.nan),
        grassvio_rotation_deg=np.full_like(raw.translation_m, np.nan),
        anchor_frame=int(common[anchor_index]),
        anchor_timestamp_ns=int(visual.timestamps_ns[anchor_index]),
        openvins_points=openvins_points,
        alignment_rmse_m=alignment_rmse_m,
        anchor_poses=anchor_poses,
        world_metadata=None,
    )
    write_component_anchor(dataset, series)

    raw_rotation_world, raw_meta = _chain_world(dataset, raw_chains.imu_chain)
    visual_rotation_world, visual_meta = _chain_world(dataset, raw_chains.visual_chain)
    grassvio_rotation_world, grassvio_meta = _chain_world(dataset, aligned_poses)
    _same_world(raw_meta, visual_meta, "visual chain")
    _same_world(raw_meta, grassvio_meta, "GrassVIO chain")
    if str(raw_meta.get("format")) != RECORDED_FORMAT:
        raise ValueError(f"{dataset.name}: component export requires {RECORDED_FORMAT}")

    raw_translation = anchor_relative_displacement(
        raw.translation_m, anchor_index, raw_rotation_world
    )
    raw_rotation = relative_world_rotation_deg(
        raw.rotation_matrix, anchor_index, raw_rotation_world
    )
    compensated_translation = np.full_like(openvins_translation, np.nan)
    compensated_translation[matched] = (
        openvins_translation[matched] - openvins_translation[anchor_index]
    )
    compensated_translation = map_world_vectors(compensated_translation, visual_rotation_world)
    compensated_rotation = relative_world_rotation_deg(
        compensated.rotation_matrix,
        anchor_index,
        grassvio_rotation_world,
    )

    if int(common[0]) != int(visual.frames[0]) or int(common[-1]) != int(visual.frames[-1]):
        raise ValueError("common motion frames are not a contiguous recording suffix")
    if aligned_start > int(common[0]):
        raise ValueError("GrassVIO aligned poses do not cover the first common frame")

    world_series = RecordingSeries(
        recording=series.recording,
        frames=series.frames,
        timestamps_ns=series.timestamps_ns,
        times_s=series.times_s,
        raw_translation_m=raw_translation,
        raw_rotation_deg=raw_rotation,
        openvins_translation_m=compensated_translation,
        grassvio_rotation_deg=compensated_rotation,
        anchor_frame=series.anchor_frame,
        anchor_timestamp_ns=series.anchor_timestamp_ns,
        openvins_points=series.openvins_points,
        alignment_rmse_m=series.alignment_rmse_m,
        anchor_poses=anchor_poses,
        world_metadata=raw_meta,
    )
    return world_series


def _write_component(
    path: Path,
    series: RecordingSeries,
    values: np.ndarray,
    value_name: str,
) -> None:
    partial = path.with_suffix(".csv.partial")
    with partial.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            (
                "frame",
                "timestamp_ns",
                "t_s",
                "common_anchor_frame",
                "common_anchor_timestamp_ns",
                "coordinate_frame",
                value_name,
            )
        )
        for index, frame in enumerate(series.frames):
            writer.writerow(
                (
                    int(frame),
                    int(series.timestamps_ns[index]),
                    f"{series.times_s[index]:.9f}",
                    series.anchor_frame,
                    series.anchor_timestamp_ns,
                    RECORDED_FORMAT,
                    format(float(values[index]), ".17g"),
                )
            )
    partial.replace(path)


def write_component_sidecar(dataset: Path, series: RecordingSeries) -> Path:
    """Record the world axes used by the twelve component tables."""
    if series.world_metadata is None:
        raise ValueError(f"{dataset}: component tables have no world anchor metadata")
    metadata = dict(series.world_metadata)
    metadata.update(
        component_anchor={
            "frame": series.anchor_frame,
            "timestamp_ns": series.anchor_timestamp_ns,
            "evidence": ANCHOR_FILE,
        },
        translation_components=(
            "GrassVIO world displacement of the camera center from the common anchor"
        ),
        rotation_components=(
            "world rotation vector in degrees of R_anchor.T @ R_i; "
            "the vector is expressed in GrassVIO world axes"
        ),
        openvins_missing="unmatched OpenVINS translations stay non-finite",
    )
    path = dataset / SIDECAR_FILE
    path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return path


def write_recording_csvs(dataset: Path, series: RecordingSeries) -> list[Path]:
    """Write exactly six raw and six compensated world component CSVs."""
    if series.world_metadata is None or series.world_metadata.get("format") != RECORDED_FORMAT:
        raise ValueError(f"{dataset}: refusing to write component tables without GrassVIO world")
    if series.world_metadata.get("recording") not in (None, series.recording, dataset.name):
        raise ValueError(f"{dataset}: world metadata belongs to another recording")
    written: list[Path] = []
    for axis_index, axis in enumerate(AXES):
        outputs = (
            (
                RAW_TRANSLATION_TEMPLATE.format(axis=axis),
                series.raw_translation_m[:, axis_index],
                f"imu_raw_translation_{axis}_m",
            ),
            (
                RAW_ROTATION_TEMPLATE.format(axis=axis),
                series.raw_rotation_deg[:, axis_index],
                f"imu_raw_rotation_{axis}_deg",
            ),
            (
                OPENVINS_TRANSLATION_TEMPLATE.format(axis=axis),
                series.openvins_translation_m[:, axis_index],
                f"openvins_compensated_translation_{axis}_m",
            ),
            (
                GRASSVIO_ROTATION_TEMPLATE.format(axis=axis),
                series.grassvio_rotation_deg[:, axis_index],
                f"grassvio_compensated_rotation_{axis}_deg",
            ),
        )
        for filename, values, value_name in outputs:
            path = dataset / filename
            _write_component(path, series, values, value_name)
            written.append(path)
    if len(written) != 12:
        raise RuntimeError(f"internal error: wrote {len(written)} component tables")
    written.append(write_component_anchor(dataset, series))
    written.append(write_component_sidecar(dataset, series))
    return written


def remove_legacy_files(dataset: Path) -> list[Path]:
    """Remove old combined plots and tables after component export succeeds."""
    root = dataset.resolve()
    removed: list[Path] = []
    for name in LEGACY_FILES:
        path = dataset / name
        resolved = path.resolve()
        if resolved.parent != root:
            raise RuntimeError(f"refusing to remove a file outside {root}: {resolved}")
        if resolved.is_file():
            resolved.unlink()
            removed.append(resolved)
    return removed


def validate_outputs(dataset: Path, series: RecordingSeries) -> None:
    """Check exactly 12 component files, consistent rows, and finite raw values."""
    expected = {
        *(
            template.format(axis=axis)
            for template in (
                RAW_TRANSLATION_TEMPLATE,
                RAW_ROTATION_TEMPLATE,
                OPENVINS_TRANSLATION_TEMPLATE,
                GRASSVIO_ROTATION_TEMPLATE,
            )
            for axis in AXES
        )
    }
    present = {path.name for path in dataset.glob("*.csv")} & expected
    if present != expected:
        missing = ", ".join(sorted(expected - present))
        raise ValueError(f"missing component tables in {dataset}: {missing}")
    for name in sorted(expected):
        path = dataset / name
        with path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        if len(rows) != len(series.frames):
            raise ValueError(f"{path} has {len(rows)} rows, expected {len(series.frames)}")
        if rows and rows[0]["common_anchor_frame"] != str(series.anchor_frame):
            raise ValueError(f"{path} has an inconsistent common anchor frame")
        frames = {row.get("coordinate_frame", "") for row in rows}
        if frames != {RECORDED_FORMAT}:
            raise ValueError(f"{path} is not declared as {RECORDED_FORMAT}")
    sidecar = json.loads((dataset / SIDECAR_FILE).read_text(encoding="utf-8"))
    anchor = json.loads((dataset / ANCHOR_FILE).read_text(encoding="utf-8"))
    if sidecar.get("format") != RECORDED_FORMAT or sidecar.get("recording") != series.recording:
        raise ValueError(f"{dataset / SIDECAR_FILE} does not match {series.recording}")
    if anchor.get("format") != ANCHOR_FORMAT or int(anchor["frame"]) != series.anchor_frame:
        raise ValueError(f"{dataset / ANCHOR_FILE} does not match the component anchor")
    if int(anchor["timestamp_ns"]) != series.anchor_timestamp_ns:
        raise ValueError(f"{dataset / ANCHOR_FILE} timestamp does not match the component anchor")
    for axis_index, axis in enumerate(AXES):
        raw_translation_path = dataset / RAW_TRANSLATION_TEMPLATE.format(axis=axis)
        raw_rotation_path = dataset / RAW_ROTATION_TEMPLATE.format(axis=axis)
        with raw_translation_path.open(newline="", encoding="utf-8") as handle:
            translation_rows = list(csv.DictReader(handle))
        with raw_rotation_path.open(newline="", encoding="utf-8") as handle:
            rotation_rows = list(csv.DictReader(handle))
        translation_values = np.asarray(
            [float(row[f"imu_raw_translation_{axis}_m"]) for row in translation_rows]
        )
        rotation_values = np.asarray(
            [float(row[f"imu_raw_rotation_{axis}_deg"]) for row in rotation_rows]
        )
        if not np.all(np.isfinite(translation_values)) or not np.all(np.isfinite(rotation_values)):
            raise ValueError(f"raw {axis} component is not finite")
        anchor_row = int(np.flatnonzero(series.frames == series.anchor_frame)[0])
        if abs(float(series.raw_translation_m[anchor_row, axis_index])) > 1e-12:
            raise ValueError(f"raw translation {axis} is not zero at the common anchor")
        if abs(float(series.raw_rotation_deg[anchor_row, axis_index])) > 1e-8:
            raise ValueError(f"raw rotation {axis} is not zero at the common anchor")


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=repo_root() / "dataset",
        help="Directory containing recording folders",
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
        "--match-gap-ms",
        type=float,
        default=MATCH_GAP_NS / 1e6,
        help="Maximum OpenVINS/RGB-D timestamp gap in milliseconds",
    )
    parser.add_argument(
        "--keep-legacy",
        action="store_true",
        help="Keep old combined drift_axes tables and figures",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    root = args.dataset_root.resolve()
    names = args.recording or sorted(
        path.name
        for path in root.iterdir()
        if path.is_dir() and path.name.startswith(args.recording_prefix)
    )
    if not names:
        print(f"error: no recordings under {root} match {args.recording_prefix}", file=sys.stderr)
        return 2
    max_gap_ns = round(args.match_gap_ms * 1_000_000)
    if max_gap_ns < 0:
        print("error: --match-gap-ms must be non-negative", file=sys.stderr)
        return 2

    try:
        for name in names:
            dataset = root / name
            if not dataset.is_dir():
                raise FileNotFoundError(f"recording directory does not exist: {dataset}")
            series = _load_recording(dataset, max_gap_ns)
            write_recording_csvs(dataset, series)
            validate_outputs(dataset, series)
            removed = [] if args.keep_legacy else remove_legacy_files(dataset)
            print(
                f"{name}: 12 CSV, frames {int(series.frames[0])}..{int(series.frames[-1])}, "
                f"anchor {series.anchor_frame}, OpenVINS {series.openvins_points} matches, "
                f"position RMSE {series.alignment_rmse_m:.6f} m, "
                f"removed {len(removed)} legacy files"
            )
    except (FileNotFoundError, OSError, TrajectoryDataError, ValueError, RuntimeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
