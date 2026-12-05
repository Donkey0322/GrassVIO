"""Import a metric SfM trajectory into an existing GrassVIO world frame.

``reconstruction.json`` stores camera-to-SfM poses. When ``pose_units`` is
``metres_from_initial_depth`` and ``metric_scale.usable`` is true, those
translations are already metric and this importer does not scale them again.
The other accepted file is the gravity exporter's world pose JSON. Poses that
already use the supplied sidecar basis are copied. Every other metric pose is
moved by one rigid transform that places the sidecar reference camera on its
saved center and rotation.

Run from the repository root:

    PYTHONPATH=src .venv/bin/python -m scripts.analysis.sfm.import_trajectory \\
        --dataset out/extract/20261119_073137 \\
        --sfm /path/to/reconstruction.json \\
        --world-frame out/analysis/visual_inertial/dual_imu/20261119_073137/world_frame.json \\
        --comparison out/analysis/visual_inertial/dual_imu/20261119_073137/world_trajectory.csv \\
        --out out/analysis/sfm/20261119_073137
"""

# NumPy and Matplotlib stubs expose partially unknown members.
# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from channels.rgbd.method.errors import FeatureError  # noqa: E402
from extract.frames import read_frames  # noqa: E402
from scripts.analysis.trajectory_world import (  # noqa: E402
    RECORDED_FORMAT,
    WORLD_ROTATION_COLUMNS,
    source_frame,
)
from scripts.plot.display_labels import require_public  # noqa: E402
from scripts.plot.trajectory_frames import (  # noqa: E402
    WORLD_COLUMNS,
    RigidTransform,
    consecutive_chunks,
    invariants,
)

SFM_SOURCE = "sfm"
RGBD_SOURCE = "sift_rgbd"
IMU_SOURCE = "imu_fitted_to_sift_rgbd"
RGBD_LABEL = "SIFT RGB-D"
IMU_LABEL = "IMU (RGB-D assisted)"
COMPARED_SOURCES = (RGBD_SOURCE, IMU_SOURCE)
ACCEPTED_SCALE_SOURCE = "first_frame_registered_depth_only"
CSV_COLUMNS = (
    "source",
    "frame",
    "timestamp_ns",
    *WORLD_COLUMNS,
    "coordinate_frame",
    *WORLD_ROTATION_COLUMNS,
)
COLORS = {
    SFM_SOURCE: "#1665a3",
    RGBD_SOURCE: "#ea580c",
    IMU_SOURCE: "#2563eb",
}
UNSUPPORTED = (
    "unsupported SfM pose file; expected reconstruction.json "
    "(registered_frames, poses_camera_to_world, pose_units, metric_scale) "
    "or an exported world pose JSON "
    "(sfm_poses_camera_to_world, units, metric_scale, world_frame_inputs, "
    "world_from_first_rgb_camera). Summary tables and figures are not per-frame poses."
)


@dataclass(frozen=True)
class CameraSample:
    frame: int
    timestamp_ns: int
    center: np.ndarray
    rotation: np.ndarray | None


@dataclass(frozen=True)
class ParsedSfm:
    schema: str
    recording_field: str
    recording: str
    frames: tuple[int, ...]
    rotations: tuple[np.ndarray, ...]
    centers: tuple[np.ndarray, ...]
    pose_units: str
    scale: dict[str, Any]
    coefficient: float
    synthetic_fixture: bool
    source_fingerprint: str | None
    upstream_commit: str | None
    inputs: dict[str, Any] | None


def sfm_label(sparse: bool) -> str:
    """Return the public SfM name, including the sparse-sampling mark when needed."""
    return "SfM (sparse)" if sparse else "SfM"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--sfm", type=Path, required=True)
    parser.add_argument("--world-frame", type=Path, required=True)
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    try:
        summary = import_sfm(
            args.dataset,
            args.sfm,
            args.world_frame,
            args.comparison,
            args.out,
        )
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"wrote {args.out}")
    print(
        f"scored {summary['scored_sample_count']} samples "
        f"after excluding f{summary['anchor_frame']}"
    )
    return 0


def import_sfm(
    dataset: Path,
    sfm_path: Path,
    world_frame_path: Path,
    comparison_csv: Path,
    output: Path,
) -> dict[str, Any]:
    """Validate one SfM file, write the world export, and return the summary."""
    if not sfm_path.is_file():
        raise ValueError(f"missing SfM poses: {sfm_path}. {UNSUPPORTED}")
    require_separate_output(output, dataset, sfm_path, world_frame_path, comparison_csv)
    payload = read_object(sfm_path)
    parsed = parse_sfm(payload)
    if parsed.recording != dataset.name:
        raise ValueError(
            f"SfM recording {parsed.recording_field!r} does not match {dataset.name!r}"
        )
    stamps = rgb_stamps(dataset)
    sidecar = read_object(world_frame_path)
    anchor_frame, anchor_stamp, anchor_rotation, anchor_center = read_anchor(
        sidecar, world_frame_path, dataset.name
    )
    if stamps.get(anchor_frame) != anchor_stamp:
        raise ValueError(
            f"{world_frame_path}: anchor f{anchor_frame} timestamp {anchor_stamp} "
            f"does not match rgb global_timestamp_ns {stamps.get(anchor_frame)}"
        )
    samples = bind_timestamps(parsed, stamps, payload)
    if anchor_frame not in {sample.frame for sample in samples}:
        raise ValueError(f"shared anchor f{anchor_frame} is not in the SfM poses")
    if parsed.inputs is not None:
        check_embedded_inputs(parsed.inputs, dataset.name, stamps)
    mode = alignment_mode(parsed, samples, sidecar, anchor_frame, anchor_rotation, anchor_center)
    anchor_poses = {
        sample.frame: (sample.timestamp_ns, sample.center, _rotation(sample)) for sample in samples
    }
    transform, _metadata = source_frame(dataset, anchor_poses, world_frame_path)
    world_samples = samples if mode == "copy" else apply_rigid(samples, transform)
    check_anchor(world_samples, anchor_frame, anchor_rotation, anchor_center)
    validation = preserved_geometry(samples, world_samples)
    compared = read_comparison(comparison_csv, stamps, anchor_frame, anchor_stamp, anchor_center)
    summary = build_summary(
        dataset=dataset,
        parsed=parsed,
        sfm_path=sfm_path,
        world_frame_path=world_frame_path,
        comparison_csv=comparison_csv,
        stamps=stamps,
        samples=world_samples,
        compared=compared,
        anchor_frame=anchor_frame,
        anchor_stamp=anchor_stamp,
        anchor_center=anchor_center,
        mode=mode,
        validation=validation,
    )
    sidecar_out = build_sidecar(
        sidecar=sidecar,
        world_frame_path=world_frame_path,
        parsed=parsed,
        sfm_path=sfm_path,
        stamp_path=dataset / "rgb_timestamps.csv",
        mode=mode,
        transform=transform,
        anchor_frame=anchor_frame,
        validation=validation,
        summary=summary,
    )
    publish(
        output,
        lambda staging: write_export(
            staging,
            dataset.name,
            world_samples,
            compared,
            anchor_frame,
            summary,
            sidecar_out,
        ),
    )
    return summary


def require_separate_output(output: Path, *inputs: Path) -> None:
    if output.exists() and not output.is_dir():
        raise ValueError(f"{output} is not a directory")
    resolved = output.resolve()
    for path in inputs:
        source = path.resolve() if path.is_dir() else path.parent.resolve()
        if resolved == source:
            raise ValueError(f"{output} would replace the input directory {source}")


def read_object(path: Path) -> dict[str, Any]:
    loaded: Any = json.loads(path.read_text())
    if not isinstance(loaded, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return cast(dict[str, Any], loaded)


def parse_sfm(payload: Mapping[str, Any]) -> ParsedSfm:
    reconstruction = "poses_camera_to_world" in payload
    exported = "sfm_poses_camera_to_world" in payload
    if reconstruction and exported:
        raise ValueError("SfM file mixes reconstruction and world-pose fields")
    if reconstruction:
        return parse_reconstruction(payload)
    if exported:
        return parse_world_poses(payload)
    raise ValueError(UNSUPPORTED)


def parse_reconstruction(payload: Mapping[str, Any]) -> ParsedSfm:
    pose_units = payload.get("pose_units")
    if not isinstance(pose_units, str):
        raise ValueError("reconstruction.json has no pose_units string")
    scale, coefficient = require_metric(payload, pose_units=pose_units)
    reject_estimator_flags(payload)
    frames, rotations, centers = parse_pose_table(
        payload.get("registered_frames"), payload.get("poses_camera_to_world"), "SfM pose"
    )
    require_identity(
        rotations[0],
        centers[0],
        "the first registered reconstruction pose must be the fixed SfM camera at the origin",
    )
    recording_field = require_recording_field(payload)
    return ParsedSfm(
        "reconstruction",
        recording_field,
        recording_id(recording_field),
        frames,
        rotations,
        centers,
        pose_units,
        scale,
        coefficient,
        synthetic_flag(payload),
        optional_text(payload, "source_fingerprint"),
        optional_text(payload, "upstream_commit", "git_commit", "source_commit"),
        None,
    )


def parse_world_poses(payload: Mapping[str, Any]) -> ParsedSfm:
    units = payload.get("units")
    if units != "metres":
        raise ValueError("exported SfM world poses must declare units 'metres'")
    scale, coefficient = require_metric(payload, pose_units=None)
    reject_estimator_flags(payload)
    inputs = payload.get("world_frame_inputs")
    if not isinstance(inputs, dict):
        raise ValueError("exported SfM world poses have no world_frame_inputs object")
    frames, rotations, centers = parse_pose_table(
        payload.get("registered_frames"),
        payload.get("sfm_poses_camera_to_world"),
        "SfM world pose",
    )
    origin_rotation, origin_center = parse_pose_matrix(
        payload.get("world_from_first_rgb_camera"), "world_from_first_rgb_camera"
    )
    frame0 = next((index for index, frame in enumerate(frames) if frame == 0), None)
    if (
        frame0 is None
        or not np.allclose(rotations[frame0], origin_rotation, atol=1e-5, rtol=0)
        or not np.allclose(centers[frame0], origin_center, atol=1e-5, rtol=0)
    ):
        raise ValueError(
            "frame 0 does not match world_from_first_rgb_camera, so the camera-to-world "
            "direction is not verified"
        )
    recording_field = require_recording_field(payload)
    return ParsedSfm(
        "world-poses",
        recording_field,
        recording_id(recording_field),
        frames,
        rotations,
        centers,
        "metres",
        scale,
        coefficient,
        synthetic_flag(payload),
        optional_text(payload, "source_fingerprint"),
        optional_text(payload, "upstream_commit", "git_commit", "source_commit"),
        inputs,
    )


def require_metric(
    payload: Mapping[str, Any], *, pose_units: str | None
) -> tuple[dict[str, Any], float]:
    if pose_units not in (None, "metres_from_initial_depth"):
        raise ValueError(
            f"SfM pose_units is {pose_units!r}; arbitrary scale is blocked "
            "until a verified metric calibration exists"
        )
    scale = payload.get("metric_scale")
    if not isinstance(scale, dict):
        raise ValueError("SfM metric_scale is missing")
    scale_map = cast(dict[str, Any], scale)
    if scale_map.get("usable") is not True or scale_map.get("status") != "estimated":
        raise ValueError("SfM metric scale is not marked usable")
    if scale_map.get("source") != ACCEPTED_SCALE_SOURCE:
        raise ValueError(
            f"SfM scale source {scale_map.get('source')!r} is not first-frame registered depth; "
            "an RGB-D fitted scale needs a separate verification"
        )
    try:
        coefficient = float(scale_map["scale_m_per_unit"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("SfM scale coefficient must be a positive finite number") from exc
    if not np.isfinite(coefficient) or coefficient <= 0:
        raise ValueError("SfM scale coefficient must be a positive finite number")
    return scale_map, coefficient


def reject_estimator_flags(payload: Mapping[str, Any]) -> None:
    if payload.get("depth_used_in_pose_or_bundle_fit") not in (None, False):
        raise ValueError(
            "SfM reconstruction used depth inside the pose or bundle fit; "
            "this import expects depth only for the recorded metric scale"
        )
    if payload.get("imu_used_in_reconstruction") not in (None, False):
        raise ValueError("SfM reconstruction used IMU; this import expects image-only poses")


def parse_pose_table(
    frames_value: Any, poses_value: Any, label: str
) -> tuple[tuple[int, ...], tuple[np.ndarray, ...], tuple[np.ndarray, ...]]:
    frames = frame_ids(frames_value)
    poses = cast(list[Any], poses_value) if isinstance(poses_value, list) else None
    if poses is None or len(poses) != len(frames):
        raise ValueError(f"{label} table needs one 4x4 pose per registered frame")
    rotations: list[np.ndarray] = []
    centers: list[np.ndarray] = []
    for frame, pose in zip(frames, poses, strict=True):
        rotation, center = parse_pose_matrix(pose, f"{label} f{frame}")
        rotations.append(rotation)
        centers.append(center)
    return tuple(frames), tuple(rotations), tuple(centers)


def frame_ids(value: Any) -> tuple[int, ...]:
    if not isinstance(value, list) or not value:
        raise ValueError("SfM registered_frames must be a nonempty list")
    items = cast(list[Any], value)
    if any(type(frame) is not int or frame < 0 for frame in items):
        raise ValueError("SfM frame IDs must be nonnegative integers")
    frames = [int(frame) for frame in items]
    if frames != sorted(set(frames)):
        raise ValueError("SfM frame IDs must be unique and increasing")
    return tuple(frames)


def parse_pose_matrix(value: Any, label: str) -> tuple[np.ndarray, np.ndarray]:
    if not isinstance(value, list):
        raise ValueError(f"{label} must be a 4x4 pose")
    rows = cast(list[Any], value)
    if len(rows) != 4 or any(not isinstance(row, list) or len(row) != 4 for row in rows):
        raise ValueError(f"{label} must be a 4x4 pose")
    try:
        pose = np.array(rows, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must contain numbers") from exc
    if pose.shape != (4, 4) or not np.isfinite(pose).all():
        raise ValueError(f"{label} must be a finite 4x4 pose")
    if not np.allclose(pose[3], [0.0, 0.0, 0.0, 1.0], atol=1e-6, rtol=0):
        raise ValueError(f"{label} must be a homogeneous camera pose")
    rotation = pose[:3, :3].copy()
    center = pose[:3, 3].copy()
    require_proper(rotation, label)
    return rotation, center


def require_proper(rotation: np.ndarray, label: str) -> None:
    if not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-5, rtol=0) or not np.isclose(
        np.linalg.det(rotation), 1.0, atol=1e-5, rtol=0
    ):
        raise ValueError(f"{label} rotation is not a proper rotation")


def require_identity(rotation: np.ndarray, center: np.ndarray, message: str) -> None:
    if not np.allclose(rotation, np.eye(3), atol=1e-8, rtol=0) or not np.allclose(
        center, 0.0, atol=1e-8, rtol=0
    ):
        raise ValueError(message)


def require_recording_field(payload: Mapping[str, Any]) -> str:
    recording = payload.get("recording")
    if not isinstance(recording, str) or not recording:
        raise ValueError("SfM file has no recording id")
    return recording


def recording_id(value: str) -> str:
    """Normalize a bag filename or bare recording id and require an exact id."""
    name = value.replace("\\", "/").rsplit("/", 1)[-1]
    if name.endswith(".db3"):
        name = name[: -len(".db3")]
    if not name or "." in name:
        raise ValueError(f"unsupported recording name {value!r}")
    return name


def synthetic_flag(payload: Mapping[str, Any]) -> bool:
    flag = payload.get("synthetic_fixture", False)
    if type(flag) is not bool:
        raise ValueError("synthetic_fixture must be a boolean")
    return flag


def optional_text(payload: Mapping[str, Any], *keys: str) -> str | None:
    for key in keys:
        value = payload.get(key)
        if isinstance(value, str) and value:
            return value
    return None


def rgb_stamps(dataset: Path) -> dict[int, int]:
    try:
        frames = read_frames(dataset / "rgb_timestamps.csv")
    except FeatureError as exc:
        raise ValueError(str(exc)) from exc
    stamps: dict[int, int] = {}
    for frame in frames:
        if frame.index in stamps:
            raise ValueError(f"{dataset}: duplicate RGB frame {frame.index}")
        stamps[frame.index] = frame.global_timestamp_ns
    return stamps


def read_anchor(
    sidecar: Mapping[str, Any], path: Path, recording: str
) -> tuple[int, int, np.ndarray, np.ndarray]:
    if sidecar.get("format") != RECORDED_FORMAT or sidecar.get("recording") != recording:
        raise ValueError(f"{path}: expected {RECORDED_FORMAT} for {recording}")
    if sidecar.get("position_unit") != "m":
        raise ValueError(f"{path}: position_unit must be m")
    reference = sidecar.get("reference")
    if (
        not isinstance(reference, dict)
        or type(reference.get("frame")) is not int
        or type(reference.get("timestamp_ns")) is not int
    ):
        raise ValueError(f"{path}: reference frame and timestamp must be integers")
    rotation = parse_basis_rotation(sidecar.get("rotation_world_from_camera"), path)
    translation = parse_basis_translation(sidecar.get("translation_world_from_camera_m"), path)
    return int(reference["frame"]), int(reference["timestamp_ns"]), rotation, translation


def parse_basis_rotation(value: Any, path: Path) -> np.ndarray:
    try:
        rotation = np.array(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{path}: rotation_world_from_camera is invalid") from exc
    if rotation.shape != (3, 3):
        raise ValueError(f"{path}: rotation_world_from_camera is invalid")
    require_proper(rotation, f"{path} anchor")
    return rotation


def parse_basis_translation(value: Any, path: Path) -> np.ndarray:
    try:
        translation = np.array(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{path}: translation_world_from_camera_m is invalid") from exc
    if translation.shape != (3,) or not np.isfinite(translation).all():
        raise ValueError(f"{path}: translation_world_from_camera_m is invalid")
    return translation


def bind_timestamps(
    parsed: ParsedSfm, stamps: Mapping[int, int], payload: Mapping[str, Any]
) -> tuple[CameraSample, ...]:
    provided = payload.get("timestamps_ns")
    if provided is not None:
        if not isinstance(provided, list) or len(provided) != len(parsed.frames):
            raise ValueError("timestamps_ns must be one integer per registered frame")
        provided_stamps = cast(list[Any], provided)
        if any(type(stamp) is not int for stamp in provided_stamps):
            raise ValueError("timestamps_ns must be one integer per registered frame")
        for frame, stamp in zip(parsed.frames, provided_stamps, strict=True):
            if stamps.get(frame) != stamp:
                raise ValueError(
                    f"SfM timestamp for f{frame} is {stamp}, "
                    f"but rgb global_timestamp_ns is {stamps.get(frame)}"
                )
    missing = [frame for frame in parsed.frames if frame not in stamps]
    if missing:
        shown = ", ".join(f"f{frame}" for frame in missing[:8])
        raise ValueError(f"SfM frame IDs are not in the RGB timestamp table: {shown}")
    return tuple(
        CameraSample(frame, stamps[frame], center, rotation)
        for frame, rotation, center in zip(
            parsed.frames, parsed.rotations, parsed.centers, strict=True
        )
    )


def check_embedded_inputs(
    inputs: Mapping[str, Any], recording: str, stamps: Mapping[int, int]
) -> None:
    field = inputs.get("recording")
    if not isinstance(field, str):
        raise ValueError("world pose JSON has no recording in world_frame_inputs")
    found = recording_id(field)
    if found != recording:
        raise ValueError(f"world_frame_inputs recording {field!r} does not match {recording!r}")
    reference = inputs.get("reference")
    if reference is None:
        return
    if (
        not isinstance(reference, dict)
        or type(reference.get("frame")) is not int
        or type(reference.get("timestamp_ns")) is not int
    ):
        raise ValueError("world_frame_inputs.reference frame and timestamp must be integers")
    frame = int(reference["frame"])
    stamp = int(reference["timestamp_ns"])
    if stamps.get(frame) != stamp:
        raise ValueError(
            f"world_frame_inputs timestamp for f{frame} is {stamp}, "
            f"but rgb global_timestamp_ns is {stamps.get(frame)}"
        )


def alignment_mode(
    parsed: ParsedSfm,
    samples: Sequence[CameraSample],
    sidecar: Mapping[str, Any],
    anchor_frame: int,
    anchor_rotation: np.ndarray,
    anchor_center: np.ndarray,
) -> str:
    if parsed.inputs is None:
        return "rigid"
    if not same_basis(parsed.inputs, sidecar):
        return "rigid"
    anchor = next(sample for sample in samples if sample.frame == anchor_frame)
    if not pose_matches(anchor, anchor_rotation, anchor_center):
        raise ValueError(
            "SfM world poses claim this GrassVIO basis, but the anchor camera pose differs"
        )
    return "copy"


def same_basis(inputs: Mapping[str, Any], sidecar: Mapping[str, Any]) -> bool:
    if inputs.get("format") != RECORDED_FORMAT or inputs.get("position_unit") != "m":
        return False
    left = inputs.get("reference")
    right = sidecar.get("reference")
    if not isinstance(left, dict) or not isinstance(right, dict):
        return False
    left_map = cast(dict[str, Any], left)
    right_map = cast(dict[str, Any], right)
    same_reference = left_map.get("frame") == right_map.get("frame")
    same_stamp = left_map.get("timestamp_ns") == right_map.get("timestamp_ns")
    if not same_reference or not same_stamp:
        return False
    try:
        rotation = np.array(inputs.get("rotation_world_from_camera"), dtype=np.float64)
        translation = np.array(inputs.get("translation_world_from_camera_m"), dtype=np.float64)
        side_rotation = np.array(sidecar.get("rotation_world_from_camera"), dtype=np.float64)
        side_translation = np.array(
            sidecar.get("translation_world_from_camera_m"), dtype=np.float64
        )
    except (TypeError, ValueError):
        return False
    return (
        rotation.shape == side_rotation.shape == (3, 3)
        and translation.shape == side_translation.shape == (3,)
        and np.allclose(rotation, side_rotation, atol=1e-8, rtol=0)
        and np.allclose(translation, side_translation, atol=1e-8, rtol=0)
    )


def pose_matches(sample: CameraSample, rotation: np.ndarray, center: np.ndarray) -> bool:
    return (
        sample.rotation is not None
        and np.allclose(sample.rotation, rotation, atol=1e-8, rtol=0)
        and np.allclose(sample.center, center, atol=1e-8, rtol=0)
    )


def apply_rigid(
    samples: Sequence[CameraSample], transform: RigidTransform
) -> tuple[CameraSample, ...]:
    """Left-multiply every camera-to-source pose by the sidecar alignment."""
    converted: list[CameraSample] = []
    for sample in samples:
        rotation = transform.rotation @ _rotation(sample)
        center = np.asarray(transform.apply(sample.center), dtype=np.float64)
        converted.append(CameraSample(sample.frame, sample.timestamp_ns, center, rotation))
    return tuple(converted)


def check_anchor(
    samples: Sequence[CameraSample],
    frame: int,
    rotation: np.ndarray,
    center: np.ndarray,
) -> None:
    anchor = next(sample for sample in samples if sample.frame == frame)
    if not pose_matches(anchor, rotation, center):
        raise ValueError("converted anchor camera pose does not match the GrassVIO sidecar")


def preserved_geometry(
    before: Sequence[CameraSample], after: Sequence[CameraSample]
) -> dict[str, Any]:
    if [sample.frame for sample in before] != [sample.frame for sample in after]:
        raise ValueError("SfM conversion changed the frame list")
    old = {(sample.frame, sample.timestamp_ns): sample.center for sample in before}
    new = {(sample.frame, sample.timestamp_ns): sample.center for sample in after}
    validation = invariants({"sfm": old}, {"sfm": new})
    max_error = 0.0
    origin_before = _rotation(before[0])
    origin_after = _rotation(after[0])
    for source, result in zip(before, after, strict=True):
        original = origin_before.T @ _rotation(source)
        converted = origin_after.T @ _rotation(result)
        max_error = max(max_error, float(np.max(np.abs(original - converted))))
    if max_error > 1e-8:
        raise ValueError("rigid transform changed a relative camera rotation")
    validation["max_relative_rotation_change"] = max_error
    return validation


def read_comparison(
    path: Path,
    stamps: Mapping[int, int],
    anchor_frame: int,
    anchor_stamp: int,
    anchor_center: np.ndarray,
) -> dict[str, dict[tuple[int, int], CameraSample]]:
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"{path}: comparison table is empty")
    grouped: dict[str, dict[tuple[int, int], CameraSample]] = {
        name: {} for name in COMPARED_SOURCES
    }
    for row in rows:
        source = row.get("source", "")
        if source not in grouped:
            continue
        frame, stamp, center = comparison_position(path, row)
        if stamps.get(frame) != stamp:
            raise ValueError(
                f"{path}: {source} f{frame} timestamp {stamp} "
                f"does not match rgb global_timestamp_ns {stamps.get(frame)}"
            )
        if row.get("coordinate_frame") != RECORDED_FORMAT:
            raise ValueError(f"{path}: {source} f{frame} is not in {RECORDED_FORMAT}")
        key = (frame, stamp)
        if key in grouped[source]:
            raise ValueError(f"{path}: duplicate {source} sample at f{frame} timestamp {stamp}")
        grouped[source][key] = CameraSample(frame, stamp, center, comparison_rotation(row))
    anchor = (anchor_frame, anchor_stamp)
    for source, samples in grouped.items():
        if not samples:
            raise ValueError(f"{path}: missing {source}")
        sample = samples.get(anchor)
        if sample is None:
            raise ValueError(f"{path}: {source} has no sample at anchor f{anchor_frame}")
        if not np.allclose(sample.center, anchor_center, atol=1e-8, rtol=0):
            raise ValueError(
                f"{path}: {source} anchor position does not match the GrassVIO sidecar"
            )
    return grouped


def comparison_position(path: Path, row: Mapping[str, str]) -> tuple[int, int, np.ndarray]:
    try:
        frame = int(row["frame"])
        stamp = int(row["timestamp_ns"])
        center = np.array([float(row[name]) for name in WORLD_COLUMNS], dtype=np.float64)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{path}: a comparison row has no world position") from exc
    if not np.isfinite(center).all():
        raise ValueError(f"{path}: non-finite comparison position at f{frame}")
    return frame, stamp, center


def comparison_rotation(row: Mapping[str, str]) -> np.ndarray | None:
    if any(not row.get(name) for name in WORLD_ROTATION_COLUMNS):
        return None
    try:
        rotation = np.array(
            [float(row[name]) for name in WORLD_ROTATION_COLUMNS], dtype=np.float64
        ).reshape(3, 3)
    except ValueError:
        return None
    if not np.isfinite(rotation).all():
        return None
    try:
        require_proper(rotation, "comparison")
    except ValueError:
        return None
    return rotation


def build_summary(
    *,
    dataset: Path,
    parsed: ParsedSfm,
    sfm_path: Path,
    world_frame_path: Path,
    comparison_csv: Path,
    stamps: Mapping[int, int],
    samples: Sequence[CameraSample],
    compared: Mapping[str, Mapping[tuple[int, int], CameraSample]],
    anchor_frame: int,
    anchor_stamp: int,
    anchor_center: np.ndarray,
    mode: str,
    validation: Mapping[str, Any],
) -> dict[str, Any]:
    sfm_keys = {(sample.frame, sample.timestamp_ns): sample for sample in samples}
    common = sorted(set(sfm_keys) & set(compared[RGBD_SOURCE]) & set(compared[IMU_SOURCE]))
    anchor_key = (anchor_frame, anchor_stamp)
    scored = [key for key in common if key != anchor_key]
    sparse = len(samples) != len(stamps) or any(
        right > left + 1
        for left, right in zip(
            [sample.frame for sample in samples],
            [sample.frame for sample in samples][1:],
            strict=False,
        )
    )
    labels = {
        SFM_SOURCE: sfm_label(sparse),
        RGBD_SOURCE: RGBD_LABEL,
        IMU_SOURCE: IMU_LABEL,
    }
    reason = None
    if not scored:
        reason = (
            "no scored samples remain after excluding the alignment frame "
            "from the exact (frame, timestamp_ns) matches"
        )
    rotations_ready = bool(scored) and all(
        sfm_keys[key].rotation is not None
        and compared[RGBD_SOURCE][key].rotation is not None
        and compared[IMU_SOURCE][key].rotation is not None
        for key in scored
    )
    position_differences = (
        None if reason else difference_table(scored, sfm_keys, compared, labels, angles=False)
    )
    rotation_differences = (
        difference_table(scored, sfm_keys, compared, labels, angles=True)
        if rotations_ready
        else None
    )
    if reason:
        rotation_reason = reason
    elif rotations_ready:
        rotation_reason = None
    else:
        rotation_reason = "not every scored method has a verifiable world_from_camera rotation"
    note = coverage_note(labels[SFM_SOURCE], samples, compared)
    return {
        "recording": dataset.name,
        "synthetic_fixture": parsed.synthetic_fixture,
        "schema": parsed.schema,
        "alignment_mode": mode,
        "anchor_frame": anchor_frame,
        "anchor_timestamp_ns": anchor_stamp,
        "anchor_camera_center_m": anchor_center.tolist(),
        "anchor_excluded_from_differences": True,
        "coordinate_frame": RECORDED_FORMAT,
        "sfm_sampling": "sparse" if sparse else "registered",
        "coverage_note": note,
        "methods": method_coverage(samples, compared, labels),
        "common_sample_count": len(common),
        "scored_sample_count": len(scored),
        "scored_frames": [frame for frame, _stamp in scored],
        "difference_reason": reason,
        "position_differences_m": position_differences,
        "rotation_differences_deg": rotation_differences,
        "rotation_reason": rotation_reason,
        "imu_uses_rgbd_assistance": True,
        "scale": {
            "pose_units": parsed.pose_units,
            "source": parsed.scale.get("source"),
            "coefficient_m_per_unit": parsed.coefficient,
            "applied_again": False,
        },
        "input": {
            "sfm": str(sfm_path.resolve()),
            "sfm_sha256": sha256_file(sfm_path),
            "source_fingerprint": parsed.source_fingerprint,
            "upstream_commit": parsed.upstream_commit,
            "world_frame": str(world_frame_path.resolve()),
            "world_frame_sha256": sha256_file(world_frame_path),
            "comparison": str(comparison_csv.resolve()),
            "comparison_sha256": sha256_file(comparison_csv),
            "rgb_timestamps": str((dataset / "rgb_timestamps.csv").resolve()),
            "rgb_timestamps_sha256": sha256_file(dataset / "rgb_timestamps.csv"),
        },
        "geometry_validation": validation,
    }


def coverage_note(
    sfm_name: str,
    samples: Sequence[CameraSample],
    compared: Mapping[str, Mapping[tuple[int, int], CameraSample]],
) -> str:
    frames = [sample.frame for sample in samples]
    return (
        f"{sfm_name}: {len(samples)} registered frames from f{frames[0]} to f{frames[-1]}. "
        "Missing RGB frames are left empty. "
        f"{RGBD_LABEL}: {len(compared[RGBD_SOURCE])} frames. "
        f"{IMU_LABEL}: {len(compared[IMU_SOURCE])} frames. "
        "Each method keeps its own frames."
    )


def method_coverage(
    samples: Sequence[CameraSample],
    compared: Mapping[str, Mapping[tuple[int, int], CameraSample]],
    labels: Mapping[str, str],
) -> dict[str, Any]:
    def pack(name: str, rows: Sequence[CameraSample], *, frames: bool = False) -> dict[str, Any]:
        ordered = sorted(rows, key=lambda sample: sample.frame)
        numbers = [sample.frame for sample in ordered]
        packed: dict[str, Any] = {
            "label": labels[name],
            "count": len(ordered),
            "first_frame": numbers[0],
            "last_frame": numbers[-1],
            "gaps": [
                [left, right]
                for left, right in zip(numbers, numbers[1:], strict=False)
                if right > left + 1
            ],
        }
        if frames:
            packed["frames"] = numbers
        if name == IMU_SOURCE:
            packed["uses_rgbd_assistance"] = True
        return packed

    return {
        SFM_SOURCE: pack(SFM_SOURCE, samples, frames=True),
        RGBD_SOURCE: pack(RGBD_SOURCE, tuple(compared[RGBD_SOURCE].values())),
        IMU_SOURCE: pack(IMU_SOURCE, tuple(compared[IMU_SOURCE].values())),
    }


def difference_table(
    keys: Sequence[tuple[int, int]],
    sfm: Mapping[tuple[int, int], CameraSample],
    compared: Mapping[str, Mapping[tuple[int, int], CameraSample]],
    labels: Mapping[str, str],
    *,
    angles: bool,
) -> dict[str, Any]:
    series = {
        SFM_SOURCE: sfm,
        RGBD_SOURCE: compared[RGBD_SOURCE],
        IMU_SOURCE: compared[IMU_SOURCE],
    }
    names = (SFM_SOURCE, RGBD_SOURCE, IMU_SOURCE)
    result: dict[str, Any] = {}
    for index, left in enumerate(names):
        for right in names[index + 1 :]:
            if angles:
                values = rotation_angles_deg(
                    np.stack([_rotation(series[left][key]) for key in keys]),
                    np.stack([_rotation(series[right][key]) for key in keys]),
                )
                result[f"{labels[left]} / {labels[right]}"] = {
                    "count": int(values.size),
                    "rmse_deg": float(np.sqrt(np.mean(values**2))),
                    "median_deg": float(np.median(values)),
                    "max_deg": float(np.max(values)),
                }
            else:
                delta = np.stack([series[left][key].center for key in keys]) - np.stack(
                    [series[right][key].center for key in keys]
                )
                distances = np.linalg.norm(delta, axis=1)
                result[f"{labels[left]} / {labels[right]}"] = {
                    "count": int(distances.size),
                    "rmse_m": float(np.sqrt(np.mean(distances**2))),
                    "median_m": float(np.median(distances)),
                    "max_m": float(np.max(distances)),
                }
    return result


def rotation_angles_deg(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    relative = left @ np.swapaxes(right, -1, -2)
    cosine = (np.trace(relative, axis1=1, axis2=2) - 1.0) / 2.0
    return np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))


def build_sidecar(
    *,
    sidecar: Mapping[str, Any],
    world_frame_path: Path,
    parsed: ParsedSfm,
    sfm_path: Path,
    stamp_path: Path,
    mode: str,
    transform: RigidTransform,
    anchor_frame: int,
    validation: Mapping[str, Any],
    summary: Mapping[str, Any],
) -> dict[str, Any]:
    basis_transform = RigidTransform(np.eye(3), np.zeros(3)) if mode == "copy" else transform
    return {
        "format": RECORDED_FORMAT,
        "recording": sidecar["recording"],
        "frame_kind": sidecar.get("frame_kind", "grassvio-world"),
        "position_unit": "m",
        "documentation": "docs/world_camera_frames.md",
        "reference": sidecar["reference"],
        "rotation_world_from_camera": sidecar["rotation_world_from_camera"],
        "translation_world_from_camera_m": sidecar["translation_world_from_camera_m"],
        "basis_sidecar": str(world_frame_path.resolve()),
        "basis_sidecar_sha256": sha256_file(world_frame_path),
        "pose_convention": "camera-to-parent; translation is the camera center",
        "timestamp_source": "rgb_timestamps.csv index mapped to global_timestamp_ns",
        "source_stamp_table": str(stamp_path.resolve()),
        "source_stamp_sha256": sha256_file(stamp_path),
        "sfm_source": {
            "schema": parsed.schema,
            "path": str(sfm_path.resolve()),
            "sha256": sha256_file(sfm_path),
            "recording": parsed.recording_field,
            "synthetic_fixture": parsed.synthetic_fixture,
            "source_fingerprint": parsed.source_fingerprint,
            "upstream_commit": parsed.upstream_commit,
        },
        "scale": summary["scale"],
        "metric_scale": parsed.scale,
        "alignment": {
            "mode": mode,
            "anchor_frame": anchor_frame,
            "applied": mode == "rigid",
            **basis_transform.metadata(),
        },
        "validation": validation,
        "coverage_note": summary["coverage_note"],
    }


def publish(destination: Path, write: Callable[[Path], None]) -> None:
    """Write a complete export, and leave any previous directory untouched on failure."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{destination.name}-", dir=destination.parent))
    previous: Path | None = None
    committed = False
    try:
        write(staging)
        if destination.exists():
            previous = Path(
                tempfile.mkdtemp(prefix=f".{destination.name}-old-", dir=destination.parent)
            )
            previous.rmdir()
            destination.rename(previous)
        staging.rename(destination)
        committed = True
    finally:
        if not committed and staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
        if previous is not None and previous.exists():
            if not committed and not destination.exists():
                previous.rename(destination)
            elif committed:
                shutil.rmtree(previous, ignore_errors=True)


def write_export(
    destination: Path,
    recording: str,
    samples: Sequence[CameraSample],
    compared: Mapping[str, Mapping[tuple[int, int], CameraSample]],
    anchor_frame: int,
    summary: Mapping[str, Any],
    sidecar: Mapping[str, Any],
) -> None:
    write_sfm_csv(destination / "sfm_world.csv", samples)
    (destination / "world_frame.json").write_text(
        json.dumps(sidecar, indent=2, allow_nan=False) + "\n"
    )
    write_common_csv(
        destination / "common_samples.csv",
        samples,
        compared,
        anchor_frame,
        int(summary["anchor_timestamp_ns"]),
    )
    (destination / "comparison_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    (destination / "summary.md").write_text(summary_markdown(summary))
    write_figures(
        destination,
        recording,
        samples,
        compared,
        anchor_frame,
        str(summary["coverage_note"]),
        sparse=summary["sfm_sampling"] == "sparse",
    )


def write_sfm_csv(path: Path, samples: Sequence[CameraSample]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, CSV_COLUMNS)
        writer.writeheader()
        for sample in samples:
            rotation = _rotation(sample).reshape(-1)
            writer.writerow(
                {
                    "source": SFM_SOURCE,
                    "frame": sample.frame,
                    "timestamp_ns": sample.timestamp_ns,
                    "coordinate_frame": RECORDED_FORMAT,
                    **{
                        name: format_float(float(value))
                        for name, value in zip(WORLD_COLUMNS, sample.center, strict=True)
                    },
                    **{
                        name: format_float(float(value))
                        for name, value in zip(WORLD_ROTATION_COLUMNS, rotation, strict=True)
                    },
                }
            )


def write_common_csv(
    path: Path,
    samples: Sequence[CameraSample],
    compared: Mapping[str, Mapping[tuple[int, int], CameraSample]],
    anchor_frame: int,
    anchor_stamp: int,
) -> None:
    sfm = {(sample.frame, sample.timestamp_ns): sample for sample in samples}
    keys = sorted(set(sfm) & set(compared[RGBD_SOURCE]) & set(compared[IMU_SOURCE]))
    columns = ["frame", "timestamp_ns", "role", "coordinate_frame"]
    for source in (SFM_SOURCE, *COMPARED_SOURCES):
        columns.extend(f"{source}_{name}" for name in WORLD_COLUMNS)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, columns)
        writer.writeheader()
        for key in keys:
            frame, stamp = key
            row: dict[str, Any] = {
                "frame": frame,
                "timestamp_ns": stamp,
                "role": "alignment" if key == (anchor_frame, anchor_stamp) else "scored",
                "coordinate_frame": RECORDED_FORMAT,
            }
            for source, sample in (
                (SFM_SOURCE, sfm[key]),
                (RGBD_SOURCE, compared[RGBD_SOURCE][key]),
                (IMU_SOURCE, compared[IMU_SOURCE][key]),
            ):
                for name, value in zip(WORLD_COLUMNS, sample.center, strict=True):
                    row[f"{source}_{name}"] = format_float(float(value))
            writer.writerow(row)


def summary_markdown(summary: Mapping[str, Any]) -> str:
    lines = [
        f"# {summary['recording']} SfM in GrassVIO world",
        "",
        str(summary["coverage_note"]),
        "",
        f"Anchor f{summary['anchor_frame']} at `{summary['anchor_timestamp_ns']}` "
        "is excluded from the differences.",
        f"Alignment mode: `{summary['alignment_mode']}`.",
        f"IMU series `{IMU_SOURCE}` uses RGB-D assistance.",
        "",
    ]
    if summary["synthetic_fixture"]:
        lines.extend(
            [
                "This export uses a synthetic SfM fixture. It is not a recorded SfM overlay.",
                "",
            ]
        )
    if summary["difference_reason"]:
        lines.append(str(summary["difference_reason"]))
    else:
        lines.append(f"Scored samples: {summary['scored_sample_count']}.")
    lines.append("")
    return "\n".join(lines)


def write_figures(
    destination: Path,
    recording: str,
    samples: Sequence[CameraSample],
    compared: Mapping[str, Mapping[tuple[int, int], CameraSample]],
    anchor_frame: int,
    note: str,
    *,
    sparse: bool,
) -> None:
    series = {
        SFM_SOURCE: list(samples),
        RGBD_SOURCE: list(compared[RGBD_SOURCE].values()),
        IMU_SOURCE: list(compared[IMU_SOURCE].values()),
    }
    labels = {
        SFM_SOURCE: sfm_label(sparse),
        RGBD_SOURCE: RGBD_LABEL,
        IMU_SOURCE: IMU_LABEL,
    }
    save_figure(
        xy_figure(series, labels, anchor_frame, recording, note),
        destination / f"{recording}_xy_overlay",
    )
    save_figure(
        component_figure(series, labels, anchor_frame, recording, note),
        destination / f"{recording}_xyz_components",
    )


def xy_figure(
    series: Mapping[str, Sequence[CameraSample]],
    labels: Mapping[str, str],
    anchor_frame: int,
    recording: str,
    note: str,
) -> Figure:
    figure, axis = plt.subplots(figsize=(7.4, 6.2))
    for name in (RGBD_SOURCE, IMU_SOURCE, SFM_SOURCE):
        draw_xy(axis, series[name], COLORS[name], labels[name], markers=name == SFM_SOURCE)
    anchor = next(sample for sample in series[SFM_SOURCE] if sample.frame == anchor_frame)
    axis.scatter(
        [anchor.center[0]],
        [anchor.center[1]],
        s=46,
        marker="o",
        facecolors="white",
        edgecolors="#152940",
        linewidths=1.3,
        zorder=5,
        label=f"f{anchor_frame} anchor",
    )
    axis.set_aspect("equal", adjustable="datalim")
    axis.grid(True, linewidth=0.4, alpha=0.4)
    axis.set_xlabel("World X (m)")
    axis.set_ylabel("World Y (m)")
    axis.set_title(f"{recording} top view")
    axis.legend(loc="best", fontsize=8, frameon=False)
    figure.suptitle("GrassVIO world", fontsize=12)
    figure.text(0.02, 0.01, note, fontsize=7.5, color="#52667d")
    figure.tight_layout(rect=(0.02, 0.08, 0.98, 0.94))
    return figure


def component_figure(
    series: Mapping[str, Sequence[CameraSample]],
    labels: Mapping[str, str],
    anchor_frame: int,
    recording: str,
    note: str,
) -> Figure:
    figure, axes = plt.subplots(3, 1, figsize=(8.2, 7.2), sharex=True)
    axis_names = ("World X (m)", "World Y (m)", "World Z (m)")
    for index, (axis, ylabel) in enumerate(zip(axes, axis_names, strict=True)):
        for name in (RGBD_SOURCE, IMU_SOURCE, SFM_SOURCE):
            draw_component(
                axis,
                series[name],
                index,
                COLORS[name],
                labels[name],
                markers=name == SFM_SOURCE,
            )
        axis.axvline(anchor_frame, color="#152940", linewidth=0.8, alpha=0.5)
        axis.set_ylabel(ylabel)
        axis.grid(True, linewidth=0.4, alpha=0.4)
    axes[0].set_title(f"{recording} position components")
    axes[0].legend(loc="best", fontsize=8, frameon=False)
    axes[-1].set_xlabel("RGB frame")
    figure.suptitle("GrassVIO world", fontsize=12)
    figure.text(0.02, 0.01, note, fontsize=7.5, color="#52667d")
    figure.tight_layout(rect=(0.02, 0.07, 0.98, 0.94))
    return figure


def draw_xy(
    axis: Axes, samples: Sequence[CameraSample], color: str, label: str, *, markers: bool
) -> None:
    ordered = sorted(samples, key=lambda sample: sample.frame)
    frames = np.array([sample.frame for sample in ordered])
    points = np.vstack([sample.center for sample in ordered])
    for index, chunk in enumerate(consecutive_chunks(frames)):
        axis.plot(
            points[chunk, 0],
            points[chunk, 1],
            color=color,
            linewidth=1.6,
            marker="o" if markers or len(chunk) == 1 else None,
            markersize=3.4 if markers else 2.6,
            label=label if index == 0 else None,
        )


def draw_component(
    axis: Axes,
    samples: Sequence[CameraSample],
    component: int,
    color: str,
    label: str,
    *,
    markers: bool,
) -> None:
    ordered = sorted(samples, key=lambda sample: sample.frame)
    frames = np.array([sample.frame for sample in ordered])
    values = np.array([sample.center[component] for sample in ordered])
    for index, chunk in enumerate(consecutive_chunks(frames)):
        axis.plot(
            frames[chunk],
            values[chunk],
            color=color,
            linewidth=1.5,
            marker="o" if markers or len(chunk) == 1 else None,
            markersize=3.2 if markers else 2.4,
            label=label if index == 0 else None,
        )


def save_figure(figure: Figure, stem: Path) -> None:
    require_public(figure)
    figure.savefig(stem.with_suffix(".png"), dpi=160)
    figure.savefig(stem.with_suffix(".pdf"))
    plt.close(figure)


def format_float(value: float) -> str:
    return format(value, ".17g")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _rotation(sample: CameraSample) -> np.ndarray:
    if sample.rotation is None:
        raise ValueError(f"f{sample.frame} has no camera rotation")
    return sample.rotation


if __name__ == "__main__":
    raise SystemExit(main())
