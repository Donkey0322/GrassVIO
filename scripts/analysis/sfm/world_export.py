"""Place a metric reconstruction into one recording's GrassVIO world.

The rigid transform is the same one used for the camera poses:
``T_world_from_camera(anchor) @ inverse(T_sfm_from_camera(anchor))``.
Landmarks and registered-depth samples use that transform and no extra scale.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from channels.sfm.map import write_depth_map
from scripts.analysis.sfm.import_trajectory import (
    RECORDED_FORMAT,
    CameraSample,
    alignment_mode,
    apply_rigid,
    bind_timestamps,
    build_sidecar,
    check_anchor,
    import_sfm,
    parse_sfm,
    preserved_geometry,
    read_anchor,
    read_object,
    rgb_stamps,
    write_sfm_csv,
)
from scripts.analysis.trajectory_world import source_frame
from scripts.plot.trajectory_frames import RigidTransform

_WORLD_NOTE = (
    "comparison trajectory was not provided; SfM poses and the sparse cloud "
    "were still placed in the GrassVIO world"
)


def export_world(
    dataset: Path,
    sfm_path: Path,
    world_frame_path: Path,
    output: Path,
    comparison_csv: Path | None = None,
) -> dict[str, Any]:
    """Write the world trajectory. A comparison CSV also writes the overlay."""
    output.mkdir(parents=True, exist_ok=True)
    if comparison_csv is not None:
        return import_sfm(dataset, sfm_path, world_frame_path, comparison_csv, output)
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
    anchor_poses = {
        sample.frame: (sample.timestamp_ns, sample.center, _rotation(sample)) for sample in samples
    }
    transform, _metadata = source_frame(dataset, anchor_poses, world_frame_path)
    mode = alignment_mode(parsed, samples, sidecar, anchor_frame, anchor_rotation, anchor_center)
    world_samples = samples if mode == "copy" else apply_rigid(samples, transform)
    check_anchor(world_samples, anchor_frame, anchor_rotation, anchor_center)
    validation = preserved_geometry(samples, world_samples)
    summary = {
        "recording": dataset.name,
        "synthetic_fixture": parsed.synthetic_fixture,
        "alignment_mode": mode,
        "anchor_frame": anchor_frame,
        "anchor_timestamp_ns": anchor_stamp,
        "coordinate_frame": RECORDED_FORMAT,
        "scored_sample_count": 0,
        "difference_reason": _WORLD_NOTE,
        "coverage_note": _WORLD_NOTE,
        "scale": {
            "pose_units": parsed.pose_units,
            "source": parsed.scale.get("source"),
            "coefficient_m_per_unit": parsed.coefficient,
            "applied_again": False,
        },
        "geometry_validation": validation,
    }
    written = build_sidecar(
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
    write_sfm_csv(output / "sfm_world.csv", world_samples)
    (output / "world_frame.json").write_text(json.dumps(written, indent=2, allow_nan=False) + "\n")
    (output / "summary.md").write_text(f"# {dataset.name}\n\n{_WORLD_NOTE}\n")
    return summary


def alignment_transform(world_frame_path: Path) -> RigidTransform:
    """Return the rigid map stored beside an exported SfM trajectory."""
    payload = json.loads(world_frame_path.read_text())
    alignment = payload["alignment"]
    if alignment.get("applied") is not True:
        return RigidTransform(np.eye(3), np.zeros(3))
    rotation = np.asarray(alignment["rotation"], dtype=np.float64)
    translation = np.asarray(alignment["translation_m"], dtype=np.float64)
    return RigidTransform(rotation, translation)


def write_world_cloud(points: np.ndarray, transform: RigidTransform, path: Path) -> int:
    """Apply ``transform`` to the sparse cloud and write an ASCII PLY."""
    finite = points[np.isfinite(points).all(axis=1)] if len(points) else np.empty((0, 3))
    mapped = np.asarray(transform.apply(finite), dtype=np.float64) if len(finite) else finite
    _write_ply(path, mapped)
    return int(len(mapped))


def write_world_depth_map(
    samples: np.ndarray, transform: RigidTransform, directory: Path
) -> dict[str, Any]:
    """Rasterize registered depth after the same rigid transform as the poses."""
    finite = samples[np.isfinite(samples).all(axis=1)] if len(samples) else np.empty((0, 3))
    mapped = np.asarray(transform.apply(finite), dtype=np.float64) if len(finite) else finite
    return write_depth_map(
        mapped,
        directory,
        frame_name=RECORDED_FORMAT,
        note=(
            "registered depth posed by image-only SfM, then the GrassVIO anchor transform; "
            "empty bins have no depth sample"
        ),
    )


def _rotation(sample: CameraSample) -> np.ndarray:
    if sample.rotation is None:
        raise ValueError(f"f{sample.frame} has no camera rotation")
    return sample.rotation


def _write_ply(path: Path, points: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "ply",
        "format ascii 1.0",
        f"element vertex {len(points)}",
        "property float x",
        "property float y",
        "property float z",
        "end_header",
    ]
    lines.extend(f"{point[0]:.8g} {point[1]:.8g} {point[2]:.8g}" for point in points)
    path.write_text("\n".join(lines) + "\n")
