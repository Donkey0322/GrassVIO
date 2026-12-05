"""Convert recorded camera trajectories into the GrassVIO world frame.

The conversion follows ``docs/world_camera_frames.md``. Each recording's
gravity anchor is treated as camera frame 0 for the conversion: its gravity
defines the world axes, its SIFT feature depth estimates the grass-top depth,
and the documented grass height supplies the ground offset. OpenVINS camera
poses are then rigidly registered from their own gravity-aligned world into
the resulting world frame.
"""

# OpenCV image reads and NumPy operations are partially typed by their stubs.
# pyright: reportAttributeAccessIssue=false, reportUnknownArgumentType=false
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import cv2
import numpy as np

from channels.calibration import COLOR
from channels.camera_world import (
    DEFAULT_GRASS_HEIGHT_M,
    CameraToWorldConverter,
    convert_camera_pose_to_world,
)
from channels.rgbd.pose.backprojection import bilinear_depth
from channels.rgbd.pose.depth_alignment import align_depth_to_color
from channels.rgbd.trajectory.drawing import SpatialFrame, write_series_plot
from channels.rgbd.trajectory.model import PlotSeries
from channels.trajectory.io import (
    read_trajectory,
    trajectory_coordinate_frame,
    write_trajectory,
    write_tum,
)
from channels.trajectory.types import TrajectoryPoint
from extract.frames import Frame, read_frames
from extract.repo import repo_root
from extract.timestamps import depth_row_for_rgb, load_stamp_table

RECORDING_PREFIX = "20261119"
WORLD_TRAJECTORY_FILENAME = "world_trajectory.csv"
WORLD_TUM_FILENAME = "world_trajectory.tum"
WORLD_METADATA_FILENAME = "world_frame.json"
MIN_DEPTH_FEATURES = 3


@dataclass(frozen=True)
class GravityAnchor:
    """Camera pitch/roll reference read from ``gravity_unit_vector.csv``."""

    frame: int
    timestamp_ns: int
    gravity_camera: np.ndarray
    provenance: dict[str, object] | None = None

    @property
    def gravity_norm(self) -> float:
        return float(np.linalg.norm(self.gravity_camera))


@dataclass(frozen=True)
class FeatureDepthEstimate:
    """Gravity-plane depth from SIFT features at the gravity anchor."""

    grass_depth_m: float
    sift_feature_count: int
    depth_feature_count: int
    plane_inlier_count: int
    depth_frame: str
    depth_gap_ns: int
    feature_depth_mean_m: float
    depth_median_m: float
    camera_height_m: float
    plane_height_mad_m: float


def read_gravity_anchor(dataset: Path) -> GravityAnchor:
    """Read the one-row gravity table and validate its camera-frame convention."""
    path = dataset / "gravity_unit_vector.csv"
    if not path.is_file():
        raise FileNotFoundError(f"gravity table does not exist: {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 1:
        raise ValueError(f"{path} must contain exactly one data row")
    row = rows[0]
    coordinate_frame = row.get("coordinate_frame", "")
    if coordinate_frame != "rgb_camera_at_common_anchor":
        raise ValueError(f"{path} has unsupported coordinate_frame {coordinate_frame!r}")
    try:
        frame = int(row["frame"])
        timestamp_ns = int(row["timestamp_ns"])
        gravity = np.array(
            [
                float(row["gravity_unit_x"]),
                float(row["gravity_unit_y"]),
                float(row["gravity_unit_z"]),
            ],
            dtype=np.float64,
        )
    except (KeyError, ValueError) as error:
        raise ValueError(f"{path} has invalid gravity fields") from error
    if row.get("recording", dataset.name) != dataset.name:
        raise ValueError(f"{path} recording does not match {dataset.name}")
    anchor = GravityAnchor(
        frame,
        timestamp_ns,
        gravity,
        {
            "source": "rest accelerometer transported with bias-corrected gyro",
            "source_file": str(path.resolve()),
            "gyro_bias_source": row.get("gyro_bias_source") or "GrassVIO alignment.txt",
            "depends_on_rgbd": True,
            "table": row,
        },
    )
    if not math.isfinite(anchor.gravity_norm) or abs(anchor.gravity_norm - 1.0) > 1e-6:
        raise ValueError(f"{path} gravity must be a unit vector")
    return anchor


def _has_image_stream(root: Path) -> bool:
    rgb = root / "rgb"
    depth = root / "depth"
    return (
        (root / "rgb_timestamps.csv").is_file()
        and (root / "depth_timestamps.csv").is_file()
        and rgb.is_dir()
        and depth.is_dir()
        and next(rgb.glob("*.png"), None) is not None
        and next(depth.glob("*.png"), None) is not None
    )


def resolve_image_root(dataset: Path, image_root: Path | None) -> Path:
    """Find the color/depth images belonging to a component-CSV recording."""
    if image_root is not None:
        candidate = image_root if image_root.name == dataset.name else image_root / dataset.name
        if not _has_image_stream(candidate):
            raise FileNotFoundError(f"no complete RGB/depth image stream under {candidate}")
        return candidate
    candidates = (dataset, repo_root() / "out" / "extract" / dataset.name)
    for candidate in candidates:
        if _has_image_stream(candidate):
            return candidate
    raise FileNotFoundError(
        f"{dataset.name} has no RGB/depth PNG stream; run extract for the recording "
        "or pass --image-root"
    )


def verify_image_anchor(image_root: Path, anchor: GravityAnchor) -> Frame:
    frames = read_frames(image_root / "rgb_timestamps.csv")
    matching = [frame for frame in frames if frame.index == anchor.frame]
    if not matching:
        raise ValueError(f"{image_root} does not contain gravity anchor frame {anchor.frame}")
    frame = matching[0]
    if frame.global_timestamp_ns != anchor.timestamp_ns:
        raise ValueError(
            f"gravity anchor timestamp {anchor.timestamp_ns} does not match "
            f"frame {anchor.frame}: {frame.global_timestamp_ns}"
        )
    return frame


def estimate_feature_depth(image_root: Path, anchor: GravityAnchor) -> FeatureDepthEstimate:
    """Estimate ``Z_c^0`` from SIFT feature depths at the anchor camera."""
    frame = verify_image_anchor(image_root, anchor)
    rgb_path = image_root / "rgb" / frame.filename
    gray = cv2.imread(str(rgb_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError(f"could not read color image: {rgb_path}")
    keypoints = cv2.SIFT_create().detect(gray, None)
    if not keypoints:
        raise ValueError(f"SIFT found no features in anchor frame {anchor.frame}")
    points = np.asarray([keypoint.pt for keypoint in keypoints], dtype=np.float64)

    depth_pair = depth_row_for_rgb(
        load_stamp_table(image_root / "depth_timestamps.csv"),
        frame.global_timestamp_ns,
    )
    if depth_pair is None:
        raise ValueError(f"no depth frame near gravity anchor frame {anchor.frame}")
    depth_row, depth_gap_ns = depth_pair
    depth_path = image_root / "depth" / depth_row["filename"]
    raw_depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
    if raw_depth is None:
        raise ValueError(f"could not read depth image: {depth_path}")
    aligned_depth_mm = align_depth_to_color(np.asarray(raw_depth))
    depths_m = bilinear_depth(aligned_depth_mm, points) * 0.001
    valid_mask = np.isfinite(depths_m) & (depths_m > 0.0)
    valid_points = points[valid_mask]
    valid_depths = depths_m[valid_mask]
    if len(valid_depths) < MIN_DEPTH_FEATURES:
        raise ValueError(
            f"only {len(valid_depths)} SIFT features have valid depth at frame {anchor.frame}; "
            "pass --grass-depth-m to override"
        )

    rays = np.linalg.solve(
        COLOR.matrix(),
        np.column_stack((valid_points, np.ones(len(valid_points)))).T,
    ).T
    ground_coordinates = valid_depths * (rays @ anchor.gravity_camera)
    positive = ground_coordinates > 0.0
    ground_coordinates = ground_coordinates[positive]
    valid_depths = valid_depths[positive]
    if len(ground_coordinates) < MIN_DEPTH_FEATURES:
        raise ValueError(
            f"only {len(ground_coordinates)} SIFT features lie below the camera "
            f"at frame {anchor.frame}; pass --grass-depth-m to override"
        )
    plane_height = float(np.median(ground_coordinates))
    plane_mad = float(np.median(np.abs(ground_coordinates - plane_height)))
    tolerance = max(0.05, 3.0 * 1.4826 * plane_mad)
    inliers = np.abs(ground_coordinates - plane_height) <= tolerance
    if np.count_nonzero(inliers) < MIN_DEPTH_FEATURES:
        raise ValueError(f"too few ground-plane SIFT features at frame {anchor.frame}")
    ground_depths = valid_depths[inliers]
    plane_height = float(np.median(ground_coordinates[inliers]))
    if anchor.gravity_camera[2] <= 1e-6:
        raise ValueError("gravity has no forward/down depth component in the camera")
    grass_depth = plane_height / float(anchor.gravity_camera[2])
    return FeatureDepthEstimate(
        grass_depth_m=grass_depth,
        sift_feature_count=len(keypoints),
        depth_feature_count=int(np.count_nonzero(valid_mask)),
        plane_inlier_count=int(np.count_nonzero(inliers)),
        depth_frame=depth_row["filename"],
        depth_gap_ns=depth_gap_ns,
        feature_depth_mean_m=float(np.mean(ground_depths)),
        depth_median_m=float(np.median(ground_depths)),
        camera_height_m=plane_height,
        plane_height_mad_m=plane_mad,
    )


def _nearest_anchor_point(
    points: list[TrajectoryPoint],
    anchor: GravityAnchor,
) -> TrajectoryPoint:
    matches = [point for point in points if point.frame == anchor.frame]
    if len(matches) == 1:
        point = matches[0]
        if point.timestamp_ns != anchor.timestamp_ns:
            raise ValueError(
                f"OpenVINS frame {anchor.frame} timestamp {point.timestamp_ns} "
                f"does not match gravity timestamp {anchor.timestamp_ns}"
            )
        return point
    timestamp_matches = [point for point in points if point.timestamp_ns == anchor.timestamp_ns]
    if len(timestamp_matches) == 1:
        return timestamp_matches[0]
    raise ValueError(
        f"OpenVINS trajectory has no unique pose for gravity anchor frame {anchor.frame}"
    )


def _matrix_values(rotation: np.ndarray) -> list[list[float]]:
    return [[float(value) for value in row] for row in rotation]


def _vector_values(vector: np.ndarray) -> list[float]:
    return [float(value) for value in vector]


def _convert_points(
    source: list[TrajectoryPoint],
    anchor_point: TrajectoryPoint,
    converter: CameraToWorldConverter,
) -> list[TrajectoryPoint]:
    converted: list[TrajectoryPoint] = []
    for point in source:
        position, rotation = convert_camera_pose_to_world(
            converter,
            point.position_m,
            point.rotation_world_from_body,
            reference_position_source_world_m=anchor_point.position_m,
            reference_rotation_source_world_from_camera=anchor_point.rotation_world_from_body,
        )
        converted.append(
            TrajectoryPoint(
                timestamp_ns=point.timestamp_ns,
                position_m=position,
                rotation_world_from_body=rotation,
                source="openvins_camera_world",
                frame=point.frame,
                source_frame=point.source_frame,
            )
        )
    return converted


def _write_json(path: Path, value: dict[str, object]) -> None:
    partial = path.with_suffix(".json.partial")
    partial.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    partial.replace(path)


def _write_world_trajectories(
    destination: Path,
    points: list[TrajectoryPoint],
    metadata: dict[str, object],
) -> tuple[Path, Path, Path]:
    destination.mkdir(parents=True, exist_ok=True)
    csv_path = destination / WORLD_TRAJECTORY_FILENAME
    tum_path = destination / WORLD_TUM_FILENAME
    metadata_path = destination / WORLD_METADATA_FILENAME

    csv_partial = csv_path.with_suffix(".csv.partial")
    write_trajectory(csv_partial, points, coordinate_frame="grassvio-world-frame-v1")
    csv_partial.replace(csv_path)

    tum_partial = tum_path.with_suffix(".tum.partial")
    write_tum(tum_partial, points, points[0].timestamp_ns)
    tum_partial.replace(tum_path)

    _write_json(metadata_path, metadata)
    return csv_path, tum_path, metadata_path


def build_ground_frame(
    dataset: Path,
    anchor: GravityAnchor,
    *,
    grass_height_m: float,
    grass_depth_override_m: float | None,
    image_root: Path | None,
) -> tuple[CameraToWorldConverter, dict[str, object]]:
    """Build the shared ground frame from gravity already expressed at the camera anchor."""
    if abs(anchor.gravity_norm - 1.0) > 1e-6 or not math.isfinite(anchor.gravity_norm):
        raise ValueError(f"{dataset.name} anchor gravity must be a unit vector")
    if anchor.gravity_camera[2] <= 1e-6:
        raise ValueError(
            f"{dataset.name} anchor optical axis does not intersect the grass in front"
        )
    if grass_depth_override_m is None:
        image_root = resolve_image_root(dataset, image_root)
        depth = estimate_feature_depth(image_root, anchor)
    else:
        depth = FeatureDepthEstimate(
            grass_depth_m=float(grass_depth_override_m),
            sift_feature_count=0,
            depth_feature_count=0,
            plane_inlier_count=0,
            depth_frame="",
            depth_gap_ns=0,
            feature_depth_mean_m=float(grass_depth_override_m),
            depth_median_m=float(grass_depth_override_m),
            camera_height_m=float(grass_depth_override_m) * anchor.gravity_camera[2],
            plane_height_mad_m=0.0,
        )
        if image_root is not None:
            image_root = resolve_image_root(dataset, image_root)
            verify_image_anchor(image_root, anchor)

    converter = CameraToWorldConverter(
        gravity_camera=anchor.gravity_camera,
        grass_depth_m=depth.grass_depth_m,
        grass_height_m=grass_height_m,
    )
    world_gravity = converter.rotation_world_from_camera @ anchor.gravity_camera
    if not np.allclose(world_gravity, [0.0, 0.0, -1.0], atol=1e-9):
        raise RuntimeError("converted anchor gravity is not world down")

    stamps = (
        dataset / "rgb_timestamps.csv" if image_root is None else image_root / "rgb_timestamps.csv"
    )
    if image_root is None and stamps.is_file():
        verify_image_anchor(dataset, anchor)
    metadata: dict[str, object] = {
        "format": "grassvio-world-frame-v1",
        "recording": dataset.name,
        "frame_kind": "grassvio-world",
        "gravity_provenance": anchor.provenance,
        "documentation": "docs/world_camera_frames.md",
        "source_stamp_table": str(stamps.resolve()) if stamps.is_file() else None,
        "camera_convention": "OpenCV: x right, y down, z optical forward",
        "world_convention": {
            "axes": "x heading, y left, z up; right-handed",
            "origin": "ground directly below the reference camera",
            "ground": "z_w = 0",
            "grass_top": "z_w = grass_height_m",
        },
        "reference": {
            "role": "camera frame 0 for this conversion",
            "frame": anchor.frame,
            "timestamp_ns": anchor.timestamp_ns,
        },
        "gravity_down_camera": _vector_values(anchor.gravity_camera),
        "gravity_world": _vector_values(world_gravity),
        "rotation_world_from_camera": _matrix_values(converter.rotation_world_from_camera),
        "translation_world_from_camera_m": _vector_values(converter.translation_world_from_camera),
        "grass_depth_m": depth.grass_depth_m,
        "grass_depth_estimate": {
            "method": (
                "override"
                if grass_depth_override_m is not None
                else "gravity-constrained ground-plane inliers from SIFT feature depth"
            ),
            "image_root": None if image_root is None else str(image_root.resolve()),
            "sift_feature_count": depth.sift_feature_count,
            "depth_feature_count": depth.depth_feature_count,
            "plane_inlier_count": depth.plane_inlier_count,
            "depth_frame": depth.depth_frame,
            "depth_gap_ns": depth.depth_gap_ns,
            "feature_depth_mean_m": depth.feature_depth_mean_m,
            "depth_median_m": depth.depth_median_m,
            "plane_height_m": depth.camera_height_m,
            "plane_height_mad_m": depth.plane_height_mad_m,
        },
        "grass_height_m": grass_height_m,
        "grass_height_source": "CLI/default assumption",
        "camera_height_above_ground_m": float(converter.camera_center_world_m[2]),
        "camera_height_above_grass_m": converter.camera_height_above_grass_m,
        "position_unit": "m",
        "rotation": "rotation_world_from_camera maps camera-frame vectors to world",
    }
    return converter, metadata


def convert_recording(
    dataset: Path,
    destination: Path,
    *,
    grass_height_m: float,
    grass_depth_override_m: float | None,
    image_root: Path | None,
    source_path: Path | None = None,
) -> tuple[Path, Path, Path, dict[str, object]]:
    """Convert one recording and write its world trajectory products."""
    source_path = source_path or (
        repo_root()
        / "out"
        / "analysis"
        / "openvins"
        / dataset.name
        / "runtime"
        / "openvins_camera_trajectory.csv"
    )
    if source_path.resolve() == (destination / WORLD_TRAJECTORY_FILENAME).resolve():
        raise ValueError(f"{destination}: world output would overwrite the source trajectory")
    source = read_trajectory(source_path)
    if not source:
        raise ValueError(f"OpenVINS trajectory is empty: {source_path}")
    kind = trajectory_coordinate_frame(source_path)
    if kind is not None:
        sidecar = source_path.parent / "world_frame.json"
        metadata = json.loads(sidecar.read_text())
        if (
            kind != "grassvio-world-frame-v1"
            or metadata["format"] != kind
            or metadata["recording"] != dataset.name
        ):
            raise ValueError(f"{sidecar}: expected GrassVIO world metadata for {dataset.name}")
        paths = _write_world_trajectories(destination, source, metadata)
        return *paths, metadata
    anchor = read_gravity_anchor(dataset)
    anchor_point = _nearest_anchor_point(source, anchor)

    converter, metadata = build_ground_frame(
        dataset,
        anchor,
        grass_height_m=grass_height_m,
        grass_depth_override_m=grass_depth_override_m,
        image_root=image_root,
    )
    world = _convert_points(source, anchor_point, converter)
    rotation = converter.rotation_world_from_camera @ anchor_point.rotation_world_from_body.T
    translation = converter.translation_world_from_camera - rotation @ anchor_point.position_m
    metadata.update(
        source_trajectory=str(source_path.resolve()),
        source_pose_count=len(source),
        output_pose_count=len(world),
        source_world_to_world_rotation=_matrix_values(rotation),
        source_world_to_world_translation_m=_vector_values(translation),
        alignment="registered at the saved OpenVINS camera anchor pose",
        support_frames=[point.frame for point in source],
    )
    paths = _write_world_trajectories(destination, world, metadata)
    return *paths, metadata


def plot_world_trajectory(path: Path) -> Path:
    """Draw the independently registered OpenVINS path in its own world frame."""
    points = read_trajectory(path)
    if not points:
        raise ValueError(f"empty world trajectory: {path}")
    breaks = tuple(
        left.frame is not None and right.frame is not None and right.frame > left.frame + 1
        for left, right in zip(points, points[1:], strict=False)
    )
    series = PlotSeries(
        "OpenVINS", "#c2410c", np.vstack([point.position_m for point in points]), breaks
    )
    output = path.with_suffix(".svg")
    last = points[-1].frame
    write_series_plot(
        output,
        [series],
        "OpenVINS · GrassVIO world frame",
        origin=points[0].position_m,
        end=points[-1].position_m,
        end_label=f"frame {last}" if last is not None else "",
        frame=SpatialFrame.GRASSVIO_WORLD,
    )
    return output


def parse_args(argv: list[str]) -> argparse.Namespace:
    root = repo_root()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "datasets",
        nargs="*",
        type=Path,
        help="Recording directories. Defaults to dataset/<recording-prefix>*.",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=root / "dataset",
        help="Root used when no recording directories are passed",
    )
    parser.add_argument(
        "--recording-prefix",
        default=RECORDING_PREFIX,
        help="Recording prefix used when no directories are passed",
    )
    parser.add_argument(
        "--image-root",
        type=Path,
        default=None,
        help="Root containing <recording>/rgb and <recording>/depth; otherwise auto-detect",
    )
    parser.add_argument(
        "--out-root",
        type=Path,
        default=None,
        help="Write to <out-root>/<recording>; default is each input recording directory",
    )
    parser.add_argument(
        "--grass-height-m",
        type=float,
        default=DEFAULT_GRASS_HEIGHT_M,
        help="Average grass height d_w, in meters",
    )
    parser.add_argument(
        "--grass-depth-m",
        type=float,
        default=None,
        help="Override Z_c and skip feature-depth estimation",
    )
    parser.add_argument(
        "--source-trajectory", type=Path, help="Override runtime CSV for one recording"
    )
    parser.add_argument("--plot", action="store_true", help="Also write the world trajectory SVG")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    if not math.isfinite(args.grass_height_m) or args.grass_height_m < 0.0:
        print("error: --grass-height-m must be finite and non-negative", file=sys.stderr)
        return 2
    if args.grass_depth_m is not None and (
        not math.isfinite(args.grass_depth_m) or args.grass_depth_m <= 0.0
    ):
        print("error: --grass-depth-m must be finite and strictly positive", file=sys.stderr)
        return 2

    if args.datasets:
        datasets = [path.resolve() for path in args.datasets]
    else:
        root = args.dataset_root.resolve()
        if not root.is_dir():
            print(f"error: dataset root does not exist: {root}", file=sys.stderr)
            return 1
        datasets = sorted(
            path.resolve()
            for path in root.iterdir()
            if path.is_dir() and path.name.startswith(args.recording_prefix)
        )
    if not datasets:
        print("error: no recording directories selected", file=sys.stderr)
        return 2

    if args.source_trajectory is not None and len(datasets) != 1:
        print("error: --source-trajectory requires one recording", file=sys.stderr)
        return 2
    try:
        for dataset in datasets:
            if not dataset.is_dir():
                raise FileNotFoundError(f"recording directory does not exist: {dataset}")
            destination = (
                dataset if args.out_root is None else args.out_root.resolve() / dataset.name
            )
            csv_path, tum_path, metadata_path, metadata = convert_recording(
                dataset,
                destination,
                grass_height_m=args.grass_height_m,
                grass_depth_override_m=args.grass_depth_m,
                image_root=args.image_root,
                source_path=args.source_trajectory,
            )
            depth = cast(float, metadata["grass_depth_m"])
            height = cast(float, metadata["camera_height_above_grass_m"])
            poses = cast(int, metadata["output_pose_count"])
            print(f"{dataset.name}: {poses} poses, Z_c={depth:.4f} m, camera height={height:.4f} m")
            print(f"  {csv_path}")
            print(f"  {tum_path}")
            print(f"  {metadata_path}")
            if args.plot:
                print(f"  {plot_world_trajectory(csv_path)}")
    except (FileNotFoundError, OSError, ValueError, RuntimeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
