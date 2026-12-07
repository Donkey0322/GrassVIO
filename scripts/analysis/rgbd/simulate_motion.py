"""Command-line entry for the GrassVIO planar simulator."""

# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false

from __future__ import annotations

import argparse
import csv
import json
import math
import shlex
import sys
from pathlib import Path

import cv2
import numpy as np

from channels.calibration import COLOR, DEPTH, DEPTH_SCALE
from channels.geometry import camera_pose_world, relative_transform
from channels.imu.simulation import synthesize_imu
from channels.rgbd.simulation.files import filename as _filename
from channels.rgbd.simulation.files import write_image as _write_image
from channels.rgbd.simulation.files import write_timestamps as _write_timestamps
from channels.rgbd.simulation.photometric import PhotometricPerturbation
from channels.rgbd.simulation.photometric import add_arguments as _add_photometric_arguments
from channels.rgbd.simulation.photometric import apply as _apply_photometric
from channels.rgbd.simulation.render import depth_planar, warp_coverage_mask, warp_planar
from channels.rgbd.simulation.sequences import load_rgb_frame, perturbed_pose, scale_intrinsics


def _csv_row_count(path: Path) -> int:
    with path.open(newline="") as handle:
        return sum(1 for _ in csv.DictReader(handle))


def _tile(label: str, image: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    bar = 28
    canvas = np.full((height + bar, width, 3), 255, dtype=np.uint8)
    canvas[bar:, :] = image
    cv2.putText(canvas, label, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    return canvas


def _write_preview(path: Path, images: list[tuple[str, np.ndarray]]) -> None:
    columns = min(4, len(images))
    rows = math.ceil(len(images) / columns)
    row_images: list[np.ndarray] = []
    for row in range(rows):
        tiles = [
            _tile(label, image) for label, image in images[row * columns : (row + 1) * columns]
        ]
        while len(tiles) < columns:
            tiles.append(np.full(tiles[0].shape, 255, dtype=np.uint8))
        row_images.append(cv2.hconcat(tiles))
    montage = cv2.vconcat(row_images)
    _write_image(path, montage)


def _write_imu_csv(
    path: Path,
    samples: list[tuple[int, tuple[float, float, float]]],
    fieldnames: list[str],
) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for timestamp_ns, values in samples:
            writer.writerow(
                {
                    "timestamp_ns": timestamp_ns,
                    fieldnames[1]: values[0],
                    fieldnames[2]: values[1],
                    fieldnames[3]: values[2],
                }
            )


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate planar grass frame pairs with known 6-DoF ground truth."
    )
    parser.add_argument(
        "dataset",
        nargs="?",
        type=Path,
        help="Extracted recording directory, e.g. out/extract/<bag>",
    )
    parser.add_argument("--list", action="store_true", help="List extracted recordings.")
    parser.add_argument("--bag", action="append", default=None, help="Recording id.")
    parser.add_argument("--input", type=Path, default=None, help="One extracted recording.")
    parser.add_argument("--source", type=Path, default=None, help="Folder of extracts.")
    parser.add_argument(
        "--out", type=Path, default=None, help="Output directory, e.g. out/simulation/<name>"
    )
    parser.add_argument("--frame", type=int, default=0, help="Source RGB frame index")
    parser.add_argument("--height", type=float, default=1.0, help="Camera height in meters")
    parser.add_argument(
        "--initial-rpy",
        type=float,
        nargs=3,
        default=[0.0, 0.0, 0.0],
        metavar=("RX", "RY", "RZ"),
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=1,
        help="Number of simulated frames (besides the source frame)",
    )
    parser.add_argument(
        "--motion-xyz",
        type=float,
        nargs=3,
        default=[0.05, 0.03, 0.10],
        metavar=("DX", "DY", "DZ"),
    )
    parser.add_argument(
        "--motion-rpy",
        type=float,
        nargs=3,
        default=[5.0, 10.0, 20.0],
        metavar=("RX", "RY", "RZ"),
    )
    parser.add_argument(
        "--sigma-xyz",
        type=float,
        nargs=3,
        default=[0.0, 0.0, 0.0],
        metavar=("SX", "SY", "SZ"),
    )
    parser.add_argument(
        "--sigma-rpy",
        type=float,
        nargs=3,
        default=[0.0, 0.0, 0.0],
        metavar=("SX", "SY", "SZ"),
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--imu-dt",
        type=float,
        default=1.0 / 30.0,
        help="Frame interval in seconds",
    )
    parser.add_argument("--gyro-rate", type=float, default=200.0)
    parser.add_argument("--accel-rate", type=float, default=100.0)
    parser.add_argument("--preview", action="store_true", help="Write a side-by-side preview image")
    _add_photometric_arguments(parser)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    from extract.recording import REPO, extract_ids, require_extract

    source_root = args.source or (REPO / "out" / "extract")
    if args.list:
        found = extract_ids(source_root)
        if not found:
            print(f"No extracts in {source_root}")
        for name in found:
            print(name)
        return 0
    dataset = args.dataset or args.input
    if dataset is None and args.bag:
        if len(args.bag) != 1:
            print("error: poe simulate-motion takes one --bag.", file=sys.stderr)
            return 2
        try:
            dataset = require_extract(source_root, args.bag[0])
        except FileNotFoundError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
    if dataset is None or args.out is None:
        print("error: pass an extracted recording and --out.", file=sys.stderr)
        return 2
    args.dataset = dataset
    photometric = _photometric(args)
    source = load_rgb_frame(args.dataset, args.frame)
    source_count = _csv_row_count(args.dataset / "rgb_timestamps.csv")
    color_k = scale_intrinsics(COLOR, source.shape[:2])
    depth_k = scale_intrinsics(DEPTH, source.shape[:2])

    initial_rpy = (
        float(args.initial_rpy[0]),
        float(args.initial_rpy[1]),
        float(args.initial_rpy[2]),
    )
    c0, r_wc0 = camera_pose_world((0.0, 0.0, args.height), initial_rpy)
    total = args.samples + 1
    digits = max(6, len(str(total - 1)))
    rgb_dir = args.out / "rgb"
    depth_dir = args.out / "depth"
    geometry_depth_dir = args.out / "geometry_depth"
    valid_mask_dir = args.out / "valid_mask"
    rgb_dir.mkdir(parents=True, exist_ok=True)
    depth_dir.mkdir(parents=True, exist_ok=True)
    geometry_depth_dir.mkdir(parents=True, exist_ok=True)
    valid_mask_dir.mkdir(parents=True, exist_ok=True)

    source_depth = depth_planar(depth_k, c0, r_wc0, source.shape[:2], DEPTH_SCALE)
    source_valid = (source_depth > 0).astype(np.uint8) * 255
    _write_image(rgb_dir / _filename(0, digits), source)
    _write_image(depth_dir / _filename(0, digits), source_depth)
    _write_image(geometry_depth_dir / _filename(0, digits), source_depth)
    _write_image(valid_mask_dir / _filename(0, digits), source_valid)
    _write_timestamps(args.out / "rgb_timestamps.csv", total, digits)
    _write_timestamps(args.out / "depth_timestamps.csv", total, digits)

    preview_images: list[tuple[str, np.ndarray]] = [("real 000000", source)]

    gyro_rows: list[tuple[int, tuple[float, float, float]]] = []
    accel_rows: list[tuple[int, tuple[float, float, float]]] = []
    gyro_fields = [
        "timestamp_ns",
        "angular_velocity_x",
        "angular_velocity_y",
        "angular_velocity_z",
    ]
    accel_fields = [
        "timestamp_ns",
        "linear_acceleration_x",
        "linear_acceleration_y",
        "linear_acceleration_z",
    ]

    rng = np.random.default_rng(args.seed)
    ground_truth: list[dict[str, object]] = [
        {
            "index": 0,
            "source": True,
            "motion_xyz": [0.0, 0.0, 0.0],
            "motion_rpy": [0.0, 0.0, 0.0],
            "c_w": [0.0, 0.0, args.height],
            "r_wc": r_wc0.ravel().tolist(),
            "r10": np.eye(3).ravel().tolist(),
            "t10": [0.0, 0.0, 0.0],
            "homography": np.eye(3).ravel().tolist(),
            "photometric": None,
        }
    ]

    zero_segment = synthesize_imu(
        c0, r_wc0, c0, r_wc0, args.imu_dt, args.gyro_rate, args.accel_rate, 0.0
    )
    gyro_rows.extend((sample.timestamp_ns, sample.values) for sample in zero_segment.gyro)
    accel_rows.extend((sample.timestamp_ns, sample.values) for sample in zero_segment.accel)

    for sample in range(args.samples):
        motion_xyz = np.asarray(args.motion_xyz, dtype=float) + rng.normal(
            0.0, np.asarray(args.sigma_xyz, dtype=float)
        )
        motion_rpy = np.asarray(args.motion_rpy, dtype=float) + rng.normal(
            0.0, np.asarray(args.sigma_rpy, dtype=float)
        )
        index = sample + 1
        c1, r_wc1 = perturbed_pose(c0, r_wc0, tuple(motion_xyz), tuple(motion_rpy))
        warped, homography = warp_planar(source, color_k, c0, r_wc0, c1, r_wc1)
        coverage = warp_coverage_mask(source.shape[:2], homography)
        sample_photometric = photometric.at_sample(sample)
        warped = _apply_photometric(warped, sample_photometric, coverage)
        preview_images.append((f"sim {_filename(index, digits)}", warped))
        r10, t10 = relative_transform(c0, r_wc0, c1, r_wc1)
        geometry_depth = depth_planar(depth_k, c1, r_wc1, source.shape[:2], DEPTH_SCALE)
        rgb_depth = depth_planar(
            depth_k, c1, r_wc1, source.shape[:2], DEPTH_SCALE, valid_mask=coverage
        )
        valid_mask = (coverage & (geometry_depth > 0)).astype(np.uint8) * 255
        _write_image(rgb_dir / _filename(index, digits), warped)
        _write_image(depth_dir / _filename(index, digits), rgb_depth)
        _write_image(geometry_depth_dir / _filename(index, digits), geometry_depth)
        _write_image(valid_mask_dir / _filename(index, digits), valid_mask)
        ground_truth.append(
            {
                "index": index,
                "source": False,
                "motion_xyz": motion_xyz.tolist(),
                "motion_rpy": motion_rpy.tolist(),
                "c_w": c1.ravel().tolist(),
                "r_wc": r_wc1.ravel().tolist(),
                "r10": r10.ravel().tolist(),
                "t10": t10.ravel().tolist(),
                "homography": homography.ravel().tolist(),
                "photometric": sample_photometric.as_dict(),
            }
        )
        segment = synthesize_imu(
            c0,
            r_wc0,
            c1,
            r_wc1,
            args.imu_dt,
            args.gyro_rate,
            args.accel_rate,
            (sample + 1) * args.imu_dt,
        )
        gyro_rows.extend((row.timestamp_ns, row.values) for row in segment.gyro)
        accel_rows.extend((row.timestamp_ns, row.values) for row in segment.accel)

    _write_imu_csv(args.out / "gyro.csv", gyro_rows, gyro_fields)
    _write_imu_csv(args.out / "accel.csv", accel_rows, accel_fields)

    manifest = args.out / "simulation_ground_truth.json"
    manifest.write_text(json.dumps(ground_truth, indent=2) + "\n")
    _write_simulate_args(args, sys.argv[1:] if argv is None else argv, photometric)
    print(f"wrote {total} RGB, depth, geometry depth, and valid mask frames to {args.out}")
    print(f"ground truth: {manifest}")
    print(f"source dataset real RGB frames: {source_count}")
    print(f"simulated frames: {args.samples} (+1 source copy = {total} output frames)")
    if args.preview:
        preview_path = args.out / "preview.png"
        _write_preview(preview_path, preview_images)
        print(f"preview: {preview_path}")
    return 0


def _photometric(args: argparse.Namespace) -> PhotometricPerturbation:
    return PhotometricPerturbation(
        gain=float(args.intensity_gain),
        offset=float(args.intensity_offset),
        gamma=float(args.gamma),
        shadow_gain=float(args.shadow_gain),
        shadow_center=(float(args.shadow_center[0]), float(args.shadow_center[1])),
        shadow_radius=(float(args.shadow_radius[0]), float(args.shadow_radius[1])),
        shadow_softness=float(args.shadow_softness),
        shadow_drift=(float(args.shadow_drift[0]), float(args.shadow_drift[1])),
    )


def _write_simulate_args(
    args: argparse.Namespace,
    argv: list[str],
    photometric: PhotometricPerturbation,
) -> None:
    """Keep the exact generate command next to the images for the report."""
    argv_parts = ["python3", "-m", "simulate", *[str(part) for part in argv]]
    record = {
        "command": shlex.join(argv_parts),
        "argv": argv_parts,
        "parsed": {
            "dataset": str(args.dataset),
            "out": str(args.out),
            "frame": int(args.frame),
            "height": float(args.height),
            "initial_rpy": [float(value) for value in args.initial_rpy],
            "samples": int(args.samples),
            "motion_xyz": [float(value) for value in args.motion_xyz],
            "motion_rpy": [float(value) for value in args.motion_rpy],
            "sigma_xyz": [float(value) for value in args.sigma_xyz],
            "sigma_rpy": [float(value) for value in args.sigma_rpy],
            "seed": int(args.seed),
            "imu_dt": float(args.imu_dt),
            "gyro_rate": float(args.gyro_rate),
            "accel_rate": float(args.accel_rate),
            "preview": bool(args.preview),
            "photometric": photometric.as_dict(),
        },
    }
    path = args.out / "simulate_args.json"
    path.write_text(json.dumps(record, indent=2) + "\n")
    print(f"command: {path}")


if __name__ == "__main__":
    raise SystemExit(main())
