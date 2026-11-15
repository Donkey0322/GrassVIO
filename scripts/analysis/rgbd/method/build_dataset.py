#!/usr/bin/env python3
"""Build one large simulated dataset from several extracted recordings.

For every real RGB frame in each source dataset, the script writes the frame
itself (a source copy) plus ``--samples-per-frame`` simulated frames under
known 6-DoF poses. All sources are merged into one continuously indexed
dataset that follows the simulator output layout: ``rgb/``, ``depth/``,
``geometry_depth/``, ``valid_mask/``, timestamp CSVs, ``gyro.csv``,
``accel.csv``, and ``simulation_ground_truth.json``.

Run from the repository root:

    .venv\\Scripts\\python.exe scripts\\build_sim_dataset.py \\
        dataset\\20260926_153610 dataset\\20261007_080033 \\
        --out dataset\\combined_sim
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from channels.calibration import COLOR, DEPTH, DEPTH_SCALE
from channels.geometry import camera_pose_world, relative_transform
from channels.imu.simulation import synthesize_imu
from channels.rgbd.simulation.render import depth_planar, warp_coverage_mask, warp_planar
from channels.rgbd.simulation.sequences import load_rgb_frame, perturbed_pose, scale_intrinsics

TIMESTAMP_STEP_NS = 33_333_333  # 33.33 ms, matching the single-frame simulator.


def _filename(index: int, digits: int) -> str:
    return f"{index:0{digits}d}.png"


def _write_image(path: Path, image: np.ndarray) -> None:
    if not cv2.imwrite(str(path), image):
        raise RuntimeError(f"could not write {path}")


def _frame_indices(dataset: Path) -> list[int]:
    table = dataset / "rgb_timestamps.csv"
    if not table.is_file():
        raise FileNotFoundError(f"missing RGB table: {table}")
    with table.open(newline="") as handle:
        return [int(row["index"]) for row in csv.DictReader(handle)]


def _write_timestamps(path: Path, count: int, digits: int) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["index", "filename", "timestamp_ns", "global_timestamp_ns"]
        )
        writer.writeheader()
        for index in range(count):
            stamp = index * TIMESTAMP_STEP_NS
            writer.writerow(
                {
                    "index": index,
                    "filename": _filename(index, digits),
                    "timestamp_ns": stamp,
                    "global_timestamp_ns": stamp,
                }
            )


def _write_imu_csv(
    path: Path,
    rows: list[tuple[int, tuple[float, float, float]]],
    fieldnames: list[str],
) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for timestamp_ns, values in rows:
            writer.writerow(
                {
                    "timestamp_ns": timestamp_ns,
                    fieldnames[1]: values[0],
                    fieldnames[2]: values[1],
                    fieldnames[3]: values[2],
                }
            )


def _source_entry(
    index: int,
    c0: np.ndarray,
    r_wc0: np.ndarray,
    source_dataset: str,
    source_frame: int,
) -> dict[str, object]:
    return {
        "index": index,
        "source": True,
        "motion_xyz": [0.0, 0.0, 0.0],
        "motion_rpy": [0.0, 0.0, 0.0],
        "c_w": c0.ravel().tolist(),
        "r_wc": r_wc0.ravel().tolist(),
        "r10": np.eye(3).ravel().tolist(),
        "t10": [0.0, 0.0, 0.0],
        "homography": np.eye(3).ravel().tolist(),
        "source_dataset": source_dataset,
        "source_frame": source_frame,
    }


def _sim_entry(
    index: int,
    motion_xyz: np.ndarray,
    motion_rpy: np.ndarray,
    c1: np.ndarray,
    r_wc1: np.ndarray,
    r10: np.ndarray,
    t10: np.ndarray,
    homography: np.ndarray,
    source_dataset: str,
    source_frame: int,
) -> dict[str, object]:
    return {
        "index": index,
        "source": False,
        "motion_xyz": motion_xyz.tolist(),
        "motion_rpy": motion_rpy.tolist(),
        "c_w": c1.ravel().tolist(),
        "r_wc": r_wc1.ravel().tolist(),
        "r10": r10.ravel().tolist(),
        "t10": t10.ravel().tolist(),
        "homography": homography.ravel().tolist(),
        "source_dataset": source_dataset,
        "source_frame": source_frame,
    }


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", type=Path, nargs="+", help="Extracted dataset directories")
    parser.add_argument("--out", type=Path, required=True, help="Combined output directory")
    parser.add_argument(
        "--samples-per-frame", type=int, default=1, help="Simulated frames per real frame"
    )
    parser.add_argument(
        "--limit", type=int, default=0, help="Stop after this many source frames (0 = all)"
    )
    parser.add_argument("--height", type=float, default=1.0, help="Camera height in meters")
    parser.add_argument(
        "--initial-rpy", type=float, nargs=3, default=[0.0, 0.0, 0.0], metavar=("RX", "RY", "RZ")
    )
    parser.add_argument(
        "--motion-xyz", type=float, nargs=3, default=[0.05, 0.03, 0.10], metavar=("DX", "DY", "DZ")
    )
    parser.add_argument(
        "--motion-rpy", type=float, nargs=3, default=[5.0, 10.0, 20.0], metavar=("RX", "RY", "RZ")
    )
    parser.add_argument(
        "--sigma-xyz", type=float, nargs=3, default=[0.0, 0.0, 0.0], metavar=("SX", "SY", "SZ")
    )
    parser.add_argument(
        "--sigma-rpy", type=float, nargs=3, default=[0.0, 0.0, 0.0], metavar=("SX", "SY", "SZ")
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--imu-dt", type=float, default=1.0 / 30.0, help="Frame interval in seconds"
    )
    parser.add_argument("--gyro-rate", type=float, default=200.0)
    parser.add_argument("--accel-rate", type=float, default=100.0)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    if args.samples_per_frame < 0:
        raise ValueError("--samples-per-frame must be non-negative")

    jobs: list[tuple[Path, int]] = []
    for dataset in args.datasets:
        jobs.extend((dataset, index) for index in _frame_indices(dataset))
    if args.limit > 0:
        jobs = jobs[: args.limit]
    total_frames = len(jobs) * (1 + args.samples_per_frame)

    digits = max(6, len(str(total_frames - 1)))
    rgb_dir = args.out / "rgb"
    depth_dir = args.out / "depth"
    geometry_dir = args.out / "geometry_depth"
    mask_dir = args.out / "valid_mask"
    for directory in (rgb_dir, depth_dir, geometry_dir, mask_dir):
        directory.mkdir(parents=True, exist_ok=True)

    initial_rpy = (
        float(args.initial_rpy[0]),
        float(args.initial_rpy[1]),
        float(args.initial_rpy[2]),
    )
    rng = np.random.default_rng(args.seed)
    ground_truth: list[dict[str, object]] = []
    gyro_rows: list[tuple[int, tuple[float, float, float]]] = []
    accel_rows: list[tuple[int, tuple[float, float, float]]] = []
    global_index = 0

    for dataset, frame_index in jobs:
        stem = dataset.name
        source = load_rgb_frame(dataset, frame_index)
        shape = source.shape[:2]
        color_k = scale_intrinsics(COLOR, shape)
        depth_k = scale_intrinsics(DEPTH, shape)
        c0, r_wc0 = camera_pose_world((0.0, 0.0, args.height), initial_rpy)

        geometry_depth = depth_planar(depth_k, c0, r_wc0, shape, DEPTH_SCALE)
        valid_mask = (geometry_depth > 0).astype(np.uint8) * 255
        _write_image(rgb_dir / _filename(global_index, digits), source)
        _write_image(depth_dir / _filename(global_index, digits), geometry_depth)
        _write_image(geometry_dir / _filename(global_index, digits), geometry_depth)
        _write_image(mask_dir / _filename(global_index, digits), valid_mask)
        ground_truth.append(_source_entry(global_index, c0, r_wc0, stem, frame_index))
        source_segment = synthesize_imu(
            c0,
            r_wc0,
            c0,
            r_wc0,
            args.imu_dt,
            args.gyro_rate,
            args.accel_rate,
            global_index * args.imu_dt,
        )
        gyro_rows.extend((s.timestamp_ns, s.values) for s in source_segment.gyro)
        accel_rows.extend((s.timestamp_ns, s.values) for s in source_segment.accel)
        global_index += 1

        for _ in range(args.samples_per_frame):
            motion_xyz = np.asarray(args.motion_xyz, dtype=float) + rng.normal(
                0.0, np.asarray(args.sigma_xyz, dtype=float)
            )
            motion_rpy = np.asarray(args.motion_rpy, dtype=float) + rng.normal(
                0.0, np.asarray(args.sigma_rpy, dtype=float)
            )
            c1, r_wc1 = perturbed_pose(c0, r_wc0, tuple(motion_xyz), tuple(motion_rpy))
            warped, homography = warp_planar(source, color_k, c0, r_wc0, c1, r_wc1)
            coverage = warp_coverage_mask(shape, homography)
            geometry_depth = depth_planar(depth_k, c1, r_wc1, shape, DEPTH_SCALE)
            rgb_depth = depth_planar(depth_k, c1, r_wc1, shape, DEPTH_SCALE, valid_mask=coverage)
            valid_mask = (coverage & (geometry_depth > 0)).astype(np.uint8) * 255
            r10, t10 = relative_transform(c0, r_wc0, c1, r_wc1)
            _write_image(rgb_dir / _filename(global_index, digits), warped)
            _write_image(depth_dir / _filename(global_index, digits), rgb_depth)
            _write_image(geometry_dir / _filename(global_index, digits), geometry_depth)
            _write_image(mask_dir / _filename(global_index, digits), valid_mask)
            ground_truth.append(
                _sim_entry(
                    global_index,
                    motion_xyz,
                    motion_rpy,
                    c1,
                    r_wc1,
                    r10,
                    t10,
                    homography,
                    stem,
                    frame_index,
                )
            )
            segment = synthesize_imu(
                c0,
                r_wc0,
                c1,
                r_wc1,
                args.imu_dt,
                args.gyro_rate,
                args.accel_rate,
                global_index * args.imu_dt,
            )
            gyro_rows.extend((s.timestamp_ns, s.values) for s in segment.gyro)
            accel_rows.extend((s.timestamp_ns, s.values) for s in segment.accel)
            global_index += 1

        if global_index % 100 == 0:
            print(f"progress: {global_index}/{total_frames} frames", flush=True)

    _write_timestamps(args.out / "rgb_timestamps.csv", total_frames, digits)
    _write_timestamps(args.out / "depth_timestamps.csv", total_frames, digits)
    _write_imu_csv(
        args.out / "gyro.csv",
        gyro_rows,
        ["timestamp_ns", "angular_velocity_x", "angular_velocity_y", "angular_velocity_z"],
    )
    _write_imu_csv(
        args.out / "accel.csv",
        accel_rows,
        ["timestamp_ns", "linear_acceleration_x", "linear_acceleration_y", "linear_acceleration_z"],
    )
    manifest = args.out / "simulation_ground_truth.json"
    manifest.write_text(json.dumps(ground_truth, indent=2) + "\n")
    print(f"wrote {global_index} frames to {args.out}")
    print(f"ground truth: {manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
