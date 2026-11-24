# OpenCV and NumPy stubs leave some reductions unknown.
# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false
# pyright: reportUnknownVariableType=false
"""Build or inspect an RGB-D versus IMU comparison for one recording.

``--stage inspect`` records the frame table and does not estimate poses.
Visual, IMU, and plot stages read that same frame table. Pair counts come from
the recording, not from a fixed length.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from channels.calibration import COLOR, DEPTH_SCALE, motion_imu_to_color
from channels.imu.alignment.fit import AlignParams, align, initial_guess, reintegrate
from channels.imu.io import load_imu_csv
from channels.imu.method.basic import Basic
from channels.imu.strapdown import rest_periods
from channels.rgbd.method.errors import FeatureError
from channels.rgbd.method.registry import METHOD_NAMES
from channels.rgbd.pose.pairs import adjacent_pose
from channels.rgbd.pose.pnp import RANSAC_PX, rotation_angle_deg
from channels.rgbd.trajectory.odometry import camera_center, read_frames
from extract.timestamps import depth_row_for_rgb, load_stamp_table

MANIFEST_SCHEMA = 2
IMU_FIT_ITERATIONS = 15
IMU_FIT_SETTINGS = {
    "iterations": IMU_FIT_ITERATIONS,
    "initial_velocity_m_s": [0.0, 0.0, 0.0],
    "integration": "stateful-basic-and-sift-reintegration-v1",
}
NUMERIC_FIELDS = (
    "visual_rotation_deg",
    "visual_translation_mm",
    "imu_rotation_deg",
    "imu_translation_mm",
    "imu_zero_rotation_deg",
    "imu_zero_translation_mm",
    "imu_fit_rotation_deg",
    "imu_fit_translation_mm",
)

POSE_FIELDS = [
    "pair_index",
    "target_frame",
    "t0_ns",
    "t1_ns",
    "status",
    "reason",
    "rotation_deg",
    "translation_mm",
    "matches",
    "with_depth",
    "inliers",
    *[f"r{row}{column}" for row in range(3) for column in range(3)],
    "tx",
    "ty",
    "tz",
]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare RGB-D and IMU motion for one recording.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--stage",
        choices=("all", "visual", "imu", "plot", "inspect"),
        default="inspect",
        help=(
            "inspect records inputs; visual estimates RGB-D poses; imu fits IMU; "
            "plot writes comparison CSV files and comparison_motion.png"
        ),
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=1,
        help="Process count for RGB-D methods. Values above 1 use a process pool.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--reuse-historical",
        action="store_true",
        help=(
            "Keep an interval-valid visual CSV that has no provenance manifest. "
            "Solver settings stay unverified."
        ),
    )
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    try:
        written = run(
            args.dataset,
            args.out,
            stage=str(args.stage),
            seed=int(args.seed),
            jobs=int(args.jobs),
            reuse_historical=bool(args.reuse_historical),
        )
    except (OSError, FeatureError, ValueError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    for path in written:
        print(path)
    return 0


def run(
    dataset: Path,
    destination: Path,
    *,
    stage: str,
    seed: int,
    jobs: int = 1,
    methods: tuple[str, ...] | None = None,
    reuse_historical: bool = False,
) -> list[Path]:
    """Run one stage. Inspect never estimates a pose."""
    if jobs < 1:
        raise FeatureError("--jobs must be at least 1")
    dataset = dataset.resolve()
    destination = destination.resolve()
    frames = read_frames(dataset / "rgb_timestamps.csv")
    if len(frames) < 2:
        raise FeatureError(f"{dataset} has fewer than two RGB frames")
    selected = METHOD_NAMES if methods is None else methods
    if stage == "inspect":
        return [write_inspect(dataset, destination, frames)]
    fingerprint = {} if stage == "plot" and reuse_historical else input_fingerprint(dataset, frames)
    if stage in {"visual", "all"}:
        _estimate_visuals(dataset, destination, selected, seed, jobs, reuse_historical, fingerprint)
    if stage in {"imu", "all"}:
        estimate_imu(
            dataset,
            destination,
            frames,
            fingerprint,
            seed=seed,
            reuse_historical=reuse_historical,
        )
    if stage in {"plot", "all"}:
        write_comparison_tables(
            dataset,
            destination,
            frames,
            fingerprint,
            seed=seed,
            reuse_historical=reuse_historical,
        )
        _write_motion_figure(destination)
    return (
        sorted(destination.glob("*.csv"))
        + sorted(destination.glob("*.json"))
        + sorted(destination.glob("*.png"))
    )


def write_inspect(dataset: Path, destination: Path, frames: list[Any]) -> Path:
    """Write the input manifest without estimating motion."""
    destination.mkdir(parents=True, exist_ok=True)
    stamps = [int(frame.global_timestamp_ns) for frame in frames]
    payload = {
        "recording": _recording_name(dataset),
        "dataset": str(dataset),
        "frame_count": len(frames),
        "pair_count": len(frames) - 1,
        "first_frame": int(frames[0].index),
        "last_frame": int(frames[-1].index),
        "first_timestamp_ns": stamps[0],
        "last_timestamp_ns": stamps[-1],
        "timestamp_sha256": hashlib.sha256(
            ",".join(str(item) for item in stamps).encode()
        ).hexdigest(),
        "stage": "inspect",
        "poses_estimated": False,
    }
    path = destination / "inputs.json"
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def _estimate_visuals(
    dataset: Path,
    destination: Path,
    methods: tuple[str, ...],
    seed: int,
    jobs: int,
    reuse_historical: bool,
    fingerprint: dict[str, Any],
) -> None:
    encoded = json.dumps(fingerprint, sort_keys=True)
    specs = [
        (str(dataset), str(destination), method, seed, reuse_historical, encoded)
        for method in methods
    ]
    if jobs == 1:
        for spec in specs:
            _visual_job(spec)
        return
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(_visual_job, specs))


def _visual_job(spec: tuple[str, str, str, int, bool, str]) -> str:
    dataset, destination, method, seed, reuse_historical, encoded = spec
    return str(
        estimate_visual(
            Path(dataset),
            Path(destination),
            method,
            seed,
            reuse_historical=reuse_historical,
            fingerprint=json.loads(encoded),
        )
    )


def estimate_visual(
    dataset: Path,
    destination: Path,
    method: str,
    seed: int,
    *,
    reuse_historical: bool = False,
    fingerprint: dict[str, Any] | None = None,
) -> Path:
    """Estimate adjacent RGB-D poses. A verified cache binds the image bytes."""
    frames = read_frames(dataset / "rgb_timestamps.csv")
    destination.mkdir(parents=True, exist_ok=True)
    path = destination / f"visual_{method}.csv"
    manifest_path = path.with_suffix(".manifest.json")
    if path.is_file() and not manifest_path.is_file() and not reuse_historical:
        problem = _interval_problem(_read_csv(path), frames)
        if problem:
            raise FeatureError(f"visual cache intervals do not match this recording: {problem}")
        raise FeatureError(
            "visual cache has no provenance manifest; "
            "pass --reuse-historical to accept interval-checked historical rows"
        )
    identity = (
        fingerprint
        if fingerprint is not None
        else _identity_for_cache(
            dataset, frames, reuse_historical=reuse_historical and not manifest_path.is_file()
        )
    )
    if path.is_file():
        problem = _interval_problem(_read_csv(path), frames)
        if problem:
            raise FeatureError(f"visual cache intervals do not match this recording: {problem}")
        if not manifest_path.is_file():
            _write_historical_manifest(manifest_path, dataset, method, seed, frames, identity)
            return path
        if _manifest_current(manifest_path, dataset, method, seed, frames, identity):
            return path
        if reuse_historical:
            _write_historical_manifest(manifest_path, dataset, method, seed, frames, identity)
            return path
    depth_rows = load_stamp_table(dataset / "depth_timestamps.csv")
    cache: dict[str, np.ndarray | None] = {}
    rows: list[dict[str, Any]] = []
    for left, right in zip(frames[:-1], frames[1:], strict=True):
        cv2.setRNGSeed(seed)
        try:
            result = adjacent_pose(dataset, method, left, right, depth_rows, cache)
            estimate = result.estimate
            ok = estimate.rotation is not None and estimate.translation is not None
            row = _pose_row(
                left,
                right,
                estimate.rotation,
                estimate.translation,
                "ok" if ok else result.status,
            )
            row.update(
                matches=estimate.matches,
                with_depth=estimate.with_depth,
                inliers=estimate.inliers,
            )
        except FeatureError as exc:
            row = _pose_row(left, right, None, None, "image_read_failed", str(exc))
        rows.append(row)
        while len(cache) > 4:
            cache.pop(next(iter(cache)))
    document = _manifest_document(
        dataset, method, seed, frames, identity, verified=True, csv_sha256=""
    )
    _publish_table(path, rows, manifest_path, document)
    return path


def estimate_imu(
    dataset: Path,
    destination: Path,
    frames: list[Any],
    fingerprint: dict[str, Any] | None = None,
    *,
    seed: int = 0,
    reuse_historical: bool = False,
) -> Path:
    """Integrate one Basic IMU and one offline SIFT fit across the supported frames."""
    gyro = load_imu_csv(dataset / "gyro.csv", "gyro")
    accel = load_imu_csv(dataset / "accel.csv", "accel")
    gyro_time = np.array([row["timestamp_ns"] for row in gyro], dtype=np.int64)
    accel_time = np.array([row["timestamp_ns"] for row in accel], dtype=np.int64)
    gyro_rate = np.array([row["angular_velocity"] for row in gyro], dtype=np.float64)
    accel_force = np.array([row["linear_acceleration"] for row in accel], dtype=np.float64)
    low = max(int(gyro_time[0]), int(accel_time[0]))
    high = min(int(gyro_time[-1]), int(accel_time[-1]))
    supported = [frame for frame in frames if low <= int(frame.global_timestamp_ns) <= high]
    if len(supported) < 2:
        raise FeatureError(f"{dataset.name} has no IMU coverage across adjacent RGB frames")
    first = supported[0]
    stamps = np.array([frame.global_timestamp_ns for frame in supported], dtype=np.float64)
    by_source = {int(frame.index): index for index, frame in enumerate(supported[:-1])}
    raw = initial_guess(
        gyro_time.astype(float),
        gyro_rate,
        accel_time.astype(float),
        accel_force,
        np.zeros(3),
        start_ns=float(first.global_timestamp_ns),
    )
    periods = rest_periods(gyro_time, gyro_rate, accel_time, accel_force)
    sift_path = destination / "visual_sift.csv"
    if not sift_path.is_file():
        raise FeatureError("the IMU fit needs visual_sift.csv from --stage visual")
    identity = fingerprint if fingerprint is not None else input_fingerprint(dataset, frames)
    sift_manifest = sift_path.with_suffix(".manifest.json")
    if not _visual_matches(sift_path, frames):
        raise FeatureError("visual_sift.csv does not match this recording's frame table")
    if not _manifest_current(sift_manifest, dataset, "sift", seed, frames, identity):
        if not reuse_historical:
            raise FeatureError(
                "visual_sift.csv has no content-verified manifest; "
                "rerun --stage visual or pass --reuse-historical"
            )
    sift_rows = _read_csv(sift_path)
    fit_pairs = [
        (by_source[int(row["pair_index"])], *_unpack(row))
        for row in sift_rows
        if row["status"] == "ok" and int(row["pair_index"]) in by_source
    ]
    if not fit_pairs:
        raise FeatureError("SIFT has no successful pose inside the IMU coverage")
    fitted = align(
        gyro_time.astype(float),
        gyro_rate,
        accel_time.astype(float),
        accel_force,
        stamps,
        fit_pairs,
        raw,
        iterations=IMU_FIT_ITERATIONS,
    )
    origin = int(frames[0].global_timestamp_ns)
    metadata = {
        "recording": _recording_name(dataset),
        "first_supported_frame": int(first.index),
        "first_supported_timestamp_ns": int(first.global_timestamp_ns),
        "imu_coverage_ns": [low, high],
        "fit_method": "sift",
        "fit_pair_count": len(fit_pairs),
        "fit_scope": "all supported SIFT adjacent pairs in this recording",
        "rest_periods_s_from_frame0": [
            [(period.start_ns - origin) / 1e9, (period.end_ns - origin) / 1e9] for period in periods
        ],
        "fit_initial_guess": _params_dict(raw),
        "fitted": _params_dict(fitted),
        "not_ground_truth": True,
        "openvins_used": False,
    }
    fitted_poses = reintegrate(
        gyro_time.astype(float),
        gyro_rate,
        accel_time.astype(float),
        accel_force,
        stamps,
        fitted.gravity,
        fitted.accel_bias,
        fitted.gyro_bias,
        fitted.initial_velocity,
    )
    basic = Basic()
    basic.set_initial_velocity(np.zeros(3))
    basic_poses: list[tuple[np.ndarray, np.ndarray]] = []
    for left, right in zip(supported[:-1], supported[1:], strict=True):
        result = basic.estimate(gyro, accel, left.global_timestamp_ns, right.global_timestamp_ns)
        basic_poses.append((np.array(result["r10"]), np.array(result["t10"])))
    for name, poses in (("zero_v0", basic_poses), ("rgbd_fit", fitted_poses)):
        rows = []
        for left, right in zip(frames[:-1], frames[1:], strict=True):
            index = by_source.get(int(left.index))
            if index is None or int(right.global_timestamp_ns) > high:
                row = _pose_row(
                    left, right, None, None, "unavailable", "IMU does not bracket this interval"
                )
            else:
                rotation, translation = motion_imu_to_color(*poses[index])
                row = _pose_row(left, right, rotation, translation)
            rows.append(row)
        _write_csv(destination / f"imu_{name}.csv", rows)
    path = destination / "fit_parameters.json"
    metadata["input_fingerprint"] = identity
    metadata["visual_sift_sha256"] = _sha256(sift_path)
    metadata["schema_version"] = MANIFEST_SCHEMA
    metadata["content_verified"] = not reuse_historical
    metadata["historical_tables_accepted"] = reuse_historical
    path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    imu_manifest = {
        "schema_version": MANIFEST_SCHEMA,
        "recording": _recording_name(dataset),
        "gyro_sha256": _sha256(dataset / "gyro.csv"),
        "accel_sha256": _sha256(dataset / "accel.csv"),
        "visual_sift_sha256": metadata["visual_sift_sha256"],
        "visual_input_fingerprint": identity,
        "fit_method": "sift",
        "solver_seed": seed,
        "fit_settings": IMU_FIT_SETTINGS,
        "imu_zero_v0_sha256": _sha256(destination / "imu_zero_v0.csv"),
        "imu_rgbd_fit_sha256": _sha256(destination / "imu_rgbd_fit.csv"),
        "fit_parameters_sha256": _sha256(path),
        "content_verified": not reuse_historical,
        "historical_tables_accepted": reuse_historical,
    }
    (destination / "imu_manifest.json").write_text(
        json.dumps(imu_manifest, indent=2) + "\n", encoding="utf-8"
    )
    return path


def write_comparison_tables(
    dataset: Path,
    destination: Path,
    frames: list[Any],
    fingerprint: dict[str, Any] | None = None,
    *,
    seed: int = 0,
    reuse_historical: bool = False,
) -> None:
    """Join visual and IMU rows by the full interval key, then write both modes."""
    identity = fingerprint if fingerprint is not None else input_fingerprint(dataset, frames)
    _require_comparison_inputs(dataset, destination, frames, identity, seed, reuse_historical)
    payloads: list[tuple[str, list[dict[str, Any]]]] = []
    for mode in ("zero_v0", "rgbd_fit"):
        payloads.append((mode, _joined_rows(destination, mode, frames)))
    for mode, rows in payloads:
        _write_csv(destination / f"comparison_{mode}.csv", rows)
    (destination / "comparison_acceptance.json").write_text(
        json.dumps(
            {
                "schema_version": MANIFEST_SCHEMA,
                "content_verified": not reuse_historical,
                "historical_tables_accepted": reuse_historical,
                "input_fingerprint": None if reuse_historical else identity,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def _require_comparison_inputs(
    dataset: Path,
    destination: Path,
    frames: list[Any],
    fingerprint: dict[str, Any],
    seed: int,
    reuse_historical: bool,
) -> None:
    missing = [
        f"visual_{method}.csv (--stage visual)"
        for method in METHOD_NAMES
        if not (destination / f"visual_{method}.csv").is_file()
    ]
    for name in ("imu_zero_v0.csv", "imu_rgbd_fit.csv"):
        if not (destination / name).is_file():
            missing.append(f"{name} (--stage imu)")
    if missing:
        raise FeatureError("missing tables: " + ", ".join(missing))
    if reuse_historical:
        return
    for method in METHOD_NAMES:
        manifest = destination / f"visual_{method}.manifest.json"
        if not _manifest_current(manifest, dataset, method, seed, frames, fingerprint):
            raise FeatureError(
                f"visual_{method}.csv provenance does not match the current images; "
                "rerun --stage visual or pass --reuse-historical"
            )
    imu_manifest = destination / "imu_manifest.json"
    if not imu_manifest.is_file() or not _imu_manifest_current(
        imu_manifest, dataset, fingerprint, seed=seed
    ):
        raise FeatureError(
            "IMU tables have no content-verified manifest; "
            "rerun --stage imu or pass --reuse-historical"
        )


def _imu_manifest_current(
    path: Path, dataset: Path, fingerprint: dict[str, Any], *, seed: int = 0
) -> bool:
    """Bind the IMU fit to its SIFT result, settings, and published output tables."""
    if not path.is_file():
        return False
    document = json.loads(path.read_text(encoding="utf-8"))
    if (
        document.get("schema_version") != MANIFEST_SCHEMA
        or document.get("content_verified") is not True
        or document.get("recording") != _recording_name(dataset)
        or document.get("fit_method") != "sift"
        or document.get("solver_seed") != seed
        or document.get("fit_settings") != IMU_FIT_SETTINGS
    ):
        return False
    dependencies = {
        "gyro_sha256": dataset / "gyro.csv",
        "accel_sha256": dataset / "accel.csv",
        "visual_sift_sha256": path.parent / "visual_sift.csv",
        "imu_zero_v0_sha256": path.parent / "imu_zero_v0.csv",
        "imu_rgbd_fit_sha256": path.parent / "imu_rgbd_fit.csv",
        "fit_parameters_sha256": path.parent / "fit_parameters.json",
    }
    if any(
        not dependency.is_file() or document.get(key) != _sha256(dependency)
        for key, dependency in dependencies.items()
    ):
        return False
    return _canonical(document.get("visual_input_fingerprint")) == _canonical(fingerprint)


def _joined_rows(destination: Path, mode: str, frames: list[Any]) -> list[dict[str, Any]]:
    imu_path = destination / f"imu_{mode}.csv"
    if not imu_path.is_file():
        raise FeatureError(f"missing {imu_path.name} (--stage imu)")
    imu = _read_csv(imu_path)
    problem = _interval_problem(imu, frames)
    if problem:
        raise FeatureError(f"imu_{mode}.csv {problem}")
    imu_by_key = {_interval_key(row): row for row in imu}
    rows: list[dict[str, Any]] = []
    for method in METHOD_NAMES:
        visual_path = destination / f"visual_{method}.csv"
        if not visual_path.is_file():
            raise FeatureError(f"missing visual_{method}.csv (--stage visual)")
        visual = _read_csv(visual_path)
        problem = _interval_problem(visual, frames)
        if problem:
            raise FeatureError(f"visual_{method}.csv {problem}")
        for left in visual:
            right = imu_by_key[_interval_key(left)]
            rows.append(
                {
                    "method": method,
                    "source_frame": left["pair_index"],
                    "target_frame": left["target_frame"],
                    "t0_ns": left["t0_ns"],
                    "t1_ns": left["t1_ns"],
                    "visual_status": left["status"],
                    "imu_status": right["status"],
                    "visual_rotation_deg": left["rotation_deg"],
                    "visual_translation_mm": left["translation_mm"],
                    "imu_rotation_deg": right["rotation_deg"],
                    "imu_translation_mm": right["translation_mm"],
                }
            )
    return rows


def _write_motion_figure(destination: Path) -> Path:
    from scripts.plot.dual_imu import plot_motion_rows

    rows = _eight_panel_rows(destination)
    _validate_measurements(rows)
    notes = []
    for method in METHOD_NAMES:
        kept = [row for row in rows if row["method"] == method]
        if kept and all(row["visual_status"] not in {"ok", "success"} for row in kept):
            notes.append(f"{method.upper()} RGB-D has no successful pose")
    _record_pose_status(destination, notes)
    written = plot_motion_rows(
        rows,
        destination / "comparison_motion",
        _recording_name(destination)
        if (destination / "metadata.json").is_file()
        else destination.name,
    )
    return written[0]


def _record_pose_status(destination: Path, notes: list[str]) -> None:
    """Keep an all-failed pose note beside the figure, not on it."""
    path = destination / "comparison_acceptance.json"
    document = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    document["pose_status_notes"] = notes
    path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")


def _visual_matches(path: Path, frames: list[Any]) -> bool:
    if not path.is_file():
        return False
    return _interval_problem(_read_csv(path), frames) is None


def _interval_key(row: dict[str, str]) -> tuple[int, int, int, int]:
    source = row["pair_index"] if row.get("pair_index") else row["source_frame"]
    return (int(source), int(row["target_frame"]), int(row["t0_ns"]), int(row["t1_ns"]))


def _expected_intervals(frames: list[Any]) -> list[tuple[int, int, int, int]]:
    return [
        (
            int(left.index),
            int(right.index),
            int(left.global_timestamp_ns),
            int(right.global_timestamp_ns),
        )
        for left, right in zip(frames[:-1], frames[1:], strict=True)
    ]


def _interval_problem(rows: list[dict[str, str]], frames: list[Any]) -> str | None:
    expected = _expected_intervals(frames)
    try:
        keys = [_interval_key(row) for row in rows]
    except (KeyError, ValueError) as exc:
        return f"unreadable interval ({exc})"
    if len(keys) != len(set(keys)):
        return "duplicate interval"
    if keys != expected:
        return "missing, extra, or out-of-order interval"
    return None


def _identity_for_cache(
    dataset: Path, frames: list[Any], *, reuse_historical: bool
) -> dict[str, Any]:
    if reuse_historical:
        return {"status": "historical-intervals-only"}
    return input_fingerprint(dataset, frames)


def input_fingerprint(dataset: Path, frames: list[Any]) -> dict[str, Any]:
    """Hash the RGB, paired depth, tables, metadata, and calibration actually used."""
    files: list[dict[str, Any]] = [
        _file_record(dataset, "metadata.json", "metadata"),
        _file_record(dataset, "rgb_timestamps.csv", "rgb-timestamps"),
        _file_record(dataset, "depth_timestamps.csv", "depth-timestamps"),
    ]
    depth_rows = load_stamp_table(dataset / "depth_timestamps.csv")
    seen: set[str] = set()
    for frame in frames:
        relative = f"rgb/{frame.filename}"
        files.append(_file_record(dataset, relative, "rgb"))
        paired = depth_row_for_rgb(depth_rows, int(frame.global_timestamp_ns))
        if paired is None:
            files.append(
                {
                    "role": "depth-unpaired",
                    "relative_path": "",
                    "rgb_timestamp_ns": int(frame.global_timestamp_ns),
                    "sha256": "",
                }
            )
            continue
        depth_relative = f"depth/{paired[0]['filename']}"
        if depth_relative not in seen:
            seen.add(depth_relative)
            files.append(_file_record(dataset, depth_relative, "depth"))
    files.sort(key=lambda item: (str(item["role"]), str(item["relative_path"])))
    return {
        "files": files,
        "calibration_sha256": _calibration_sha256(),
        "depth_scale": float(DEPTH_SCALE),
    }


def _file_record(dataset: Path, relative: str, role: str) -> dict[str, str]:
    path = dataset / relative
    if not path.is_file():
        raise FeatureError(f"missing {role} input {path}")
    return {"role": role, "relative_path": relative, "sha256": _sha256(path)}


def _calibration_sha256() -> str:
    payload = np.asarray(COLOR.matrix(), dtype=np.float64).tobytes()
    payload += np.float64(DEPTH_SCALE).tobytes()
    return hashlib.sha256(payload).hexdigest()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _manifest_current(
    path: Path,
    dataset: Path,
    method: str,
    seed: int,
    frames: list[Any],
    fingerprint: dict[str, Any],
) -> bool:
    if not path.is_file():
        return False
    document = json.loads(path.read_text(encoding="utf-8"))
    csv_path = Path(str(path).removesuffix(".manifest.json") + ".csv")
    if document.get("schema_version") != MANIFEST_SCHEMA:
        return False
    if document.get("solver_settings_verified") is not True:
        return False
    if document.get("content_verified") is not True:
        return False
    expected = _manifest_document(
        dataset,
        method,
        seed,
        frames,
        fingerprint,
        verified=True,
        csv_sha256=_sha256(csv_path) if csv_path.is_file() else "",
    )
    compared = (
        "schema_version",
        "recording",
        "method",
        "solver_seed",
        "opencv",
        "ransac_px",
        "intervals",
        "timestamp_sha256",
        "solver_settings_verified",
        "content_verified",
        "csv_sha256",
    )
    if any(document.get(key) != expected[key] for key in compared):
        return False
    return _canonical(document.get("input_fingerprint")) == _canonical(fingerprint)


def _write_historical_manifest(
    path: Path,
    dataset: Path,
    method: str,
    seed: int,
    frames: list[Any],
    fingerprint: dict[str, Any],
) -> None:
    csv_path = Path(str(path).removesuffix(".manifest.json") + ".csv")
    document = _manifest_document(
        dataset,
        method,
        seed,
        frames,
        fingerprint,
        verified=False,
        csv_sha256=_sha256(csv_path),
    )
    document["content_verified"] = False
    document["historical_intervals_checked"] = True
    document["solver_settings_verified"] = False
    path.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _manifest_document(
    dataset: Path,
    method: str,
    seed: int,
    frames: list[Any],
    fingerprint: dict[str, Any],
    *,
    verified: bool,
    csv_sha256: str,
) -> dict[str, Any]:
    stamps = [int(frame.global_timestamp_ns) for frame in frames]
    return {
        "schema_version": MANIFEST_SCHEMA,
        "recording": _recording_name(dataset),
        "method": method,
        "solver_seed": seed,
        "opencv": cv2.__version__,
        "ransac_px": RANSAC_PX,
        "intervals": [list(item) for item in _expected_intervals(frames)],
        "timestamp_sha256": hashlib.sha256(
            ",".join(str(item) for item in stamps).encode()
        ).hexdigest(),
        "input_fingerprint": fingerprint,
        "csv_sha256": csv_sha256,
        "historical_intervals_checked": True,
        "solver_settings_verified": verified,
        "content_verified": verified,
    }


def _publish_table(
    csv_path: Path, rows: list[dict[str, Any]], manifest_path: Path, document: dict[str, Any]
) -> None:
    payload = _csv_bytes(rows)
    document = dict(document)
    document["csv_sha256"] = hashlib.sha256(payload).hexdigest()
    csv_temporary = csv_path.with_name(csv_path.name + ".partial")
    manifest_temporary = manifest_path.with_name(manifest_path.name + ".partial")
    csv_temporary.write_bytes(payload)
    manifest_temporary.write_text(
        json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    csv_temporary.replace(csv_path)
    manifest_temporary.replace(manifest_path)


def _csv_bytes(rows: list[dict[str, Any]]) -> bytes:
    buffer = io.StringIO()
    fieldnames = list(rows[0].keys()) if rows else POSE_FIELDS
    writer = csv.DictWriter(buffer, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8")


def _eight_panel_rows(destination: Path) -> list[dict[str, str]]:
    zero = _read_csv(destination / "comparison_zero_v0.csv")
    fitted = _read_csv(destination / "comparison_rgbd_fit.csv")
    fitted_by = {
        (row["method"], row["source_frame"], row["target_frame"], row["t0_ns"], row["t1_ns"]): row
        for row in fitted
    }
    rows = []
    for row in zero:
        key = (row["method"], row["source_frame"], row["target_frame"], row["t0_ns"], row["t1_ns"])
        other = fitted_by[key]
        rows.append(
            {
                "method": row["method"],
                "source_frame": row["source_frame"],
                "target_frame": row["target_frame"],
                "t0_ns": row["t0_ns"],
                "t1_ns": row["t1_ns"],
                "visual_rotation_deg": row["visual_rotation_deg"],
                "visual_translation_mm": row["visual_translation_mm"],
                "imu_zero_rotation_deg": row["imu_rotation_deg"],
                "imu_zero_translation_mm": row["imu_translation_mm"],
                "imu_fit_rotation_deg": other["imu_rotation_deg"],
                "imu_fit_translation_mm": other["imu_translation_mm"],
                "visual_status": row["visual_status"],
                "imu_zero_status": row["imu_status"],
                "imu_fit_status": other["imu_status"],
            }
        )
    return rows


def _validate_measurements(rows: list[dict[str, str]]) -> None:
    for field in (
        "visual_rotation_deg",
        "visual_translation_mm",
        "imu_zero_rotation_deg",
        "imu_zero_translation_mm",
        "imu_fit_rotation_deg",
        "imu_fit_translation_mm",
    ):
        _numeric_column(rows, field)


def _numeric_column(rows: list[dict[str, str]], field: str) -> np.ndarray:
    values = []
    for row in rows:
        interval = f"{row.get('source_frame', '')}->{row.get('target_frame', '')}"
        values.append(_measurement(row.get(field, ""), field, interval))
    return np.asarray(values, dtype=np.float64)


def _measurement(text: str, field: str, interval: str) -> float:
    if text.strip() == "":
        return float("nan")
    try:
        return float(text)
    except ValueError as exc:
        raise FeatureError(f"{field} at interval {interval} is not a number: {text!r}") from exc


def _recording_name(dataset: Path) -> str:
    metadata_path = dataset / "metadata.json"
    names = [dataset.name]
    if metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        origin = metadata.get("source")
        if isinstance(origin, dict) and origin.get("path"):
            names.append(Path(str(origin["path"])).stem)
    unique = list(dict.fromkeys(names))
    if len(unique) != 1:
        raise FeatureError(f"recording names disagree: {unique}")
    return unique[0]


def _pose_row(
    left: Any,
    right: Any,
    rotation: np.ndarray | None,
    translation: np.ndarray | None,
    status: str = "ok",
    reason: str = "",
) -> dict[str, Any]:
    row: dict[str, Any] = {field: "" for field in POSE_FIELDS}
    row.update(
        pair_index=int(left.index),
        target_frame=int(right.index),
        t0_ns=int(left.global_timestamp_ns),
        t1_ns=int(right.global_timestamp_ns),
        status=status,
        reason=reason,
    )
    if rotation is not None and translation is not None:
        row.update(
            rotation_deg=rotation_angle_deg(rotation),
            translation_mm=float(np.linalg.norm(camera_center(rotation, translation))) * 1000,
        )
        row.update({f"r{i}{j}": float(rotation[i, j]) for i in range(3) for j in range(3)})
        row.update({f"t{axis}": float(translation[index]) for index, axis in enumerate("xyz")})
    return row


def _unpack(row: dict[str, str]) -> tuple[np.ndarray, np.ndarray]:
    rotation = np.array(
        [[float(row[f"r{i}{j}"]) for j in range(3)] for i in range(3)],
        dtype=np.float64,
    )
    translation = np.array([float(row[f"t{axis}"]) for axis in "xyz"], dtype=np.float64)
    return rotation, translation


def _params_dict(params: AlignParams) -> dict[str, list[float]]:
    return {
        key: np.asarray(getattr(params, key)).tolist()
        for key in ("gravity", "accel_bias", "gyro_bias", "initial_velocity")
    }


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()) if rows else POSE_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    raise SystemExit(main())
