# Third-party stubs type NumPy reductions as Unknown.
# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false
"""Normalize saved dual-IMU tables and chain a shared world frame.

This command reads pose CSV files. It does not match features, estimate a pose,
or run the RGB-D alignment again.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

from channels.calibration import IMU_TO_COLOR
from channels.imu.alignment.fit import initial_guess
from channels.imu.io import load_imu_csv
from channels.imu.strapdown import rest_periods, trapezoid_rotation
from channels.trajectory.gravity_frame import (
    adjacent_distances,
    angle_deg,
    apply_world_rotation,
    chain_camera_centers,
    rotation_is_proper,
    unit_vector,
    world_rotation_from_down,
)

METHODS = ("orb", "sift", "hog", "bfm")
VISUAL_FIELDS = ("visual_status", "visual_rotation_deg", "visual_translation_mm")
IMU_ZERO = "imu_initial_v0"
IMU_FIT = "imu_fitted_to_sift_rgbd"
RGBD = "sift_rgbd"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Normalize dual-IMU poses and chain world centers")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--rgbd-method", default="sift")
    parser.add_argument(
        "--gravity-source",
        choices=("imu-rest", "rgbd-fitted-imu"),
        default="imu-rest",
    )
    parser.add_argument("--anchor-frame", type=int)
    parser.add_argument("--start-frame", type=int)
    parser.add_argument("--end-frame", type=int)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    try:
        written = run(
            args.input,
            args.dataset,
            args.out,
            rgbd_method=str(args.rgbd_method),
            gravity_source=str(args.gravity_source),
            anchor_frame=args.anchor_frame,
            start_frame=args.start_frame,
            end_frame=args.end_frame,
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    for path in written:
        print(f"wrote {path}")
    return 0


def run(
    source: Path,
    dataset: Path,
    destination: Path,
    *,
    rgbd_method: str = "sift",
    gravity_source: str = "imu-rest",
    anchor_frame: int | None = None,
    start_frame: int | None = None,
    end_frame: int | None = None,
) -> list[Path]:
    """Validate the saved tables, write the normalized grid, and chain world centers."""
    if rgbd_method != "sift":
        raise ValueError("the saved fitted IMU was aligned to SIFT")
    if gravity_source not in {"imu-rest", "rgbd-fitted-imu"}:
        raise ValueError(f"unknown gravity source {gravity_source}")
    destination.mkdir(parents=True, exist_ok=True)
    recording = _recording_name(dataset, source)
    frames = _read_rgb_frames(dataset / "rgb_timestamps.csv")
    expected = _expected_pairs(frames, start_frame, end_frame)
    zero_rows = _read_csv(source / "comparison_zero_v0.csv")
    fit_rows = _read_csv(source / "comparison_rgbd_fit.csv")
    _require_same_visual(zero_rows, fit_rows)
    grid = _normalized_grid(zero_rows, fit_rows, recording=recording, expected_pairs=expected)
    pairs_path = destination / "pairs_dual.csv"
    _write_csv(pairs_path, list(grid[0].keys()), grid)
    poses = {method: _read_csv(source / f"visual_{method}.csv") for method in METHODS}
    imu_zero = _read_csv(source / "imu_zero_v0.csv")
    imu_fit = _read_csv(source / "imu_rgbd_fit.csv")
    _require_pose_magnitudes(grid, poses, imu_zero, imu_fit)
    anchor = _anchor(
        frames,
        source / "fit_parameters.json",
        poses["sift"],
        imu_zero,
        imu_fit,
        anchor_frame,
    )
    paths = {
        IMU_ZERO: _chain_source(imu_zero, anchor, "raw IMU"),
        IMU_FIT: _chain_source(imu_fit, anchor, "fitted IMU"),
        RGBD: _chain_source(poses["sift"], anchor, "SIFT RGB-D"),
    }
    try:
        gravity = _rest_gravity(
            dataset, frames, anchor, source / "fit_parameters.json", gravity_source
        )
    except ValueError as exc:
        if "rest period" not in str(exc):
            raise
        manifest_path = _write_unavailable_manifest(
            destination, recording, source, dataset, anchor, grid, str(exc)
        )
        return [pairs_path, manifest_path]
    rotation, yaw = world_rotation_from_down(gravity["down_color"])
    if not rotation_is_proper(rotation):
        raise ValueError("the gravity frame is not a right-handed rotation")
    mapped = rotation @ gravity["down_color"]
    if float(np.linalg.norm(mapped - np.array([0.0, 0.0, -1.0]))) > 1e-8:
        raise ValueError("world Z is not opposite the measured downward direction")
    world_rows: list[dict[str, Any]] = []
    summaries: dict[str, dict[str, Any]] = {}
    for name, chained in paths.items():
        world = apply_world_rotation(chained["centers"], rotation)
        before = adjacent_distances(chained["centers"])
        after = adjacent_distances(world)
        if not np.allclose(before, after, atol=1e-9, rtol=0.0):
            raise ValueError(f"{name} changed length under the world rotation")
        summaries[name] = _path_summary(chained, world)
        for item, center in zip(chained["samples"], world, strict=True):
            world_rows.append(
                {
                    "source": name,
                    "frame": item["frame"],
                    "timestamp_ns": item["timestamp_ns"],
                    "world_x_m": f"{float(center[0]):.17g}",
                    "world_y_m": f"{float(center[1]):.17g}",
                    "world_z_m": f"{float(center[2]):.17g}",
                    "center_anchor_x_m": f"{float(item['center'][0]):.17g}",
                    "center_anchor_y_m": f"{float(item['center'][1]):.17g}",
                    "center_anchor_z_m": f"{float(item['center'][2]):.17g}",
                    "position_meaning": "color_camera_center",
                }
            )
    world_path = destination / "world_trajectory.csv"
    _write_csv(world_path, list(world_rows[0].keys()), world_rows)
    manifest = {
        "recording": recording,
        "input_directory": str(source),
        "dataset": str(dataset),
        "input_sha256": {
            path.name: _sha256(path)
            for path in sorted(source.glob("*.csv"))
            if path.name.startswith(("visual_", "imu_", "comparison_"))
        },
        "visual_tables_identical": True,
        "rgbd_method": "sift",
        "rgbd_filter": "none",
        "imu_fit_scope": "one offline fit to all supported SIFT pairs, shared by every method",
        "anchor_frame": anchor["frame"],
        "anchor_timestamp_ns": anchor["timestamp_ns"],
        "world_frame": "Gravity-aligned local world frame; Z up",
        "not_geographic": True,
        "not_ground_truth": True,
        "not_openvins": True,
        "gravity": gravity,
        "yaw_source": yaw,
        "rotation_wc2": rotation.tolist(),
        "down_maps_to": mapped.tolist(),
        "paths": summaries,
        "pair_count": len({int(row["source_frame"]) for row in grid if row["method"] == "sift"}),
        "unavailable_imu_pairs": _unavailable_sources(grid),
    }
    manifest_path = destination / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    from scripts.plot.recorded_frames import publish_comparison

    publish_comparison(destination, destination, dual=True)
    summary_path = write_world_summary(destination, manifest)
    return [pairs_path, world_path, manifest_path, summary_path]


def _normalized_grid(
    zero_rows: list[dict[str, str]],
    fit_rows: list[dict[str, str]],
    *,
    recording: str = "",
    expected_pairs: list[tuple[int, int]] | None = None,
) -> list[dict[str, str]]:
    zero = _index_comparison(zero_rows, "zero_v0")
    fitted = _index_comparison(fit_rows, "rgbd_fit")
    if set(zero) != set(fitted):
        raise ValueError("the zero-velocity and fitted comparison tables cover different pairs")
    grid: list[dict[str, str]] = []
    observed: list[tuple[int, int]] | None = None
    for method in METHODS:
        keys = [key for key in zero if key[0] == method]
        keys.sort(key=lambda item: item[1])
        pairs = [(key[1], int(zero[key]["target_frame"])) for key in keys]
        if expected_pairs is not None and pairs != expected_pairs:
            raise ValueError(f"{method} pairs do not match the RGB frame table")
        if observed is None:
            observed = pairs
        elif pairs != observed:
            raise ValueError(f"{method} pairs differ from the other methods")
        for key in keys:
            left = zero[key]
            right = fitted[key]
            if (left["t0_ns"], left["t1_ns"], left["target_frame"]) != (
                right["t0_ns"],
                right["t1_ns"],
                right["target_frame"],
            ):
                raise ValueError(f"{method} pair {key[1]} timestamps differ")
            if (
                expected_pairs is None
                and int(left["target_frame"]) != int(left["source_frame"]) + 1
            ):
                raise ValueError(f"{method} pair {key[1]} is not an adjacent frame")
            grid.append(
                {
                    "recording": recording,
                    "method": method,
                    "source_frame": left["source_frame"],
                    "target_frame": left["target_frame"],
                    "t0_ns": left["t0_ns"],
                    "t1_ns": left["t1_ns"],
                    "visual_rotation_deg": _optional_number(left["visual_rotation_deg"]),
                    "visual_translation_mm": _optional_number(left["visual_translation_mm"]),
                    "imu_zero_rotation_deg": _optional_number(left["imu_rotation_deg"]),
                    "imu_zero_translation_mm": _optional_number(left["imu_translation_mm"]),
                    "imu_fit_rotation_deg": _optional_number(right["imu_rotation_deg"]),
                    "imu_fit_translation_mm": _optional_number(right["imu_translation_mm"]),
                    "visual_status": left["visual_status"],
                    "imu_zero_status": left["imu_status"],
                    "imu_fit_status": right["imu_status"],
                }
            )
    _require_imu_coverage(grid)
    return grid


def _require_same_visual(left_rows: list[dict[str, str]], right_rows: list[dict[str, str]]) -> None:
    left = _index_comparison(left_rows, "zero_v0")
    right = _index_comparison(right_rows, "rgbd_fit")
    if set(left) != set(right):
        raise ValueError("visual keys differ between the two comparison tables")
    for key, row in left.items():
        other = right[key]
        for field in VISUAL_FIELDS:
            if row[field] != other[field]:
                raise ValueError(f"visual value {field} differs at {key}")


def _index_comparison(
    rows: list[dict[str, str]], label: str
) -> dict[tuple[str, int], dict[str, str]]:
    indexed: dict[tuple[str, int], dict[str, str]] = {}
    for row in rows:
        key = (row["method"], int(row["source_frame"]))
        if key in indexed:
            raise ValueError(f"duplicate {label} row for {key}")
        indexed[key] = row
    return indexed


def _require_imu_coverage(grid: list[dict[str, str]]) -> None:
    for row in grid:
        source = int(row["source_frame"])
        for status_name, value_name in (
            ("imu_zero_status", "imu_zero_rotation_deg"),
            ("imu_fit_status", "imu_fit_rotation_deg"),
        ):
            blank = row[value_name] == ""
            unavailable = row[status_name] == "unavailable"
            if blank != unavailable:
                raise ValueError(
                    f"pair {source} {status_name}={row[status_name]!r} "
                    f"does not match a blank measurement"
                )


def _require_pose_magnitudes(
    grid: list[dict[str, str]],
    visuals: dict[str, list[dict[str, str]]],
    imu_zero: list[dict[str, str]],
    imu_fit: list[dict[str, str]],
) -> None:
    visual_index = {
        method: {int(row["pair_index"]): row for row in rows} for method, rows in visuals.items()
    }
    zero_index = {int(row["pair_index"]): row for row in imu_zero}
    fit_index = {int(row["pair_index"]): row for row in imu_fit}
    for row in grid:
        source = int(row["source_frame"])
        visual = visual_index[row["method"]][source]
        _same_magnitude(
            row["visual_rotation_deg"], visual.get("rotation_deg", ""), "visual rotation"
        )
        _same_magnitude(
            row["visual_translation_mm"], visual.get("translation_mm", ""), "visual translation"
        )
        _same_magnitude(
            row["imu_zero_rotation_deg"],
            zero_index[source].get("rotation_deg", ""),
            "raw IMU rotation",
        )
        _same_magnitude(
            row["imu_fit_rotation_deg"],
            fit_index[source].get("rotation_deg", ""),
            "fitted IMU rotation",
        )


def _same_magnitude(compared: str, pose: str, label: str) -> None:
    if compared == "" and pose == "":
        return
    if compared == "" or pose == "":
        raise ValueError(f"{label} is present in only one table")
    if abs(float(compared) - float(pose)) > 1e-6:
        raise ValueError(f"{label} does not match the pose table")


def _chain_source(rows: list[dict[str, str]], anchor: dict[str, int], label: str) -> dict[str, Any]:
    by_source = {int(row["pair_index"]): row for row in rows}
    rotations: list[np.ndarray] = []
    translations: list[np.ndarray] = []
    frames = [anchor["frame"]]
    timestamps = [anchor["timestamp_ns"]]
    source = anchor["frame"]
    while source in by_source:
        row = by_source[source]
        if row.get("status") != "ok" or not row.get("r00"):
            break
        if int(row["target_frame"]) != source + 1:
            break
        rotations.append(_rotation(row))
        translations.append(
            np.array([float(row["tx"]), float(row["ty"]), float(row["tz"])], dtype=np.float64)
        )
        frames.append(int(row["target_frame"]))
        timestamps.append(int(row["t1_ns"]))
        source += 1
    if frames[0] != anchor["frame"] or len(frames) < 1:
        raise ValueError(f"{label} chain does not include the anchor frame {anchor['frame']}")
    _rotations, _translations, centers = chain_camera_centers(rotations, translations)
    samples = [
        {"frame": frame, "timestamp_ns": stamp, "center": center}
        for frame, stamp, center in zip(frames, timestamps, centers, strict=True)
    ]
    return {"samples": samples, "centers": centers, "truncated": source in by_source}


def _rest_gravity(
    dataset: Path,
    frames: list[dict[str, int]],
    anchor: dict[str, int],
    fit_path: Path,
    gravity_source: str,
) -> dict[str, Any]:
    gyro = load_imu_csv(dataset / "gyro.csv", "gyro")
    accel = load_imu_csv(dataset / "accel.csv", "accel")
    gyro_stamps = np.array([row["timestamp_ns"] for row in gyro], dtype=np.float64)
    gyro_rate = np.array([row["angular_velocity"] for row in gyro], dtype=np.float64)
    accel_stamps = np.array([row["timestamp_ns"] for row in accel], dtype=np.float64)
    accel_force = np.array([row["linear_acceleration"] for row in accel], dtype=np.float64)
    periods = rest_periods(
        gyro_stamps.astype(np.int64),
        gyro_rate,
        accel_stamps.astype(np.int64),
        accel_force,
    )
    origin = frames[0]["timestamp_ns"]
    period_rows = [
        {
            "start_s_from_frame0": (period.start_ns - origin) / 1e9,
            "end_s_from_frame0": (period.end_ns - origin) / 1e9,
        }
        for period in periods
    ]
    guess = initial_guess(
        gyro_stamps,
        gyro_rate,
        accel_stamps,
        accel_force,
        np.zeros(3),
        start_ns=float(anchor["timestamp_ns"]),
    )
    stored = json.loads(fit_path.read_text(encoding="utf-8"))
    stored_gravity = np.array(stored["fit_initial_guess"]["gravity"], dtype=np.float64)
    stored_angle = angle_deg(np.asarray(guess.gravity), stored_gravity)
    if stored_angle > 1e-4:
        raise ValueError(
            "recomputed IMU-rest gravity does not match fit_parameters.json "
            f"({stored_angle:.6f} deg)"
        )
    selected = next(
        (
            period
            for period in periods
            if period.start_ns <= anchor["timestamp_ns"] <= period.end_ns
        ),
        None,
    )
    if selected is None:
        raise ValueError(
            f"anchor frame {anchor['frame']} is outside every detected IMU rest period"
        )
    mask = (accel_stamps >= selected.start_ns) & (accel_stamps <= selected.end_ns)
    gyro_mask = (gyro_stamps >= selected.start_ns) & (gyro_stamps <= selected.end_ns)
    specific = accel_force[mask]
    mean_force = specific.mean(axis=0)
    half = len(specific) // 2
    first_half = specific[:half].mean(axis=0)
    second_half = specific[half:].mean(axis=0)
    middle = 0.5 * (selected.start_ns + selected.end_ns)
    carry = trapezoid_rotation(
        gyro_stamps,
        gyro_rate - np.asarray(guess.gyro_bias, dtype=np.float64),
        middle,
        float(anchor["timestamp_ns"]),
    )
    carry_angle = math.degrees(math.acos(float(np.clip((np.trace(carry) - 1.0) / 2.0, -1.0, 1.0))))
    down_imu = unit_vector(np.asarray(guess.gravity, dtype=np.float64))
    down_color = unit_vector(np.asarray(IMU_TO_COLOR, dtype=np.float64)[:3, :3] @ down_imu)
    return {
        "source": gravity_source,
        "depends_on_rgbd": gravity_source != "imu-rest",
        "anchor_frame": anchor["frame"],
        "periods_s_from_frame0": period_rows,
        "selected_period_s_from_frame0": [
            (selected.start_ns - origin) / 1e9,
            (selected.end_ns - origin) / 1e9,
        ],
        "gyro_mean_rad_s": gyro_rate[gyro_mask].mean(axis=0).tolist(),
        "gyro_std_rad_s": gyro_rate[gyro_mask].std(axis=0).tolist(),
        "accel_mean_m_s2": mean_force.tolist(),
        "accel_std_m_s2": specific.std(axis=0).tolist(),
        "accel_magnitude_m_s2": float(np.linalg.norm(mean_force)),
        "half_period_direction_deg": angle_deg(first_half, second_half),
        "rest_midpoint_to_anchor_deg": carry_angle,
        "transport": "same body axes because the anchor is inside the rest period",
        "specific_force_sign": "down = -specific_force / norm",
        "down_imu": down_imu.tolist(),
        "down_color": down_color.tolist(),
        "extrinsic": "IMU_TO_COLOR rotation only",
        "stored_initial_guess_angle_deg": stored_angle,
        "known_ground_truth": False,
    }


def _anchor(
    frames: list[dict[str, int]],
    fit_path: Path,
    sift_rows: list[dict[str, str]],
    imu_zero: list[dict[str, str]],
    imu_fit: list[dict[str, str]],
    requested: int | None,
) -> dict[str, int]:
    by_index = {frame["index"]: frame for frame in frames}
    common = (
        _successful_frames(sift_rows) & _successful_frames(imu_zero) & _successful_frames(imu_fit)
    )
    if not common:
        raise ValueError("no frame has raw IMU, fitted IMU, and RGB-D poses together")
    frame = min(common) if requested is None else requested
    if frame not in by_index:
        raise ValueError(f"anchor frame {frame} is not in the RGB timestamp table")
    if frame not in common:
        raise ValueError(
            f"anchor frame {frame} is missing a successful raw IMU, fitted IMU, or RGB-D pose"
        )
    anchor = by_index[frame]
    saved = json.loads(fit_path.read_text(encoding="utf-8"))
    if int(saved["first_supported_timestamp_ns"]) != anchor["timestamp_ns"] and requested is None:
        if int(saved["first_supported_frame"]) != frame:
            raise ValueError(
                "the first common pose frame does not match fit_parameters.json "
                f"({saved['first_supported_frame']} vs {frame})"
            )
    return {"frame": frame, "timestamp_ns": anchor["timestamp_ns"]}


def _read_rgb_frames(path: Path) -> list[dict[str, int]]:
    frames: list[dict[str, int]] = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            frames.append(
                {"index": int(row["index"]), "timestamp_ns": int(row["global_timestamp_ns"])}
            )
    frames.sort(key=lambda item: item["index"])
    return frames


def _path_summary(chained: dict[str, Any], world: list[np.ndarray]) -> dict[str, Any]:
    samples = chained["samples"]
    distances = adjacent_distances(world)
    start = world[0]
    end = world[-1]
    height = np.array([float(center[2]) for center in world])
    return {
        "count": len(samples),
        "first_frame": samples[0]["frame"],
        "last_frame": samples[-1]["frame"],
        "path_length_m": float(np.sum(distances)),
        "endpoint_distance_m": float(np.linalg.norm(end - start)),
        "height_min_m": float(np.min(height)),
        "height_max_m": float(np.max(height)),
        "truncated": bool(chained["truncated"]),
    }


def _summary_text(manifest: dict[str, Any]) -> str:
    lines = [
        f"# {manifest['recording']} dual IMU",
        "",
        "GrassVIO world frame with Z up and an estimated ground origin.",
        "The table describes the SIFT RGB-D and two IMU paths.",
        "",
        f"Anchor frame: `{manifest['anchor_frame']}` at `{manifest['anchor_timestamp_ns']}`.",
        f"Yaw source: `{manifest['yaw_source']}`.",
        "",
        "| source | positions | frames | length m | endpoint m | height m |",
        "| --- | ---: | --- | ---: | ---: | --- |",
    ]
    for name, row in manifest["paths"].items():
        lines.append(
            f"| {name} | {row['count']} | {row['first_frame']}–{row['last_frame']} | "
            f"{row['path_length_m']:.6f} | {row['endpoint_distance_m']:.6f} | "
            f"{row['height_min_m']:.6f} to {row['height_max_m']:.6f} |"
        )
    lines.extend(
        [
            "",
            "Unavailable IMU pairs are the source frames whose status is unavailable.",
            "The fitted IMU is one offline fit to SIFT and is drawn against every",
            "RGB-D method without refitting.",
            "",
        ]
    )
    return "\n".join(lines)


def write_world_summary(destination: Path, manifest: dict[str, Any]) -> Path:
    rows = _read_csv(destination / "world_trajectory.csv")
    for name, summary in manifest["paths"].items():
        heights = [float(row["world_z_m"]) for row in rows if row["source"] == name]
        summary.update(height_min_m=min(heights), height_max_m=max(heights))
    manifest.setdefault("camera_origin_yaw_source", manifest["yaw_source"])
    manifest.update(
        world_frame="grassvio-world-frame-v1",
        world_frame_metadata="world_frame.json",
        yaw_source="horizontal projection of the reference camera optical axis",
    )
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    path = destination / "summary.md"
    path.write_text(_summary_text(manifest), encoding="utf-8")
    return path


def _expected_pairs(
    frames: list[dict[str, int]], start_frame: int | None, end_frame: int | None
) -> list[tuple[int, int]]:
    indexes = [frame["index"] for frame in frames]
    if start_frame is not None and start_frame not in indexes:
        raise ValueError(f"start frame {start_frame} is not an RGB frame")
    if end_frame is not None and end_frame not in indexes:
        raise ValueError(f"end frame {end_frame} is not an RGB frame")
    selected = [
        index
        for index in indexes
        if (start_frame is None or index >= start_frame)
        and (end_frame is None or index <= end_frame)
    ]
    if len(selected) < 2:
        raise ValueError("the requested frame range has fewer than two RGB frames")
    return [(selected[index], selected[index + 1]) for index in range(len(selected) - 1)]


def _recording_name(dataset: Path, source: Path) -> str:
    names: list[str] = []
    metadata_path = dataset / "metadata.json"
    if metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        origin = metadata.get("source")
        if isinstance(origin, dict) and origin.get("path"):
            names.append(Path(str(origin["path"])).stem)
    names.append(dataset.name)
    fit = json.loads((source / "fit_parameters.json").read_text(encoding="utf-8"))
    if fit.get("recording"):
        names.append(str(fit["recording"]))
    provenance = source / "provenance.json"
    if provenance.is_file():
        document = json.loads(provenance.read_text(encoding="utf-8"))
        recorded = str(document.get("dataset") or document.get("recording") or "")
        if recorded:
            names.append(Path(recorded).name)
    unique = list(dict.fromkeys(names))
    if len(unique) != 1:
        raise ValueError(f"recording names disagree: {unique}")
    return unique[0]


def _successful_frames(rows: list[dict[str, str]]) -> set[int]:
    return {int(row["pair_index"]) for row in rows if row.get("status") == "ok" and row.get("r00")}


def _unavailable_sources(grid: list[dict[str, str]]) -> list[int]:
    return sorted(
        {
            int(row["source_frame"])
            for row in grid
            if row["method"] == "sift" and row["imu_zero_status"] == "unavailable"
        }
    )


def _write_unavailable_manifest(
    destination: Path,
    recording: str,
    source: Path,
    dataset: Path,
    anchor: dict[str, int],
    grid: list[dict[str, str]],
    reason: str,
) -> Path:
    path = destination / "manifest.json"
    payload = {
        "recording": recording,
        "input_directory": str(source),
        "dataset": str(dataset),
        "anchor_frame": anchor["frame"],
        "anchor_timestamp_ns": anchor["timestamp_ns"],
        "world_status": "unavailable",
        "world_reason": reason,
        "pair_count": len({int(row["source_frame"]) for row in grid if row["method"] == "sift"}),
        "unavailable_imu_pairs": _unavailable_sources(grid),
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def _rotation(row: dict[str, str]) -> np.ndarray:
    return np.array(
        [
            [float(row["r00"]), float(row["r01"]), float(row["r02"])],
            [float(row["r10"]), float(row["r11"]), float(row["r12"])],
            [float(row["r20"]), float(row["r21"]), float(row["r22"])],
        ],
        dtype=np.float64,
    )


def _optional_number(value: str) -> str:
    text = value.strip()
    if text == "":
        return ""
    number = float(text)
    if not math.isfinite(number):
        raise ValueError(f"non-finite measurement {value!r}")
    return text


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
