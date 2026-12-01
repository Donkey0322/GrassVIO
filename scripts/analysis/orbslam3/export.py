"""Prepare auditable RGB-D input for the headless ORB-SLAM3 feeder."""

# OpenCV and NumPy expose partially unknown stubs.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
from bisect import bisect_left, bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from statistics import median
from typing import Any

import cv2
import numpy as np

from channels.calibration import COLOR, DEPTH, DEPTH_SCALE, DEPTH_TO_COLOR
from channels.rgbd.method.errors import FeatureError
from channels.rgbd.pose.depth_alignment import COLOR_DISTORTION, depth_meters_on_color
from extract.frames import Frame, read_frames
from extract.timestamps import MAX_DEPTH_GAP_NS, depth_row_for_rgb, load_stamp_table, stamp_ns

NS = 1_000_000_000
ORBSLAM3_REF = "0df83dde1c85c7ab91a0d47de7a29685d046f637"


@dataclass(frozen=True)
class Pair:
    color: Frame
    depth: Frame | None
    gap_ns: int | None


@dataclass(frozen=True)
class GrassCamera:
    units: float
    fps: int
    baseline_m: float
    metadata_color_fx: float
    metadata_color_fy: float


def _static(metadata: dict[str, Any], stream: str, suffix: str) -> dict[str, Any]:
    topics: dict[str, Any] = metadata["streams"][stream]["static_topics"]
    return next(topic["fields"] for name, topic in topics.items() if name.endswith(suffix))


def grass_camera(dataset: Path) -> GrassCamera:
    metadata = json.loads((dataset / "metadata.json").read_text())
    try:
        if metadata["device"]["fields"]["Name"].lower() != "realsense d455f":
            raise ValueError("expected the GrassVIO D455F")
        for role, calibration, model, distortion, encoding in (
            ("rgb", COLOR, "Inverse Brown Conrady", COLOR_DISTORTION, "rgb8"),
            ("depth", DEPTH, "Brown Conrady", np.zeros(5), "mono16"),
        ):
            stream = metadata["streams"][role]
            camera = _static(metadata, role, "/camera_info")
            shape = (int(camera["height"]), int(camera["width"]))
            if (
                shape != (calibration.height, calibration.width)
                or stream["saved_encoding"] != encoding
                or camera["model"] != model
                or not np.allclose(
                    np.array(camera["coeffs"].split(","), dtype=float), distortion, atol=1e-8
                )
                or abs(float(camera["fx"]) - calibration.fx) > 1.0
                or abs(float(camera["fy"]) - calibration.fy) > 1.0
                or abs(float(camera["ppx"]) - calibration.cx) > 0.01
                or abs(float(camera["ppy"]) - calibration.cy) > 0.01
            ):
                raise ValueError(f"{role} metadata differs from the GrassVIO calibration")
        color = _static(metadata, "rgb", "/camera_info")
        extrinsic = _static(metadata, "rgb", "/tf/ref_0")
        if not np.allclose(
            np.array(extrinsic["rotation"].split(","), dtype=float).reshape(3, 3),
            DEPTH_TO_COLOR[:3, :3],
            atol=1e-6,
            rtol=0,
        ) or not np.allclose(
            np.array(extrinsic["translation"].split(","), dtype=float),
            DEPTH_TO_COLOR[:3, 3],
            atol=1e-6,
            rtol=0,
        ):
            raise ValueError("recorded depth-to-color transform differs from GrassVIO")
        units = float(metadata["streams"]["depth"]["depth_units"])
        if not math.isclose(units, DEPTH_SCALE, abs_tol=1e-10):
            raise ValueError("unexpected D455F meters per depth count")
        fps = int(_static(metadata, "rgb", "/Color_0/info")["fps"])
        option = metadata["static_topics"]["/device_0/sensor_0/option/Stereo_Baseline/value"]
        baseline = float(option["value"]) / 1000.0
        if fps <= 0 or not math.isfinite(baseline) or baseline <= 0:
            raise ValueError("invalid FPS or stereo imager baseline")
        return GrassCamera(units, fps, baseline, float(color["fx"]), float(color["fy"]))
    except (KeyError, TypeError, StopIteration, ValueError) as error:
        raise ValueError(f"{dataset}: invalid or incompatible device metadata: {error}") from error


def grass_pairs(dataset: Path, max_gap_ns: int) -> list[Pair]:
    frames = read_frames(dataset / "rgb_timestamps.csv")
    depth_rows = sorted(load_stamp_table(dataset / "depth_timestamps.csv"), key=stamp_ns)
    pairs: list[Pair] = []
    for frame in frames:
        match = depth_row_for_rgb(depth_rows, frame.global_timestamp_ns, max_gap_ns)
        if match is None:
            pairs.append(Pair(frame, None, None))
        else:
            row, gap = match
            pairs.append(Pair(frame, Frame(int(row["index"]), row["filename"], stamp_ns(row)), gap))
    return pairs


def _tum_frames(path: Path) -> list[Frame]:
    frames: list[Frame] = []
    for line in path.read_text().splitlines():
        text = line.split("#", 1)[0].strip()
        if text:
            timestamp, filename = text.split()
            parsed = Decimal(timestamp) * NS
            if not parsed.is_finite() or parsed != parsed.to_integral_value():
                raise ValueError(f"{path}: expected timestamps at integral nanosecond resolution")
            frames.append(Frame(len(frames), filename, int(parsed)))
    return sorted(frames, key=lambda frame: frame.global_timestamp_ns)


def tum_pairs(dataset: Path, max_gap_ns: int) -> list[Pair]:
    """TUM's greedy one-to-one association, ordered by absolute time difference."""
    rgb = _tum_frames(dataset / "rgb.txt")
    depth = _tum_frames(dataset / "depth.txt")
    candidates: list[tuple[int, int, int]] = []
    stamps = [frame.global_timestamp_ns for frame in depth]
    for i, frame in enumerate(rgb):
        t = frame.global_timestamp_ns
        for j in range(bisect_left(stamps, t - max_gap_ns), bisect_right(stamps, t + max_gap_ns)):
            candidates.append((abs(t - stamps[j]), i, j))
    selected: dict[int, tuple[int, int]] = {}
    used: set[int] = set()
    for gap, i, j in sorted(candidates):
        if i not in selected and j not in used:
            selected[i] = (j, gap)
            used.add(j)
    return [
        Pair(frame, depth[selected[i][0]], selected[i][1])
        if i in selected
        else Pair(frame, None, None)
        for i, frame in enumerate(rgb)
    ]


def seconds_text(ns: int) -> str:
    return f"{'-' if ns < 0 else ''}{abs(ns) // NS}.{abs(ns) % NS:09d}"


def quantize_depth(meters: np.ndarray) -> np.ndarray:
    if not np.all(np.isfinite(meters)) or np.any(meters < 0):
        raise ValueError("depth must be finite and nonnegative")
    counts = np.rint(meters * 1000)
    if np.any(counts > np.iinfo(np.uint16).max):
        raise ValueError("aligned depth exceeds the uint16 millimeter range")
    if np.any((meters > 0) & (counts == 0)):
        raise ValueError("positive sample rounds down to the invalid-depth sentinel")
    return counts.astype(np.uint16)


def grass_settings(camera: GrassCamera) -> str:
    return f"""%YAML:1.0
File.version: "1.0"
Camera.type: "PinHole"
Camera1.fx: {COLOR.fx}
Camera1.fy: {COLOR.fy}
Camera1.cx: {COLOR.cx}
Camera1.cy: {COLOR.cy}
Camera.width: {COLOR.width}
Camera.height: {COLOR.height}
Camera.fps: {camera.fps}
Camera.RGB: 0
Stereo.ThDepth: 40.0
Stereo.b: {camera.baseline_m:.9f}
RGBD.DepthMapFactor: 1000.0
ORBextractor.nFeatures: 1000
ORBextractor.scaleFactor: 1.2
ORBextractor.nLevels: 8
ORBextractor.iniThFAST: 20
ORBextractor.minThFAST: 7
Viewer.KeyFrameSize: 0.05
Viewer.KeyFrameLineWidth: 1.0
Viewer.GraphLineWidth: 0.9
Viewer.PointSize: 2.0
Viewer.CameraSize: 0.08
Viewer.CameraLineWidth: 3.0
Viewer.ViewpointX: 0.0
Viewer.ViewpointY: -0.7
Viewer.ViewpointZ: -1.8
Viewer.ViewpointF: 500.0
"""


def _write_png(path: Path, image: np.ndarray) -> None:
    if not cv2.imwrite(str(path), image):
        raise OSError(f"could not write {path}")


def _files(dataset: Path, pair: Pair, tum: bool) -> tuple[Path, Path]:
    assert pair.depth is not None
    color = dataset / pair.color.filename if tum else dataset / "rgb" / pair.color.filename
    depth = dataset / pair.depth.filename if tum else dataset / "depth" / pair.depth.filename
    if not color.resolve().is_relative_to(dataset) or not depth.resolve().is_relative_to(dataset):
        raise ValueError("timestamp table points outside the source recording")
    return color, depth


def _audit(
    counts: np.ndarray, factor: int
) -> tuple[float, float | None, float | None, float | None]:
    valid = counts[counts > 0]
    return (
        float(len(valid) / counts.size),
        float(valid.min() / factor) if len(valid) else None,
        float(np.median(valid) / factor) if len(valid) else None,
        float(valid.max() / factor) if len(valid) else None,
    )


def export(
    dataset: Path,
    output: Path,
    pairs: Sequence[Pair],
    settings: str,
    camera: GrassCamera | None,
    max_gap_ns: int,
) -> dict[str, object]:
    dataset, output = dataset.resolve(), output.resolve()
    if output.is_relative_to(dataset) or dataset.is_relative_to(output):
        raise ValueError("output must be separate from the input recording")
    if not pairs:
        raise ValueError("no RGB frames")
    stamps = [pair.color.global_timestamp_ns for pair in pairs]
    if any(a >= b for a, b in zip(stamps, stamps[1:], strict=False)):
        raise ValueError("RGB timestamps must be strictly increasing")
    if len({pair.color.index for pair in pairs}) != len(pairs):
        raise ValueError("duplicate source RGB frame index")
    output.mkdir(parents=True, exist_ok=False)
    for folder in ("rgb", "depth", "audit"):
        (output / folder).mkdir()
    maps = (
        cv2.initUndistortRectifyMap(
            COLOR.matrix(),
            COLOR_DISTORTION,
            None,
            COLOR.matrix(),
            (COLOR.width, COLOR.height),
            cv2.CV_32FC1,
        )
        if camera is not None
        else None
    )
    cv2.setNumThreads(1)
    origin = stamps[0]
    factor = 1000 if camera else 5000
    mapping: list[dict[str, object]] = []
    associations: list[str] = []
    feed: list[str] = []
    skips: dict[str, int] = {}
    quantization_max_m = 0.0
    last_depth: int | None = None
    sample_frames = {pairs[i].color.index for i in (0, len(pairs) // 2, len(pairs) - 1)}
    for pair in pairs:
        frame, depth = pair.color, pair.depth
        row: dict[str, object] = {
            "source_frame": frame.index,
            "timestamp_ns": frame.global_timestamp_ns,
            "source_rgb": frame.filename,
            "depth_frame": depth.index if depth else None,
            "depth_timestamp_ns": depth.global_timestamp_ns if depth else None,
            "source_depth": depth.filename if depth else None,
            "gap_ns": pair.gap_ns,
            "input_index": None,
            "skip_reason": "",
            "valid_depth_fraction": None,
            "out_of_range_aligned_samples": 0,
            "min_depth_m": None,
            "median_depth_m": None,
            "max_depth_m": None,
        }
        mapping.append(row)
        if depth is None:
            reason = "no_depth_pair"
        elif last_depth is not None and depth.global_timestamp_ns <= last_depth:
            reason = "nonincreasing_depth_timestamp"
        else:
            rgb_path, depth_path = _files(dataset, pair, camera is None)
            missing = [path for path in (rgb_path, depth_path) if not path.is_file()]
            reason = "missing_image" if missing else ""
        if reason:
            row["skip_reason"] = reason
            skips[reason] = skips.get(reason, 0) + 1
            continue
        assert depth is not None
        rgb_path, depth_path = _files(dataset, pair, camera is None)
        rgb = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
        raw = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
        if (
            rgb is None
            or raw is None
            or rgb.shape != (COLOR.height, COLOR.width, 3)
            or raw.shape != (DEPTH.height, DEPTH.width)
            or raw.dtype != np.uint16
        ):
            row["skip_reason"] = "invalid_image"
            skips["invalid_image"] = skips.get("invalid_image", 0) + 1
            continue
        index = len(feed)
        rgb_name, depth_name = f"rgb/{index:06d}.png", f"depth/{index:06d}.png"
        if camera is not None and maps is not None:
            meters = depth_meters_on_color(raw, camera.units)
            rgb = cv2.remap(rgb, *maps, cv2.INTER_LINEAR)
            meters = cv2.remap(meters, *maps, cv2.INTER_NEAREST)
            overflow = np.rint(meters * factor) > np.iinfo(np.uint16).max
            row["out_of_range_aligned_samples"] = int(np.count_nonzero(overflow))
            meters[overflow] = 0
            counts = quantize_depth(meters)
            quantization_max_m = max(
                quantization_max_m, float(np.max(np.abs(counts / factor - meters)))
            )
            _write_png(output / rgb_name, rgb)
            _write_png(output / depth_name, counts)
        else:
            counts = raw
            shutil.copyfile(rgb_path, output / rgb_name)
            shutil.copyfile(depth_path, output / depth_name)
        if frame.index in sample_frames:
            scaled = np.clip(counts * (255.0 / (3 * factor)), 0, 255).astype(np.uint8)
            depth_color = cv2.applyColorMap(scaled, cv2.COLORMAP_TURBO)
            overlay = cv2.addWeighted(rgb, 0.55, depth_color, 0.45, 0)
            overlay[counts == 0] = rgb[counts == 0]
            _write_png(output / "audit" / f"frame_{frame.index:06d}.png", np.hstack([rgb, overlay]))
        valid, low, med, high = _audit(counts, factor)
        row.update(
            input_index=index,
            valid_depth_fraction=valid,
            min_depth_m=low,
            median_depth_m=med,
            max_depth_m=high,
        )
        last_depth = depth.global_timestamp_ns
        rgb_time, depth_time = (
            seconds_text(frame.global_timestamp_ns - origin),
            seconds_text(last_depth - origin),
        )
        associations.append(f"{rgb_time} {rgb_name} {depth_time} {depth_name}")
        feed.append(
            f"{index} {frame.index} {frame.global_timestamp_ns} {rgb_time} {rgb_name} {depth_name}"
        )
    with (output / "frame_mapping.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(mapping[0]))
        writer.writeheader()
        writer.writerows(mapping)
    (output / "associations.txt").write_text("".join(line + "\n" for line in associations))
    (output / "feed.txt").write_text("".join(line + "\n" for line in feed))
    (output / "camera.yaml").write_text(settings)
    gaps = [pair.gap_ns for pair in pairs if pair.gap_ns is not None]
    result: dict[str, object] = {
        "dataset": dataset.name,
        "source": str(dataset),
        "upstream_ref": ORBSLAM3_REF,
        "source_rgb": len(pairs),
        "timestamp_pairs": len(gaps),
        "exported": len(feed),
        "skip_counts": skips,
        "out_of_range_aligned_samples": sum(
            int(str(row["out_of_range_aligned_samples"])) for row in mapping
        ),
        "out_of_range_policy": "out-of-range aligned samples become invalid zero",
        "time_origin_ns": origin,
        "first_source_frame": pairs[0].color.index,
        "last_source_frame": pairs[-1].color.index,
        "maximum_allowed_gap_ns": max_gap_ns,
        "median_pair_gap_ns": median(gaps) if gaps else None,
        "max_pair_gap_ns": max(gaps, default=None),
        "depth_counts_per_meter": factor,
        "max_depth_quantization_error_m": quantization_max_m,
        "status": "ready" if feed else "no_input",
        "calibration": "upstream TUM1.yaml, original registered depth"
        if camera is None
        else {
            "device": "D455F",
            "source_depth_units_m": camera.units,
            "metadata_focal_px": [camera.metadata_color_fx, camera.metadata_color_fy],
            "rectified_intrinsics": COLOR.matrix().tolist(),
            "stereo_imager_baseline_m": camera.baseline_m,
            "rectification": (
                "Undo the polynomial of GrassVIO's RGB-depth projection on both streams. "
                "This uses the existing projection as an approximation to the device RGB grid. "
                "The pinhole export passes no RealSense inverse coefficients to ORB-SLAM3."
            ),
            "rgb_sampling": "bilinear",
            "depth_sampling": "nearest with zero border",
            "nominal_fps": camera.fps,
        },
    }
    (output / "export_manifest.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-gap-ms", type=float)
    parser.add_argument(
        "--tum-settings", type=Path, help="Pinned upstream TUM1.yaml for freiburg1_xyz"
    )
    args = parser.parse_args(argv)
    try:
        gap = args.max_gap_ms
        if gap is not None and (not math.isfinite(gap) or gap < 0):
            raise ValueError("--max-gap-ms must be finite and nonnegative")
        max_gap_ns = (
            round(gap * 1e6)
            if gap is not None
            else (20_000_000 if args.tum_settings else MAX_DEPTH_GAP_NS)
        )
        if args.tum_settings:
            pairs, settings, camera = (
                tum_pairs(args.dataset, max_gap_ns),
                args.tum_settings.read_text(),
                None,
            )
        else:
            camera = grass_camera(args.dataset)
            pairs = grass_pairs(args.dataset, max_gap_ns)
            settings = grass_settings(camera)
        result = export(args.dataset, args.out, pairs, settings, camera, max_gap_ns)
    except (OSError, ValueError, InvalidOperation, FeatureError, cv2.error) as error:
        parser.exit(1, f"export failed: {error}\n")
    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "ready" else 1


if __name__ == "__main__":
    raise SystemExit(main())
