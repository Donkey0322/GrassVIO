"""Run all feature methods on simulator image pairs described by a JSON manifest."""

# OpenCV's stubs do not fully cover image functions.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import cv2
import numpy as np

from channels.calibration import COLOR
from channels.rgbd.method.batch_report import write_simulator_report
from channels.rgbd.method.errors import FeatureError
from channels.rgbd.method.registry import METHOD_NAMES, match_method
from channels.rgbd.method.score import (
    MatchAuditRow,
    audit_matches,
    csv_float,
    evaluate_result,
    homography_transfer_error,
    median_audit,
    transform_point,
    write_match_audit,
)
from channels.rgbd.method.selection import select_matches, selected_result
from channels.rgbd.pose.pnp import estimate_pose, pose_error
from extract.frames import list_frames, read_gray

_METHODS = METHOD_NAMES
_Matrix = np.ndarray[tuple[int, int], np.dtype[np.float64]]


@dataclass(frozen=True)
class SimulatorPair:
    pair_id: str
    image_a: Path
    image_b: Path
    depth_a: Path | None
    depth_b: Path | None
    homography_a_to_b: _Matrix
    rotation_a_to_b: _Matrix | None
    translation_m: tuple[float, float, float] | None
    motion_xyz: tuple[float, float, float] | None
    motion_rpy: tuple[float, float, float] | None
    source_frame: int | None


@dataclass(frozen=True)
class SimulatorManifest:
    path: Path
    camera_matrix: _Matrix | None
    pairs: tuple[SimulatorPair, ...]


@dataclass(frozen=True)
class SimulatorRow:
    pair_id: str
    image_a: str
    image_b: str
    method: str
    translation_norm_m: float | None
    tx_m: float | None
    ty_m: float | None
    tz_m: float | None
    rotation_deg: float | None
    roll_deg: float | None
    pitch_deg: float | None
    yaw_deg: float | None
    source_frame: int | None
    image_shift_px: float
    ransac_error_px: float | None
    vo_inliers: int
    vo_reprojection_px: float | None
    vo_depth_check_m: float | None
    vo_rotation_error_deg: float | None
    vo_direction_error_deg: float | None
    vo_translation_error_m: float | None
    detected_a: int
    detected_b: int
    visible_a: int
    repeated: int
    retention: float
    matches: int
    correct: int
    wrong: int
    precision: float
    median_error_px: float
    ratio_kept: int
    selected: int
    selected_correct: int
    selected_wrong: int
    selected_precision: float
    selected_median_error_px: float
    correct_retention: float
    median_ratio: float | None
    median_ratio_correct: float | None
    median_ratio_wrong: float | None
    median_margin: float | None
    median_margin_correct: float | None
    median_margin_wrong: float | None
    runtime_ms: float


@dataclass(frozen=True)
class SimulatorArgs:
    manifest: Path
    output: Path | None
    tolerance_px: float
    max_pairs: int | None


@dataclass(frozen=True)
class SimulatorOutput:
    table: Path
    match_table: Path
    summary_table: Path
    analysis: Path
    rows: tuple[SimulatorRow, ...]


def load_manifest(path: Path) -> SimulatorManifest:
    """Read a simulation batch's ``simulation_ground_truth.json``.

    A directory is treated as a simulator output folder. Homography is required
    for pixel scoring. ``R`` and ``t`` are kept for the later motion test.
    """
    manifest_path = _manifest_file(path)
    try:
        raw = cast(object, json.loads(manifest_path.read_text()))
    except (OSError, json.JSONDecodeError) as exc:
        raise FeatureError(f"could not read simulator manifest {manifest_path}: {exc}") from exc
    if not isinstance(raw, list):
        raise FeatureError(
            "simulator ground truth must be a frame list (simulation_ground_truth.json)"
        )
    return _from_batch(manifest_path, raw)


def _manifest_file(path: Path) -> Path:
    if path.is_file():
        return path
    candidate = path / "simulation_ground_truth.json"
    if candidate.is_file():
        return candidate
    raise FeatureError(f"simulator manifest not found: {path}")


def _from_batch(manifest_path: Path, raw: list[object]) -> SimulatorManifest:
    """Pair each source frame with the simulated viewpoints that share it."""
    frames: list[dict[str, object]] = []
    for index, value in enumerate(raw):
        frames.append(_dict(value, f"frames[{index}]"))
    root = manifest_path.parent
    names = _rgb_names(root)
    grouped: dict[int, list[dict[str, object]]] = {}
    if any("source_frame" in frame for frame in frames):
        for frame in frames:
            key = _int(frame.get("source_frame"), "source_frame")
            grouped.setdefault(key, []).append(frame)
    else:
        sources = [frame for frame in frames if bool(frame.get("source"))]
        if len(sources) != 1:
            raise FeatureError("ground truth must contain exactly one source frame")
        grouped[0] = frames
    pairs: list[SimulatorPair] = []
    for key in sorted(grouped):
        pairs.extend(_pairs_in_group(root, names, grouped[key]))
    if not pairs:
        raise FeatureError("ground truth has no simulated frames")
    return SimulatorManifest(manifest_path, COLOR.matrix().astype(np.float64), tuple(pairs))


def _pairs_in_group(
    root: Path,
    names: dict[int, str],
    frames: list[dict[str, object]],
) -> list[SimulatorPair]:
    sources = [frame for frame in frames if bool(frame.get("source"))]
    if len(sources) != 1:
        raise FeatureError("each source_frame group must contain exactly one source frame")
    source = sources[0]
    source_index = _int(source.get("index"), "source.index")
    source_image = root / "rgb" / names[source_index]
    source_depth = _optional_file(root / "depth" / names[source_index])
    source_frame = (
        _int(source.get("source_frame"), "source.source_frame")
        if "source_frame" in source
        else source_index
    )
    pairs: list[SimulatorPair] = []
    for frame in frames:
        if bool(frame.get("source")):
            continue
        index = _int(frame.get("index"), "frame.index")
        pair_id = f"{source_index:06d}_{index:06d}"
        pairs.append(
            SimulatorPair(
                pair_id,
                source_image,
                root / "rgb" / names[index],
                source_depth,
                _optional_file(root / "depth" / names[index]),
                _matrix(frame.get("homography"), 3, 3, f"{pair_id}.homography"),
                _matrix(frame.get("r10"), 3, 3, f"{pair_id}.r10"),
                _vector3(frame.get("t10"), f"{pair_id}.t10"),
                _optional_vector3(frame.get("motion_xyz"), f"{pair_id}.motion_xyz"),
                _optional_vector3(frame.get("motion_rpy"), f"{pair_id}.motion_rpy"),
                source_frame,
            )
        )
    return pairs


def _optional_file(path: Path) -> Path | None:
    return path if path.is_file() else None


def _rgb_names(root: Path) -> dict[int, str]:
    if (root / "rgb_timestamps.csv").is_file():
        return {frame.index: frame.filename for frame in list_frames(root)}
    names: dict[int, str] = {}
    rgb_dir = root / "rgb"
    if rgb_dir.is_dir():
        for path in sorted(rgb_dir.glob("*.png")):
            names[int(path.stem)] = path.name
    if not names:
        raise FeatureError(f"no RGB frames found under {root}")
    return names


def run_manifest(
    manifest_path: Path,
    output: Path | None = None,
    tolerance_px: float = 3.0,
    max_pairs: int | None = None,
    quiet: bool = False,
) -> SimulatorOutput:
    """Evaluate every simulator pair and write one CSV row per feature method."""
    manifest = load_manifest(manifest_path)
    pairs = manifest.pairs if max_pairs is None else manifest.pairs[:max_pairs]
    default_output = manifest.path.parent / "features" / "simulator" / "results.csv"
    rows: list[SimulatorRow] = []
    match_rows: list[MatchAuditRow] = []
    keep_match_audit = len(pairs) <= 24
    for pair_index, pair in enumerate(pairs):
        image_a = read_gray(pair.image_a)
        image_b = read_gray(pair.image_b)
        if image_a.shape[:2] != image_b.shape[:2]:
            raise FeatureError(
                f"simulator pair {pair.pair_id!r} has different image sizes: "
                f"{image_a.shape[:2]} and {image_b.shape[:2]}"
            )
        height, width = image_a.shape[:2]
        image_shift = _image_shift_px(pair.homography_a_to_b, width, height)
        rotation_deg = _rotation_deg(pair.rotation_a_to_b)
        translation_norm = _norm3(pair.translation_m)
        tx, ty, tz = _xyz(pair.translation_m)
        roll, pitch, yaw = _xyz(pair.motion_rpy)
        depth_a = _read_depth(pair.depth_a)
        depth_b = _read_depth(pair.depth_b)
        for method in _METHODS:
            started = time.perf_counter()
            result = match_method(method, image_a, image_b)
            runtime_ms = (time.perf_counter() - started) * 1000.0
            visible, repeated, retention, correct, wrong, precision, median_error = evaluate_result(
                result,
                pair.homography_a_to_b,
                width,
                height,
                tolerance_px,
            )
            selection = select_matches(result["matches"])
            selected = selected_result(result, selection)
            _, _, _, selected_correct, selected_wrong, selected_precision, selected_error = (
                evaluate_result(
                    selected,
                    pair.homography_a_to_b,
                    width,
                    height,
                    tolerance_px,
                )
            )
            estimate = None
            vo_error = None
            if depth_a is not None and manifest.camera_matrix is not None:
                # PnP-RANSAC is the geometric check: it gets the ratio-test matches,
                # not the ones the homography RANSAC already kept.
                estimate = estimate_pose(
                    selection.ratio_kept, depth_a, manifest.camera_matrix, depth_b
                )
                if pair.rotation_a_to_b is not None and pair.translation_m is not None:
                    vo_error = pose_error(
                        estimate,
                        pair.rotation_a_to_b,
                        np.asarray(pair.translation_m, dtype=np.float64),
                    )
            audits = audit_matches(
                pair_index,
                pair.pair_id,
                method,
                result,
                selection.ratio_kept,
                selection.selected,
                pair.homography_a_to_b,
                width,
                height,
                tolerance_px,
            )
            if keep_match_audit:
                match_rows.extend(audits)
            rows.append(
                SimulatorRow(
                    pair_id=pair.pair_id,
                    image_a=str(pair.image_a),
                    image_b=str(pair.image_b),
                    method=method,
                    translation_norm_m=translation_norm,
                    tx_m=tx,
                    ty_m=ty,
                    tz_m=tz,
                    rotation_deg=rotation_deg,
                    roll_deg=roll,
                    pitch_deg=pitch,
                    yaw_deg=yaw,
                    source_frame=pair.source_frame,
                    image_shift_px=image_shift,
                    ransac_error_px=homography_transfer_error(
                        selection.homography,
                        pair.homography_a_to_b,
                        width,
                        height,
                    ),
                    vo_inliers=0 if estimate is None else estimate.inliers,
                    vo_reprojection_px=None
                    if estimate is None
                    else estimate.median_reprojection_px,
                    vo_depth_check_m=None if estimate is None else estimate.median_depth_check_m,
                    vo_rotation_error_deg=None if vo_error is None else vo_error.rotation_deg,
                    vo_direction_error_deg=None if vo_error is None else vo_error.direction_deg,
                    vo_translation_error_m=None if vo_error is None else vo_error.translation_m,
                    detected_a=len(result["points_a"]),
                    detected_b=len(result["points_b"]),
                    visible_a=visible,
                    repeated=repeated,
                    retention=retention,
                    matches=len(result["matches"]),
                    correct=correct,
                    wrong=wrong,
                    precision=precision,
                    median_error_px=median_error,
                    ratio_kept=len(selection.ratio_kept),
                    selected=len(selection.selected),
                    selected_correct=selected_correct,
                    selected_wrong=selected_wrong,
                    selected_precision=selected_precision,
                    selected_median_error_px=selected_error,
                    correct_retention=selected_correct / correct if correct else 0.0,
                    median_ratio=median_audit(audits, "ratio", None),
                    median_ratio_correct=median_audit(audits, "ratio", True),
                    median_ratio_wrong=median_audit(audits, "ratio", False),
                    median_margin=median_audit(audits, "margin", None),
                    median_margin_correct=median_audit(audits, "margin", True),
                    median_margin_wrong=median_audit(audits, "margin", False),
                    runtime_ms=runtime_ms,
                )
            )
            if not quiet:
                print(f"scored {pair.pair_id:20s} {method}", file=sys.stderr)
    output_path = output or default_output
    match_output = output_path.with_name(f"{output_path.stem}_matches.csv")
    _write_rows(output_path, rows)
    write_match_audit(match_output, match_rows)
    analysis = write_simulator_report(
        output_path.parent,
        manifest.path,
        rows,
        match_rows,
        tolerance_px,
    )
    return SimulatorOutput(
        output_path,
        match_output,
        output_path.parent / "summary.csv",
        analysis,
        tuple(rows),
    )


def _write_rows(path: Path, rows: list[SimulatorRow]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "pair_id",
                "image_a",
                "image_b",
                "method",
                "translation_norm_m",
                "tx_m",
                "ty_m",
                "tz_m",
                "rotation_deg",
                "roll_deg",
                "pitch_deg",
                "yaw_deg",
                "source_frame",
                "image_shift_px",
                "ransac_error_px",
                "vo_inliers",
                "vo_reprojection_px",
                "vo_depth_check_m",
                "vo_rotation_error_deg",
                "vo_direction_error_deg",
                "vo_translation_error_m",
                "detected_a",
                "detected_b",
                "visible_a",
                "repeated",
                "retention",
                "matches",
                "correct",
                "wrong",
                "precision",
                "median_error_px",
                "ratio_kept",
                "selected",
                "selected_correct",
                "selected_wrong",
                "selected_precision",
                "selected_median_error_px",
                "correct_retention",
                "median_ratio",
                "median_ratio_correct",
                "median_ratio_wrong",
                "median_margin",
                "median_margin_correct",
                "median_margin_wrong",
                "runtime_ms",
            ]
        )
        for row in rows:
            writer.writerow(
                [
                    row.pair_id,
                    row.image_a,
                    row.image_b,
                    row.method,
                    csv_float(row.translation_norm_m),
                    csv_float(row.tx_m),
                    csv_float(row.ty_m),
                    csv_float(row.tz_m),
                    csv_float(row.rotation_deg),
                    csv_float(row.roll_deg),
                    csv_float(row.pitch_deg),
                    csv_float(row.yaw_deg),
                    "" if row.source_frame is None else row.source_frame,
                    f"{row.image_shift_px:.6f}",
                    csv_float(row.ransac_error_px),
                    row.vo_inliers,
                    csv_float(row.vo_reprojection_px),
                    csv_float(row.vo_depth_check_m),
                    csv_float(row.vo_rotation_error_deg),
                    csv_float(row.vo_direction_error_deg),
                    csv_float(row.vo_translation_error_m),
                    row.detected_a,
                    row.detected_b,
                    row.visible_a,
                    row.repeated,
                    f"{row.retention:.6f}",
                    row.matches,
                    row.correct,
                    row.wrong,
                    f"{row.precision:.6f}",
                    f"{row.median_error_px:.6f}",
                    row.ratio_kept,
                    row.selected,
                    row.selected_correct,
                    row.selected_wrong,
                    f"{row.selected_precision:.6f}",
                    f"{row.selected_median_error_px:.6f}",
                    f"{row.correct_retention:.6f}",
                    csv_float(row.median_ratio),
                    csv_float(row.median_ratio_correct),
                    csv_float(row.median_ratio_wrong),
                    csv_float(row.median_margin),
                    csv_float(row.median_margin_correct),
                    csv_float(row.median_margin_wrong),
                    f"{row.runtime_ms:.3f}",
                ]
            )


def _read_depth(path: Path | None) -> np.ndarray | None:
    """Read the source depth PNG as stored (uint16 millimeters, zero is missing)."""
    if path is None:
        return None
    depth = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if depth is None or depth.ndim != 2:
        raise FeatureError(f"could not read single-channel depth image {path}")
    return depth


def _dict(value: object, label: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise FeatureError(f"{label} must be an object")
    result: dict[str, object] = {}
    for key, item in cast(dict[object, object], value).items():
        if not isinstance(key, str):
            raise FeatureError(f"{label} has a non-string key")
        result[key] = item
    return result


def _list(value: object, label: str) -> list[object]:
    if not isinstance(value, list):
        raise FeatureError(f"{label} must be a list")
    return cast(list[object], value)


def _number(value: object, label: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise FeatureError(f"{label} must be a number")
    return float(value)


def _matrix(value: object, rows: int, cols: int, label: str) -> _Matrix:
    raw = _list(value, label)
    size = rows * cols
    numbers = all(isinstance(item, (int, float)) and not isinstance(item, bool) for item in raw)
    if len(raw) == size and numbers:
        matrix = np.empty((rows, cols), dtype=np.float64)
        for index, item in enumerate(raw):
            matrix[index // cols, index % cols] = _number(item, f"{label}[{index}]")
        return matrix
    if len(raw) != rows:
        raise FeatureError(f"{label} must have {rows} rows or {size} values")
    matrix = np.empty((rows, cols), dtype=np.float64)
    for row_index, raw_row in enumerate(raw):
        row = _list(raw_row, f"{label}[{row_index}]")
        if len(row) != cols:
            raise FeatureError(f"{label}[{row_index}] must have {cols} values")
        for col_index, item in enumerate(row):
            matrix[row_index, col_index] = _number(
                item,
                f"{label}[{row_index}][{col_index}]",
            )
    return matrix


def _int(value: object, label: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise FeatureError(f"{label} must be an integer")
    return value


def _vector3(value: object, label: str) -> tuple[float, float, float]:
    raw = _list(value, label)
    if len(raw) != 3:
        raise FeatureError(f"{label} must have 3 values")
    return (
        _number(raw[0], f"{label}[0]"),
        _number(raw[1], f"{label}[1]"),
        _number(raw[2], f"{label}[2]"),
    )


def _optional_vector3(value: object, label: str) -> tuple[float, float, float] | None:
    if value is None:
        return None
    return _vector3(value, label)


def _xyz(
    values: tuple[float, float, float] | None,
) -> tuple[float | None, float | None, float | None]:
    if values is None:
        return None, None, None
    return values[0], values[1], values[2]


def _norm3(values: tuple[float, float, float] | None) -> float | None:
    if values is None:
        return None
    return math.sqrt(values[0] ** 2 + values[1] ** 2 + values[2] ** 2)


def _rotation_deg(rotation: _Matrix | None) -> float | None:
    if rotation is None:
        return None
    trace = float(rotation[0, 0]) + float(rotation[1, 1]) + float(rotation[2, 2])
    cosine = max(-1.0, min(1.0, (trace - 1.0) / 2.0))
    return math.degrees(math.acos(cosine))


def _image_shift_px(homography: _Matrix, width: int, height: int) -> float:
    center_x = (width - 1) / 2.0
    center_y = (height - 1) / 2.0
    target_x, target_y = transform_point(homography, center_x, center_y)
    return math.hypot(target_x - center_x, target_y - center_y)


def parse_args(argv: list[str]) -> SimulatorArgs:
    parser = argparse.ArgumentParser(
        description="Evaluate feature methods on simulator pairs with ground truth."
    )
    parser.add_argument(
        "manifest",
        type=Path,
        help="Simulator JSON, or a folder that contains simulation_ground_truth.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Result CSV path; summary and analysis go beside it "
        "(default: <batch>/features/simulator/results.csv)",
    )
    parser.add_argument("--tolerance", type=float, default=3.0)
    parser.add_argument(
        "--max-pairs",
        type=int,
        help="Evaluate only the first N source-sim pairs",
    )
    namespace = parser.parse_args(argv)
    manifest = namespace.manifest
    output = namespace.output
    tolerance = namespace.tolerance
    max_pairs = namespace.max_pairs
    if (
        not isinstance(manifest, Path)
        or (output is not None and not isinstance(output, Path))
        or not isinstance(tolerance, float)
        or (max_pairs is not None and not isinstance(max_pairs, int))
    ):
        raise FeatureError("invalid simulator arguments")
    return SimulatorArgs(manifest, output, tolerance, max_pairs)


def main(argv: list[str] | None = None) -> int:
    try:
        args = parse_args(sys.argv[1:] if argv is None else argv)
        output = run_manifest(args.manifest, args.output, args.tolerance_px, args.max_pairs)
    except (FeatureError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"pairs: {len(output.rows) // len(_METHODS)}")
    print(f"rows: {len(output.rows)}")
    print(f"table: {output.table}")
    print(f"per-match table: {output.match_table}")
    print(f"summary: {output.summary_table}")
    print(f"analysis: {output.analysis}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
