"""Evaluate feature methods against known 2-D image transformations.

One real color frame is warped by transformations that we choose. Because the
same affine matrix makes the second image and moves the points, every expected
correspondence is known exactly. This is a synthetic benchmark, not an estimate
of the motion in a recorded sequence.
"""

# OpenCV's stubs do not fully cover the feature matcher and image functions.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false, reportCallIssue=false

from __future__ import annotations

import argparse
import csv
import html
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, cast

import cv2
import numpy as np

from .errors import FeatureError
from .match import list_frames, load_frame
from .registry import MATCHERS, match_method
from .selection import select_matches, selected_result
from .types import Keypoint, MatchPair, MatchResult

_METHODS = ("orb", "sift", "hog", "bfm")
_CASES = (
    ("identity", "identity", 0.0, 0.0),
    ("translate_5px", "translation", 5.0, 0.0),
    ("translate_10px", "translation", 10.0, 0.0),
    ("translate_20px", "translation", 20.0, 0.0),
    ("rotate_5deg", "rotation", 0.0, 5.0),
    ("rotate_10deg", "rotation", 0.0, 10.0),
    ("rotate_20deg", "rotation", 0.0, 20.0),
)

_Matrix = np.ndarray[tuple[int, int], np.dtype[np.float64]]
_Image = np.ndarray[tuple[int, ...], np.dtype[np.uint8]]


class _HasDistance(Protocol):
    @property
    def distance(self) -> float: ...


@dataclass(frozen=True)
class SyntheticCase:
    name: str
    kind: str
    translation_px: float
    rotation_deg: float
    matrix: _Matrix


@dataclass(frozen=True)
class BenchmarkRow:
    frame: int
    case: str
    kind: str
    translation_px: float
    rotation_deg: float
    method: str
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
    runtime_ms: float


@dataclass(frozen=True)
class MatchAuditRow:
    frame: int
    case: str
    method: str
    index_a: int
    index_b: int
    x_a: float
    y_a: float
    x_b: float
    y_b: float
    expected_x_b: float
    expected_y_b: float
    error_px: float
    correct: bool
    distance: float | None
    second_distance: float | None
    ratio: float | None
    margin: float | None
    ratio_kept: bool
    selected: bool


@dataclass(frozen=True)
class BenchmarkOutput:
    table: Path
    match_table: Path
    precision_chart: Path
    selected_precision_chart: Path
    retention_chart: Path
    image_dir: Path
    rows: tuple[BenchmarkRow, ...]
    match_rows: tuple[MatchAuditRow, ...]


@dataclass(frozen=True)
class BenchmarkArgs:
    dataset: Path
    frames: tuple[int, ...]
    tolerance_px: float


def affine_matrix(
    width: int,
    height: int,
    translation_px: float,
    rotation_deg: float,
) -> _Matrix:
    """Source-to-target affine matrix, rotating around the image center."""
    raw = cv2.getRotationMatrix2D(
        ((width - 1) / 2.0, (height - 1) / 2.0),
        rotation_deg,
        1.0,
    )
    matrix = np.asarray(raw, dtype=np.float64)
    matrix[0, 2] += translation_px
    return matrix


def transform_point(matrix: _Matrix, x: float, y: float) -> tuple[float, float]:
    """Apply a 2-by-3 affine or 3-by-3 homography to one point."""
    target_x = float(matrix[0, 0]) * x + float(matrix[0, 1]) * y + float(matrix[0, 2])
    target_y = float(matrix[1, 0]) * x + float(matrix[1, 1]) * y + float(matrix[1, 2])
    if matrix.shape == (2, 3):
        return target_x, target_y
    if matrix.shape != (3, 3):
        raise ValueError("ground-truth transform must be 2-by-3 or 3-by-3")
    scale = float(matrix[2, 0]) * x + float(matrix[2, 1]) * y + float(matrix[2, 2])
    if scale == 0.0:
        return math.inf, math.inf
    return target_x / scale, target_y / scale


def evaluate_result(
    result: MatchResult,
    matrix: _Matrix,
    width: int,
    height: int,
    tolerance_px: float,
) -> tuple[int, int, float, int, int, float, float]:
    """Return visibility, repeatability and matching metrics.

    A source detection is repeatable when the target detector has a point
    within ``tolerance_px`` of its known transformed location. A returned
    match is correct under the same pixel tolerance.
    """
    if tolerance_px < 0:
        raise ValueError("tolerance_px must be >= 0")
    expected = _visible_expected(result["points_a"], matrix, width, height)
    repeated = _repeatable_count(expected, result["points_b"], tolerance_px)
    visible = len(expected)
    retention = repeated / visible if visible else 0.0

    errors: list[float] = []
    correct = 0
    for pair in result["matches"]:
        target_x, target_y = transform_point(matrix, pair["x_a"], pair["y_a"])
        error = math.hypot(pair["x_b"] - target_x, pair["y_b"] - target_y)
        errors.append(error)
        if _inside(target_x, target_y, width, height) and error <= tolerance_px:
            correct += 1
    matches = len(result["matches"])
    wrong = matches - correct
    precision = correct / matches if matches else 0.0
    median_error = _median(errors) if errors else 0.0
    return visible, repeated, retention, correct, wrong, precision, median_error


def run_benchmark(
    dataset: Path,
    frame_index: int = 0,
    tolerance_px: float = 3.0,
) -> BenchmarkOutput:
    """Run all four methods against the same known transformations."""
    frame, source = load_frame(dataset, frame_index)
    gray_source = _gray(source)
    height, width = gray_source.shape[:2]
    root = dataset / "features" / "synthetic" / f"frame_{frame.index:06d}"
    image_dir = root / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    rows: list[BenchmarkRow] = []
    match_rows: list[MatchAuditRow] = []

    for name, kind, translation_px, rotation_deg in _CASES:
        matrix = affine_matrix(width, height, translation_px, rotation_deg)
        synthetic = _warp(source, matrix, width, height)
        image_path = image_dir / f"{name}.png"
        if not cv2.imwrite(str(image_path), synthetic):
            raise FeatureError(f"could not write {image_path}")
        gray_synthetic = _gray(synthetic)
        case = SyntheticCase(name, kind, translation_px, rotation_deg, matrix)
        for method in _METHODS:
            if method not in MATCHERS:
                raise FeatureError(f"method {method!r} is not registered")
            started = time.perf_counter()
            result = match_method(method, gray_source, gray_synthetic)
            runtime_ms = (time.perf_counter() - started) * 1000.0
            visible, repeated, retention, correct, wrong, precision, median_error = evaluate_result(
                result, matrix, width, height, tolerance_px
            )
            selection = select_matches(result["matches"])
            selected = selected_result(result, selection)
            _, _, _, selected_correct, selected_wrong, selected_precision, selected_error = (
                evaluate_result(selected, matrix, width, height, tolerance_px)
            )
            correct_retention = selected_correct / correct if correct else 0.0
            match_rows.extend(
                audit_matches(
                    frame.index,
                    case.name,
                    method,
                    result,
                    selection.ratio_kept,
                    selection.selected,
                    matrix,
                    width,
                    height,
                    tolerance_px,
                )
            )
            rows.append(
                BenchmarkRow(
                    frame=frame.index,
                    case=case.name,
                    kind=case.kind,
                    translation_px=case.translation_px,
                    rotation_deg=case.rotation_deg,
                    method=method,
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
                    correct_retention=correct_retention,
                    runtime_ms=runtime_ms,
                )
            )
            print(f"scored {case.name:16s} {method}", file=sys.stderr)

    table = root / "results.csv"
    match_table = root / "matches.csv"
    precision_chart = root / "match_precision.svg"
    selected_precision_chart = root / "selected_match_precision.svg"
    retention_chart = root / "feature_retention.svg"
    write_results(table, rows)
    write_match_audit(match_table, match_rows)
    _write_chart(precision_chart, rows, "precision", "Correct match fraction")
    _write_chart(
        selected_precision_chart,
        rows,
        "selected_precision",
        "Correct match fraction after selection",
    )
    _write_chart(retention_chart, rows, "retention", "Feature retention")
    return BenchmarkOutput(
        table,
        match_table,
        precision_chart,
        selected_precision_chart,
        retention_chart,
        image_dir,
        tuple(rows),
        tuple(match_rows),
    )


def run_benchmarks(
    dataset: Path,
    frame_indices: tuple[int, ...],
    tolerance_px: float = 3.0,
) -> BenchmarkOutput:
    """Run and aggregate several real source frames."""
    if not frame_indices:
        raise ValueError("at least one frame is required")
    if len(frame_indices) == 1:
        return run_benchmark(dataset, frame_indices[0], tolerance_px)
    rows: list[BenchmarkRow] = []
    match_rows: list[MatchAuditRow] = []
    for frame_index in frame_indices:
        output = run_benchmark(dataset, frame_index, tolerance_px)
        rows.extend(output.rows)
        match_rows.extend(output.match_rows)
    root = dataset / "features" / "synthetic" / "summary"
    table = root / "results.csv"
    match_table = root / "matches.csv"
    precision_chart = root / "match_precision.svg"
    selected_precision_chart = root / "selected_match_precision.svg"
    retention_chart = root / "feature_retention.svg"
    write_results(table, rows)
    write_match_audit(match_table, match_rows)
    _write_chart(precision_chart, rows, "precision", "Mean correct match fraction")
    _write_chart(
        selected_precision_chart,
        rows,
        "selected_precision",
        "Mean correct match fraction after selection",
    )
    _write_chart(retention_chart, rows, "retention", "Mean feature retention")
    return BenchmarkOutput(
        table,
        match_table,
        precision_chart,
        selected_precision_chart,
        retention_chart,
        dataset / "features" / "synthetic",
        tuple(rows),
        tuple(match_rows),
    )


def sample_frame_indices(dataset: Path, count: int) -> tuple[int, ...]:
    """Evenly sample frame indices from the beginning through the end."""
    if count < 1:
        raise ValueError("sample count must be >= 1")
    frames = list_frames(dataset)
    if count >= len(frames):
        return tuple(frame.index for frame in frames)
    if count == 1:
        return (frames[0].index,)
    positions = [round(index * (len(frames) - 1) / (count - 1)) for index in range(count)]
    return tuple(frames[position].index for position in positions)


def write_results(path: Path, rows: list[BenchmarkRow]) -> None:
    """Write one row per transformation and method."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "frame",
                "case",
                "kind",
                "translation_px",
                "rotation_deg",
                "method",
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
                "runtime_ms",
            ]
        )
        for row in rows:
            writer.writerow(
                [
                    row.frame,
                    row.case,
                    row.kind,
                    f"{row.translation_px:.1f}",
                    f"{row.rotation_deg:.1f}",
                    row.method,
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
                    f"{row.runtime_ms:.3f}",
                ]
            )


def write_match_audit(path: Path, rows: list[MatchAuditRow]) -> None:
    """Write the confidence and ground-truth label for every returned match."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "frame",
                "case",
                "method",
                "index_a",
                "index_b",
                "x_a",
                "y_a",
                "x_b",
                "y_b",
                "expected_x_b",
                "expected_y_b",
                "error_px",
                "correct",
                "distance",
                "second_distance",
                "ratio",
                "margin",
                "ratio_kept",
                "selected",
            ]
        )
        for row in rows:
            writer.writerow(
                [
                    row.frame,
                    row.case,
                    row.method,
                    row.index_a,
                    row.index_b,
                    f"{row.x_a:.6f}",
                    f"{row.y_a:.6f}",
                    f"{row.x_b:.6f}",
                    f"{row.y_b:.6f}",
                    f"{row.expected_x_b:.6f}",
                    f"{row.expected_y_b:.6f}",
                    f"{row.error_px:.6f}",
                    int(row.correct),
                    _optional_float(row.distance),
                    _optional_float(row.second_distance),
                    _optional_float(row.ratio),
                    _optional_float(row.margin),
                    int(row.ratio_kept),
                    int(row.selected),
                ]
            )


def audit_matches(
    frame: int,
    case: str,
    method: str,
    result: MatchResult,
    ratio_kept: tuple[MatchPair, ...],
    selected: tuple[MatchPair, ...],
    matrix: _Matrix,
    width: int,
    height: int,
    tolerance_px: float,
) -> list[MatchAuditRow]:
    ratio_keys = {(int(pair["index_a"]), int(pair["index_b"])) for pair in ratio_kept}
    selected_keys = {(int(pair["index_a"]), int(pair["index_b"])) for pair in selected}
    rows: list[MatchAuditRow] = []
    for pair in result["matches"]:
        expected_x, expected_y = transform_point(matrix, pair["x_a"], pair["y_a"])
        error = math.hypot(pair["x_b"] - expected_x, pair["y_b"] - expected_y)
        key = (pair["index_a"], pair["index_b"])
        rows.append(
            MatchAuditRow(
                frame=frame,
                case=case,
                method=method,
                index_a=pair["index_a"],
                index_b=pair["index_b"],
                x_a=pair["x_a"],
                y_a=pair["y_a"],
                x_b=pair["x_b"],
                y_b=pair["y_b"],
                expected_x_b=expected_x,
                expected_y_b=expected_y,
                error_px=error,
                correct=(_inside(expected_x, expected_y, width, height) and error <= tolerance_px),
                distance=pair.get("distance"),
                second_distance=pair.get("second_distance"),
                ratio=pair.get("ratio"),
                margin=pair.get("margin"),
                ratio_kept=key in ratio_keys,
                selected=key in selected_keys,
            )
        )
    return rows


def _optional_float(value: float | None) -> str:
    return "" if value is None else f"{value:.6f}"


def _visible_expected(
    points: list[Keypoint],
    matrix: _Matrix,
    width: int,
    height: int,
) -> list[tuple[float, float]]:
    expected: list[tuple[float, float]] = []
    for point in points:
        x, y = transform_point(matrix, point["x"], point["y"])
        if _inside(x, y, width, height):
            expected.append((x, y))
    return expected


def _repeatable_count(
    expected: list[tuple[float, float]],
    target_points: list[Keypoint],
    tolerance_px: float,
) -> int:
    if not expected or not target_points:
        return 0
    query = np.array(expected, dtype=np.float32)
    target = np.array(
        [(point["x"], point["y"]) for point in target_points],
        dtype=np.float32,
    )
    raw_matches = cv2.BFMatcher(cv2.NORM_L2).match(query, target)
    repeated = 0
    for item in cast(tuple[object, ...], raw_matches):
        match = cast(_HasDistance, item)
        if float(match.distance) <= tolerance_px:
            repeated += 1
    return repeated


def _warp(image: np.ndarray, matrix: _Matrix, width: int, height: int) -> _Image:
    warped = cv2.warpAffine(
        image,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return np.asarray(warped, dtype=np.uint8)


def _gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def _inside(x: float, y: float, width: int, height: int) -> bool:
    return 0.0 <= x < width and 0.0 <= y < height


def _median(values: list[float]) -> float:
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2.0


def _write_chart(
    path: Path,
    rows: list[BenchmarkRow],
    field: str,
    title: str,
) -> None:
    width, height = 960, 520
    left, top, right, bottom = 76, 64, 28, 110
    plot_width = width - left - right
    plot_height = height - top - bottom
    cases = [name for name, _, _, _ in _CASES]
    colors = {
        "orb": "#2563eb",
        "sift": "#dc2626",
        "hog": "#16a34a",
        "bfm": "#9333ea",
    }
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{left}" y="32" font-family="sans-serif" font-size="22" '
        f'font-weight="bold">{html.escape(title)}</text>',
    ]
    for tick in range(6):
        value = tick / 5.0
        y = top + plot_height * (1.0 - value)
        parts.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_width}" y2="{y:.1f}" '
            'stroke="#e5e7eb"/>'
        )
        parts.append(
            f'<text x="{left - 12}" y="{y + 5:.1f}" text-anchor="end" '
            f'font-family="sans-serif" font-size="13">{value:.1f}</text>'
        )
    parts.append(
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_height}" stroke="#111827"/>'
    )
    parts.append(
        f'<line x1="{left}" y1="{top + plot_height}" '
        f'x2="{left + plot_width}" y2="{top + plot_height}" stroke="#111827"/>'
    )
    for index, case in enumerate(cases):
        x = left + plot_width * index / (len(cases) - 1)
        label = case.replace("translate_", "T ").replace("rotate_", "R ").replace("identity", "0")
        label = label.replace("px", " px").replace("deg", "°")
        parts.append(
            f'<text x="{x:.1f}" y="{top + plot_height + 25}" text-anchor="end" '
            f'transform="rotate(-30 {x:.1f} {top + plot_height + 25})" '
            f'font-family="sans-serif" font-size="13">{html.escape(label)}</text>'
        )
    by_key: dict[tuple[str, str], list[BenchmarkRow]] = {}
    for row in rows:
        by_key.setdefault((row.case, row.method), []).append(row)
    for method in _METHODS:
        points: list[str] = []
        for index, case in enumerate(cases):
            group = by_key[(case, method)]
            value = sum(_metric(row, field) for row in group) / len(group)
            x = left + plot_width * index / (len(cases) - 1)
            y = top + plot_height * (1.0 - value)
            points.append(f"{x:.1f},{y:.1f}")
        color = colors[method]
        parts.append(
            f'<polyline points="{" ".join(points)}" fill="none" stroke="{color}" stroke-width="3"/>'
        )
        for point in points:
            x, y = point.split(",")
            parts.append(f'<circle cx="{x}" cy="{y}" r="4" fill="{color}"/>')
    legend_x = left + 8
    legend_y = height - 24
    for index, method in enumerate(_METHODS):
        x = legend_x + index * 132
        parts.append(
            f'<line x1="{x}" y1="{legend_y}" x2="{x + 24}" y2="{legend_y}" '
            f'stroke="{colors[method]}" stroke-width="4"/>'
        )
        parts.append(
            f'<text x="{x + 31}" y="{legend_y + 5}" font-family="sans-serif" '
            f'font-size="14">{method.upper()}</text>'
        )
    parts.append("</svg>")
    path.write_text("\n".join(parts))


def _metric(row: BenchmarkRow, field: str) -> float:
    if field == "precision":
        return row.precision
    if field == "selected_precision":
        return row.selected_precision
    if field == "retention":
        return row.retention
    raise ValueError(f"unknown chart metric {field!r}")


def parse_args(argv: list[str]) -> BenchmarkArgs:
    parser = argparse.ArgumentParser(
        description="Evaluate ORB, SIFT, HOG, and BFM on known 2-D transformations."
    )
    parser.add_argument("dataset", type=Path, help="Extracted dataset directory")
    frame_group = parser.add_mutually_exclusive_group()
    frame_group.add_argument(
        "--frame",
        type=int,
        action="append",
        dest="frames",
        help="Source color frame. Repeat to use several frames.",
    )
    frame_group.add_argument(
        "--sample",
        type=int,
        help="Evenly sample this many source frames (default: 3).",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=3.0,
        help="Maximum ground-truth pixel error counted as correct (default: 3)",
    )
    namespace = parser.parse_args(argv)
    dataset = namespace.dataset
    raw_frames = namespace.frames
    sample = namespace.sample
    tolerance = namespace.tolerance
    if (
        not isinstance(dataset, Path)
        or not isinstance(tolerance, float)
        or (sample is not None and not isinstance(sample, int))
        or (raw_frames is not None and not isinstance(raw_frames, list))
    ):
        raise FeatureError("invalid benchmark arguments")
    frames: tuple[int, ...]
    if raw_frames is not None:
        if not all(isinstance(item, int) for item in raw_frames):
            raise FeatureError("invalid frame indices")
        frames = tuple(cast(list[int], raw_frames))
    else:
        frames = sample_frame_indices(dataset, 3 if sample is None else sample)
    return BenchmarkArgs(dataset, frames, tolerance)


def main(argv: list[str] | None = None) -> int:
    try:
        args = parse_args(sys.argv[1:] if argv is None else argv)
        output = run_benchmarks(args.dataset, args.frames, args.tolerance_px)
    except (FeatureError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"rows: {len(output.rows)}")
    print(f"frames: {', '.join(str(frame) for frame in args.frames)}")
    print(f"table: {output.table}")
    print(f"per-match table: {output.match_table}")
    print(f"match precision chart: {output.precision_chart}")
    print(f"selected match precision chart: {output.selected_precision_chart}")
    print(f"feature retention chart: {output.retention_chart}")
    print(f"synthetic images: {output.image_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
