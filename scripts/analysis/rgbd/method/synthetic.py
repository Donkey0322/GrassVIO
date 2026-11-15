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
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import cv2
import numpy as np

from channels.rgbd.method.errors import FeatureError
from channels.rgbd.method.registry import METHOD_COLORS, METHOD_NAMES, match_method
from channels.rgbd.method.score import (
    MatchAuditRow,
    audit_matches,
    evaluate_result,
    write_match_audit,
)
from channels.rgbd.method.selection import select_matches, selected_result
from extract.frames import as_gray, list_frames, load_frame
from extract.repo import repo_root

_METHODS = METHOD_NAMES
_REPO = repo_root()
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
    output: Path | None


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


def default_output(dataset: Path) -> Path:
    return _REPO / "out" / "analysis" / "rgbd" / "method" / "synthetic" / dataset.resolve().name


def run_benchmark(
    dataset: Path,
    frame_index: int = 0,
    tolerance_px: float = 3.0,
    output: Path | None = None,
) -> BenchmarkOutput:
    """Run all four methods against the same known transformations."""
    frame, source = load_frame(dataset, frame_index)
    gray_source = as_gray(source)
    height, width = gray_source.shape[:2]
    base = output if output is not None else default_output(dataset)
    root = base / f"frame_{frame.index:06d}"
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
        gray_synthetic = as_gray(synthetic)
        case = SyntheticCase(name, kind, translation_px, rotation_deg, matrix)
        for method in _METHODS:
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
    output: Path | None = None,
) -> BenchmarkOutput:
    """Run and aggregate several real source frames."""
    if not frame_indices:
        raise ValueError("at least one frame is required")
    base = output if output is not None else default_output(dataset)
    if len(frame_indices) == 1:
        return run_benchmark(dataset, frame_indices[0], tolerance_px, base)
    rows: list[BenchmarkRow] = []
    match_rows: list[MatchAuditRow] = []
    for frame_index in frame_indices:
        result = run_benchmark(dataset, frame_index, tolerance_px, base)
        rows.extend(result.rows)
        match_rows.extend(result.match_rows)
    root = base / "summary"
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
        base,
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
    colors = METHOD_COLORS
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
    parser.add_argument(
        "dataset", type=Path, help="Extracted recording directory, e.g. out/extract/<bag>"
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Result folder (default: out/analysis/rgbd/method/synthetic/<dataset name> in the repo)",  # noqa: E501
    )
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
    output = namespace.output
    raw_frames = namespace.frames
    sample = namespace.sample
    tolerance = namespace.tolerance
    if (
        not isinstance(dataset, Path)
        or (output is not None and not isinstance(output, Path))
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
    return BenchmarkArgs(dataset, frames, tolerance, output)


def main(argv: list[str] | None = None) -> int:
    try:
        args = parse_args(sys.argv[1:] if argv is None else argv)
        output = run_benchmarks(args.dataset, args.frames, args.tolerance_px, args.output)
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
