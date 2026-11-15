"""Score matches against a known 2-D transform, independent of the descriptor."""

# OpenCV's stubs do not fully cover BFMatcher.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false, reportCallIssue=false

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, cast

import cv2
import numpy as np

from channels.rgbd.method.consistency import median
from channels.rgbd.method.types import Keypoint, MatchPair, MatchResult

_Matrix = np.ndarray[tuple[int, int], np.dtype[np.float64]]


class _HasDistance(Protocol):
    @property
    def distance(self) -> float: ...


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
    median_error = median(errors) if errors else 0.0
    return visible, repeated, retention, correct, wrong, precision, median_error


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
                    csv_float(row.distance),
                    csv_float(row.second_distance),
                    csv_float(row.ratio),
                    csv_float(row.margin),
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


def median_audit(
    rows: list[MatchAuditRow],
    field: str,
    correct: bool | None,
) -> float | None:
    values: list[float] = []
    for row in rows:
        if correct is not None and row.correct != correct:
            continue
        value = getattr(row, field)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            values.append(float(value))
    if not values:
        return None
    return median(values)


def homography_transfer_error(
    estimated: _Matrix | None,
    ground_truth: _Matrix,
    width: int,
    height: int,
) -> float | None:
    """Mean corner-and-center transfer error of a RANSAC homography versus ground truth."""
    if estimated is None:
        return None
    samples = (
        (0.0, 0.0),
        (float(width - 1), 0.0),
        (0.0, float(height - 1)),
        (float(width - 1), float(height - 1)),
        ((width - 1) / 2.0, (height - 1) / 2.0),
    )
    errors: list[float] = []
    for x, y in samples:
        expected_x, expected_y = transform_point(ground_truth, x, y)
        got_x, got_y = transform_point(estimated, x, y)
        errors.append(math.hypot(got_x - expected_x, got_y - expected_y))
    return median(errors)


def csv_float(value: float | None) -> str:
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


def _inside(x: float, y: float, width: int, height: int) -> bool:
    return 0.0 <= x < width and 0.0 <= y < height
