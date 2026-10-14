"""Run all feature methods on simulator image pairs described by a JSON manifest."""

# OpenCV's stubs do not fully cover image functions.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import cv2
import numpy as np

from .errors import FeatureError
from .registry import MATCHERS, match_method
from .selection import select_matches, selected_result
from .synthetic import MatchAuditRow, audit_matches, evaluate_result, write_match_audit

_METHODS = ("orb", "sift", "hog", "bfm")
_Matrix = np.ndarray[tuple[int, int], np.dtype[np.float64]]


@dataclass(frozen=True)
class SimulatorPair:
    pair_id: str
    image_a: Path
    image_b: Path
    homography_a_to_b: _Matrix
    rotation_a_to_b: _Matrix | None
    translation_m: tuple[float, float, float] | None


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
    correct_retention: float
    runtime_ms: float


@dataclass(frozen=True)
class SimulatorArgs:
    manifest: Path
    output: Path | None
    tolerance_px: float


@dataclass(frozen=True)
class SimulatorOutput:
    table: Path
    match_table: Path
    rows: tuple[SimulatorRow, ...]


def load_manifest(path: Path) -> SimulatorManifest:
    """Read the agreed simulator handoff format.

    Paths are relative to the manifest. ``ground_truth_homography`` is required
    because R, t, and K alone do not determine pixel correspondences without
    depth or a plane model. R, t, and K are retained for the later motion test.
    """
    if not path.is_file():
        raise FeatureError(f"simulator manifest not found: {path}")
    try:
        raw = cast(object, json.loads(path.read_text()))
    except (OSError, json.JSONDecodeError) as exc:
        raise FeatureError(f"could not read simulator manifest {path}: {exc}") from exc
    root = _dict(raw, "manifest")
    camera_value = root.get("camera_matrix")
    camera_matrix = None if camera_value is None else _matrix(camera_value, 3, 3, "camera_matrix")
    pair_values = _list(root.get("pairs"), "pairs")
    pairs: list[SimulatorPair] = []
    for index, value in enumerate(pair_values):
        item = _dict(value, f"pairs[{index}]")
        pair_id = _string(item.get("id"), f"pairs[{index}].id")
        image_a = path.parent / _string(item.get("image_a"), f"{pair_id}.image_a")
        image_b = path.parent / _string(item.get("image_b"), f"{pair_id}.image_b")
        homography = _matrix(
            item.get("ground_truth_homography"),
            3,
            3,
            f"{pair_id}.ground_truth_homography",
        )
        rotation_value = item.get("rotation_a_to_b")
        rotation = (
            None
            if rotation_value is None
            else _matrix(rotation_value, 3, 3, f"{pair_id}.rotation_a_to_b")
        )
        translation_value = item.get("translation_m")
        translation = (
            None
            if translation_value is None
            else _vector3(translation_value, f"{pair_id}.translation_m")
        )
        pairs.append(
            SimulatorPair(
                pair_id,
                image_a,
                image_b,
                homography,
                rotation,
                translation,
            )
        )
    if not pairs:
        raise FeatureError("simulator manifest has no pairs")
    return SimulatorManifest(path, camera_matrix, tuple(pairs))


def run_manifest(
    manifest_path: Path,
    output: Path | None = None,
    tolerance_px: float = 3.0,
) -> SimulatorOutput:
    """Evaluate every simulator pair and write one CSV row per feature method."""
    manifest = load_manifest(manifest_path)
    rows: list[SimulatorRow] = []
    match_rows: list[MatchAuditRow] = []
    for pair_index, pair in enumerate(manifest.pairs):
        image_a = _read_gray(pair.image_a)
        image_b = _read_gray(pair.image_b)
        if image_a.shape[:2] != image_b.shape[:2]:
            raise FeatureError(
                f"simulator pair {pair.pair_id!r} has different image sizes: "
                f"{image_a.shape[:2]} and {image_b.shape[:2]}"
            )
        height, width = image_a.shape[:2]
        for method in _METHODS:
            if method not in MATCHERS:
                raise FeatureError(f"method {method!r} is not registered")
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
            _, _, _, selected_correct, selected_wrong, selected_precision, _ = evaluate_result(
                selected,
                pair.homography_a_to_b,
                width,
                height,
                tolerance_px,
            )
            match_rows.extend(
                audit_matches(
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
            )
            rows.append(
                SimulatorRow(
                    pair_id=pair.pair_id,
                    image_a=str(pair.image_a),
                    image_b=str(pair.image_b),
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
                    correct_retention=selected_correct / correct if correct else 0.0,
                    runtime_ms=runtime_ms,
                )
            )
            print(f"scored {pair.pair_id:20s} {method}", file=sys.stderr)
    output_path = output or manifest_path.with_name("feature_results.csv")
    match_output = output_path.with_name(f"{output_path.stem}_matches.csv")
    _write_rows(output_path, rows)
    write_match_audit(match_output, match_rows)
    return SimulatorOutput(output_path, match_output, tuple(rows))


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
                "correct_retention",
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
                    f"{row.correct_retention:.6f}",
                    f"{row.runtime_ms:.3f}",
                ]
            )


def _read_gray(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FeatureError(f"could not read simulator image {path}")
    return image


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


def _string(value: object, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise FeatureError(f"{label} must be a non-empty string")
    return value


def _number(value: object, label: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise FeatureError(f"{label} must be a number")
    return float(value)


def _matrix(value: object, rows: int, cols: int, label: str) -> _Matrix:
    raw_rows = _list(value, label)
    if len(raw_rows) != rows:
        raise FeatureError(f"{label} must have {rows} rows")
    matrix = np.empty((rows, cols), dtype=np.float64)
    for row_index, raw_row in enumerate(raw_rows):
        row = _list(raw_row, f"{label}[{row_index}]")
        if len(row) != cols:
            raise FeatureError(f"{label}[{row_index}] must have {cols} values")
        for col_index, item in enumerate(row):
            matrix[row_index, col_index] = _number(
                item,
                f"{label}[{row_index}][{col_index}]",
            )
    return matrix


def _vector3(value: object, label: str) -> tuple[float, float, float]:
    raw = _list(value, label)
    if len(raw) != 3:
        raise FeatureError(f"{label} must have 3 values")
    return (
        _number(raw[0], f"{label}[0]"),
        _number(raw[1], f"{label}[1]"),
        _number(raw[2], f"{label}[2]"),
    )


def parse_args(argv: list[str]) -> SimulatorArgs:
    parser = argparse.ArgumentParser(
        description="Evaluate feature methods on simulator pairs with ground truth."
    )
    parser.add_argument("manifest", type=Path, help="Simulator JSON manifest")
    parser.add_argument("--output", type=Path, help="Result CSV path")
    parser.add_argument("--tolerance", type=float, default=3.0)
    namespace = parser.parse_args(argv)
    manifest = namespace.manifest
    output = namespace.output
    tolerance = namespace.tolerance
    if (
        not isinstance(manifest, Path)
        or (output is not None and not isinstance(output, Path))
        or not isinstance(tolerance, float)
    ):
        raise FeatureError("invalid simulator arguments")
    return SimulatorArgs(manifest, output, tolerance)


def main(argv: list[str] | None = None) -> int:
    try:
        args = parse_args(sys.argv[1:] if argv is None else argv)
        output = run_manifest(args.manifest, args.output, args.tolerance_px)
    except (FeatureError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"pairs: {len(output.rows) // len(_METHODS)}")
    print(f"rows: {len(output.rows)}")
    print(f"table: {output.table}")
    print(f"per-match table: {output.match_table}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
