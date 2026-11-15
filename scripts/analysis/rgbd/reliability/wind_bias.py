"""Rescore one wind simulation under a wrong camera prediction.

Each source picture is warped once and tracked once. The same sightings are
then scored at several predicted rotations. The image, the depth, and the
tracks do not change between those scores.

The predicted error is a positive rotation about the color camera's x axis
(image right), from ``simulate.transform.rot_x``. Translation stays zero, and
both frame pairs use that same prediction. Zero degrees uses the identity.

    .venv/bin/python -m scripts.analysis.rgbd.reliability.wind_bias \
        --out out/analysis/rgbd/reliability/wind_bias
"""

# pyright: reportUnknownMemberType=false

from __future__ import annotations

import argparse
import csv
import html
import math
import shlex
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from channels.geometry import rot_x
from channels.rgbd.method.errors import FeatureError
from channels.rgbd.reliability.recording import score_tracked_frames
from channels.rgbd.reliability.scoring import (
    LandmarkReliability,
    PredictedMotion,
    Sighting,
    fused_score,
    score_landmarks,
)
from channels.rgbd.simulation.deformation import side_limits, wind_frames
from extract.frames import list_frames, read_gray
from extract.repo import repo_root

DEPTH_M = 1.0
AXIS = "camera_x"
BIAS_DEGREES = (0.0, 0.25, 0.5, 1.0)
STILL_KEEP = 0.9
METHODS = ("residual_only", "temporal_off", "full")
METHOD_LABELS = {
    "residual_only": "residual",
    "temporal_off": "T=1",
    "full": "full",
}


def source_list() -> tuple[tuple[str, int], ...]:
    """Synthetic source frames from data/experiments/sources.csv."""
    from scripts.analysis.support.inputs import source_rows

    return tuple(source_rows("wind_bias"))


_REPO = repo_root()


@dataclass(frozen=True)
class OperatingPoint:
    """High-score prefix that keeps at least 90% of the still points."""

    threshold: float | None
    still_n: int
    deformed_n: int
    still_kept: float | None
    deformed_rejected: float | None


@dataclass(frozen=True)
class PointRow:
    """One third-frame point under one predicted rotation."""

    track_id: int
    region: str
    x0: float
    y0: float
    x2: float
    y2: float
    residual_px: float | None
    neighborhood_px: float | None
    innovation_px: float | None
    spatial: float
    deformation: float
    temporal: float
    persistence: float
    depth: float
    appearance: float
    residual_only: float | None
    temporal_off: float
    full: float


@dataclass(frozen=True)
class BiasSlice:
    degrees: float
    points: tuple[PointRow, ...]


@dataclass(frozen=True)
class ImageExperiment:
    recording: str
    frame_index: int
    path: str
    cut: float
    still_limit: float
    wind_limit: float
    frame0_still: int
    frame0_deformed: int
    frame2_still: int
    frame2_deformed: int
    comparison_ids: frozenset[int]
    biases: tuple[BiasSlice, ...]


@dataclass(frozen=True)
class MethodSummary:
    name: str
    still_n: int
    deformed_n: int
    still_median: float | None
    deformed_median: float | None
    threshold: float | None
    still_kept: float | None
    deformed_rejected: float | None


def predicted_motion(degrees: float) -> PredictedMotion:
    """One inter-frame prediction. Both pairs in a trial use this same value."""
    rotation = np.eye(3) if degrees == 0.0 else rot_x(degrees)
    return PredictedMotion(rotation, np.zeros(3))


def operating_point(
    still: Sequence[float],
    deformed: Sequence[float],
    minimum: float = STILL_KEEP,
) -> OperatingPoint:
    """Keep a high-score prefix of the still points, taking each tie as a group."""
    still_n = len(still)
    deformed_n = len(deformed)
    if still_n == 0:
        return OperatingPoint(None, 0, deformed_n, None, None)
    counts: dict[float, int] = {}
    for score in still:
        value = float(score)
        counts[value] = counts.get(value, 0) + 1
    needed = max(1, math.ceil(minimum * still_n - 1e-9))
    kept = 0
    threshold = 0.0
    for value in sorted(counts, reverse=True):
        kept += counts[value]
        threshold = value
        if kept >= needed:
            break
    still_kept = sum(float(score) >= threshold for score in still) / still_n
    rejected = None
    if deformed_n:
        rejected = sum(float(score) < threshold for score in deformed) / deformed_n
    return OperatingPoint(threshold, still_n, deformed_n, still_kept, rejected)


def median_of(values: Sequence[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    mid = len(ordered) // 2
    if len(ordered) % 2 == 1:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def evaluate_gray(
    gray: np.ndarray,
    camera_matrix: np.ndarray,
    split_x: float | None = None,
    recording: str = "",
    frame_index: int = -1,
    path: str = "",
) -> ImageExperiment:
    """Warp and track ``gray`` once, then score ``BIAS_DEGREES`` on those tracks."""
    height = int(gray.shape[0])
    width = int(gray.shape[1])
    cut, still_limit, wind_limit = side_limits(width, split_x)
    frames = wind_frames(gray, cut)
    depth = np.full((height, width), DEPTH_M, dtype=np.float64)
    identity = predicted_motion(0.0)
    sightings, _zero = score_tracked_frames(
        frames,
        [depth, depth, depth],
        {0: identity, 1: identity},
        camera_matrix,
    )
    starts = {item.track_id: item for item in sightings if item.frame == 0}
    ends = {item.track_id: item for item in sightings if item.frame == 2}
    slices: list[BiasSlice] = []
    id_sets: list[set[int]] = []
    for degrees in BIAS_DEGREES:
        motion = predicted_motion(degrees)
        scored = score_landmarks(sightings, {0: motion, 1: motion}, camera_matrix)
        points = _point_rows(scored, starts, ends, still_limit, wind_limit)
        slices.append(BiasSlice(degrees, points))
        id_sets.append({point.track_id for point in points if point.residual_only is not None})
    comparison: set[int] = set()
    if id_sets:
        comparison = id_sets[0].intersection(*id_sets[1:])
    return ImageExperiment(
        recording,
        frame_index,
        path,
        cut,
        still_limit,
        wind_limit,
        _count_region(starts, starts, still_limit, wind_limit, "still"),
        _count_region(starts, starts, still_limit, wind_limit, "deformed"),
        _count_region(ends, starts, still_limit, wind_limit, "still"),
        _count_region(ends, starts, still_limit, wind_limit, "deformed"),
        frozenset(comparison),
        tuple(slices),
    )


def comparison_points(experiment: ImageExperiment, bias: BiasSlice) -> tuple[PointRow, ...]:
    """Third-frame points that have a residual at every predicted angle."""
    return tuple(
        point
        for point in bias.points
        if point.track_id in experiment.comparison_ids and point.residual_only is not None
    )


def summarize_method(points: Sequence[PointRow], method: str) -> MethodSummary:
    still = _values(points, "still", method)
    deformed = _values(points, "deformed", method)
    decision = operating_point(still, deformed)
    return MethodSummary(
        method,
        len(still),
        len(deformed),
        median_of(still),
        median_of(deformed),
        decision.threshold,
        decision.still_kept,
        decision.deformed_rejected,
    )


def load_source(root: Path, recording: str, frame_index: int) -> tuple[int, Path, np.ndarray]:
    dataset = root / recording
    frame = next((item for item in list_frames(dataset) if item.index == frame_index), None)
    if frame is None:
        raise FeatureError(f"frame {frame_index} is not in {dataset / 'rgb_timestamps.csv'}")
    path = dataset / "rgb" / frame.filename
    return frame.index, path, read_gray(path)


def write_report(results: Sequence[ImageExperiment], out: Path, command: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    _write_points(out / "points.csv", results)
    _write_summary_csv(out / "summary.csv", results)
    text = _summary_text(results, command)
    (out / "summary.txt").write_text(text, encoding="utf-8")
    (out / "trend.svg").write_text(_trend_svg(results), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Rescore one wind track under camera-x bias.")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("out/analysis/rgbd/reliability/wind_bias"),
    )
    parser.add_argument("--source-root", type=Path, default=None)
    args = parser.parse_args(argv)
    root = args.source_root if args.source_root is not None else _REPO / "out" / "extract"
    from channels.calibration import COLOR

    results: list[ImageExperiment] = []
    for recording, frame_index in source_list():
        index, path, gray = load_source(root, recording, frame_index)
        results.append(
            evaluate_gray(
                gray,
                COLOR.matrix(),
                recording=recording,
                frame_index=index,
                path=str(path),
            )
        )
    command = (
        ".venv/bin/python -m scripts.analysis.rgbd.reliability.wind_bias --out "
        + shlex.quote(str(args.out))
    )
    if args.source_root is not None:
        command += " --source-root " + shlex.quote(str(args.source_root))
    write_report(results, args.out, command)
    print(args.out / "summary.txt")
    return 0


def _region(x: float, still_limit: float, wind_limit: float) -> str | None:
    if x < still_limit:
        return "still"
    if x > wind_limit:
        return "deformed"
    return None


def _count_region(
    chosen: dict[int, Sighting],
    starts: dict[int, Sighting],
    still_limit: float,
    wind_limit: float,
    region: str,
) -> int:
    count = 0
    for track_id in chosen:
        start = starts.get(track_id)
        if start is None:
            continue
        if _region(start.x, still_limit, wind_limit) == region:
            count += 1
    return count


def _point_rows(
    scored: Sequence[LandmarkReliability],
    starts: dict[int, Sighting],
    ends: dict[int, Sighting],
    still_limit: float,
    wind_limit: float,
) -> tuple[PointRow, ...]:
    rows: list[PointRow] = []
    for score in scored:
        if score.frame != 2:
            continue
        start = starts.get(score.track_id)
        end = ends.get(score.track_id)
        if start is None or end is None:
            continue
        region = _region(start.x, still_limit, wind_limit)
        if region is None:
            continue
        rows.append(
            PointRow(
                score.track_id,
                region,
                start.x,
                start.y,
                end.x,
                end.y,
                score.residual_px,
                score.neighborhood_px,
                score.innovation_px,
                score.spatial,
                score.deformation,
                score.temporal,
                score.persistence,
                score.depth,
                score.appearance,
                score.residual_only,
                fused_score(
                    score.spatial,
                    score.deformation,
                    1.0,
                    score.persistence,
                    score.depth,
                    score.appearance,
                ),
                score.reliability,
            )
        )
    return tuple(rows)


def _values(points: Sequence[PointRow], region: str, method: str) -> list[float]:
    values: list[float] = []
    for point in points:
        if point.region != region:
            continue
        score = _method_score(point, method)
        if score is not None:
            values.append(score)
    return values


def _method_score(point: PointRow, method: str) -> float | None:
    if method == "residual_only":
        return point.residual_only
    if method == "temporal_off":
        return point.temporal_off
    if method == "full":
        return point.full
    raise ValueError(f"unknown score {method}")


def _cell(value: float | None, digits: int = 6) -> str:
    if value is None:
        return ""
    return f"{value:.{digits}f}"


def _write_points(path: Path, results: Sequence[ImageExperiment]) -> None:
    fields = (
        "recording",
        "frame_index",
        "source_path",
        "bias_deg",
        "axis",
        "track_id",
        "region",
        "in_comparison",
        "x0",
        "y0",
        "x2",
        "y2",
        "residual_px",
        "neighborhood_px",
        "innovation_px",
        "spatial",
        "deformation",
        "temporal",
        "persistence",
        "depth",
        "appearance",
        "residual_only",
        "temporal_off",
        "full",
    )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for result in results:
            for bias in result.biases:
                for point in bias.points:
                    kept = (
                        point.track_id in result.comparison_ids and point.residual_only is not None
                    )
                    writer.writerow(
                        {
                            "recording": result.recording,
                            "frame_index": result.frame_index,
                            "source_path": result.path,
                            "bias_deg": f"{bias.degrees:.2f}",
                            "axis": AXIS,
                            "track_id": point.track_id,
                            "region": point.region,
                            "in_comparison": int(kept),
                            "x0": _cell(point.x0, 3),
                            "y0": _cell(point.y0, 3),
                            "x2": _cell(point.x2, 3),
                            "y2": _cell(point.y2, 3),
                            "residual_px": _cell(point.residual_px),
                            "neighborhood_px": _cell(point.neighborhood_px),
                            "innovation_px": _cell(point.innovation_px),
                            "spatial": _cell(point.spatial),
                            "deformation": _cell(point.deformation),
                            "temporal": _cell(point.temporal),
                            "persistence": _cell(point.persistence),
                            "depth": _cell(point.depth),
                            "appearance": _cell(point.appearance),
                            "residual_only": _cell(point.residual_only),
                            "temporal_off": _cell(point.temporal_off),
                            "full": _cell(point.full),
                        }
                    )


def _write_summary_csv(path: Path, results: Sequence[ImageExperiment]) -> None:
    fields = [
        "recording",
        "frame_index",
        "source_path",
        "bias_deg",
        "axis",
        "frame0_still",
        "frame0_deformed",
        "frame2_still",
        "frame2_deformed",
        "comparison_still",
        "comparison_deformed",
    ]
    for method in METHODS:
        fields.extend(
            [
                f"{method}_still_n",
                f"{method}_deformed_n",
                f"{method}_still_median",
                f"{method}_deformed_median",
                f"{method}_threshold",
                f"{method}_still_kept",
                f"{method}_deformed_rejected",
            ]
        )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for result in results:
            for bias in result.biases:
                points = comparison_points(result, bias)
                row: dict[str, str | int] = {
                    "recording": result.recording,
                    "frame_index": result.frame_index,
                    "source_path": result.path,
                    "bias_deg": f"{bias.degrees:.2f}",
                    "axis": AXIS,
                    "frame0_still": result.frame0_still,
                    "frame0_deformed": result.frame0_deformed,
                    "frame2_still": result.frame2_still,
                    "frame2_deformed": result.frame2_deformed,
                    "comparison_still": sum(point.region == "still" for point in points),
                    "comparison_deformed": sum(point.region == "deformed" for point in points),
                }
                for method in METHODS:
                    summary = summarize_method(points, method)
                    row[f"{method}_still_n"] = summary.still_n
                    row[f"{method}_deformed_n"] = summary.deformed_n
                    row[f"{method}_still_median"] = _cell(summary.still_median)
                    row[f"{method}_deformed_median"] = _cell(summary.deformed_median)
                    row[f"{method}_threshold"] = _cell(summary.threshold)
                    row[f"{method}_still_kept"] = _cell(summary.still_kept)
                    row[f"{method}_deformed_rejected"] = _cell(summary.deformed_rejected)
                writer.writerow(row)


def _summary_text(results: Sequence[ImageExperiment], command: str) -> str:
    lines = [
        "Wind simulation under camera-prediction error",
        "",
        "Each source image is turned into three frames once and tracked once. "
        "Only the camera prediction passed to the scorer changes after that.",
        "The true camera is still. The left side is the still region and the right side is "
        "the deformed region. Depth is 1.0 m at every pixel.",
        "The prediction error is a rotation about the color-camera x axis (image right). "
        "The matrix is simulate.transform.rot_x.",
        "0 deg uses the identity. +0.25, +0.5, and +1.0 deg are each used once. "
        "Both adjacent-frame steps use the same prediction, and translation is 0.",
        "The still region is frame-0 x < cut - 48. The deformed region is frame-0 x > cut + 48. "
        "The band between them is ignored.",
        "The three scores use the same points: residual only, the full formula with temporal "
        "term T=1, and the current full formula.",
        "Compared points are still tracked on the third frame and have a residual "
        "at all four angles.",
        "The fair threshold walks down from high scores until at least 90% of the "
        "still region remains.",
        "Tied scores are kept as a group, so the kept fraction can be above 90%.",
        "That threshold is then used for the fraction rejected in the deformed region.",
        "",
        f"Rerun: {command}",
        "",
    ]
    for result in results:
        lines.extend(_image_lines(result))
    lines.extend(
        [
            "",
            "From 0 deg to 1.0 deg, fraction of the deformed region rejected "
            "while at least 90% of the still region is kept",
            "",
        ]
    )
    lines.append(_rejection_table(results))
    lines.append("")
    return "\n".join(lines)


def _image_lines(result: ImageExperiment) -> list[str]:
    lines = [
        f"Source {result.recording} frame {result.frame_index}",
        f"Path: {result.path}",
        (
            f"cut x={result.cut:.1f}, still region x<{result.still_limit:.1f}, "
            f"deformed region x>{result.wind_limit:.1f}"
        ),
        (
            f"Frame 0 found still {result.frame0_still}, deformed {result.frame0_deformed}; "
            f"frame 2 still tracked still {result.frame2_still}, deformed {result.frame2_deformed}"
        ),
    ]
    zero = next(bias for bias in result.biases if bias.degrees == 0.0)
    lines.append(
        "Zero-error full-score median of every third-frame point in region "
        "(the same points as score_still_wind): "
        f"still {_fmt(median_of(_values(zero.points, 'still', 'full')))} "
        f"(n={sum(point.region == 'still' for point in zero.points)}), "
        f"deformed {_fmt(median_of(_values(zero.points, 'deformed', 'full')))} "
        f"(n={sum(point.region == 'deformed' for point in zero.points)})"
    )
    header = (
        f"{'deg':>6}  {'method':<8}  {'still_n':>7}  {'still_med':>10}  "
        f"{'def_n':>6}  {'def_med':>10}  {'keep':>8}  {'reject':>8}"
    )
    lines.append(header)
    for bias in result.biases:
        points = comparison_points(result, bias)
        for method in METHODS:
            summary = summarize_method(points, method)
            lines.append(
                f"{bias.degrees:6.2f}  {METHOD_LABELS[method]:<8}  "
                f"{summary.still_n:6d}  {_fmt(summary.still_median):>10}  "
                f"{summary.deformed_n:6d}  {_fmt(summary.deformed_median):>10}  "
                f"{_fmt(summary.still_kept):>8}  {_fmt(summary.deformed_rejected):>8}"
            )
        if not points:
            lines.append(
                "This group has no point with all three scores, "
                "so medians and rejection rates are missing."
            )
        else:
            still_n = sum(point.region == "still" for point in points)
            deformed_n = sum(point.region == "deformed" for point in points)
            if still_n == 0:
                lines.append(
                    "The still region has no usable points, so the 90% keep threshold "
                    "and the deformed rejection rate are missing."
                )
            if deformed_n == 0:
                lines.append(
                    "The deformed region has no usable points, so the rejection rate is missing."
                )
    lines.append("")
    return lines


def _rejection_table(results: Sequence[ImageExperiment]) -> str:
    heading = ["recording", "frame"]
    for degrees in BIAS_DEGREES:
        for method in METHODS:
            heading.append(f"{degrees:.2f}° {METHOD_LABELS[method]}")
    rows = [",".join(heading)]
    for result in results:
        cells = [result.recording, str(result.frame_index)]
        for bias in result.biases:
            points = comparison_points(result, bias)
            for method in METHODS:
                summary = summarize_method(points, method)
                cells.append(_fmt(summary.deformed_rejected))
        rows.append(",".join(cells))
    return "\n".join(rows)


def _fmt(value: float | None) -> str:
    if value is None:
        return "missing"
    return f"{value:.3f}"


def _trend_svg(results: Sequence[ImageExperiment]) -> str:
    width = 80 + max(len(results), 1) * 300
    height = 460
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="24" y="28" font-family="Helvetica, Arial, sans-serif" '
        'font-size="16" fill="#111827">'
        "Deformed-region rejection while at least 90% of the still region is kept</text>",
    ]
    colors = {"residual_only": "#b45309", "temporal_off": "#1d4ed8", "full": "#15803d"}
    legend_x = 24
    for method in METHODS:
        parts.append(
            f'<line x1="{legend_x}" y1="48" x2="{legend_x + 22}" y2="48" '
            f'stroke="{colors[method]}" stroke-width="2"/>'
        )
        parts.append(
            f'<text x="{legend_x + 28}" y="52" font-family="Helvetica, Arial, sans-serif" '
            f'font-size="12" fill="#111827">{html.escape(METHOD_LABELS[method])}</text>'
        )
        legend_x += 120
    for index, result in enumerate(results):
        parts.extend(_panel(result, 36 + index * 300, 78, colors))
    parts.append("</svg>")
    return "\n".join(parts)


def _panel(
    result: ImageExperiment,
    left: int,
    top: int,
    colors: dict[str, str],
) -> list[str]:
    plot_w = 250
    plot_h = 300
    parts = [
        f'<text x="{left}" y="{top - 8}" font-family="Helvetica, Arial, sans-serif" '
        f'font-size="13" fill="#111827">'
        f"{html.escape(result.recording)} frame {result.frame_index}</text>"
    ]
    parts.append(
        f'<rect x="{left}" y="{top}" width="{plot_w}" height="{plot_h}" '
        'fill="none" stroke="#e5e7eb"/>'
    )
    for tick, label in ((0.0, "0"), (0.5, "0.5"), (1.0, "1")):
        y = top + plot_h - tick * plot_h
        parts.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_w}" y2="{y:.1f}" stroke="#f3f4f6"/>'
        )
        parts.append(
            f'<text x="{left - 8}" y="{y + 4:.1f}" text-anchor="end" font-size="11" '
            f'fill="#6b7280">{label}</text>'
        )
    for tick, label in ((0.0, "0°"), (0.5, "0.5°"), (1.0, "1.0°")):
        x = left + tick * plot_w
        parts.append(
            f'<text x="{x:.1f}" y="{top + plot_h + 16}" text-anchor="middle" font-size="11" '
            f'fill="#6b7280">{label}</text>'
        )
    for method in METHODS:
        coords: list[tuple[float, float]] = []
        for bias in result.biases:
            summary = summarize_method(comparison_points(result, bias), method)
            if summary.deformed_rejected is None:
                continue
            x = left + (bias.degrees / 1.0) * plot_w
            y = top + plot_h - summary.deformed_rejected * plot_h
            coords.append((x, y))
        if len(coords) >= 2:
            points = " ".join(f"{x:.1f},{y:.1f}" for x, y in coords)
            parts.append(
                f'<polyline fill="none" stroke="{colors[method]}" stroke-width="2" '
                f'points="{points}"/>'
            )
        for x, y in coords:
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3" fill="{colors[method]}"/>')
    return parts


if __name__ == "__main__":
    sys.exit(main())
