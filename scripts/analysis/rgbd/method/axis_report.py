"""Which single-axis camera motion is hardest for each descriptor?

``python -m channels.rgbd.simulation.camera_motion`` writes one simulation batch
per axis and size under ``<sweep>/<recording>/<motion>/``. This module scores
every batch with ``channels.rgbd.method.evaluate`` (several processes at once),
then pools the batches by axis and size. Ground truth is the simulator
homography, never a descriptor.

Each source frame is a separate trial. Frames are evenly spaced across a
recording, so neighbouring trials are far apart in time; the interval resamples
whole frames within each recording.
"""

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false

from __future__ import annotations

import argparse
import csv
import html
import json
import math
import sys
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from channels.calibration import COLOR
from channels.rgbd.method.consistency import median_or_none
from channels.rgbd.method.errors import FeatureError
from channels.rgbd.method.evaluate import run_manifest
from channels.rgbd.method.registry import METHOD_COLORS, METHOD_NAMES
from channels.rgbd.method.score import csv_float
from scripts.analysis.rgbd.method.recording_report import block_bootstrap_mean, interval

AXES: tuple[tuple[str, str, str], ...] = (
    ("roll", "deg", "rotate about camera x (tilt)"),
    ("pitch", "deg", "rotate about camera y (tilt)"),
    ("yaw", "deg", "rotate about camera z, the optical axis (spin in the image plane)"),
    ("x", "m", "translate along world X, parallel to the ground"),
    ("y", "m", "translate along world Y, parallel to the ground"),
    ("z", "m", "translate along world Z, up away from the ground"),
)
SEED = 566
BOOTSTRAP_ITERATIONS = 2000
# A method that keeps fewer selected matches than this per frame cannot be read.
MIN_SELECTED_FOR_READING = 1.0
# Displacement used to compare axes on equal image motion.
MATCHED_SHIFT_PX = 80.0


@dataclass(frozen=True)
class Trial:
    recording: str
    axis: str
    level: float
    method: str
    source_frame: int
    precision: float
    selected_correct: int
    selected_precision: float
    correct_retention: float
    repeat_fraction: float
    margin_correct: float | None
    margin_wrong: float | None
    ransac_error_px: float | None
    vo_inliers: int
    vo_reprojection_px: float | None
    vo_depth_check_m: float | None
    vo_rotation_error_deg: float | None
    vo_direction_error_deg: float | None
    vo_translation_error_m: float | None
    runtime_ms: float
    mean_shift_px: float


def parse_motion(name: str) -> tuple[str, float]:
    """``yaw_20deg`` -> (``yaw``, 20.0); ``z_0.1m`` -> (``z``, 0.1)."""
    axis, _, rest = name.partition("_")
    for suffix in ("deg", "m"):
        if rest.endswith(suffix):
            return axis, float(rest.removesuffix(suffix))
    raise FeatureError(f"unrecognised motion folder name: {name}")


def find_batches(sweep: Path) -> list[tuple[str, str, Path]]:
    """Every ``<sweep>/<recording>/<motion>`` folder that holds a ground-truth file."""
    batches: list[tuple[str, str, Path]] = []
    for recording in sorted(path for path in sweep.iterdir() if path.is_dir()):
        for motion in sorted(path for path in recording.iterdir() if path.is_dir()):
            if (motion / "simulation_ground_truth.json").is_file():
                batches.append((recording.name, motion.name, motion))
    if not batches:
        raise FeatureError(
            f"no sweep batches under {sweep} "
            "(run python3 -m channels.rgbd.simulation.camera_motion)"
        )
    return batches


def _score(path: Path) -> str:
    """Score one batch. Top-level so worker processes can import it."""
    run_manifest(path)
    return path.name


def score_batches(
    batches: list[tuple[str, str, Path]],
    jobs: int,
    rescore: bool,
    on_progress: Callable[[int, int], None] | None = None,
) -> None:
    todo = [
        path
        for _, _, path in batches
        if rescore or not (path / "features" / "simulator" / "results.csv").is_file()
    ]
    if not todo:
        return
    if on_progress is None:
        message = f"scoring {len(todo)} of {len(batches)} batches with {jobs} processes"
        print(message, file=sys.stderr)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for done, name in enumerate(pool.map(_score, todo), start=1):
            if on_progress is None:
                print(f"  [{done}/{len(todo)}] {name}", file=sys.stderr)
            else:
                on_progress(done, len(todo))


def load_trials(
    batches: list[tuple[str, str, Path]],
    results_csv: Callable[[str, str, Path], Path] | None = None,
) -> list[Trial]:
    trials: list[Trial] = []
    for recording, motion, path in batches:
        axis, level = parse_motion(motion)
        table = (
            results_csv(recording, motion, path)
            if results_csv is not None
            else path / "features" / "simulator" / "results.csv"
        )
        if not table.is_file():
            raise FeatureError(f"no results for {path}: {table}")
        shift = grid_shift_px(path / "simulation_ground_truth.json")
        with table.open(newline="") as handle:
            for row in csv.DictReader(handle):
                trials.append(
                    Trial(
                        recording=recording,
                        axis=axis,
                        level=level,
                        method=row["method"],
                        source_frame=int(row["source_frame"]),
                        precision=float(row["precision"]),
                        selected_correct=int(row["selected_correct"]),
                        selected_precision=float(row["selected_precision"]),
                        correct_retention=float(row["correct_retention"]),
                        repeat_fraction=float(row["retention"]),
                        margin_correct=_opt(row["median_margin_correct"]),
                        margin_wrong=_opt(row["median_margin_wrong"]),
                        ransac_error_px=_opt(row["ransac_error_px"]),
                        vo_inliers=int(row["vo_inliers"] or 0),
                        vo_reprojection_px=_opt(row["vo_reprojection_px"]),
                        vo_depth_check_m=_opt(row["vo_depth_check_m"]),
                        vo_rotation_error_deg=_opt(row["vo_rotation_error_deg"]),
                        vo_direction_error_deg=_opt(row["vo_direction_error_deg"]),
                        vo_translation_error_m=_opt(row["vo_translation_error_m"]),
                        runtime_ms=float(row["runtime_ms"]),
                        mean_shift_px=shift,
                    )
                )
    return trials


def grid_shift_px(ground_truth: Path) -> float:
    """Mean pixel displacement of a 9 x 7 grid under the batch's plane homography.

    The centre shift alone hides spin about the optical axis and scaling toward it, so
    this is the common currency for comparing rotation with translation.
    """
    frames = json.loads(ground_truth.read_text())
    for frame in frames:
        if not frame.get("source"):
            homography = np.asarray(frame["homography"], dtype=np.float64).reshape(3, 3)
            break
    else:
        raise FeatureError(f"{ground_truth} has no simulated frame")
    xs, ys = np.meshgrid(
        np.linspace(0.0, COLOR.width - 1.0, 9), np.linspace(0.0, COLOR.height - 1.0, 7)
    )
    points = np.stack([xs.ravel(), ys.ravel(), np.ones(xs.size)], axis=0)
    mapped = homography @ points
    mapped = mapped[:2] / mapped[2]
    return float(np.mean(np.hypot(mapped[0] - points[0], mapped[1] - points[1])))


def _opt(text: str) -> float | None:
    return None if text == "" else float(text)


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Cell:
    axis: str
    level: float
    method: str
    trials: int
    shift_px: float
    precision: float
    precision_low: float
    precision_high: float
    selected_correct: float
    selected_precision: float
    correct_retention: float
    repeat_fraction: float
    margin_correct: float | None
    margin_wrong: float | None
    ransac_error_px: float | None
    vo_success: float
    vo_inliers: float | None
    vo_reprojection_px: float | None
    vo_depth_check_m: float | None
    vo_rotation_error_deg: float | None
    vo_direction_error_deg: float | None
    vo_translation_error_m: float | None
    runtime_ms: float


def _by_recording(trials: list[Trial]) -> list[np.ndarray]:
    groups: dict[str, list[float]] = {}
    for trial in trials:
        groups.setdefault(trial.recording, []).append(trial.precision)
    return [np.asarray(values, dtype=np.float64) for values in groups.values()]


def _present(trials: list[Trial], field: str) -> list[float]:
    values: list[float] = []
    for trial in trials:
        raw = getattr(trial, field)
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            continue
        value = float(raw)
        if math.isfinite(value):
            values.append(value)
    return values


def build_cells(trials: list[Trial], rng: np.random.Generator) -> list[Cell]:
    cells: list[Cell] = []
    levels = sorted({(trial.axis, trial.level) for trial in trials})
    for axis, level in levels:
        for method in METHOD_NAMES:
            group = [
                t for t in trials if t.axis == axis and t.level == level and t.method == method
            ]
            if not group:
                continue
            low, high = interval(block_bootstrap_mean(_by_recording(group), rng, block=1))
            successes = [t for t in group if t.vo_rotation_error_deg is not None]
            cells.append(
                Cell(
                    axis=axis,
                    level=level,
                    method=method,
                    trials=len(group),
                    shift_px=float(np.mean([t.mean_shift_px for t in group])),
                    precision=float(np.mean([t.precision for t in group])),
                    precision_low=low,
                    precision_high=high,
                    selected_correct=float(np.mean([t.selected_correct for t in group])),
                    selected_precision=float(np.mean([t.selected_precision for t in group])),
                    correct_retention=float(np.mean([t.correct_retention for t in group])),
                    repeat_fraction=float(np.mean([t.repeat_fraction for t in group])),
                    margin_correct=median_or_none(_present(group, "margin_correct")),
                    margin_wrong=median_or_none(_present(group, "margin_wrong")),
                    ransac_error_px=median_or_none(_present(group, "ransac_error_px")),
                    vo_success=len(successes) / len(group),
                    vo_inliers=median_or_none([float(t.vo_inliers) for t in successes]),
                    vo_reprojection_px=median_or_none(_present(successes, "vo_reprojection_px")),
                    vo_depth_check_m=median_or_none(_present(successes, "vo_depth_check_m")),
                    vo_rotation_error_deg=median_or_none(
                        _present(successes, "vo_rotation_error_deg")
                    ),
                    vo_direction_error_deg=median_or_none(
                        _present(successes, "vo_direction_error_deg")
                    ),
                    vo_translation_error_m=median_or_none(
                        _present(successes, "vo_translation_error_m")
                    ),
                    runtime_ms=float(np.median([t.runtime_ms for t in group])),
                )
            )
    return cells


def _winner_by_recording(
    trials: list[Trial], axis: str, level: float, field: str
) -> dict[str, str]:
    """Best method per recording by mean ``field`` (higher is better)."""
    result: dict[str, str] = {}
    for recording in sorted({t.recording for t in trials}):
        best: tuple[float, str] | None = None
        for method in METHOD_NAMES:
            values = [
                float(getattr(t, field))
                for t in trials
                if t.recording == recording
                and t.axis == axis
                and t.level == level
                and t.method == method
            ]
            if not values:
                continue
            score = float(np.mean(values))
            if best is None or score > best[0]:
                best = (score, method)
        if best is not None:
            result[recording] = best[1]
    return result


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

_CELL_HEADER = [
    "axis",
    "level",
    "unit",
    "method",
    "trials",
    "mean_pixel_displacement_px",
    "mean_precision",
    "precision_ci95_low",
    "precision_ci95_high",
    "mean_selected_correct",
    "mean_selected_precision",
    "mean_correct_retention",
    "mean_keypoint_retention",
    "median_margin_correct",
    "median_margin_wrong",
    "median_ransac_error_px",
    "vo_success_rate",
    "median_vo_inliers",
    "median_vo_reprojection_px",
    "median_vo_depth_check_m",
    "median_vo_rotation_error_deg",
    "median_vo_direction_error_deg",
    "median_vo_translation_error_m",
    "median_runtime_ms",
]


def _unit(axis: str) -> str:
    return "deg" if axis in ("roll", "pitch", "yaw") else "m"


def _fmt(value: float | None, digits: int = 3) -> str:
    return "—" if value is None or math.isnan(value) else f"{value:.{digits}f}"


def _axis_ceiling(cells: list[Cell], field: str) -> float:
    """Top of a panel axis, just above the largest finite cell value."""
    peak = 0.0
    for cell in cells:
        raw = getattr(cell, field)
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            continue
        value = float(raw)
        if math.isfinite(value):
            peak = max(peak, value)
    if peak <= 0:
        return 1.0
    return peak * 1.1


def _panel_tick(value: float, y_max: float) -> str:
    if y_max >= 100:
        return f"{value:.0f}"
    if y_max >= 1:
        return f"{value:.2f}"
    if y_max >= 0.1:
        return f"{value:.2f}"
    if y_max >= 0.01:
        return f"{value:.3f}"
    return f"{value:.4f}"


def _top_axis_table(
    cells: list[Cell],
    top_levels: dict[str, float],
    field: str,
    digits: int,
) -> list[str]:
    table = [
        "| method | " + " | ".join(f"{a} {top_levels[a]:g} {u}" for a, u, _ in AXES) + " |",
        "| --- | " + " | ".join("---:" for _ in AXES) + " |",
    ]
    for method in METHOD_NAMES:
        row = [method.upper()]
        for axis, _, _ in AXES:
            match = [
                c
                for c in cells
                if c.axis == axis and c.level == top_levels[axis] and c.method == method
            ]
            raw = getattr(match[0], field) if match else None
            if isinstance(raw, (int, float)) and not isinstance(raw, bool):
                row.append(_fmt(float(raw), digits))
            else:
                row.append(_fmt(None, digits))
        table.append("| " + " | ".join(row) + " |")
    return table


def _write_cells(path: Path, cells: list[Cell]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(_CELL_HEADER)
        for c in cells:
            writer.writerow(
                [
                    c.axis,
                    f"{c.level:g}",
                    _unit(c.axis),
                    c.method,
                    c.trials,
                    f"{c.shift_px:.2f}",
                    csv_float(c.precision),
                    csv_float(c.precision_low),
                    csv_float(c.precision_high),
                    csv_float(c.selected_correct),
                    csv_float(c.selected_precision),
                    csv_float(c.correct_retention),
                    csv_float(c.repeat_fraction),
                    csv_float(c.margin_correct),
                    csv_float(c.margin_wrong),
                    csv_float(c.ransac_error_px),
                    csv_float(c.vo_success),
                    csv_float(c.vo_inliers),
                    csv_float(c.vo_reprojection_px),
                    csv_float(c.vo_depth_check_m),
                    csv_float(c.vo_rotation_error_deg),
                    csv_float(c.vo_direction_error_deg),
                    csv_float(c.vo_translation_error_m),
                    csv_float(c.runtime_ms),
                ]
            )


def _write_trials(path: Path, trials: list[Trial]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "recording",
                "axis",
                "level",
                "method",
                "source_frame",
                "mean_pixel_displacement_px",
                "precision",
                "selected_correct",
                "selected_precision",
                "correct_retention",
                "keypoint_retention",
                "margin_correct",
                "margin_wrong",
                "ransac_error_px",
                "vo_inliers",
                "vo_reprojection_px",
                "vo_depth_check_m",
                "vo_rotation_error_deg",
                "vo_direction_error_deg",
                "vo_translation_error_m",
                "runtime_ms",
            ]
        )
        for t in trials:
            writer.writerow(
                [
                    t.recording,
                    t.axis,
                    f"{t.level:g}",
                    t.method,
                    t.source_frame,
                    f"{t.mean_shift_px:.3f}",
                    f"{t.precision:.6f}",
                    t.selected_correct,
                    f"{t.selected_precision:.6f}",
                    f"{t.correct_retention:.6f}",
                    f"{t.repeat_fraction:.6f}",
                    csv_float(t.margin_correct),
                    csv_float(t.margin_wrong),
                    csv_float(t.ransac_error_px),
                    t.vo_inliers,
                    csv_float(t.vo_reprojection_px),
                    csv_float(t.vo_depth_check_m),
                    csv_float(t.vo_rotation_error_deg),
                    csv_float(t.vo_direction_error_deg),
                    csv_float(t.vo_translation_error_m),
                    f"{t.runtime_ms:.3f}",
                ]
            )


def _write_panels(
    path: Path,
    title: str,
    cells: list[Cell],
    field: str,
    y_label: str,
    y_max: float,
) -> None:
    """Six small plots, one per axis, each with a line per method."""
    # y_gutter keeps tick labels inside the panel, clear of the previous plot.
    y_gutter, plot_w, plot_h = 48, 250, 210
    h_gap, v_gap = 28, 64
    panel_w = y_gutter + plot_w
    left, top = 16, 66
    columns, rows = 3, 2
    width = left + columns * panel_w + (columns - 1) * h_gap + 16
    height = top + rows * plot_h + (rows - 1) * v_gap + 76
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{left}" y="32" font-family="sans-serif" font-size="20" '
        f'font-weight="bold">{html.escape(title)}</text>',
    ]
    for index, (axis, unit, _) in enumerate(AXES):
        col, row = index % columns, index // columns
        x0 = left + col * (panel_w + h_gap)
        y0 = top + row * (plot_h + v_gap)
        x_plot = x0 + y_gutter
        levels = sorted({c.level for c in cells if c.axis == axis})
        parts.append(
            f'<text x="{x_plot}" y="{y0 - 12}" font-family="sans-serif" font-size="15" '
            f'font-weight="bold">{axis} ({unit})</text>'
        )
        for tick in range(5):
            value = y_max * tick / 4.0
            y = y0 + plot_h * (1.0 - tick / 4.0)
            parts.append(
                f'<line x1="{x_plot}" y1="{y:.1f}" x2="{x_plot + plot_w}" y2="{y:.1f}" '
                'stroke="#e5e7eb"/>'
            )
            parts.append(
                f'<text x="{x_plot - 8}" y="{y + 4:.1f}" text-anchor="end" '
                'font-family="sans-serif" font-size="11">'
                f"{_panel_tick(value, y_max)}</text>"
            )
        slot = plot_w / max(1, len(levels))
        for li, level in enumerate(levels):
            x = x_plot + slot * (li + 0.5)
            parts.append(
                f'<text x="{x:.1f}" y="{y0 + plot_h + 20}" text-anchor="middle" '
                f'font-family="sans-serif" font-size="12">{level:g}</text>'
            )
        for method in METHOD_NAMES:
            points: list[str] = []
            for li, level in enumerate(levels):
                match = [
                    c for c in cells if c.axis == axis and c.level == level and c.method == method
                ]
                if not match:
                    continue
                raw = getattr(match[0], field)
                if raw is None:
                    continue
                value = min(float(raw), y_max)
                x = x_plot + slot * (li + 0.5)
                y = y0 + plot_h * (1.0 - value / y_max)
                points.append(f"{x:.1f},{y:.1f}")
            if len(points) > 1:
                parts.append(
                    f'<polyline points="{" ".join(points)}" fill="none" '
                    f'stroke="{METHOD_COLORS[method]}" stroke-width="2.5"/>'
                )
            for point in points:
                cx, cy = point.split(",")
                parts.append(
                    f'<circle cx="{cx}" cy="{cy}" r="3.5" fill="{METHOD_COLORS[method]}"/>'
                )
    legend_y = height - 22
    for index, method in enumerate(METHOD_NAMES):
        x = left + index * 110
        parts.append(
            f'<rect x="{x}" y="{legend_y - 10}" width="16" height="12" '
            f'fill="{METHOD_COLORS[method]}"/>'
        )
        parts.append(
            f'<text x="{x + 22}" y="{legend_y}" font-family="sans-serif" font-size="14">'
            f"{method.upper()}</text>"
        )
    parts.append(
        f'<text x="{left + 4 * 110 + 10}" y="{legend_y}" font-family="sans-serif" '
        f'font-size="12" fill="#4b5563">{html.escape(y_label)}</text>'
    )
    parts.append("</svg>")
    path.write_text("\n".join(parts))


def _write_axis_charts(output_dir: Path, cells: list[Cell]) -> None:
    """Write the one-axis SVG charts from aggregated cells."""
    _write_panels(
        output_dir / "precision_by_axis.svg",
        "Correct-match fraction by motion axis and size",
        cells,
        "precision",
        "mean precision",
        1.0,
    )
    _write_panels(
        output_dir / "selected_precision_by_axis.svg",
        "Precision of matches kept for VO, by motion axis and size",
        cells,
        "selected_precision",
        "mean precision after Lowe 0.8 and RANSAC",
        1.0,
    )
    _write_panels(
        output_dir / "correct_retention_by_axis.svg",
        "Share of correct matches that survive selection",
        cells,
        "correct_retention",
        "selected correct / all correct matches",
        1.0,
    )
    _write_panels(
        output_dir / "keypoint_retention_by_axis.svg",
        "Keypoints found again in the warped frame",
        cells,
        "repeat_fraction",
        "repeated detections / visible keypoints",
        1.0,
    )
    _write_panels(
        output_dir / "vo_success_by_axis.svg",
        "Two-frame VO success by motion axis and size",
        cells,
        "vo_success",
        "fraction of frames with a pose",
        1.0,
    )
    _write_panels(
        output_dir / "vo_rotation_error_by_axis.svg",
        "Two-frame VO rotation error by motion axis and size",
        cells,
        "vo_rotation_error_deg",
        "median |R_est − R| (deg)",
        1.5,
    )
    _write_panels(
        output_dir / "vo_translation_error_by_axis.svg",
        "Two-frame VO translation error by motion axis and size",
        cells,
        "vo_translation_error_m",
        "median ||t_est − t|| (m)",
        0.03,
    )
    _write_panels(
        output_dir / "vo_direction_error_by_axis.svg",
        "Two-frame VO translation-direction error by motion axis and size",
        cells,
        "vo_direction_error_deg",
        "median direction error (deg), successful poses",
        _axis_ceiling(cells, "vo_direction_error_deg"),
    )
    _write_panels(
        output_dir / "vo_inliers_by_axis.svg",
        "Inliers supporting the two-frame pose",
        cells,
        "vo_inliers",
        "median inlier count, successful poses",
        _axis_ceiling(cells, "vo_inliers"),
    )
    _write_panels(
        output_dir / "vo_reprojection_by_axis.svg",
        "Reprojection error of the two-frame pose",
        cells,
        "vo_reprojection_px",
        "median reprojection (px), successful poses",
        _axis_ceiling(cells, "vo_reprojection_px"),
    )
    _write_panels(
        output_dir / "vo_depth_check_by_axis.svg",
        "Second-view depth check of the two-frame pose",
        cells,
        "vo_depth_check_m",
        "median depth residual (m), successful poses",
        _axis_ceiling(cells, "vo_depth_check_m"),
    )


def write_transport_report(
    trials: list[Trial],
    output_dir: Path,
    command: str,
    frames_per_batch: int,
    figures: bool = True,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    cells = build_cells(trials, rng)
    _write_cells(output_dir / "axis_summary.csv", cells)
    _write_trials(output_dir / "trials.csv", trials)
    if figures:
        _write_axis_charts(output_dir, cells)

    recordings = sorted({t.recording for t in trials})
    top_levels = {axis: max(c.level for c in cells if c.axis == axis) for axis, _, _ in AXES}

    table = [
        "| axis | size | mean displacement (px) | method | precision [95% CI] | selected correct "
        "| RANSAC err (px) | VO success | VO rot err (deg) | VO trans err (m) |",
        "| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for c in cells:
        table.append(
            f"| {c.axis} | {c.level:g} {_unit(c.axis)} | {c.shift_px:.0f} | {c.method.upper()} "
            f"| {c.precision:.3f} [{c.precision_low:.3f}, {c.precision_high:.3f}] "
            f"| {c.selected_correct:.1f} | {_fmt(c.ransac_error_px)} | {c.vo_success:.2f} "
            f"| {_fmt(c.vo_rotation_error_deg)} | {_fmt(c.vo_translation_error_m, 4)} |"
        )

    # Largest-size summary: which axis is hardest for each method.
    hardest = [
        "| method | " + " | ".join(f"{a} {top_levels[a]:g} {u}" for a, u, _ in AXES) + " |",
        "| --- | " + " | ".join("---:" for _ in AXES) + " |",
    ]
    worst_axis: dict[str, str] = {}
    for method in METHOD_NAMES:
        values: list[tuple[str, float]] = []
        row = [method.upper()]
        for axis, _, _ in AXES:
            match = [
                c
                for c in cells
                if c.axis == axis and c.level == top_levels[axis] and c.method == method
            ]
            value = match[0].precision if match else math.nan
            values.append((axis, value))
            row.append(_fmt(value))
        worst = min((v for v in values if not math.isnan(v[1])), key=lambda v: v[1])
        worst_axis[method] = worst[0]
        hardest.append("| " + " | ".join(row) + " |")

    matched_levels: dict[str, float] = {}
    matched_shift: dict[str, float] = {}
    for axis, _, _ in AXES:
        nearest = min(
            (c for c in cells if c.axis == axis),
            key=lambda c: abs(c.shift_px - MATCHED_SHIFT_PX),
        )
        matched_levels[axis] = nearest.level
        matched_shift[axis] = nearest.shift_px
    matched = [
        "| method | "
        + " | ".join(
            f"{a} {matched_levels[a]:g} {u} (~{matched_shift[a]:.0f} px)" for a, u, _ in AXES
        )
        + " |",
        "| --- | " + " | ".join("---:" for _ in AXES) + " |",
    ]
    for method in METHOD_NAMES:
        row = [method.upper()]
        for axis, _, _ in AXES:
            match = [
                c
                for c in cells
                if c.axis == axis and c.level == matched_levels[axis] and c.method == method
            ]
            row.append(_fmt(match[0].precision) if match else "—")
        matched.append("| " + " | ".join(row) + " |")

    vo_table = _top_axis_table(cells, top_levels, "vo_success", 2)
    vo_rotation_table = _top_axis_table(cells, top_levels, "vo_rotation_error_deg", 3)
    vo_translation_table = _top_axis_table(cells, top_levels, "vo_translation_error_m", 4)
    selected_precision_table = _top_axis_table(cells, top_levels, "selected_precision", 3)
    selected_correct_table = _top_axis_table(cells, top_levels, "selected_correct", 1)
    correct_retention_table = _top_axis_table(cells, top_levels, "correct_retention", 3)
    repeat_table = _top_axis_table(cells, top_levels, "repeat_fraction", 3)
    margin_correct_table = _top_axis_table(cells, top_levels, "margin_correct", 3)
    margin_wrong_table = _top_axis_table(cells, top_levels, "margin_wrong", 3)
    inlier_table = _top_axis_table(cells, top_levels, "vo_inliers", 1)
    reprojection_table = _top_axis_table(cells, top_levels, "vo_reprojection_px", 3)
    direction_table = _top_axis_table(cells, top_levels, "vo_direction_error_deg", 3)
    depth_table = _top_axis_table(cells, top_levels, "vo_depth_check_m", 4)
    runtime_table = _top_axis_table(cells, top_levels, "runtime_ms", 1)

    # Best descriptor per axis and how consistently across recordings.
    winner_lines = [
        "| axis | size | mean displacement (px) | methods within 0.02 of the best precision "
        "| winner agrees in recordings | methods with VO failures |",
        "| --- | ---: | ---: | --- | ---: | --- |",
    ]
    for axis, _, _ in AXES:
        for level in sorted({c.level for c in cells if c.axis == axis}):
            group = sorted(
                (c for c in cells if c.axis == axis and c.level == level),
                key=lambda c: -c.precision,
            )
            best = group[0]
            close = [c for c in group if best.precision - c.precision <= 0.02]
            per_recording = _winner_by_recording(trials, axis, level, "precision")
            agree = sum(1 for winner in per_recording.values() if winner == best.method)
            failing = [
                f"{c.method.upper()} ({c.vo_success:.2f})" for c in group if c.vo_success < 0.95
            ]
            winner_lines.append(
                f"| {axis} | {level:g} {_unit(axis)} | {best.shift_px:.0f} "
                f"| {', '.join(f'{c.method.upper()} {c.precision:.2f}' for c in close)} "
                f"| {agree}/{len(per_recording)} | {', '.join(failing) or 'none'} |"
            )

    unreadable = [
        method
        for method in METHOD_NAMES
        if (
            float(np.mean([t.selected_correct for t in trials if t.method == method]))
            < MIN_SELECTED_FOR_READING
        )
    ]
    overall: list[str] = []
    for axis, _, _ in AXES:
        top = [c for c in cells if c.axis == axis and c.level == top_levels[axis]]
        best_per_method = max(c.precision for c in top)
        mean_all = float(np.mean([c.precision for c in top]))
        overall.append(f"- {axis}: best method {best_per_method:.2f}, mean of four {mean_all:.2f}")

    lines = [
        "# Which camera motion is hardest, one axis at a time?",
        "",
        "The combined-motion batches move all axes at once, so they cannot rank axes. This study",
        "applies one axis at a time to real frames of all recordings with the same planar",
        "warp. Ground truth is the plane homography; a match is correct at ≤ 3 px. Selection is",
        "Lowe 0.8 then RANSAC homography at 3 px. VO uses Lowe-ratio",
        "matches, source depth, EPnP-RANSAC at 2 px, then an iterative refine.",
        "",
        "Reproduce:",
        "",
        "```bash",
        command,
        "```",
        "",
        f"Recordings: {', '.join(f'`{r}`' for r in recordings)}. "
        f"{frames_per_batch} evenly spaced source frames per recording and motion, "
        f"{len({t.recording for t in trials}) * frames_per_batch} trials per cell.",
        "The interval resamples frames inside each recording "
        f"({BOOTSTRAP_ITERATIONS} draws, seed {SEED}).",
        "",
        "Rotation axes follow `src/simulate/simulator.md`: roll is about camera x, pitch about",
        "camera y, yaw about camera z (the optical axis). The camera starts looking straight down,",
        "so yaw spins the picture in its own plane. The camera moves through the axis centre, so",
        "pure rotations have no translation and VO translation error is the length of the",
        "estimated translation.",
        "",
        "## Largest size on each axis: precision",
        "",
        *hardest,
        "",
        "Hardest axis for each method at the largest size: "
        + "; ".join(f"{m.upper()} → {worst_axis[m]}" for m in METHOD_NAMES)
        + ".",
        "",
        "Best method, mean of the four methods, at the largest size:",
        "",
        *overall,
        "",
        "## Matched image motion",
        "",
        f"Each axis at the size whose mean pixel displacement is nearest {MATCHED_SHIFT_PX:g} px,",
        "so rotation and translation move the picture by about the same amount.",
        "",
        *matched,
        "",
        "## Largest size on each axis: two-frame VO success",
        "",
        "Success means PnP returned a pose with at least 6 inliers.",
        "",
        *vo_table,
        "",
        "## Largest size on each axis: two-frame VO error",
        "",
        "Medians cover successful poses only. Rotation is `|R_est − R|` in degrees.",
        "Translation is `||t_est − t||` in metres.",
        "",
        "Rotation error (deg):",
        "",
        *vo_rotation_table,
        "",
        "Translation error (m):",
        "",
        *vo_translation_table,
        "",
        "## Largest size: matches actually sent onward",
        "",
        "Precision above counts every match. VO only sees matches that pass Lowe 0.8 and",
        "RANSAC. Selected precision is that kept set. Correct retention is how many of the",
        "geometrically correct matches survive that cut. Keypoint retention is whether the",
        "same point was detected again, before matching.",
        "",
        "Selected precision:",
        "",
        *selected_precision_table,
        "",
        "Selected correct matches per frame:",
        "",
        *selected_correct_table,
        "",
        "Correct-match retention:",
        "",
        *correct_retention_table,
        "",
        "Keypoint retention:",
        "",
        *repeat_table,
        "",
        "Margin is second-best distance minus best distance. A larger correct margin than",
        "wrong margin means the right match stands out. ORB's unit is Hamming bits; SIFT,",
        "HOG, and BFM use their own distances, so compare the two columns of one method.",
        "",
        "Margin of correct matches:",
        "",
        *margin_correct_table,
        "",
        "Margin of wrong matches:",
        "",
        *margin_wrong_table,
        "",
        "## Largest size: how well a successful pose is supported",
        "",
        "These medians use frames that returned a pose. Inliers are the count behind the",
        "success flag. Reprojection is pixels. Direction error is the angle between estimated",
        "and true translation. Depth check compares the pose against the second view's depth.",
        "",
        "Inliers:",
        "",
        *inlier_table,
        "",
        "Reprojection error (px):",
        "",
        *reprojection_table,
        "",
        "Translation direction error (deg):",
        "",
        *direction_table,
        "",
        "Depth check (m):",
        "",
        *depth_table,
        "",
        "Median runtime per frame (ms):",
        "",
        *runtime_table,
        "",
        "## Best method per axis and size",
        "",
        "Methods within 0.02 precision of the best are listed together: that is a tie, not a",
        "ranking. `winner agrees in recordings` counts the recordings in which the first-listed",
        "method also has the highest mean precision, so a low count means no stable winner.",
        "",
        *winner_lines,
        "",
        "## Every cell",
        "",
        *table,
        "",
        "## Figures and tables",
        "",
        f"- `{output_dir / 'precision_by_axis.svg'}`",
        f"- `{output_dir / 'selected_precision_by_axis.svg'}`",
        f"- `{output_dir / 'correct_retention_by_axis.svg'}`",
        f"- `{output_dir / 'keypoint_retention_by_axis.svg'}`",
        f"- `{output_dir / 'vo_success_by_axis.svg'}`",
        f"- `{output_dir / 'vo_rotation_error_by_axis.svg'}`",
        f"- `{output_dir / 'vo_translation_error_by_axis.svg'}`",
        f"- `{output_dir / 'vo_direction_error_by_axis.svg'}`",
        f"- `{output_dir / 'vo_inliers_by_axis.svg'}`",
        f"- `{output_dir / 'vo_reprojection_by_axis.svg'}`",
        f"- `{output_dir / 'vo_depth_check_by_axis.svg'}`",
        f"- `{output_dir / 'axis_summary.csv'}`",
        f"- `{output_dir / 'trials.csv'}` (one row per frame, method, and motion)",
        "",
        "## Limits",
        "",
        "- The scene is a static plane. This isolates camera motion; it does not include",
        "  non-rigid grass motion.",
        "- Each size is applied to the same frames, so axes are compared on equal scenes. Sizes",
        "  of rotation (deg) and translation (m) are not the same amount of image motion; use",
        "  the mean-displacement column (a 9 x 7 pixel grid under the homography) to compare",
        "  rotation against translation.",
        "- Warp holes (black triangles) are scored as they come: a point that lands in a hole is",
        "  not matched. `valid_mask` is not used here.",
        "- Two-view VO, not a trajectory.",
    ]
    if unreadable:
        lines.extend(
            [
                "- "
                + ", ".join(m.upper() for m in unreadable)
                + " keeps fewer than one selected match per frame on average, so its precision"
                " is the precision of unselected, mostly wrong matches. It does not support a"
                " conclusion.",
            ]
        )
    lines.append("")
    if not figures:
        kept: list[str] = []
        noted = False
        for line in lines:
            if line.endswith(".svg`"):
                if not noted:
                    kept.append(
                        "- Charts are redrawn from the CSV tables with "
                        "`python -m scripts.plot.benchmark --input <analysis-dir> --out <plots>`."
                    )
                    noted = True
                continue
            kept.append(line)
        lines = kept
    report = output_dir / "analysis.md"
    report.write_text("\n".join(lines))
    (output_dir / "run.json").write_text(
        json.dumps(
            {
                "command": command,
                "recordings": recordings,
                "frames_per_batch": frames_per_batch,
                "axes": [{"axis": a, "unit": u, "meaning": m} for a, u, m in AXES],
                "bootstrap": {"iterations": BOOTSTRAP_ITERATIONS, "seed": SEED},
            },
            indent=2,
        )
        + "\n"
    )
    return report


def main(argv: list[str] | None = None) -> int:
    arguments = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(description="Score and compare one-axis motion sweeps.")
    parser.add_argument("sweep", type=Path, help="Folder with <recording>/<motion> batches")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4, help="Scoring processes")
    parser.add_argument("--rescore", action="store_true", help="Score even if results exist")
    namespace = parser.parse_args(arguments)
    sweep, output = namespace.sweep, namespace.output
    jobs, rescore = namespace.jobs, namespace.rescore
    if not isinstance(sweep, Path) or not isinstance(output, Path):
        raise FeatureError("invalid arguments")
    if not isinstance(jobs, int) or not isinstance(rescore, bool):
        raise FeatureError("invalid arguments")
    try:
        batches = find_batches(sweep)
        score_batches(batches, jobs, rescore)
        trials = load_trials(batches)
    except FeatureError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    first = trials[0]
    per_batch = len(
        {
            t.source_frame
            for t in trials
            if t.recording == first.recording
            and t.axis == first.axis
            and t.level == first.level
            and t.method == first.method
        }
    )
    command = f"python3 -m scripts.analysis.rgbd.method.axis_report {sweep} --output {output}"
    report = write_transport_report(trials, output, command, per_batch)
    print(f"analysis: {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
