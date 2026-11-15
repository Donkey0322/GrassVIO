"""Compare feature methods across recordings warped with one shared motion.

Every batch warps one real recording with the same commanded motion. The
scores are the match and two-frame pose results of each method on that motion.
The bag gyro is used only to bin frames inside one recording.
"""

# OpenCV and SciPy stubs do not fully cover these calls.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false

from __future__ import annotations

import argparse
import csv
import html
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy.stats import spearmanr

from channels.rgbd.method.consistency import median_or_none
from channels.rgbd.method.errors import FeatureError
from channels.rgbd.method.registry import METHOD_COLORS, METHOD_NAMES
from channels.rgbd.method.score import csv_float
from extract.repo import repo_root

# Real inter-frame rotation bins, in degrees per frame (30 Hz).
MOTION_BINS: tuple[tuple[str, float, float], ...] = (
    ("<0.1", 0.0, 0.1),
    ("0.1-0.3", 0.1, 0.3),
    ("0.3-1", 0.3, 1.0),
    (">=1", 1.0, math.inf),
)

BLOCK_FRAMES = 30
_REPO = repo_root()
BOOTSTRAP_ITERATIONS = 2000
SEED = 566


@dataclass(frozen=True)
class FrameScore:
    """One source frame of one recording, scored by one method."""

    method: str
    source_frame: int
    precision: float
    retention: float
    selected_correct: int
    selected_precision: float
    correct_retention: float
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


@dataclass(frozen=True)
class Recording:
    name: str
    sim_dir: Path
    extract_dir: Path
    # Real camera rotation between source frame i and the next, per source frame.
    rotation_deg_per_frame: dict[int, float]
    sharpness: dict[int, float]
    scores: tuple[FrameScore, ...]

    def frames(self, method: str) -> list[FrameScore]:
        return sorted(
            (score for score in self.scores if score.method == method),
            key=lambda score: score.source_frame,
        )


def load_recording(
    sim_dir: Path,
    extract_dir: Path,
    results: Path | None = None,
) -> Recording:
    """Read one scored simulator batch and the rosbag extract it was made from."""
    if results is None:
        results = sim_dir / "features" / "simulator" / "results.csv"
    if not results.is_file():
        raise FeatureError(
            f"no simulator results: {results} (run python -m channels.rgbd.method.evaluate first)"
        )
    scores, source_images = _read_results(results)
    frames = sorted({score.source_frame for score in scores})
    frame_count = len(frames)
    stamps = _read_stamps(extract_dir / "rgb_timestamps.csv")
    if not frames or frames[-1] >= len(stamps):
        raise FeatureError(
            f"{extract_dir} has {len(stamps)} RGB frames but {sim_dir} used {frame_count}"
        )
    gyro_t, gyro_w = _read_vectors(
        extract_dir / "gyro.csv",
        ("angular_velocity_x", "angular_velocity_y", "angular_velocity_z"),
    )
    rotation = _rotation_between_frames([stamps[frame] for frame in frames], gyro_t, gyro_w)
    rotation_by_frame = dict(zip(frames, (float(value) for value in rotation), strict=True))
    sharpness = {frame: _sharpness(source_images[frame]) for frame in frames}
    return Recording(
        name=sim_dir.name.removeprefix("sim_"),
        sim_dir=sim_dir,
        extract_dir=extract_dir,
        rotation_deg_per_frame=rotation_by_frame,
        sharpness=sharpness,
        scores=tuple(scores),
    )


def _read_results(path: Path) -> tuple[list[FrameScore], dict[int, Path]]:
    scores: list[FrameScore] = []
    images: dict[int, Path] = {}
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if not row.get("source_frame"):
                raise FeatureError(f"{path} has no source_frame; use a multi-frame batch")
            frame = int(row["source_frame"])
            images.setdefault(frame, Path(row["image_a"]))
            scores.append(
                FrameScore(
                    method=row["method"],
                    source_frame=frame,
                    precision=float(row["precision"]),
                    retention=float(row["retention"]),
                    selected_correct=int(row["selected_correct"]),
                    selected_precision=float(row["selected_precision"]),
                    correct_retention=float(row["correct_retention"]),
                    margin_correct=_optional(row.get("median_margin_correct")),
                    margin_wrong=_optional(row.get("median_margin_wrong")),
                    ransac_error_px=_optional(row.get("ransac_error_px")),
                    vo_inliers=int(row.get("vo_inliers") or 0),
                    vo_reprojection_px=_optional(row.get("vo_reprojection_px")),
                    vo_depth_check_m=_optional(row.get("vo_depth_check_m")),
                    vo_rotation_error_deg=_optional(row.get("vo_rotation_error_deg")),
                    vo_direction_error_deg=_optional(row.get("vo_direction_error_deg")),
                    vo_translation_error_m=_optional(row.get("vo_translation_error_m")),
                    runtime_ms=float(row["runtime_ms"]),
                )
            )
    return scores, images


def _optional(text: str | None) -> float | None:
    return None if text is None or text == "" else float(text)


def _read_stamps(path: Path) -> list[int]:
    if not path.is_file():
        raise FeatureError(f"missing RGB table: {path} (run python -m extract first)")
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or not rows[0].get("global_timestamp_ns"):
        raise FeatureError(f"{path} has no global_timestamp_ns; align sensors on it")
    return [int(row["global_timestamp_ns"]) for row in rows]


def _read_vectors(path: Path, columns: tuple[str, str, str]) -> tuple[np.ndarray, np.ndarray]:
    if not path.is_file():
        raise FeatureError(f"missing IMU table: {path}")
    times: list[int] = []
    values: list[tuple[float, float, float]] = []
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if not row.get("global_timestamp_ns"):
                raise FeatureError(f"{path} has no global_timestamp_ns")
            times.append(int(row["global_timestamp_ns"]))
            values.append((float(row[columns[0]]), float(row[columns[1]]), float(row[columns[2]])))
    return np.asarray(times, dtype=np.int64), np.asarray(values, dtype=np.float64)


def _rotation_between_frames(
    stamps: list[int],
    gyro_t: np.ndarray,
    gyro_w: np.ndarray,
) -> list[float]:
    """Integrate gyro over each frame interval and return the rotation angle in degrees.

    Each sample is held until the next one. The last frame has no successor, so it
    reuses the interval before it. Nothing is resampled; the gyro rows stay as recorded.
    """
    angles: list[float] = []
    for index, start in enumerate(stamps):
        if index + 1 < len(stamps):
            low, high = start, stamps[index + 1]
        else:
            low, high = stamps[index - 1], start
        inside = np.flatnonzero((gyro_t >= low) & (gyro_t < high))
        if len(inside) == 0:
            angles.append(0.0)
            continue
        edges = np.append(gyro_t[inside], high)
        dt = np.diff(edges).astype(np.float64) / 1e9
        vector = (gyro_w[inside] * dt[:, None]).sum(axis=0)
        angles.append(math.degrees(float(np.linalg.norm(vector))))
    return angles


def _sharpness(path: Path) -> float:
    """Variance of the Laplacian. Lower means blurrier."""
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FeatureError(f"could not read {path}")
    return float(cv2.Laplacian(image, cv2.CV_64F).var())


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


def block_bootstrap_mean(
    series: list[np.ndarray],
    rng: np.random.Generator,
    iterations: int = BOOTSTRAP_ITERATIONS,
    block: int = BLOCK_FRAMES,
) -> np.ndarray:
    """Resample blocks of neighbouring frames inside each recording, then pool.

    Neighbouring source frames look alike, so frames are not independent. Blocks of
    ``block`` consecutive frames keep that dependence. Each recording keeps its own
    length so a long recording is not replaced by a short one.
    """
    means = np.empty(iterations, dtype=np.float64)
    for iteration in range(iterations):
        total = 0.0
        count = 0
        for values in series:
            size = len(values)
            if size == 0:
                continue
            width = min(block, size)
            starts = rng.integers(0, size - width + 1, size=math.ceil(size / width))
            picked = np.concatenate([values[start : start + width] for start in starts])[:size]
            total += float(picked.sum())
            count += size
        means[iteration] = total / count if count else math.nan
    return means


def interval(samples: np.ndarray) -> tuple[float, float]:
    """95 percent percentile interval."""
    return float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))


def _values(recording: Recording, method: str, field: str) -> np.ndarray:
    return np.asarray([getattr(item, field) for item in recording.frames(method)], dtype=np.float64)


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else math.nan


def _fmt(value: float | None, digits: int = 3) -> str:
    if value is None or math.isnan(value):
        return "—"
    return f"{value:.{digits}f}"


def _present_scores(frames: list[FrameScore], field: str) -> list[float]:
    values: list[float] = []
    for frame in frames:
        raw = getattr(frame, field)
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            continue
        value = float(raw)
        if math.isfinite(value):
            values.append(value)
    return values


def _recording_rows(
    recordings: list[Recording],
    rng: np.random.Generator,
    block: int = BLOCK_FRAMES,
) -> list[list[str]]:
    rows: list[list[str]] = []
    for recording in recordings:
        for method in METHOD_NAMES:
            frames = recording.frames(method)
            precision = _values(recording, method, "precision")
            low, high = interval(block_bootstrap_mean([precision], rng, block=block))
            ransac = [f.ransac_error_px for f in frames if f.ransac_error_px is not None]
            ok_rotation = [
                f.vo_rotation_error_deg for f in frames if f.vo_rotation_error_deg is not None
            ]
            translation = [
                f.vo_translation_error_m for f in frames if f.vo_translation_error_m is not None
            ]
            rows.append(
                [
                    recording.name,
                    method,
                    str(len(frames)),
                    csv_float(float(precision.mean())),
                    csv_float(low),
                    csv_float(high),
                    csv_float(_mean([float(f.selected_correct) for f in frames])),
                    csv_float(_mean([f.selected_precision for f in frames])),
                    csv_float(_mean([f.correct_retention for f in frames])),
                    csv_float(median_or_none(_present_scores(frames, "margin_correct"))),
                    csv_float(median_or_none(_present_scores(frames, "margin_wrong"))),
                    csv_float(median_or_none(ransac)),
                    csv_float(len(ok_rotation) / len(frames) if frames else 0.0),
                    csv_float(
                        median_or_none(
                            [
                                float(f.vo_inliers)
                                for f in frames
                                if f.vo_rotation_error_deg is not None
                            ]
                        )
                    ),
                    csv_float(
                        median_or_none(
                            _present_scores(
                                [f for f in frames if f.vo_rotation_error_deg is not None],
                                "vo_reprojection_px",
                            )
                        )
                    ),
                    csv_float(
                        median_or_none(
                            _present_scores(
                                [f for f in frames if f.vo_rotation_error_deg is not None],
                                "vo_depth_check_m",
                            )
                        )
                    ),
                    csv_float(median_or_none(ok_rotation)),
                    csv_float(
                        median_or_none(
                            _present_scores(
                                [f for f in frames if f.vo_rotation_error_deg is not None],
                                "vo_direction_error_deg",
                            )
                        )
                    ),
                    csv_float(median_or_none(translation)),
                    csv_float(float(np.median([f.runtime_ms for f in frames])) if frames else None),
                ]
            )
    return rows


_RECORDING_HEADER = [
    "recording",
    "method",
    "source_frames",
    "mean_precision",
    "precision_ci95_low",
    "precision_ci95_high",
    "mean_selected_correct",
    "mean_selected_precision",
    "mean_correct_retention",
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


def _bin_label(value: float) -> str:
    for label, low, high in MOTION_BINS:
        if low <= value < high:
            return label
    return MOTION_BINS[-1][0]


def _bin_rows(recordings: list[Recording]) -> list[list[str]]:
    """Scores per recording and real-rotation bin, so scene is held fixed inside a row."""
    rows: list[list[str]] = []
    for recording in recordings:
        for label, _, _ in MOTION_BINS:
            for method in METHOD_NAMES:
                frames = [
                    item
                    for item in recording.frames(method)
                    if _bin_label(recording.rotation_deg_per_frame[item.source_frame]) == label
                ]
                ok = [
                    f.vo_rotation_error_deg for f in frames if f.vo_rotation_error_deg is not None
                ]
                rows.append(
                    [
                        recording.name,
                        label,
                        method,
                        str(len(frames)),
                        csv_float(_mean([f.precision for f in frames]) if frames else None),
                        csv_float(
                            _mean([float(f.selected_correct) for f in frames]) if frames else None
                        ),
                        csv_float(len(ok) / len(frames) if frames else None),
                        csv_float(median_or_none(ok)),
                    ]
                )
    return rows


_BIN_HEADER = [
    "recording",
    "real_rotation_deg_per_frame",
    "method",
    "source_frames",
    "mean_precision",
    "mean_selected_correct",
    "vo_success_rate",
    "median_vo_rotation_error_deg",
]


def _frame_rows(recordings: list[Recording]) -> list[list[str]]:
    rows: list[list[str]] = []
    for recording in recordings:
        by_method = {
            method: {item.source_frame: item for item in recording.frames(method)}
            for method in METHOD_NAMES
        }
        for frame, rotation in recording.rotation_deg_per_frame.items():
            row = [
                recording.name,
                str(frame),
                f"{rotation:.6f}",
                f"{recording.sharpness[frame]:.3f}",
            ]
            for method in METHOD_NAMES:
                item = by_method[method][frame]
                row.extend(
                    [
                        f"{item.precision:.6f}",
                        str(item.selected_correct),
                        csv_float(item.vo_rotation_error_deg),
                    ]
                )
            rows.append(row)
    return rows


def _frame_header() -> list[str]:
    header = [
        "recording",
        "source_frame",
        "real_rotation_deg_per_frame",
        "sharpness_laplacian_var",
    ]
    for method in METHOD_NAMES:
        header.extend(
            [
                f"{method}_precision",
                f"{method}_selected_correct",
                f"{method}_vo_rotation_error_deg",
            ]
        )
    return header


def _write_csv(path: Path, header: list[str], rows: list[list[str]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------


def _svg_open(width: int, height: int, title: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="76" y="32" font-family="sans-serif" font-size="20" '
        f'font-weight="bold">{html.escape(title)}</text>',
    ]


def _legend(parts: list[str], x: int, y: int) -> None:
    for index, method in enumerate(METHOD_NAMES):
        px = x + index * 110
        parts.append(
            f'<rect x="{px}" y="{y - 10}" width="16" height="12" fill="{_color(method)}"/>'
        )
        parts.append(
            f'<text x="{px + 22}" y="{y}" font-family="sans-serif" font-size="14">'
            f"{method.upper()}</text>"
        )


def _color(method: str) -> str:
    return METHOD_COLORS[method]


def _group_captions(labels: list[str]) -> list[str]:
    """Shorten ``20260926_102608b`` to ``102608b`` when every suffix is unique."""
    shorts = [label.rsplit("_", 1)[-1] for label in labels]
    if len(set(shorts)) < len(shorts):
        return list(labels)
    return shorts


def _bar_tick(value: float, y_max: float) -> str:
    if y_max >= 100:
        return f"{value:.0f}"
    if y_max >= 1:
        return f"{value:.2f}"
    if y_max >= 0.01:
        return f"{value:.3f}"
    return f"{value:.4f}"


def _chart_max(values: dict[str, list[float]]) -> float:
    peak = 0.0
    for series in values.values():
        for value in series:
            if math.isfinite(value):
                peak = max(peak, value)
    if peak <= 0:
        return 1.0
    return peak * 1.1


def _pose_median(recording: Recording, method: str, field: str) -> float:
    """Median of ``field`` on frames that returned a pose. ``nan`` when none did."""
    values = _present_scores(
        [frame for frame in recording.frames(method) if frame.vo_rotation_error_deg is not None],
        field,
    )
    if not values:
        return math.nan
    return float(np.median(values))


def _write_bar_chart(
    path: Path,
    title: str,
    y_label: str,
    groups: list[str],
    values: dict[str, list[float]],
    error: dict[str, list[tuple[float, float]]] | None,
    y_max: float,
) -> None:
    captions = _group_captions(groups)
    left, top, right = 76, 64, 28
    # Wide enough that a short id at 12px, centered, does not meet its neighbor.
    group_w = 84.0
    plot_h = 320.0
    width = int(left + right + group_w * max(1, len(groups)))
    height = int(top + plot_h + 92)
    plot_w = width - left - right
    parts = _svg_open(width, height, title)
    for tick in range(6):
        value = y_max * tick / 5.0
        y = top + plot_h * (1.0 - tick / 5.0)
        parts.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_w}" y2="{y:.1f}" stroke="#e5e7eb"/>'
        )
        parts.append(
            f'<text x="{left - 10}" y="{y + 5:.1f}" text-anchor="end" font-family="sans-serif" '
            f'font-size="13">{_bar_tick(value, y_max)}</text>'
        )
    group_w = plot_w / max(1, len(groups))
    bar_w = group_w * 0.8 / len(METHOD_NAMES)
    for gi, _label in enumerate(groups):
        base = left + gi * group_w + group_w * 0.1
        for mi, method in enumerate(METHOD_NAMES):
            raw = values[method][gi]
            if not math.isfinite(raw):
                continue
            value = min(raw, y_max)
            bar_h = plot_h * value / y_max if y_max else 0.0
            x = base + mi * bar_w
            parts.append(
                f'<rect x="{x:.1f}" y="{top + plot_h - bar_h:.1f}" width="{bar_w - 2:.1f}" '
                f'height="{bar_h:.1f}" fill="{_color(method)}"/>'
            )
            if error is not None:
                low, high = error[method][gi]
                cx = x + (bar_w - 2) / 2
                y_low = top + plot_h * (1.0 - min(low, y_max) / y_max)
                y_high = top + plot_h * (1.0 - min(high, y_max) / y_max)
                parts.append(
                    f'<line x1="{cx:.1f}" y1="{y_low:.1f}" x2="{cx:.1f}" y2="{y_high:.1f}" '
                    'stroke="#111827" stroke-width="1.5"/>'
                )
        cx = left + (gi + 0.5) * group_w
        parts.append(
            f'<text x="{cx:.1f}" y="{top + plot_h + 20:.1f}" text-anchor="middle" '
            f'font-family="sans-serif" font-size="12">{html.escape(captions[gi])}</text>'
        )
    parts.append(
        f'<line x1="{left}" y1="{top + plot_h}" x2="{left + plot_w}" y2="{top + plot_h}" '
        'stroke="#111827"/>'
    )
    parts.append(
        f'<text x="18" y="{top + plot_h / 2:.1f}" text-anchor="middle" '
        f'transform="rotate(-90 18 {top + plot_h / 2:.1f})" font-family="sans-serif" '
        f'font-size="13">{html.escape(y_label)}</text>'
    )
    _legend(parts, left + 8, height - 28)
    parts.append("</svg>")
    path.write_text("\n".join(parts))


def _write_scatter(
    path: Path,
    recordings: list[Recording],
    title: str,
) -> None:
    width, height = 960, 520
    left, top, right, bottom = 76, 64, 28, 90
    plot_w = width - left - right
    plot_h = height - top - bottom
    x_min, x_max = -2.0, 1.0  # log10 of real deg per frame, from 0.01 to 10
    parts = _svg_open(width, height, title)
    for tick in range(6):
        y = top + plot_h * (1.0 - tick / 5.0)
        parts.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_w}" y2="{y:.1f}" stroke="#e5e7eb"/>'
        )
        parts.append(
            f'<text x="{left - 10}" y="{y + 5:.1f}" text-anchor="end" font-family="sans-serif" '
            f'font-size="13">{tick / 5.0:.1f}</text>'
        )
    for exponent in range(-2, 2):
        x = left + plot_w * (exponent - x_min) / (x_max - x_min)
        parts.append(
            f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{top + plot_h}" stroke="#e5e7eb"/>'
        )
        parts.append(
            f'<text x="{x:.1f}" y="{top + plot_h + 22}" text-anchor="middle" '
            f'font-family="sans-serif" font-size="13">{10.0**exponent:g}</text>'
        )
    for method in METHOD_NAMES:
        for recording in recordings:
            for item in recording.frames(method):
                rotation = recording.rotation_deg_per_frame[item.source_frame]
                exponent = math.log10(max(rotation, 0.01))
                x = left + plot_w * (exponent - x_min) / (x_max - x_min)
                y = top + plot_h * (1.0 - item.precision)
                parts.append(
                    f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.2" fill="{_color(method)}" '
                    'fill-opacity="0.45"/>'
                )
    parts.append(
        f'<text x="{left + plot_w / 2:.1f}" y="{height - 40}" text-anchor="middle" '
        'font-family="sans-serif" font-size="13">'
        "Real camera rotation between source frames (deg per frame, log scale)</text>"
    )
    parts.append(
        f'<text x="18" y="{top + plot_h / 2:.1f}" text-anchor="middle" '
        f'transform="rotate(-90 18 {top + plot_h / 2:.1f})" font-family="sans-serif" '
        'font-size="13">Correct-match fraction</text>'
    )
    _legend(parts, left + 8, height - 14)
    parts.append("</svg>")
    path.write_text("\n".join(parts))


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def _unreadable(recordings: list[Recording], method: str) -> bool:
    """True when selection leaves under one match per pair, so precision is noise."""
    kept = [float(f.selected_correct) for r in recordings for f in r.frames(method)]
    return bool(kept) and _mean(kept) < 1.0


def _correlation(xs: list[float], ys: list[float]) -> tuple[float, float]:
    if len(xs) < 3 or len(set(xs)) < 2 or len(set(ys)) < 2:
        return math.nan, math.nan
    result = spearmanr(xs, ys)
    return float(result.statistic), float(result.pvalue)


def _interval_sentence(block: int) -> str:
    draws = f"({BOOTSTRAP_ITERATIONS} draws, seed {SEED})."
    if block <= 1:
        return f"The interval resamples frames inside each recording {draws}"
    return f"The interval resamples blocks of {block} neighbouring frames {draws}"


def write_recordings_report(
    recordings: list[Recording],
    output_dir: Path,
    command: str,
    block: int = BLOCK_FRAMES,
    figures: bool = True,
) -> Path:
    """Write CSV tables, charts, and ``analysis.md`` for the cross-recording study.

    ``block`` is how many consecutive scored frames each resample keeps together.
    One means each scored frame is drawn on its own. That matches evenly spaced
    frames. The default keeps a run of neighbouring frames together, which is
    what a recording scored on every camera frame needs.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    recording_rows = _recording_rows(recordings, rng, block)
    _write_csv(output_dir / "recordings_summary.csv", _RECORDING_HEADER, recording_rows)
    _write_csv(output_dir / "by_real_rotation.csv", _BIN_HEADER, _bin_rows(recordings))
    _write_csv(output_dir / "per_source_frame.csv", _frame_header(), _frame_rows(recordings))

    if figures:
        names = [r.name for r in recordings]
        precision_values = {
            method: [float(_values(r, method, "precision").mean()) for r in recordings]
            for method in METHOD_NAMES
        }
        precision_error: dict[str, list[tuple[float, float]]] = {}
        for method in METHOD_NAMES:
            precision_error[method] = [
                interval(block_bootstrap_mean([_values(r, method, "precision")], rng, block=block))
                for r in recordings
            ]
        _write_bar_chart(
            output_dir / "precision_by_recording.svg",
            "Correct-match fraction per recording (95% block-bootstrap interval)",
            "Mean precision",
            names,
            precision_values,
            precision_error,
            1.0,
        )
        success_values = {
            method: [
                sum(1 for f in r.frames(method) if f.vo_rotation_error_deg is not None)
                / max(1, len(r.frames(method)))
                for r in recordings
            ]
            for method in METHOD_NAMES
        }
        _write_bar_chart(
            output_dir / "vo_success_by_recording.svg",
            "Two-frame VO success per recording",
            "Fraction of source frames with a pose",
            names,
            success_values,
            None,
            1.0,
        )
        selected_values = {
            method: [float(_values(r, method, "selected_precision").mean()) for r in recordings]
            for method in METHOD_NAMES
        }
        _write_bar_chart(
            output_dir / "selected_precision_by_recording.svg",
            "Precision of matches kept for VO, per recording",
            "Mean precision after Lowe 0.8 and RANSAC",
            names,
            selected_values,
            None,
            1.0,
        )
        rotation_values = {
            method: [_pose_median(r, method, "vo_rotation_error_deg") for r in recordings]
            for method in METHOD_NAMES
        }
        _write_bar_chart(
            output_dir / "vo_rotation_error_by_recording.svg",
            "Two-frame VO rotation error per recording",
            "Median |R_est − R| (deg), successful poses",
            names,
            rotation_values,
            None,
            _chart_max(rotation_values),
        )
        translation_values = {
            method: [_pose_median(r, method, "vo_translation_error_m") for r in recordings]
            for method in METHOD_NAMES
        }
        _write_bar_chart(
            output_dir / "vo_translation_error_by_recording.svg",
            "Two-frame VO translation error per recording",
            "Median ||t_est − t|| (m), successful poses",
            names,
            translation_values,
            None,
            _chart_max(translation_values),
        )
        _write_scatter(
            output_dir / "precision_vs_real_rotation.svg",
            recordings,
            "Precision versus how far the real camera rotated between frames",
        )

    table_lines = [
        "| recording | method | mean precision [95% CI] | selected correct "
        "| RANSAC err (px) | VO success | VO rot err (deg) | VO trans err (m) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in recording_rows:
        table_lines.append(
            f"| `{row[0]}` | {row[1].upper()} "
            f"| {_fmt(float(row[3]))} [{_fmt(float(row[4]))}, {_fmt(float(row[5]))}] "
            f"| {_fmt(float(row[6]), 1)} | {_fmt(_optional(row[11]))} "
            f"| {_fmt(float(row[12]))} | {_fmt(_optional(row[16]))} "
            f"| {_fmt(_optional(row[18]), 4)} |"
        )

    bin_lines = [
        "| recording | real rotation (deg/frame) | method | frames | mean precision "
        "| selected correct | VO success | VO rot err (deg) |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in _bin_rows(recordings):
        if int(row[3]) < 10:
            continue
        bin_lines.append(
            f"| `{row[0]}` | {row[1]} | {row[2].upper()} | {row[3]} | {_fmt(_optional(row[4]))} "
            f"| {_fmt(_optional(row[5]), 1)} | {_fmt(_optional(row[6]))} "
            f"| {_fmt(_optional(row[7]))} |"
        )

    paired_lines = [
        "| recording | pair | frames with both poses | first has lower rotation error |",
        "| --- | --- | ---: | ---: |",
    ]
    for r in recordings:
        for first, second in (("bfm", "orb"), ("sift", "bfm"), ("sift", "orb")):
            a = {f.source_frame: f.vo_rotation_error_deg for f in r.frames(first)}
            b = {f.source_frame: f.vo_rotation_error_deg for f in r.frames(second)}
            both = [
                (x, y)
                for frame in a
                if (x := a[frame]) is not None and (y := b.get(frame)) is not None
            ]
            if not both:
                continue
            wins = sum(1 for x, y in both if x < y)
            paired_lines.append(
                f"| `{r.name}` | {first.upper()} vs {second.upper()} | {len(both)} "
                f"| {wins / len(both):.2f} |"
            )

    correlation_lines = [
        "| recording | method | ρ(precision, real rot/frame) | ρ(precision, Laplacian var) |",
        "| --- | --- | ---: | ---: |",
    ]
    rotation_vs_texture: list[str] = []
    for r in recordings:
        rho_rt, _ = _correlation(
            list(r.rotation_deg_per_frame.values()),
            list(r.sharpness.values()),
        )
        rotation_vs_texture.append(f"`{r.name}` {_fmt(rho_rt, 2)}")
        for method in METHOD_NAMES:
            if _unreadable([r], method):
                continue
            items = r.frames(method)
            rotations = [r.rotation_deg_per_frame[f.source_frame] for f in items]
            texture = [r.sharpness[f.source_frame] for f in items]
            precisions = [f.precision for f in items]
            rho_r, _ = _correlation(rotations, precisions)
            rho_s, _ = _correlation(texture, precisions)
            correlation_lines.append(
                f"| `{r.name}` | {method.upper()} | {_fmt(rho_r, 2)} | {_fmt(rho_s, 2)} |"
            )

    lines = [
        "# Descriptor scores under one shared camera motion",
        "",
        "Every batch warps its source frames with one commanded motion (`xyz` 0.05 0.03 0.1 m,",
        "`rpy` 5 10 20 deg). Ground truth for each pair is the simulator's plane homography,",
        "never a descriptor. The commanded motion is the same for every recording.",
        "",
        "Reproduce:",
        "",
        "```bash",
        command,
        "```",
        "",
        "## Per-recording scores",
        "",
        "A match is correct at ≤ 3 px against the homography. Selection is Lowe 0.8 followed by",
        "RANSAC homography at 3 px. VO uses Lowe-ratio matches,",
        "source depth, EPnP-RANSAC at 2 px, then an iterative refine.",
        _interval_sentence(block),
        "",
        *table_lines,
        "",
        "## Inside each recording: does faster real motion hurt?",
        "",
        "Frames are binned by the real gyro rotation between that source frame and the next",
        "(30 Hz). Bins with fewer than 10 frames are omitted. HOG is omitted where selection",
        "keeps under one match per pair.",
        "",
        *bin_lines,
        "",
        "## Two-frame VO accuracy, frame by frame",
        "",
        "Both methods must return a pose on the same source frame. The last column is the",
        "share of those frames where the first method has the smaller rotation error.",
        "",
        *paired_lines,
        "",
        "## Rank correlation inside each recording (Spearman)",
        "",
        "Laplacian variance of the source image measures texture contrast; blur lowers it.",
        "Real rotation versus Laplacian variance per recording: "
        + ", ".join(rotation_vs_texture)
        + ".",
        "Neighbouring frames are correlated, so treat these as descriptive.",
        "",
        *correlation_lines,
        "",
        "## Figures and tables",
        "",
        f"- `{output_dir / 'precision_by_recording.svg'}`",
        f"- `{output_dir / 'selected_precision_by_recording.svg'}`",
        f"- `{output_dir / 'vo_success_by_recording.svg'}`",
        f"- `{output_dir / 'vo_rotation_error_by_recording.svg'}`",
        f"- `{output_dir / 'vo_translation_error_by_recording.svg'}`",
        f"- `{output_dir / 'precision_vs_real_rotation.svg'}`",
        f"- `{output_dir / 'recordings_summary.csv'}`",
        f"- `{output_dir / 'by_real_rotation.csv'}`",
        f"- `{output_dir / 'per_source_frame.csv'}` (one row per source frame, for new plots)",
        "",
        "## Limits",
        "",
        "- The commanded warp is the same everywhere, so this study cannot rank roll,",
        "  pitch, yaw, or translation. `python3 -m scripts.analysis.rgbd.method.axis_report`",
        "  does that with one-axis batches from",
        "  `python3 -m channels.rgbd.simulation.camera_motion`.",
        "- HOG keeps under one selected match per pair here, so its precision and VO rows are",
        "  noise from unselected matches. They are listed for completeness only.",
        "- Grass is a rigid plane. Wind-driven non-rigid motion is not simulated.",
        "- Real camera motion reaches the pair only through the source frame (blur, content).",
        "  The warp applied afterwards is identical, so real motion is not itself simulated.",
        "- The Laplacian variance differs between recordings by scene and exposure, so it is a",
        "  within-recording texture cue, not a cross-recording blur measure.",
        "- VO is two-view PnP with the planar source depth, not a trajectory, and has no IMU.",
        "",
    ]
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
                "recordings": [
                    {
                        "name": r.name,
                        "sim_dir": str(r.sim_dir),
                        "extract_dir": str(r.extract_dir),
                    }
                    for r in recordings
                ],
                "bootstrap": {
                    "block_frames": block,
                    "iterations": BOOTSTRAP_ITERATIONS,
                    "seed": SEED,
                },
            },
            indent=2,
        )
        + "\n"
    )
    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def discover(batches: Path, extracts: Path) -> list[tuple[Path, Path]]:
    """Pair each batch with the bag extract beside it.

    A batch is any subfolder with a ground-truth file, named ``sim_<bag>`` (imported
    batches) or ``<bag>`` (batches generated locally by
    ``python -m channels.rgbd.simulation.camera_motion --combined``).
    """
    pairs: list[tuple[Path, Path]] = []
    if not batches.is_dir():
        raise FeatureError(f"batch folder not found: {batches}")
    candidates = [path for path in batches.iterdir() if path.is_dir()]
    # A locally generated batch sits one level down: <bag>/<motion>/.
    candidates.extend(
        nested
        for path in candidates
        if not (path / "simulation_ground_truth.json").is_file()
        for nested in path.iterdir()
        if nested.is_dir()
    )
    for sim_dir in sorted(candidates):
        if not (sim_dir / "simulation_ground_truth.json").is_file():
            continue
        extract = extracts / sim_dir.name.removeprefix("sim_")
        if not extract.is_dir():
            raise FeatureError(
                f"no extract for {sim_dir.name}: expected {extract} "
                f"(python -m extract data/{extract.name}.db3 --output {extract})"
            )
        pairs.append((sim_dir, extract))
    if not pairs:
        raise FeatureError(f"no batches under {batches}")
    return pairs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare scored simulator batches by real camera transport."
    )
    parser.add_argument(
        "batches",
        type=Path,
        help="Folder holding one scored batch directory per bag "
        "(scores read from <batch>/features/simulator/results.csv)",
    )
    parser.add_argument(
        "--extracts",
        type=Path,
        default=_REPO / "out" / "extract",
        help="Folder holding <bag> extracts (default: out/extract in the repo; "
        "pass dataset to read older extracts)",
    )
    parser.add_argument("--output", type=Path, required=True, help="Output folder")
    namespace = parser.parse_args(sys.argv[1:] if argv is None else argv)
    batches = namespace.batches
    extracts = namespace.extracts
    output = namespace.output
    if not isinstance(batches, Path) or not isinstance(extracts, Path):
        raise FeatureError("invalid arguments")
    if not isinstance(output, Path):
        raise FeatureError("invalid arguments")
    try:
        recordings = [load_recording(sim, extract) for sim, extract in discover(batches, extracts)]
    except FeatureError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    command = (
        "python3 -m scripts.analysis.rgbd.method.recording_report "
        f"{batches} --extracts {extracts} --output {output}"
    )
    report = write_recordings_report(recordings, output, command)
    print(f"analysis: {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
