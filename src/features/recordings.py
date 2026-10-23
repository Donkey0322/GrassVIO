"""Compare feature methods across recordings warped with one shared motion.

Every batch warps one real recording with the same commanded motion, so
the commanded motion cannot separate one batch from another. What does differ is
how the real camera moved while the source frames were recorded. That motion
comes from the original rosbag gyro, aligned with ``global_timestamp_ns``.

This module joins three things per source frame: the real camera rotation
between that frame and the next, the sharpness of the source image, and every
method's score from ``python -m features.simulator``. It then asks which real
camera transport makes the descriptors and two-frame odometry worse.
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

from .consistency import median_or_none
from .errors import FeatureError
from .registry import METHOD_COLORS, METHOD_NAMES
from .score import csv_float

# A recording whose 95th-percentile gyro rate stays below this is a still camera.
# The recordings here split cleanly: about 4-5 deg/s versus 17-37 deg/s.
MOVING_GYRO_P95_DEG_S = 10.0

# Real inter-frame rotation bins, in degrees per frame (30 Hz).
MOTION_BINS: tuple[tuple[str, float, float], ...] = (
    ("<0.1", 0.0, 0.1),
    ("0.1-0.3", 0.1, 0.3),
    ("0.3-1", 0.3, 1.0),
    (">=1", 1.0, math.inf),
)

BLOCK_FRAMES = 30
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
    ransac_error_px: float | None
    vo_inliers: int
    vo_rotation_error_deg: float | None
    vo_direction_error_deg: float | None
    vo_translation_error_m: float | None


@dataclass(frozen=True)
class Recording:
    name: str
    sim_dir: Path
    extract_dir: Path
    camera_motion: str
    duration_s: float
    gyro_median_deg_s: float
    gyro_p95_deg_s: float
    accel_std_ms2: float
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
        raise FeatureError(f"no simulator results: {results} (run features.simulator first)")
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
    _, accel_a = _read_vectors(
        extract_dir / "accel.csv",
        ("linear_acceleration_x", "linear_acceleration_y", "linear_acceleration_z"),
    )
    rate = np.degrees(np.linalg.norm(gyro_w, axis=1))
    accel_norm = np.linalg.norm(accel_a, axis=1)
    rotation = _rotation_between_frames([stamps[frame] for frame in frames], gyro_t, gyro_w)
    rotation_by_frame = dict(zip(frames, (float(value) for value in rotation), strict=True))
    sharpness = {frame: _sharpness(source_images[frame]) for frame in frames}
    p95 = float(np.percentile(rate, 95))
    return Recording(
        name=sim_dir.name.removeprefix("sim_"),
        sim_dir=sim_dir,
        extract_dir=extract_dir,
        camera_motion="moving" if p95 > MOVING_GYRO_P95_DEG_S else "still",
        duration_s=float(stamps[-1] - stamps[0]) / 1e9,
        gyro_median_deg_s=float(np.median(rate)),
        gyro_p95_deg_s=p95,
        accel_std_ms2=float(np.std(accel_norm)),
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
                    ransac_error_px=_optional(row.get("ransac_error_px")),
                    vo_inliers=int(row.get("vo_inliers") or 0),
                    vo_rotation_error_deg=_optional(row.get("vo_rotation_error_deg")),
                    vo_direction_error_deg=_optional(row.get("vo_direction_error_deg")),
                    vo_translation_error_m=_optional(row.get("vo_translation_error_m")),
                )
            )
    return scores, images


def _optional(text: str | None) -> float | None:
    return None if text is None or text == "" else float(text)


def _read_stamps(path: Path) -> list[int]:
    if not path.is_file():
        raise FeatureError(f"missing RGB table: {path} (run extract_bag first)")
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


def _group_difference(
    moving: list[Recording],
    still: list[Recording],
    method: str,
    field: str,
    rng: np.random.Generator,
    block: int = BLOCK_FRAMES,
) -> tuple[float, float, float] | None:
    if not moving or not still:
        return None
    draws_a = block_bootstrap_mean([_values(r, method, field) for r in moving], rng, block=block)
    draws_b = block_bootstrap_mean([_values(r, method, field) for r in still], rng, block=block)
    delta = draws_a - draws_b
    low, high = interval(delta)
    observed = float(
        np.mean(np.concatenate([_values(r, method, field) for r in moving]))
        - np.mean(np.concatenate([_values(r, method, field) for r in still]))
    )
    return observed, low, high


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else math.nan


def _fmt(value: float | None, digits: int = 3) -> str:
    if value is None or math.isnan(value):
        return "—"
    return f"{value:.{digits}f}"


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
                    recording.camera_motion,
                    method,
                    str(len(frames)),
                    csv_float(float(precision.mean())),
                    csv_float(low),
                    csv_float(high),
                    csv_float(_mean([float(f.selected_correct) for f in frames])),
                    csv_float(_mean([f.selected_precision for f in frames])),
                    csv_float(median_or_none(ransac)),
                    csv_float(len(ok_rotation) / len(frames) if frames else 0.0),
                    csv_float(median_or_none(ok_rotation)),
                    csv_float(median_or_none(translation)),
                ]
            )
    return rows


_RECORDING_HEADER = [
    "recording",
    "camera_motion",
    "method",
    "source_frames",
    "mean_precision",
    "precision_ci95_low",
    "precision_ci95_high",
    "mean_selected_correct",
    "mean_selected_precision",
    "median_ransac_error_px",
    "vo_success_rate",
    "median_vo_rotation_error_deg",
    "median_vo_translation_error_m",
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
                recording.camera_motion,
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
        "camera_motion",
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


def _group_captions(labels: list[str]) -> list[tuple[str, str]]:
    """``20260926_102608b (still)`` becomes ``(102608b, still)``.

    The full recording name is wider than one bar group, so the chart uses the
    unique suffix. If two suffixes collide, the full name is kept.
    """
    parsed: list[tuple[str, str]] = []
    for label in labels:
        name, separator, rest = label.partition(" (")
        motion = rest[:-1] if separator and rest.endswith(")") else ""
        parsed.append((name, motion))
    shorts = [name.rsplit("_", 1)[-1] for name, _motion in parsed]
    if len(set(shorts)) < len(shorts):
        shorts = [name for name, _motion in parsed]
    return [(short, motion) for short, (_name, motion) in zip(shorts, parsed, strict=True)]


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
            f'font-size="13">{value:.2f}</text>'
        )
    group_w = plot_w / max(1, len(groups))
    bar_w = group_w * 0.8 / len(METHOD_NAMES)
    for gi, _label in enumerate(groups):
        base = left + gi * group_w + group_w * 0.1
        for mi, method in enumerate(METHOD_NAMES):
            value = min(values[method][gi], y_max)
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
        short, motion = captions[gi]
        cx = left + (gi + 0.5) * group_w
        parts.append(
            f'<text x="{cx:.1f}" y="{top + plot_h + 20:.1f}" text-anchor="middle" '
            f'font-family="sans-serif" font-size="12">{html.escape(short)}</text>'
        )
        if motion:
            parts.append(
                f'<text x="{cx:.1f}" y="{top + plot_h + 36:.1f}" text-anchor="middle" '
                f'font-family="sans-serif" font-size="11" fill="#57534e">'
                f"{html.escape(motion)}</text>"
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

    names = [f"{r.name} ({r.camera_motion})" for r in recordings]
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
    _write_scatter(
        output_dir / "precision_vs_real_rotation.svg",
        recordings,
        "Precision versus how far the real camera rotated between frames",
    )

    moving = [r for r in recordings if r.camera_motion == "moving"]
    still = [r for r in recordings if r.camera_motion == "still"]

    transport_lines = [
        "| recording | camera | frames | duration (s) | gyro median (deg/s) "
        "| gyro p95 (deg/s) | accel std (m/s²) | real rot/frame median (deg) "
        "| Laplacian variance median |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in recordings:
        transport_lines.append(
            f"| `{r.name}` | {r.camera_motion} | {len(set(f.source_frame for f in r.scores))} "
            f"| {r.duration_s:.1f} | {r.gyro_median_deg_s:.1f} | {r.gyro_p95_deg_s:.1f} "
            f"| {r.accel_std_ms2:.2f} "
            f"| {_fmt(float(np.median(list(r.rotation_deg_per_frame.values()))))} "
            f"| {float(np.median(list(r.sharpness.values()))):.0f} |"
        )

    table_lines = [
        "| recording | camera | method | mean precision [95% CI] | selected correct "
        "| RANSAC err (px) | VO success | VO rot err (deg) | VO trans err (m) |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in recording_rows:
        table_lines.append(
            f"| `{row[0]}` | {row[1]} | {row[2].upper()} "
            f"| {_fmt(float(row[4]))} [{_fmt(float(row[5]))}, {_fmt(float(row[6]))}] "
            f"| {_fmt(float(row[7]), 1)} | {_fmt(_optional(row[9]))} "
            f"| {_fmt(float(row[10]))} | {_fmt(_optional(row[11]))} "
            f"| {_fmt(_optional(row[12]), 4)} |"
        )

    contrast_lines = [
        "| method | metric | moving | still | moving − still [95% CI] |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    verdicts: list[str] = []
    for method in METHOD_NAMES:
        for field, label in (
            ("precision", "precision"),
            ("selected_correct", "selected correct / pair"),
        ):
            diff = _group_difference(moving, still, method, field, rng, block)
            if diff is None:
                continue
            observed, low, high = diff
            m_mean = float(np.mean(np.concatenate([_values(r, method, field) for r in moving])))
            s_mean = float(np.mean(np.concatenate([_values(r, method, field) for r in still])))
            digits = 3 if field == "precision" else 1
            contrast_lines.append(
                f"| {method.upper()} | {label} | {m_mean:.{digits}f} | {s_mean:.{digits}f} "
                f"| {observed:+.{digits}f} [{low:+.{digits}f}, {high:+.{digits}f}] |"
            )
            if field == "precision":
                if _unreadable(moving + still, method):
                    verdicts.append(
                        f"{method.upper()} cannot be read (under one selected match per pair)"
                    )
                elif high < 0:
                    verdicts.append(f"{method.upper()} scores lower on the moving recordings")
                elif low > 0:
                    verdicts.append(f"{method.upper()} scores higher on the moving recordings")
                else:
                    verdicts.append(f"{method.upper()} shows no separable difference")
        success_m = _mean(
            [
                1.0 if f.vo_rotation_error_deg is not None else 0.0
                for r in moving
                for f in r.frames(method)
            ]
        )
        success_s = _mean(
            [
                1.0 if f.vo_rotation_error_deg is not None else 0.0
                for r in still
                for f in r.frames(method)
            ]
        )
        contrast_lines.append(
            f"| {method.upper()} | VO success | {success_m:.3f} | {success_s:.3f} "
            f"| {success_m - success_s:+.3f} |"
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
        "# Which real camera transport is harder for the descriptors?",
        "",
        "Every batch warps its source frames with one commanded motion (`xyz` 0.05 0.03 0.1 m,",
        "`rpy` 5 10 20 deg). Ground truth for each pair is the simulator's plane homography,",
        "never a descriptor. Because the commanded motion is identical, the four batches differ",
        "only in what the real camera was doing when the source frames were recorded.",
        "",
        "Reproduce:",
        "",
        "```bash",
        command,
        "```",
        "",
        "## Real camera transport per recording",
        "",
        "Gyro comes from the original bag and is aligned on `global_timestamp_ns`. A recording is",
        f"called `moving` when its gyro 95th percentile exceeds {MOVING_GYRO_P95_DEG_S:g} deg/s.",
        "The gap in this data is large (4–5 versus 17–37 deg/s), so the label does not depend on",
        "that exact cutoff.",
        "",
        *transport_lines,
        "",
        "## Per-recording scores",
        "",
        "A match is correct at ≤ 3 px against the homography. Selection is Lowe 0.8 followed by",
        "RANSAC homography at 3 px. VO follows Jinming's rgbd_odometry: Lowe-ratio matches,",
        "source depth, EPnP-RANSAC at 2 px, then an iterative refine.",
        _interval_sentence(block),
        "",
        *table_lines,
        "",
        "## Moving versus still camera",
        "",
        f"Moving: {', '.join(f'`{r.name}`' for r in moving) or 'none'}. "
        f"Still: {', '.join(f'`{r.name}`' for r in still) or 'none'}.",
        "",
        *contrast_lines,
        "",
    ]
    if verdicts:
        lines.extend(["Reading the precision intervals: " + "; ".join(verdicts) + ".", ""])
    lines.extend(
        [
            "## Inside each recording: does faster real motion hurt?",
            "",
            "The moving-versus-still gap above compares different takes, so scene and camera",
            "motion are tangled. Inside one recording the scene is the same lawn, so this is the",
            "cleaner test. Frames are binned by the real gyro rotation between that source frame",
            "and the next (30 Hz). Bins with fewer than 10 frames are omitted. HOG is omitted",
            "where selection keeps under one match per pair.",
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
            f"- `{output_dir / 'vo_success_by_recording.svg'}`",
            f"- `{output_dir / 'precision_vs_real_rotation.svg'}`",
            f"- `{output_dir / 'recordings_summary.csv'}`",
            f"- `{output_dir / 'by_real_rotation.csv'}`",
            f"- `{output_dir / 'per_source_frame.csv'}` (one row per source frame, for new plots)",
            "",
            "## Limits",
            "",
            "- Only two recordings per camera class. The interval resamples frames inside a",
            "  recording, so it does not capture recording-to-recording scene differences.",
            "  Scene content is confounded with camera motion here: the moving recordings are",
            "  different takes, not the same lawn filmed two ways.",
            "- The commanded warp is the same everywhere, so this study cannot rank roll,",
            "  pitch, yaw, or translation. `python3 -m features.transport` does that with",
            "  one-axis batches from `python3 -m simulate.sweep`.",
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
    )
    report = output_dir / "analysis.md"
    report.write_text("\n".join(lines))
    (output_dir / "run.json").write_text(
        json.dumps(
            {
                "command": command,
                "recordings": [
                    {
                        "name": r.name,
                        "camera_motion": r.camera_motion,
                        "sim_dir": str(r.sim_dir),
                        "extract_dir": str(r.extract_dir),
                    }
                    for r in recordings
                ],
                "moving_gyro_p95_deg_s": MOVING_GYRO_P95_DEG_S,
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
    batches) or ``<bag>`` (batches generated locally by ``simulate.sweep --combined``).
    """
    pairs: list[tuple[Path, Path]] = []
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
                f"(python3 -m extract_bag data/{extract.name}.db3)"
            )
        pairs.append((sim_dir, extract))
    if not pairs:
        raise FeatureError(f"no batches under {batches}")
    return pairs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare scored simulator batches by real camera transport."
    )
    parser.add_argument("batches", type=Path, help="Folder holding one batch directory per bag")
    parser.add_argument(
        "--extracts", type=Path, default=Path("dataset"), help="Folder holding <bag> extracts"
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
    command = f"python3 -m features.recordings {batches} --extracts {extracts} --output {output}"
    report = write_recordings_report(recordings, output, command)
    print(f"analysis: {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
