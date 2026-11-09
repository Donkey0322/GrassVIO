"""Regenerate the real-wind per-point scores from the review table.

The tracker is ``follow_corners`` on the frames that cover every reviewed
pair, starting at the reviewed ``track_start``. Scores use the same
``score_landmarks`` call as the earlier local checks. Point selection comes
from ``wind_point_review.csv``.
"""

from __future__ import annotations

import csv
import math
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np

from simulate.camera import COLOR

from .depth_align import align_depth_to_color
from .errors import FeatureError
from .extracts import ensure_extract
from .follow import follow_corners
from .loop_vo import color_motion, load_recording_imu
from .recording_score import MAX_DEPTH_GAP_NS, nearest_stamp
from .reliability import NEIGHBORHOOD_PX, PredictedMotion, Sighting, fused_score, score_landmarks
from .vo import DEPTH_UNIT_M, bilinear_depth

_FIELDS = (
    "point_id",
    "corner_index",
    "pipeline",
    "source_image_frame",
    "target_image_frame",
    "source_frame",
    "target_frame",
    "residual_px",
    "residual_only",
    "reliability_time_neutral",
    "reliability",
    "source_depth_m",
)


def ensure_real_scores(
    review_path: Path,
    source_root: Path,
    data_root: Path,
    real_wind: Path,
) -> dict[str, Path]:
    """Write ``<real_wind>/<recording>/scores.csv`` when a reviewed recording has none."""
    rows = _review_rows(review_path)
    written: dict[str, Path] = {}
    for recording, points in _by_recording(rows).items():
        path = real_wind / recording / "scores.csv"
        written[recording] = path
        if path.is_file():
            continue
        starts = [point.track_start for point in points if point.track_start is not None]
        first = min(starts)
        last = max(point.target_frame for point in points)
        if last <= first:
            raise FeatureError(
                f"{review_path}: {recording} track_start {first} is not before "
                f"target frame {last}."
            )
        dataset = ensure_extract(recording, source_root, data_root)
        write_scores(dataset, points, first, last, path)
    return written


def write_scores(
    dataset: Path,
    points: Sequence[ReviewedPoint],
    first: int,
    last: int,
    path: Path,
) -> None:
    """Score reviewed corners on frames ``first`` through ``last``."""
    grays, stamps = _frames(dataset, first, last)
    imu = load_recording_imu(dataset)
    if imu is None:
        raise FeatureError(f"{dataset} needs both gyro.csv and accel.csv.")
    motions: dict[int, PredictedMotion] = {}
    for seq in range(len(grays) - 1):
        motion = color_motion(imu[0], imu[1], stamps[seq], stamps[seq + 1])
        if motion is None:
            raise FeatureError(
                f"{dataset} has no IMU motion from frame {first + seq} to {first + seq + 1}."
            )
        motions[seq] = motion
    measured = _with_depth(follow_corners(grays), _depths(dataset, stamps))
    scored = {(row.track_id, row.frame): row for row in score_landmarks(
        measured, motions, COLOR.matrix(), NEIGHBORHOOD_PX
    )}
    depth_of = {(item.track_id, item.frame): item.depth_m for item in measured}
    rows: list[dict[str, str]] = []
    seen: set[tuple[str, int, int, int]] = set()
    for point in points:
        if point.target_frame != point.source_frame + 1:
            raise FeatureError(
                f"{point.recording} {point.point_id} pair {point.source_frame}->"
                f"{point.target_frame} is not one frame. The scorer follows adjacent frames."
            )
        if point.corner_index is None or point.track_start is None:
            continue
        if not first <= point.source_frame <= last:
            continue
        key = (point.point_id, point.corner_index, point.source_frame, point.target_frame)
        if key in seen:
            continue
        seen.add(key)
        seq = point.source_frame - first
        score = scored.get((point.corner_index, seq + 1))
        if score is None:
            continue
        neutral = fused_score(
            score.spatial,
            score.deformation,
            1.0,
            score.persistence,
            score.depth,
            score.appearance,
        )
        depth = depth_of.get((point.corner_index, seq))
        rows.append(
            {
                "point_id": point.point_id,
                "corner_index": str(point.corner_index),
                "pipeline": "automatic",
                "source_image_frame": str(point.source_frame),
                "target_image_frame": str(point.target_frame),
                "source_frame": str(point.source_frame),
                "target_frame": str(point.target_frame),
                "residual_px": "" if score.residual_px is None else f"{score.residual_px:.3f}",
                "residual_only": ""
                if score.residual_only is None
                else f"{score.residual_only:.6f}",
                "reliability_time_neutral": f"{neutral:.6f}",
                "reliability": f"{score.reliability:.6f}",
                "source_depth_m": "" if depth is None else f"{depth:.4f}",
            }
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(_FIELDS)
        for row in rows:
            writer.writerow([row[name] for name in _FIELDS])


def regression_note(fresh_root: Path, reference_root: Path) -> str:
    """Compare regenerated L03 and static scores with the earlier local tables."""
    pairs = (
        (
            "20261106_084741",
            fresh_root / "20261106_084741" / "scores.csv",
            reference_root / "084741" / "tracking_check" / "scores.csv",
        ),
        (
            "20261106_084852",
            fresh_root / "20261106_084852" / "scores.csv",
            reference_root / "084852" / "g01_check" / "scores.csv",
        ),
    )
    notes: list[str] = []
    for recording, fresh, reference in pairs:
        if not reference.is_file():
            notes.append(f"{recording}: no earlier scores at {reference}.")
            continue
        if not fresh.is_file():
            notes.append(f"{recording}: regenerated scores are missing at {fresh}.")
            continue
        notes.append(_compare(recording, fresh, reference))
    return " ".join(notes)


class ReviewedPoint:
    def __init__(
        self,
        recording: str,
        point_id: str,
        source_frame: int,
        target_frame: int,
        corner_index: int | None,
        track_start: int | None,
    ) -> None:
        self.recording = recording
        self.point_id = point_id
        self.source_frame = source_frame
        self.target_frame = target_frame
        self.corner_index = corner_index
        self.track_start = track_start


def _review_rows(path: Path) -> list[ReviewedPoint]:
    if not path.is_file():
        raise FeatureError(f"review table not found: {path}")
    rows: list[ReviewedPoint] = []
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = (
            "recording",
            "source_frame",
            "target_frame",
            "point_id",
            "corner_index",
            "track_start",
        )
        missing = [name for name in required if name not in (reader.fieldnames or [])]
        if missing:
            raise FeatureError(f"{path} is missing columns: {', '.join(missing)}")
        for line, row in enumerate(reader, start=2):
            recording = (row.get("recording") or "").strip()
            point = (row.get("point_id") or "").strip()
            if not recording or not point:
                raise FeatureError(f"{path}:{line} needs a recording and a point_id.")
            source = _optional_int(path, line, "source_frame", row.get("source_frame") or "")
            target = _optional_int(path, line, "target_frame", row.get("target_frame") or "")
            if source is None or target is None:
                continue
            rows.append(
                ReviewedPoint(
                    recording,
                    point,
                    source,
                    target,
                    _optional_int(path, line, "corner_index", row.get("corner_index") or ""),
                    _optional_int(path, line, "track_start", row.get("track_start") or ""),
                )
            )
    if not rows:
        raise FeatureError(f"{path} has no reviewed point rows.")
    return rows


def _by_recording(rows: Sequence[ReviewedPoint]) -> dict[str, list[ReviewedPoint]]:
    grouped: dict[str, list[ReviewedPoint]] = {}
    for row in rows:
        if row.corner_index is None or row.track_start is None:
            continue
        grouped.setdefault(row.recording, []).append(row)
    if not grouped:
        raise FeatureError("The review table has no point with a corner index and track start.")
    return grouped


def _optional_int(path: Path, line: int, name: str, text: str) -> int | None:
    if not text.strip():
        return None
    try:
        return int(text)
    except ValueError as exc:
        raise FeatureError(f"{path}:{line} {name} {text!r} is not an integer.") from exc


def _frames(dataset: Path, first: int, last: int) -> tuple[list[np.ndarray], list[int]]:
    table = {
        int(row["index"]): row
        for row in csv.DictReader((dataset / "rgb_timestamps.csv").open(newline=""))
    }
    grays: list[np.ndarray] = []
    stamps: list[int] = []
    for frame in range(first, last + 1):
        row = table.get(frame)
        if row is None:
            raise FeatureError(f"{dataset} has no RGB frame {frame}.")
        image = cv2.imread(str(dataset / "rgb" / row["filename"]), cv2.IMREAD_COLOR)
        if image is None:
            raise FeatureError(f"Cannot read {dataset / 'rgb' / row['filename']}.")
        grays.append(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
        stamps.append(int(row["global_timestamp_ns"]))
    return grays, stamps


def _depths(dataset: Path, stamps: Sequence[int]) -> list[np.ndarray | None]:
    depth_rows = list(csv.DictReader((dataset / "depth_timestamps.csv").open(newline="")))
    depth_stamps = [int(row["global_timestamp_ns"]) for row in depth_rows]
    images: list[np.ndarray | None] = []
    for stamp in stamps:
        match = nearest_stamp(depth_stamps, stamp, MAX_DEPTH_GAP_NS)
        if match is None:
            images.append(None)
            continue
        raw = cv2.imread(
            str(dataset / "depth" / depth_rows[match]["filename"]), cv2.IMREAD_UNCHANGED
        )
        if raw is None:
            raise FeatureError(f"Cannot read depth {depth_rows[match]['filename']}.")
        images.append(align_depth_to_color(raw).astype(np.float64) * DEPTH_UNIT_M)
    return images


def _with_depth(
    sightings: Sequence[Sighting], depths: Sequence[np.ndarray | None]
) -> tuple[Sighting, ...]:
    measured: list[Sighting] = []
    for sighting in sightings:
        image = depths[sighting.frame]
        depth_m = None
        if image is not None:
            sample = float(bilinear_depth(image, np.array([[sighting.x, sighting.y]]))[0])
            if math.isfinite(sample) and sample > 0:
                depth_m = sample
        measured.append(
            Sighting(sighting.track_id, sighting.frame, sighting.x, sighting.y, depth_m)
        )
    return tuple(measured)


def _compare(recording: str, fresh: Path, reference: Path) -> str:
    new_rows = _index_scores(fresh)
    old_rows = _index_scores(reference)
    shared = [key for key in old_rows if key in new_rows and _kept(old_rows[key])]
    if not shared:
        return f"{recording}: the earlier table and the regenerated scores share no scored points."
    worst = 0.0
    for key in shared:
        for field in ("residual_px", "residual_only", "reliability_time_neutral", "reliability"):
            old = _float(old_rows[key].get(field, ""))
            new = _float(new_rows[key].get(field, ""))
            if old is None or new is None:
                continue
            worst = max(worst, abs(old - new))
    moving = [
        key for key in shared if key[0] == "L03" or old_rows[key].get("role") == "moving_leaf"
    ]
    return (
        f"{recording}: {len(shared)} shared scored points, {len(moving)} moving, "
        f"largest absolute score difference {worst:.6f}."
    )


def _kept(row: dict[str, str]) -> bool:
    return bool(row.get("residual_only", "").strip()) and bool(row.get("residual_px", "").strip())


def _index_scores(path: Path) -> dict[tuple[str, int, int, int], dict[str, str]]:
    found: dict[tuple[str, int, int, int], dict[str, str]] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("pipeline", "automatic") != "automatic":
                continue
            source = row.get("source_image_frame") or row.get("source_frame") or ""
            target = row.get("target_image_frame") or row.get("target_frame") or ""
            corner = row.get("corner_index", "")
            if not (source and target and corner and row.get("point_id")):
                continue
            found[(row["point_id"], int(corner), int(source), int(target))] = row
    return found


def _float(text: str) -> float | None:
    text = text.strip()
    return float(text) if text else None
