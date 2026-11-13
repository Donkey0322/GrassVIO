"""Score tracked points in one extracted recording.

Corners are followed from frame to frame. The IMU predicts where a static
point would land, in the color camera frame. ``score_landmarks`` then reports
both the raw residual and the fused reliability. ``--preprocess clahe`` changes
the images optical flow sees. Saved depth is the unaligned depth camera, so
this loader aligns it onto the color camera once before sampling.
"""

# imread is not fully typed in the OpenCV stubs.
# pyright: reportUnknownMemberType=false

from __future__ import annotations

import argparse
import bisect
import csv
import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from imu.calibration import motion_imu_to_color
from imu.io import load_imu_csv
from imu.registry import imu_motion_method

from .depth_align import depth_meters_on_color
from .errors import FeatureError
from .follow import (
    CLAHE_CLIP_LIMIT,
    CLAHE_TILE_GRID_SIZE,
    PREPROCESS_MODES,
    follow_corners,
    normalize_preprocess,
)
from .reliability import LandmarkReliability, PredictedMotion, Sighting, score_landmarks
from .vo import DEPTH_UNIT_M, bilinear_depth

MAX_DEPTH_GAP_NS = 40_000_000
_SUMMARY_FIELDS = (
    "frames",
    "tracks",
    "scored",
    "median_rotation_deg",
    "median_translation_m",
    "median_residual_px",
    "median_neighborhood_px",
    "median_residual_only",
    "median_reliability",
    "low_reliability_fraction",
    "preprocess",
    "clahe_clip_limit",
    "clahe_tile_grid",
)


@dataclass(frozen=True)
class FrameRow:
    index: int
    filename: str
    global_timestamp_ns: int


@dataclass(frozen=True)
class RecordingSummary:
    frames: int
    tracks: int
    scored: int
    median_rotation_deg: float
    median_translation_m: float
    median_residual_px: float | None
    median_neighborhood_px: float | None
    median_residual_only: float | None
    median_reliability: float | None
    low_reliability_fraction: float | None
    preprocess: str = "none"
    clahe_clip_limit: float | None = None
    clahe_tile: tuple[int, int] | None = None

    def text(self) -> str:
        def number(value: float | None, digits: int = 3) -> str:
            return "none" if value is None else f"{value:.{digits}f}"

        return "\n".join(
            [
                f"frames: {self.frames}",
                f"tracks: {self.tracks}",
                f"scored: {self.scored}",
                f"median rotation: {self.median_rotation_deg:.3f} deg",
                f"median translation: {self.median_translation_m:.4f} m",
                f"median residual: {number(self.median_residual_px, 2)} px",
                f"median neighborhood spread: {number(self.median_neighborhood_px, 2)} px",
                f"median residual-only score: {number(self.median_residual_only)}",
                f"median reliability: {number(self.median_reliability)}",
                f"fraction below 0.5: {number(self.low_reliability_fraction)}",
                f"preprocess: {self.preprocess}",
                *_clahe_lines(self),
            ]
        )


def nearest_stamp(stamps: Sequence[int], stamp: int, max_gap_ns: int) -> int | None:
    """Index of the closest stamp, or None when every stamp is farther than ``max_gap_ns``."""
    if max_gap_ns < 0:
        raise ValueError("max_gap_ns must be >= 0")
    if not stamps:
        return None
    index = bisect.bisect_left(stamps, stamp)
    choices = [item for item in (index - 1, index) if 0 <= item < len(stamps)]
    best = min(choices, key=lambda item: abs(stamps[item] - stamp))
    if abs(stamps[best] - stamp) > max_gap_ns:
        return None
    return best


def score_tracked_frames(
    grays: Sequence[np.ndarray],
    depths: Sequence[np.ndarray | None],
    motions: Mapping[int, PredictedMotion],
    camera_matrix: np.ndarray,
    *,
    preprocess: str = "none",
) -> tuple[tuple[Sighting, ...], tuple[LandmarkReliability, ...]]:
    """Follow corners through ``grays`` and score them with the given motions.

    ``depths[i]`` is color-camera depth in meters for ``grays[i]``, or None
    when that frame has no usable depth. ``motions`` is keyed by the source
    frame. ``preprocess`` is forwarded to ``follow_corners``.
    """
    if len(grays) != len(depths):
        raise ValueError("each grayscale frame needs one depth entry")
    if len(grays) < 2:
        raise ValueError("scoring tracks needs at least two frames")
    mode = normalize_preprocess(preprocess)
    sightings = _with_depth(follow_corners(grays, preprocess=mode), depths)
    present = {sighting.frame for sighting in sightings}
    last = 0
    while last in present:
        last += 1
    last -= 1
    if last < 1:
        return sightings, ()
    kept = tuple(sighting for sighting in sightings if sighting.frame <= last)
    needed = {frame: motions[frame] for frame in range(last)}
    return kept, score_landmarks(kept, needed, camera_matrix)


def score_recording(
    dataset: Path,
    camera_matrix: np.ndarray,
    max_frames: int = 0,
    *,
    preprocess: str = "none",
) -> tuple[RecordingSummary, tuple[Sighting, ...], tuple[LandmarkReliability, ...]]:
    """Track one extracted recording and score it from IMU motion."""
    mode = normalize_preprocess(preprocess)
    color = _read_table(dataset / "rgb_timestamps.csv")
    if max_frames > 0:
        color = color[:max_frames]
    if len(color) < 2:
        raise FeatureError(f"{dataset} needs at least two RGB frames")
    depth_rows = _read_table(dataset / "depth_timestamps.csv")
    depth_stamps = [row.global_timestamp_ns for row in depth_rows]
    depth_units = _recording_depth_units(dataset)
    grays = [_read_gray(dataset / "rgb" / row.filename) for row in color]
    depths: list[np.ndarray | None] = []
    for row in color:
        match = nearest_stamp(depth_stamps, row.global_timestamp_ns, MAX_DEPTH_GAP_NS)
        if match is None:
            depths.append(None)
            continue
        depths.append(_read_depth_m(dataset / "depth" / depth_rows[match].filename, depth_units))
    motions, angles, translations = _imu_motions(
        dataset,
        [row.global_timestamp_ns for row in color],
    )
    sightings, scores = score_tracked_frames(
        grays,
        depths,
        motions,
        camera_matrix,
        preprocess=mode,
    )
    summary = _summarize(
        len(color),
        len({sighting.track_id for sighting in sightings}),
        scores,
        angles,
        translations,
        mode,
    )
    return summary, sightings, scores


def write_scores(
    directory: Path,
    summary: RecordingSummary,
    sightings: Sequence[Sighting],
    scores: Sequence[LandmarkReliability],
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    places = {(sighting.track_id, sighting.frame): sighting for sighting in sightings}
    with (directory / "scores.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "track_id",
                "frame",
                "x",
                "y",
                "depth_m",
                "residual_px",
                "neighborhood_px",
                "innovation_px",
                "residual_only",
                "reliability",
            ]
        )
        for score in scores:
            sighting = places[(score.track_id, score.frame)]
            writer.writerow(
                [
                    score.track_id,
                    score.frame,
                    f"{sighting.x:.3f}",
                    f"{sighting.y:.3f}",
                    _cell(sighting.depth_m),
                    _cell(score.residual_px),
                    _cell(score.neighborhood_px),
                    _cell(score.innovation_px),
                    _cell(score.residual_only),
                    f"{score.reliability:.6f}",
                ]
            )
    with (directory / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=_SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerow(
            {
                "frames": summary.frames,
                "tracks": summary.tracks,
                "scored": summary.scored,
                "median_rotation_deg": f"{summary.median_rotation_deg:.6f}",
                "median_translation_m": f"{summary.median_translation_m:.6f}",
                "median_residual_px": _cell(summary.median_residual_px),
                "median_neighborhood_px": _cell(summary.median_neighborhood_px),
                "median_residual_only": _cell(summary.median_residual_only),
                "median_reliability": _cell(summary.median_reliability),
                "low_reliability_fraction": _cell(summary.low_reliability_fraction),
                "preprocess": summary.preprocess,
                "clahe_clip_limit": _optional(summary.clahe_clip_limit, 1),
                "clahe_tile_grid": _tile(summary.clahe_tile),
            }
        )


def _with_depth(
    sightings: Sequence[Sighting],
    depths: Sequence[np.ndarray | None],
) -> tuple[Sighting, ...]:
    measured: list[Sighting] = []
    for sighting in sightings:
        image = depths[sighting.frame]
        depth_m: float | None = None
        if image is not None:
            sample = float(bilinear_depth(image, np.array([[sighting.x, sighting.y]]))[0])
            if math.isfinite(sample):
                depth_m = sample
        measured.append(
            Sighting(sighting.track_id, sighting.frame, sighting.x, sighting.y, depth_m)
        )
    return tuple(measured)


def _imu_motions(
    dataset: Path,
    stamps: Sequence[int],
) -> tuple[dict[int, PredictedMotion], list[float], list[float]]:
    gyro = load_imu_csv(dataset / "gyro.csv", "gyro")
    accel = load_imu_csv(dataset / "accel.csv", "accel")
    method = imu_motion_method("basic")
    motions: dict[int, PredictedMotion] = {}
    angles: list[float] = []
    translations: list[float] = []
    for frame in range(len(stamps) - 1):
        start, end = stamps[frame], stamps[frame + 1]
        result = method.estimate(gyro, accel, start, end)
        rotation, translation = motion_imu_to_color(
            np.asarray(result["r10"], dtype=np.float64),
            np.asarray(result["t10"], dtype=np.float64),
        )
        motions[frame] = PredictedMotion(rotation, translation)
        angles.append(_rotation_deg(rotation))
        translations.append(float(np.linalg.norm(translation)))
    return motions, angles, translations


def _rotation_deg(rotation: np.ndarray) -> float:
    cosine = (float(np.trace(rotation)) - 1.0) / 2.0
    cosine = max(-1.0, min(1.0, cosine))
    return math.degrees(math.acos(cosine))


def _summarize(
    frames: int,
    tracks: int,
    scores: Sequence[LandmarkReliability],
    angles: Sequence[float],
    translations: Sequence[float],
    preprocess: str,
) -> RecordingSummary:
    residuals = [score.residual_px for score in scores if score.residual_px is not None]
    spreads = [score.neighborhood_px for score in scores if score.neighborhood_px is not None]
    residual_only = [score.residual_only for score in scores if score.residual_only is not None]
    reliability = [score.reliability for score in scores]
    low = [score.reliability for score in scores if score.reliability < 0.5]
    clip: float | None = None
    tile: tuple[int, int] | None = None
    if preprocess == "clahe":
        clip = CLAHE_CLIP_LIMIT
        tile = CLAHE_TILE_GRID_SIZE
    return RecordingSummary(
        frames,
        tracks,
        len(scores),
        _median(list(angles)) or 0.0,
        _median(list(translations)) or 0.0,
        _median(residuals),
        _median(spreads),
        _median(residual_only),
        _median(reliability),
        None if not scores else len(low) / len(scores),
        preprocess,
        clip,
        tile,
    )


def _median(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2 == 1:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def _cell(value: float | None) -> str:
    return "" if value is None else f"{value:.6f}"


def _read_table(path: Path) -> list[FrameRow]:
    if not path.is_file():
        raise FeatureError(f"timestamp table not found: {path}")
    rows: list[FrameRow] = []
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            index = row.get("index") or ""
            filename = row.get("filename") or ""
            stamp = row.get("global_timestamp_ns") or ""
            if not index or not filename or not stamp:
                raise FeatureError(f"{path} has a row without index, filename, or global time")
            rows.append(FrameRow(int(index), filename, int(stamp)))
    if not rows:
        raise FeatureError(f"no rows in {path}")
    return rows


def _read_gray(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FeatureError(f"could not read {path}")
    return image


def _read_depth_m(path: Path, depth_units: float) -> np.ndarray:
    """Return color-camera depth in meters.

    The PNG is the depth camera. Align it once. ``score_tracked_frames`` then
    samples that map and does not align again.
    """
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FeatureError(f"could not read {path}")
    return depth_meters_on_color(np.asarray(image), depth_units)


def _recording_depth_units(dataset: Path) -> float:
    from .loop_vo import recorded_depth_units

    units = recorded_depth_units(dataset)
    if units is None:
        return DEPTH_UNIT_M
    if not math.isfinite(units) or units <= 0.0:
        raise FeatureError(f"{dataset} depth_units is {units}")
    return units


def _clahe_lines(summary: RecordingSummary) -> tuple[str, ...]:
    if summary.clahe_clip_limit is None or summary.clahe_tile is None:
        return ()
    width, height = summary.clahe_tile
    return (f"clahe: clipLimit={summary.clahe_clip_limit:.1f} tileGridSize=({width}, {height})",)


def _optional(value: float | None, digits: int) -> str:
    return "" if value is None else f"{value:.{digits}f}"


def _tile(value: tuple[int, int] | None) -> str:
    if value is None:
        return ""
    return f"{value[0]}x{value[1]}"


def main(argv: list[str] | None = None) -> int:
    from .cli_select import REPO, extract_ids, selected_extracts

    parser = argparse.ArgumentParser(description="Score tracked points in one extracted recording.")
    parser.add_argument("dataset", nargs="?", type=Path, help="Extracted recording directory")
    parser.add_argument("--list", action="store_true", help="List extracted recordings.")
    parser.add_argument("--bag", action="append", default=None, help="Recording id.")
    parser.add_argument("--all", action="store_true", help="Score every extracted recording.")
    parser.add_argument("--input", type=Path, default=None, help="One extracted recording.")
    parser.add_argument("--source", type=Path, default=REPO / "out" / "source")
    parser.add_argument("--out", type=Path, default=None, help="Directory for the CSV files")
    parser.add_argument("--frames", type=int, default=0, help="First N RGB frames; 0 means all")
    parser.add_argument(
        "--preprocess",
        choices=PREPROCESS_MODES,
        default="none",
        help="Optical-flow preprocessing. none keeps the grayscale image.",
    )
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    if args.list:
        found = extract_ids(args.source)
        if not found:
            print(f"No extracts in {args.source}")
        for name in found:
            print(name)
        return 0
    given = args.dataset or args.input
    if given is None and (args.bag or args.all):
        try:
            datasets = selected_extracts(None, args.bag, args.all, args.source)
        except (FileNotFoundError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        for dataset in datasets:
            forwarded = [
                str(dataset),
                "--frames",
                str(args.frames),
                "--preprocess",
                args.preprocess,
            ]
            if args.out is not None:
                destination = args.out / dataset.name if len(datasets) > 1 else args.out
                forwarded.extend(["--out", str(destination)])
            code = main(forwarded)
            if code != 0:
                return code
        return 0
    if given is None:
        print("No recording selected. Use a dataset path, --input, --bag, --all, or --list.")
        return 2
    args.dataset = given
    from simulate.camera import COLOR

    try:
        summary, sightings, scores = score_recording(
            args.dataset,
            COLOR.matrix(),
            args.frames,
            preprocess=args.preprocess,
        )
    except FeatureError as error:
        print(error, file=sys.stderr)
        return 1
    out = args.out or Path("out/feature/reliability") / args.dataset.name
    write_scores(out, summary, sightings, scores)
    print(summary.text())
    print(f"wrote {out / 'scores.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
