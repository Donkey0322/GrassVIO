"""Check landmark reliability in wind scenes: simulation table, real per-point table, report.

The simulation reruns ``scripts.analysis.rgbd.reliability.wind_bias`` unchanged (same sources, warp,
tracks, formula, and weights) and adds what its summary leaves out: initial
and lost tracks per region, whether each track followed the known warp, and
which score terms actually varied. Real points come from the existing
per-point score tables under ``out/analysis/rgbd/reliability/real_wind`` and the
human review in ``data/recording_labels/wind_point_review.csv``. A point
enters the real comparison only when the review confirms the same part, the
track followed it, and the scorer had valid depth.

    .venv/bin/python -m scripts.analysis.rgbd.reliability.validate
"""

# pyright: reportUnknownMemberType=false

from __future__ import annotations

import argparse
import csv
import math
import shlex
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from channels.rgbd.method.errors import FeatureError
from channels.rgbd.reliability.tracking import follow_corners
from channels.rgbd.simulation.deformation import wind_position
from extract.recording import ensure_extract
from extract.repo import repo_root
from scripts.analysis.rgbd.reliability import wind_bias
from scripts.analysis.rgbd.reliability.real_scores import ensure_real_scores, regression_note
from scripts.analysis.rgbd.reliability.wind_bias import (
    BIAS_DEGREES,
    METHODS,
    BiasSlice,
    ImageExperiment,
    PointRow,
    comparison_points,
    summarize_method,
)
from scripts.analysis.support.inputs import source_rows

_REPO = repo_root()
TRACK_CORRECT_PX = 1.0
KNOWN_MOVED_PX = 1.0
METHOD_NAMES = {
    "residual_only": "residual_only",
    "temporal_off": "fused (temporal=1)",
    "full": "full reliability",
}
FUSED_CUES = ("spatial", "deformation", "persistence", "depth", "appearance")


def run_simulation(
    source_root: Path,
    data_root: Path,
    out: Path,
    command: str,
) -> tuple[list[ImageExperiment], list[dict[int, KnownMotion]]]:
    from channels.calibration import COLOR

    experiments: list[ImageExperiment] = []
    for recording, frame_index in source_rows("wind_bias"):
        ensure_extract(recording, source_root, data_root)
        index, path, gray = wind_bias.load_source(source_root, recording, frame_index)
        experiments.append(
            wind_bias.evaluate_gray(
                gray, COLOR.matrix(), recording=recording, frame_index=index, path=str(path)
            )
        )
    wind_bias.write_report(experiments, out, command)
    return experiments, [motions_for(experiment) for experiment in experiments]


REVIEW_FIELDS = (
    "recording",
    "source_frame",
    "target_frame",
    "point_id",
    "object_id",
    "event_id",
    "corner_index",
    "track_start",
    "human_label",
    "same_part",
    "tracking_status",
    "include",
    "exclusion_reason",
    "reference_image",
    "basis",
)
SIM_FIELDS = (
    "recording",
    "frame_index",
    "bias_deg",
    "method",
    "terms_varying",
    "terms_constant",
    "still_initial",
    "still_lost",
    "still_scorable",
    "still_tracked_correctly",
    "still_kept",
    "still_keep_rate",
    "deformed_initial",
    "deformed_lost",
    "deformed_scorable",
    "deformed_tracked_correctly",
    "deformed_known_moved",
    "deformed_rejected",
    "deformed_reject_rate",
    "deformed_rejected_tracked_correctly",
    "extra_rejected_vs_residual_only",
    "decisions_changed_vs_temporal_off",
    "threshold",
    "still_median",
    "deformed_median",
)
SIM_POINT_FIELDS = (
    "recording",
    "frame_index",
    "track_id",
    "region",
    "in_comparison",
    "x0",
    "y0",
    "x2",
    "y2",
    "known_x2",
    "known_y2",
    "track_error_px",
    "tracked_correctly",
    "known_step_px",
    "bias_deg",
    "residual_px",
    "residual_only",
    "temporal_off",
    "full",
)
REAL_FIELDS = (
    "recording",
    "frame_pair",
    "point_id",
    "object_id",
    "event_id",
    "corner_index",
    "human_label",
    "same_part",
    "tracking_status",
    "depth_valid",
    "source_depth_m",
    "pixel_residual_px",
    "residual_only",
    "fused_temporal_neutral",
    "reliability_full",
    "score_state",
    "valid_point",
    "exclusion_reason",
    "score_source",
    "evidence_image",
    "basis",
)
REAL_SCORES = ("residual_only", "fused_temporal_neutral", "reliability_full")


@dataclass(frozen=True)
class KnownMotion:
    """Where the warp put a frame-0 corner, independent of the tracker."""

    known_x2: float
    known_y2: float
    error_px: float
    step_px: float

    @property
    def correct(self) -> bool:
        return self.error_px <= TRACK_CORRECT_PX


@dataclass(frozen=True)
class SimRow:
    values: dict[str, str]
    rejected_ids: frozenset[int]


@dataclass(frozen=True)
class Review:
    recording: str
    source_frame: int
    target_frame: int
    point_id: str
    object_id: str
    event_id: str
    corner_index: int | None
    track_start: int | None
    human_label: str
    same_part: str
    tracking_status: str
    include: bool
    exclusion_reason: str
    reference_image: str
    basis: str


@dataclass(frozen=True)
class RealRow:
    review: Review
    depth_valid: bool | None
    source_depth_m: float | None
    residual_px: float | None
    scores: dict[str, float | None]
    score_state: str
    valid: bool
    reasons: tuple[str, ...]
    score_source: str
    evidence: str


@dataclass(frozen=True)
class PairComparison:
    recording: str
    source_frame: int
    target_frame: int
    moving: tuple[RealRow, ...]
    statics: tuple[RealRow, ...]
    statics_missing: tuple[RealRow, ...]


# ---------------------------------------------------------------- simulation


def known_motion(experiment: ImageExperiment, point: PointRow) -> KnownMotion:
    """Known frame-2 position of ``point`` and its frame 1 to 2 step under the warp."""
    x1, y1 = wind_position(point.x0, point.y0, experiment.cut, 0.0)
    x2, y2 = wind_position(point.x0, point.y0, experiment.cut, math.pi / 2)
    error = math.hypot(point.x2 - x2, point.y2 - y2)
    return KnownMotion(x2, y2, error, math.hypot(x2 - x1, y2 - y1))


def motions_for(experiment: ImageExperiment) -> dict[int, KnownMotion]:
    zero = _bias(experiment, 0.0)
    return {point.track_id: known_motion(experiment, point) for point in zero.points}


def cue_activity(points: Sequence[PointRow], method: str) -> tuple[list[str], list[str]]:
    """Terms of ``method`` that varied over ``points``, and the ones that stayed at 1."""
    if method == "residual_only":
        return ["residual"], []
    cues = list(FUSED_CUES) + (["temporal"] if method == "full" else [])
    varying: list[str] = []
    constant: list[str] = []
    for cue in cues:
        values = [float(getattr(point, cue)) for point in points]
        if any(abs(value - 1.0) > 1e-9 for value in values):
            varying.append(cue)
        else:
            constant.append(f"{cue}=1")
    if method == "temporal_off":
        constant.append("temporal=1 (fixed)")
    return varying, constant


def simulation_rows(experiment: ImageExperiment, motions: dict[int, KnownMotion]) -> list[SimRow]:
    rows: list[SimRow] = []
    still_initial = experiment.frame0_still
    deformed_initial = experiment.frame0_deformed
    for bias in experiment.biases:
        points = comparison_points(experiment, bias)
        still = [point for point in points if point.region == "still"]
        deformed = [point for point in points if point.region == "deformed"]
        rejected_by: dict[str, frozenset[int]] = {}
        for method in METHODS:
            summary = summarize_method(points, method)
            threshold = summary.threshold
            kept = 0
            rejected: set[int] = set()
            if threshold is not None:
                kept = sum(_score(point, method) >= threshold for point in still)
                rejected = {
                    point.track_id for point in deformed if _score(point, method) < threshold
                }
            rejected_by[method] = frozenset(rejected)
            varying, constant = cue_activity(points, method)
            extra = ""
            if method != "residual_only":
                extra = str(len(rejected) - len(rejected_by["residual_only"]))
            changed = ""
            if method == "full":
                changed = str(len(rejected_by["full"] ^ rejected_by["temporal_off"]))
            values = {
                "recording": experiment.recording,
                "frame_index": str(experiment.frame_index),
                "bias_deg": f"{bias.degrees:.2f}",
                "method": method,
                "terms_varying": " ".join(varying),
                "terms_constant": " ".join(constant),
                "still_initial": str(still_initial),
                "still_lost": str(still_initial - experiment.frame2_still),
                "still_scorable": str(len(still)),
                "still_tracked_correctly": str(_correct(still, motions)),
                "still_kept": str(kept),
                "still_keep_rate": _rate(kept, len(still)),
                "deformed_initial": str(deformed_initial),
                "deformed_lost": str(deformed_initial - experiment.frame2_deformed),
                "deformed_scorable": str(len(deformed)),
                "deformed_tracked_correctly": str(_correct(deformed, motions)),
                "deformed_known_moved": str(
                    sum(motions[point.track_id].step_px >= KNOWN_MOVED_PX for point in deformed)
                ),
                "deformed_rejected": str(len(rejected)),
                "deformed_reject_rate": _rate(len(rejected), len(deformed)),
                "deformed_rejected_tracked_correctly": str(
                    sum(motions[track].correct for track in rejected)
                ),
                "extra_rejected_vs_residual_only": extra,
                "decisions_changed_vs_temporal_off": changed,
                "threshold": _num(threshold),
                "still_median": _num(summary.still_median),
                "deformed_median": _num(summary.deformed_median),
            }
            rows.append(SimRow(values, frozenset(rejected)))
    return rows


def same_outputs(fresh: Path, reference: Path) -> str:
    """Compare the regenerated wind_bias tables with an earlier run."""
    names = ("points.csv", "summary.csv")
    if not all((reference / name).is_file() for name in names):
        return (
            f"No earlier result to compare "
            f"({_shown(reference)} is missing points.csv or summary.csv)"
        )
    differing = [
        name for name in names if (fresh / name).read_bytes() != (reference / name).read_bytes()
    ]
    if differing:
        return f"Differs from {_shown(reference)}: {', '.join(differing)}"
    return f"points.csv and summary.csv are byte-for-byte identical to {_shown(reference)}"


# ---------------------------------------------------------------------- real


def read_review(path: Path) -> list[Review]:
    if not path.is_file():
        raise FeatureError(f"review table not found: {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        missing = [name for name in REVIEW_FIELDS if name not in (reader.fieldnames or [])]
        if missing:
            raise FeatureError(f"{path} is missing columns: {', '.join(missing)}")
        rows = [_review(row) for row in reader]
    return rows


ScoreKey = tuple[str, int, int, str, int]


def read_scores(real_wind: Path) -> tuple[dict[ScoreKey, dict[str, str]], dict[str, Path]]:
    """Per-point scores keyed by recording, pair, point, and corner."""
    table: dict[ScoreKey, dict[str, str]] = {}
    used = _score_paths(real_wind)
    for recording, path in used.items():
        used[recording] = path
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if row.get("pipeline", "automatic") != "automatic":
                    continue
                source = row.get("source_image_frame") or row.get("source_frame") or ""
                target = row.get("target_image_frame") or row.get("target_frame") or ""
                corner = row.get("corner_index", "")
                if not (source and target and corner):
                    continue
                key = (recording, int(source), int(target), row["point_id"], int(corner))
                table[key] = row
    return table, used


def _score_paths(real_wind: Path) -> dict[str, Path]:
    found: dict[str, Path] = {}
    if real_wind.is_dir():
        for child in sorted(path for path in real_wind.iterdir() if path.is_dir()):
            candidate = child / "scores.csv"
            if candidate.is_file():
                found[child.name] = candidate
    legacy = {
        "20261106_084741": real_wind / "084741" / "tracking_check" / "scores.csv",
        "20261106_084852": real_wind / "084852" / "g01_check" / "scores.csv",
    }
    for recording, path in legacy.items():
        if recording not in found and path.is_file():
            found[recording] = path
    return found


def real_rows(
    reviews: Sequence[Review],
    scores: dict[ScoreKey, dict[str, str]],
    sources: dict[str, Path],
    evidence: dict[tuple[str, int, int, str, int | None], str],
) -> list[RealRow]:
    rows: list[RealRow] = []
    for review in reviews:
        reasons = [reason for reason in review.exclusion_reason.split(";") if reason]
        key = None
        if review.corner_index is not None:
            key = (
                review.recording,
                review.source_frame,
                review.target_frame,
                review.point_id,
                review.corner_index,
            )
        found = scores.get(key) if key is not None else None
        depth_valid: bool | None = None
        depth_m: float | None = None
        residual: float | None = None
        values: dict[str, float | None] = dict.fromkeys(REAL_SCORES)
        source = ""
        status = (found.get("score_status") or "").strip() if found is not None else ""
        withheld = status in {
            "not_tracked",
            "no_corner",
            "no_seed",
            "outside_track",
            "unscorable",
        }
        if found is None or withheld:
            state = "not_scored"
            if status and status not in reasons:
                reasons.append(status)
        else:
            source = _shown(sources[review.recording])
            residual = _float(found.get("residual_px", ""))
            depth_m = _float(found.get("source_depth_m", ""))
            depth_valid = residual is not None and depth_m is not None and depth_m > 0
            if depth_valid:
                state = "scored"
                values = {
                    "residual_only": _float(found.get("residual_only", "")),
                    "fused_temporal_neutral": _float(found.get("reliability_time_neutral", "")),
                    "reliability_full": _float(found.get("reliability", "")),
                }
            else:
                state = "missing_depth"
                if "invalid_depth" not in reasons:
                    reasons.append("invalid_depth")
        valid = (
            review.include
            and review.same_part == "yes"
            and review.tracking_status == "tracked_correctly"
            and state == "scored"
        )
        rows.append(
            RealRow(
                review,
                depth_valid,
                depth_m,
                residual,
                values,
                state,
                valid,
                tuple(reasons),
                source,
                evidence.get(
                    (
                        review.recording,
                        review.source_frame,
                        review.target_frame,
                        review.point_id,
                        review.corner_index,
                    ),
                    review.reference_image,
                ),
            )
        )
    return rows


def pair_comparisons(rows: Sequence[RealRow]) -> list[PairComparison]:
    """Frame pairs that hold at least one valid moving point, with their static controls."""
    pairs: dict[tuple[str, int, int], list[RealRow]] = {}
    for row in rows:
        review = row.review
        key = (review.recording, review.source_frame, review.target_frame)
        pairs.setdefault(key, []).append(row)
    found: list[PairComparison] = []
    for (recording, source, target), members in sorted(pairs.items()):
        moving = tuple(row for row in members if row.valid and row.review.human_label == "moving")
        if not moving:
            continue
        statics = tuple(row for row in members if row.valid and row.review.human_label == "static")
        missing = tuple(
            row
            for row in members
            if row.review.human_label == "static" and row.score_state != "scored"
        )
        found.append(PairComparison(recording, source, target, moving, statics, missing))
    return found


def render_evidence(
    reviews: Sequence[Review], source_root: Path, out: Path
) -> tuple[dict[tuple[str, int, int, str, int | None], str], list[str]]:
    """Zoomed source/target crops around each tracked candidate, from the local extracts."""
    made: dict[tuple[str, int, int, str, int | None], str] = {}
    skipped: list[str] = []
    groups: dict[tuple[str, int], list[Review]] = {}
    for review in reviews:
        if review.human_label == "static" or review.corner_index is None:
            continue
        if review.track_start is None:
            continue
        groups.setdefault((review.recording, review.track_start), []).append(review)
    for (recording, start), members in sorted(groups.items()):
        rgb = source_root / recording / "rgb"
        last = max(review.target_frame for review in members)
        paths = [rgb / f"{frame:06d}.png" for frame in range(start, last + 1)]
        if not all(path.is_file() for path in paths):
            skipped.append(
                f"{recording} frames {start}-{last}: {_shown(rgb)} is missing images, "
                "so the zoomed crops were not redrawn"
            )
            continue
        images = [_read_color(path) for path in paths]
        grays = [np.asarray(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)) for image in images]
        tracks: dict[int, dict[int, tuple[float, float]]] = {}
        for sighting in follow_corners(grays):
            tracks.setdefault(sighting.track_id, {})[sighting.frame + start] = (
                sighting.x,
                sighting.y,
            )
        out.mkdir(parents=True, exist_ok=True)
        for review in members:
            corner = review.corner_index
            assert corner is not None
            track = tracks.get(corner, {})
            centre = track.get(review.source_frame)
            if centre is None:
                skipped.append(
                    f"{recording} {review.point_id} corner {corner} "
                    f"has no track at frame {review.source_frame}"
                )
                continue
            name = (
                f"{recording}_{review.point_id}_c{corner}_"
                f"{review.source_frame}_{review.target_frame}.png"
            )
            tiles = [
                _crop(
                    images[frame - start],
                    centre,
                    track.get(frame),
                    f"{frame}",
                )
                for frame in (review.source_frame, review.target_frame)
            ]
            cv2.imwrite(str(out / name), np.hstack(tiles))
            made[(recording, review.source_frame, review.target_frame, review.point_id, corner)] = (
                _shown(out / name)
            )
    return made, skipped


# -------------------------------------------------------------------- output


def write_csv(path: Path, fields: Sequence[str], rows: Sequence[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields))
        writer.writeheader()
        writer.writerows(rows)


def sim_point_rows(
    experiments: Sequence[ImageExperiment], motions: Sequence[dict[int, KnownMotion]]
) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for experiment, known in zip(experiments, motions, strict=True):
        for bias in experiment.biases:
            for point in bias.points:
                motion = known[point.track_id]
                rows.append(
                    {
                        "recording": experiment.recording,
                        "frame_index": str(experiment.frame_index),
                        "track_id": str(point.track_id),
                        "region": point.region,
                        "in_comparison": str(int(point.track_id in experiment.comparison_ids)),
                        "x0": f"{point.x0:.3f}",
                        "y0": f"{point.y0:.3f}",
                        "x2": f"{point.x2:.3f}",
                        "y2": f"{point.y2:.3f}",
                        "known_x2": f"{motion.known_x2:.3f}",
                        "known_y2": f"{motion.known_y2:.3f}",
                        "track_error_px": f"{motion.error_px:.3f}",
                        "tracked_correctly": "yes" if motion.correct else "no",
                        "known_step_px": f"{motion.step_px:.3f}",
                        "bias_deg": f"{bias.degrees:.2f}",
                        "residual_px": _num(point.residual_px),
                        "residual_only": _num(point.residual_only),
                        "temporal_off": _num(point.temporal_off),
                        "full": _num(point.full),
                    }
                )
    return rows


def real_csv_rows(rows: Sequence[RealRow]) -> list[dict[str, str]]:
    table: list[dict[str, str]] = []
    for row in rows:
        review = row.review

        def cell(value: float | None, row: RealRow = row) -> str:
            if row.score_state == "not_scored":
                return "not_scored"
            if row.score_state == "missing_depth" or value is None:
                return "missing"
            return f"{value:.6f}"

        table.append(
            {
                "recording": review.recording,
                "frame_pair": f"{review.source_frame}->{review.target_frame}",
                "point_id": review.point_id,
                "object_id": review.object_id,
                "event_id": review.event_id,
                "corner_index": "" if review.corner_index is None else str(review.corner_index),
                "human_label": review.human_label,
                "same_part": review.same_part,
                "tracking_status": review.tracking_status,
                "depth_valid": {None: "not_scored", True: "yes", False: "no"}[row.depth_valid],
                "source_depth_m": "" if row.source_depth_m is None else f"{row.source_depth_m:.4f}",
                "pixel_residual_px": (
                    "missing"
                    if row.score_state == "missing_depth"
                    else ("not_scored" if row.residual_px is None else f"{row.residual_px:.3f}")
                ),
                "residual_only": cell(row.scores["residual_only"]),
                "fused_temporal_neutral": cell(row.scores["fused_temporal_neutral"]),
                "reliability_full": cell(row.scores["reliability_full"]),
                "score_state": row.score_state,
                "valid_point": "yes" if row.valid else "no",
                "exclusion_reason": ";".join(row.reasons),
                "score_source": row.score_source,
                "evidence_image": row.evidence,
                "basis": review.basis,
            }
        )
    return table


def write_report(
    path: Path,
    experiments: Sequence[ImageExperiment],
    motions: Sequence[dict[int, KnownMotion]],
    sim: Sequence[SimRow],
    reproduced: str,
    rows: Sequence[RealRow],
    comparisons: Sequence[PairComparison],
    sources: dict[str, Path],
    review_path: Path,
    skipped: Sequence[str],
    command: str,
) -> None:
    lines = [
        "# Feature reliability on wind scenes",
        "",
        f"Rerun: `{command}`",
        "",
        "The formulas, weights, and tracking settings are the existing code. "
        "Nothing was adjusted for this report.",
        "",
        "## 1. Simulation: fixed camera, still region versus deformed region",
        "",
        "The source and procedure follow `scripts.analysis.rgbd.reliability.wind_bias`: "
        "each source image becomes "
        "three frames (original, phase 0, phase pi/2), the right half gets a sine deformation "
        "(amplitude 6 px, wavelength 48 px), depth is 1.0 m per pixel, and tracking runs once. "
        "After that, only the camera-rotation prediction passed to the scorer changes "
        "(0, 0.25, 0.5, and 1 deg about the color-camera x axis).",
        "The reference labels are the simulator regions: frame-0 x < cut-48 is still, "
        "and x > cut+48 is deformed. Labels are not taken from tracking error or from the score.",
        f"Regenerated wind_bias tables: {reproduced}.",
        "",
        "Denominators: initial = corners found on frame 0; lost = not tracked to frame 2; "
        "scorable = still present on frame 2 with a residual at all four angles "
        "(the three scores use that same set). "
        f"Tracked correctly = frame-2 position within {TRACK_CORRECT_PX:g} px of the known warp. "
        f"Known motion = the known warp moves at least {KNOWN_MOVED_PX:g} px "
        "from frame 1 to frame 2. "
        "Those two columns describe tracking. They do not set the threshold or the label.",
        "The threshold walks down from high scores until at least 90% of the still region remains; "
        "tied scores are kept as a group. "
        "The rejection rate's denominator is the scorable points in the deformed region, "
        "excluding lost tracks.",
        "",
    ]
    errors: dict[str, list[float]] = {}
    for experiment, known in zip(experiments, motions, strict=True):
        points = comparison_points(experiment, _bias(experiment, 0.0))
        errors[experiment.recording] = [
            known[point.track_id].error_px for point in points if point.region == "deformed"
        ]
    for experiment in experiments:
        mine = [row.values for row in sim if row.values["recording"] == experiment.recording]
        first = mine[0]
        survival = _rate(int(first["deformed_scorable"]), int(first["deformed_initial"]))
        lines.extend(
            [
                f"### {experiment.recording} frame {experiment.frame_index}",
                "",
                (
                    f"Still region: initial {first['still_initial']}, lost {first['still_lost']}, "
                    f"scorable {first['still_scorable']}, "
                    f"tracked correctly {first['still_tracked_correctly']}. "
                    f"Deformed region: initial {first['deformed_initial']}, "
                    f"lost {first['deformed_lost']}, "
                    f"scorable {first['deformed_scorable']} "
                    f"(track survival {survival}), "
                    f"tracked correctly {first['deformed_tracked_correctly']}, "
                    f"known motion {first['deformed_known_moved']}."
                ),
                "",
                (
                    "Median tracking error of scorable deformed points from the known position: "
                    f"{_median(errors[experiment.recording]):.2f} px. "
                    "Most surviving deformed points are no longer on the original texture, "
                    "so the deformed-rejection column is mostly rejecting tracks "
                    "pulled off by the warp."
                ),
                "",
                "| Bias | Score | Still kept | Deformed rejected | Correct tracks rejected "
                "| Extra versus residual only | Threshold |",
                "| --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for values in mine:
            extra = values["extra_rejected_vs_residual_only"]
            lines.append(
                f"| {values['bias_deg']}° | {METHOD_NAMES[values['method']]} | "
                f"{values['still_kept']}/{values['still_scorable']} "
                f"({values['still_keep_rate']}) | "
                f"{values['deformed_rejected']}/{values['deformed_scorable']} "
                f"({values['deformed_reject_rate']}) | "
                f"{values['deformed_rejected_tracked_correctly']}/"
                f"{values['deformed_tracked_correctly']} | {extra or '—'} | {values['threshold']} |"
            )
        lines.append("")
    lines.extend(_term_lines(sim))
    lines.extend(_real_lines(rows, comparisons, sources, review_path, skipped))
    lines.extend(_answer_lines(sim, comparisons))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.analysis.rgbd.reliability.validate",
        description=(
            "Wind-scene reliability check. Reruns wind_bias unchanged, adds "
            "per-region denominators and known-warp tracking checks, and joins the "
            "real per-point scores with the human review table. Missing scores are "
            "regenerated from the review and the extracted recordings."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "inputs:\n"
            "  data/<bag>.db3                         raw recording, extracted when needed\n"
            "  data/experiments/sources.csv           synthetic source frames\n"
            "  data/recording_labels/wind_point_review.csv  human review and point selection\n"
            "outputs (under --out and --real-wind):\n"
            "  simulation_comparison.csv  simulation_points.csv  real_points.csv  report.md\n"
            "  simulation/wind_bias/      regenerated wind_bias tables\n"
            "  <real-wind>/<recording>/scores.csv\n"
            "  real/evidence/             zoomed crops (local only)\n"
        ),
    )
    parser.add_argument(
        "--out", type=Path, default=_REPO / "out" / "analysis" / "rgbd" / "reliability" / "validate"
    )
    parser.add_argument("--source-root", type=Path, default=_REPO / "out" / "extract")
    parser.add_argument("--data", type=Path, default=_REPO / "data")
    parser.add_argument(
        "--real-wind",
        type=Path,
        default=_REPO / "out" / "analysis" / "rgbd" / "reliability" / "real_wind",
    )
    parser.add_argument(
        "--score-reference",
        type=Path,
        default=_REPO / "out" / "analysis" / "rgbd" / "reliability" / "real_wind",
        help="Earlier local score tables, used only to check the regenerated numbers",
    )
    parser.add_argument(
        "--review",
        type=Path,
        default=_REPO / "data" / "recording_labels" / "wind_point_review.csv",
    )
    parser.add_argument("--list", action="store_true", help="List recordings in the review table.")
    parser.add_argument("--bag", action="append", default=None, help="Recording id in the review.")
    parser.add_argument("--all", action="store_true", help="Validate the whole review table.")
    parser.add_argument(
        "--input", type=Path, default=None, help="Extract root. Same as --source-root."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Recompute per-start real-wind scores even when the manifest matches.",
    )
    parser.add_argument(
        "--reference",
        type=Path,
        default=_REPO / "out" / "analysis" / "rgbd" / "reliability" / "wind_bias",
        help="earlier wind_bias output to compare the regenerated tables with",
    )
    args = parser.parse_args(argv)
    if args.input is not None:
        args.source_root = args.input
    if args.list:
        reviews = read_review(args.review)
        names = sorted({row.recording for row in reviews})
        if not names:
            print(f"No reviewed points in {args.review}")
        for name in names:
            print(name)
        return 0
    if args.bag:
        reviews = read_review(args.review)
        known = {row.recording for row in reviews}
        missing = [name for name in args.bag if name not in known]
        if missing:
            print(
                "error: not in the review table: "
                + ", ".join(missing)
                + ". Run poe reliability-validate --list.",
                file=sys.stderr,
            )
            return 2
        print(
            "The validation report covers the whole review table. Selected: " + ", ".join(args.bag)
        )
    out: Path = args.out
    command = ".venv/bin/python -m scripts.analysis.rgbd.reliability.validate"
    if out != parser.get_default("out"):
        command += " --out " + shlex.quote(str(out))
    try:
        reviews = read_review(args.review)
        ensure_real_scores(
            args.review, args.source_root, args.data, args.real_wind, force=args.force
        )
        experiments, motions = run_simulation(
            args.source_root, args.data, out / "simulation" / "rgbd" / "wind_bias", command
        )
        reproduced = same_outputs(out / "simulation" / "rgbd" / "wind_bias", args.reference)
        sim = [
            row
            for experiment, known in zip(experiments, motions, strict=True)
            for row in simulation_rows(experiment, known)
        ]
        scores, sources = read_scores(args.real_wind)
        evidence, skipped = render_evidence(reviews, args.source_root, out / "real" / "evidence")
        rows = real_rows(reviews, scores, sources, evidence)
        comparisons = pair_comparisons(rows)
    except FeatureError as error:
        parser.exit(2, f"error: {error}\n")
    write_csv(out / "simulation_comparison.csv", SIM_FIELDS, [row.values for row in sim])
    write_csv(out / "simulation_points.csv", SIM_POINT_FIELDS, sim_point_rows(experiments, motions))
    write_csv(out / "real_points.csv", REAL_FIELDS, real_csv_rows(rows))
    write_report(
        out / "report.md",
        experiments,
        motions,
        sim,
        reproduced,
        rows,
        comparisons,
        sources,
        args.review,
        skipped,
        command,
    )
    note = regression_note(args.real_wind, args.score_reference, args.review)
    report_path = out / "report.md"
    report_path.write_text(
        report_path.read_text(encoding="utf-8") + "\n" + note + "\n", encoding="utf-8"
    )
    print(note)
    for name in ("report.md", "simulation_comparison.csv", "real_points.csv"):
        print(out / name)
    return 0


# ------------------------------------------------------------------- helpers


def _bias(experiment: ImageExperiment, degrees: float) -> BiasSlice:
    return next(bias for bias in experiment.biases if bias.degrees == degrees)


def _score(point: PointRow, method: str) -> float:
    value = {
        "residual_only": point.residual_only,
        "temporal_off": point.temporal_off,
        "full": point.full,
    }[method]
    if value is None:
        raise ValueError(f"track {point.track_id} has no {method} score")
    return float(value)


def _correct(points: Sequence[PointRow], motions: dict[int, KnownMotion]) -> int:
    return sum(motions[point.track_id].correct for point in points)


def _rate(numerator: int, denominator: int) -> str:
    return "" if denominator == 0 else f"{numerator / denominator:.3f}"


def _num(value: float | None) -> str:
    return "" if value is None else f"{value:.6f}"


def _float(text: str) -> float | None:
    text = text.strip()
    return float(text) if text else None


def _int(text: str) -> int | None:
    text = text.strip()
    return int(text) if text else None


def _review(row: dict[str, str]) -> Review:
    return Review(
        row["recording"],
        int(row["source_frame"]),
        int(row["target_frame"]),
        row["point_id"],
        row["object_id"],
        row["event_id"],
        _int(row["corner_index"]),
        _int(row["track_start"]),
        row["human_label"],
        row["same_part"],
        row["tracking_status"],
        row["include"] == "yes",
        row["exclusion_reason"],
        row["reference_image"],
        row["basis"],
    )


def _shown(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(_REPO))
    except ValueError:
        return str(path)


def _read_color(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FeatureError(f"cannot read {path}")
    return np.asarray(image)


def _crop(
    image: np.ndarray,
    centre: tuple[float, float],
    tracked: tuple[float, float] | None,
    label: str,
    half: int = 40,
    scale: int = 5,
) -> np.ndarray:
    height, width = image.shape[:2]
    x0 = min(max(int(round(centre[0])) - half, 0), width - 2 * half)
    y0 = min(max(int(round(centre[1])) - half, 0), height - 2 * half)
    crop = image[y0 : y0 + 2 * half, x0 : x0 + 2 * half]
    big = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    if tracked is None:
        label += " lost"
    else:
        point = (int((tracked[0] - x0) * scale), int((tracked[1] - y0) * scale))
        cv2.circle(big, point, 2 * scale, (0, 0, 255), 1)
    cv2.putText(big, label, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
    return big


def _term_lines(sim: Sequence[SimRow]) -> list[str]:
    seen: dict[str, tuple[str, str]] = {}
    for row in sim:
        values = row.values
        seen.setdefault(values["method"], (values["terms_varying"], values["terms_constant"]))
    lines = ["### Terms that actually vary (on scorable points)", ""]
    for method in METHODS:
        varying, constant = seen.get(method, ("", ""))
        lines.append(
            f"- {METHOD_NAMES[method]}: varying {varying or 'none'}; fixed {constant or 'none'}"
        )
    lines.extend(
        [
            "",
            "In the three-frame simulation the temporal term exists only because frame 2 has "
            "innovation from two adjacent steps. Full reliability differs from temporal=1 only "
            "in that term. The temporal term here is the innovation variation along the whole "
            "track, not the two-frame neighborhood mode of "
            "`scripts.analysis.rgbd.trajectory.odometry --reliability spatial`.",
            "",
        ]
    )
    return lines


def _real_lines(
    rows: Sequence[RealRow],
    comparisons: Sequence[PairComparison],
    sources: dict[str, Path],
    review_path: Path,
    skipped: Sequence[str],
) -> list[str]:
    lines = [
        "## 2. Real recordings: tripod-fixed camera and visible wind",
        "",
        "Intervals are the reviewed tripod_still x visible_wind rows in "
        "`data/recording_labels/segments.csv`:",
        "084741 frames 89-161, 084852 frames 217-448, 084542 frames 106-285.",
        f"Human decisions: `{_shown(review_path)}` (from the original and zoomed images, "
        "not from the scores).",
        "Scores are the existing per-point tables:",
    ]
    for recording, path in sorted(sources.items()):
        lines.append(f"- {recording}: `{_shown(path)}`")
    lines.extend(
        [
            "",
            "A point with no depth has no residual, so a fused score would only be the default; "
            "the table records it as missing. "
            "A point that fails the same-part check and is not scored is recorded as not_scored.",
            "",
        ]
    )
    reasons: dict[str, int] = {}
    candidates = [row for row in rows if row.review.human_label != "static"]
    for row in candidates:
        if row.valid:
            continue
        for reason in row.reasons or ("other",):
            reasons[reason] = reasons.get(reason, 0) + 1
    valid_moving = [row for row in candidates if row.valid]
    lines.append(
        f"Moving candidates: {len(candidates)} rows (point x frame pair), "
        f"valid {len(valid_moving)}. "
        "Exclusion reasons (a row can have more than one): "
        + ", ".join(f"{name} {count}" for name, count in sorted(reasons.items()))
        + "."
    )
    objects = sorted({row.review.object_id for row in valid_moving})
    events = sorted({row.review.event_id for row in valid_moving})
    lines.append(
        f"Valid moving cases: independent leaves {len(objects)} "
        f"({', '.join(objects) or 'none'}), "
        f"wind events {len(events)} ({', '.join(events) or 'none'}), "
        f"points {len({(r.review.recording, r.review.point_id) for r in valid_moving})}, "
        f"frame pairs {len({(r.review.recording, r.review.source_frame) for r in valid_moving})}."
    )
    lines.append("")
    for item in comparisons:
        lines.extend(_pair_lines(item))
    if skipped:
        lines.append("Zoomed crops that were not redrawn:")
        lines.extend(f"- {text}" for text in skipped)
        lines.append("")
    lines.extend(["Decision for each candidate (see the basis column of real_points.csv):", ""])
    for row in candidates:
        review = row.review
        state = "valid" if row.valid else "excluded: " + ";".join(row.reasons)
        corner = "-" if review.corner_index is None else str(review.corner_index)
        lines.append(
            f"- {review.recording} {review.source_frame}->{review.target_frame} "
            f"{review.point_id} (corner {corner}): {state}. Evidence `{row.evidence}`"
        )
    lines.append("")
    return lines


def _pair_lines(item: PairComparison) -> list[str]:
    lines = [
        f"### {item.recording} frames {item.source_frame}->{item.target_frame}",
        "",
        f"Still points in the same frames: {len(item.statics)} valid"
        + (
            f"; {len(item.statics_missing)} missing depth ("
            + ", ".join(row.review.point_id for row in item.statics_missing)
            + ", scores recorded as missing and left out)"
            if item.statics_missing
            else ""
        )
        + ".",
        "",
        "| Point | Pixel residual | residual_only | fused (temporal=1) | full reliability |",
        "| --- | --- | --- | --- | --- |",
    ]
    for row in item.moving:
        lines.append(_score_line(row))
    for name, pick in (("Still median", _median), ("Still minimum", min), ("Still maximum", max)):
        numbers = [pick([r.residual_px or 0.0 for r in item.statics])]
        numbers += [pick([float(r.scores[k] or 0.0) for r in item.statics]) for k in REAL_SCORES]
        lines.append("| " + " | ".join([name, *(f"{value:.3f}" for value in numbers)]) + " |")
    lines.append("")
    for row in item.moving:
        parts: list[str] = []
        for key in REAL_SCORES:
            moving = float(row.scores[key] or 0.0)
            statics = [float(r.scores[key] or 0.0) for r in item.statics]
            below = sum(value <= moving for value in statics)
            parts.append(
                f"{_score_label(key)} difference {moving - _median(statics):+.3f} "
                f"({below}/{len(statics)} still points score at or below it)"
            )
        lines.append(
            f"{row.review.point_id} versus the same-frame still median: " + "; ".join(parts) + "."
        )
    lines.append("")
    return lines


def _score_line(row: RealRow) -> str:
    values = [row.residual_px, *(row.scores[key] for key in REAL_SCORES)]
    cells = [row.review.point_id]
    cells += ["missing" if value is None else f"{value:.3f}" for value in values]
    return "| " + " | ".join(cells) + " |"


def _score_label(key: str) -> str:
    return {
        "residual_only": "residual_only",
        "fused_temporal_neutral": "fused (temporal=1)",
        "reliability_full": "full",
    }[key]


def _median(values: Sequence[float]) -> float:
    ordered = sorted(values)
    if not ordered:
        return math.nan
    mid = len(ordered) // 2
    return ordered[mid] if len(ordered) % 2 else (ordered[mid - 1] + ordered[mid]) / 2


def _answer_lines(sim: Sequence[SimRow], comparisons: Sequence[PairComparison]) -> list[str]:
    lines = [
        "## 3. Answers",
        "",
        "**(1) In the simulation, at which biases does neighborhood information reject more "
        "deformed points than residual only, and by how many?**",
        "",
    ]
    for degrees in BIAS_DEGREES:
        label = f"{degrees:.2f}"
        cells: list[str] = []
        for row in sim:
            values = row.values
            if values["bias_deg"] != label or values["method"] != "temporal_off":
                continue
            cells.append(
                f"{values['recording']} {int(values['extra_rejected_vs_residual_only']):+d}"
                f"/{values['deformed_scorable']}"
            )
        lines.append(
            f"- {label} deg: fused (temporal=1) rejects this many more than residual_only: "
            + ", ".join(cells)
        )
    changed = [
        row.values
        for row in sim
        if row.values["method"] == "full" and row.values["decisions_changed_vs_temporal_off"] != "0"
    ]
    lines.extend(
        [
            "",
            "Deformed points whose rejection decision changes between full reliability and "
            "temporal=1 at the 90% keep threshold: "
            + (
                "none"
                if not changed
                else ", ".join(
                    f"{v['recording']} {v['bias_deg']} deg "
                    f"{v['decisions_changed_vs_temporal_off']} points"
                    for v in changed
                )
            )
            + ".",
            "",
            "**(2) Score difference between verified moving points and same-frame still points**",
            "",
        ]
    )
    if not comparisons:
        lines.append("There are no verified moving points.")
    for item in comparisons:
        for row in item.moving:
            parts = [
                f"{_score_label(key)} {float(row.scores[key] or 0.0):.3f} versus "
                f"{_median([float(r.scores[key] or 0.0) for r in item.statics]):.3f}"
                for key in REAL_SCORES
            ]
            lines.append(
                f"- {item.recording} {item.source_frame}->{item.target_frame} "
                f"{row.review.point_id} (still n={len(item.statics)}): " + "; ".join(parts) + "."
            )
    moving = [row for item in comparisons for row in item.moving]
    objects = {row.review.object_id for row in moving}
    lines.extend(
        ["", f"Verified moving points: {len(moving)}, from {len(objects)} independent leaves.", ""]
    )
    lines.extend(
        [
            "**(3) Do the real recordings show that the neighborhood or temporal term "
            "is more useful than residual only?**",
            "",
        ]
    )
    separated: dict[str, int] = dict.fromkeys(REAL_SCORES, 0)
    for item in comparisons:
        for row in item.moving:
            for key in REAL_SCORES:
                moving_score = float(row.scores[key] or 0.0)
                if all(float(r.scores[key] or 0.0) > moving_score for r in item.statics):
                    separated[key] += 1
    if not moving:
        lines.append("No: there are no verified moving points in the real recordings.")
    elif len(set(separated.values())) == 1:
        lines.append(
            f"No. Of {len(moving)} verified moving points, each of the three scores ranks "
            f"{separated['residual_only']} below every same-frame still point, and the ranking "
            "is the same. The neighborhood and temporal terms do not separate any additional "
            "point. The sample is too small to conclude that those terms are useless."
        )
    else:
        lines.append(
            "Moving points ranked below every same-frame still point: "
            + ", ".join(f"{_score_label(k)} {v}" for k, v in separated.items())
            + f" (of {len(moving)})."
        )
    return lines


if __name__ == "__main__":
    raise SystemExit(main())
