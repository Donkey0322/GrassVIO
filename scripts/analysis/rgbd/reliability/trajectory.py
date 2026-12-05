"""Compare RGB-D VO before and after a frozen reliability filter.

The camera motion and the wind field are known. Ground truth, unfiltered
RGB-D VO, and reliability-filtered RGB-D VO stay on the same SIFT candidates.
Single-step displacement and the accumulated path are stored separately.
Nothing is fitted or scaled to make the paths overlap.

Temporal, persistence, depth, and appearance cues are held at 1 inside the
two-frame selector, so only the frozen spatial and deformation weights change
that score. This command does not search weights and does not read an IMU.
"""

# OpenCV and NumPy stubs leave image and solver values partially unknown.
# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false, reportUnknownVariableType=false

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shlex
import subprocess
import sys
from collections import defaultdict
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import cv2
import numpy as np

from channels.calibration import COLOR, DEPTH_SCALE
from channels.geometry import format_float64
from channels.rgbd.method.errors import FeatureError
from channels.rgbd.method.registry import match_method
from channels.rgbd.method.selection import select_matches
from channels.rgbd.method.types import MatchPair
from channels.rgbd.pose.depth_alignment import align_depth_to_color
from channels.rgbd.pose.pnp import MIN_POINTS, RANSAC_ITERATIONS, RANSAC_PX, estimate_pose
from channels.rgbd.reliability.config import document_hash, load_weight_artifact
from channels.rgbd.reliability.matches import (
    MatchCues,
    filter_scored_matches,
    fuse_match_cues,
    match_cues,
)
from channels.rgbd.reliability.scoring import (
    DEFORMATION_SCALE_PX,
    MIN_NEIGHBORS,
    RESIDUAL_SCALE_PX,
    SPATIAL_SCALE_PX,
    TEMPORAL_SCALE_PX,
    PredictedMotion,
    ReliabilityWeights,
)
from channels.rgbd.simulation.files import FRAME_INTERVAL_NS, filename
from channels.rgbd.simulation.loop_route import CameraView
from channels.rgbd.simulation.sequence import (
    GENERATOR_VERSION,
    ArcSpec,
    render_sequence,
    sequence_id,
    texture_hash,
)
from channels.rgbd.simulation.wind_motion import (
    WindField,
    bias_axis,
    material_shift_px,
    prediction_motion,
)
from channels.rgbd.trajectory.evaluation import (
    AccumulatedFrame,
    RelativeStep,
    accumulate,
    assert_truth_consistent,
    common_prefix,
    completed,
    displacement_mm,
    frame_errors,
    pair_errors,
    position_rmse,
    quantile,
    rotation_magnitude_deg,
    step_displacement,
    truth_relative,
    truth_trajectory,
)
from extract.recording import ensure_extract
from extract.repo import repo_root
from scripts.analysis.support.inputs import source_rows

MATCH_VERSION = "sift-mutual-lowe-0.8"
CUE_VERSION = "spatial-pair-cues-1"
SOLVER_VERSION = f"epnp-ransac-{RANSAC_PX:g}px-{RANSAC_ITERATIONS}-min{MIN_POINTS}"
MODULE = "scripts.analysis.rgbd.reliability.trajectory"

PAIR_COLUMNS = (
    "case_id",
    "sequence_id",
    "recording",
    "source_frame",
    "motion",
    "wind",
    "frame_count",
    "simulation_seed",
    "bias_deg",
    "pnp_seed",
    "retention",
    "weight_hash",
    "method",
    "pair_index",
    "frame_a",
    "frame_b",
    "timestamp_a_ns",
    "timestamp_b_ns",
    "elapsed_s",
    "r00",
    "r01",
    "r02",
    "r10",
    "r11",
    "r12",
    "r20",
    "r21",
    "r22",
    "tx_m",
    "ty_m",
    "tz_m",
    "step_dx_m",
    "step_dy_m",
    "step_dz_m",
    "rotation_magnitude_deg",
    "displacement_mm",
    "rotation_error_deg",
    "displacement_error_m",
    "success",
    "reason",
    "candidates",
    "with_depth",
    "scorable",
    "unscorable",
    "kept",
    "kept_scorable",
    "inliers",
    "reprojection_px",
    "dynamic_matches",
    "dynamic_visible",
    "nominal_area_fraction",
    "support_radius_px",
)
TRAJECTORY_COLUMNS = (
    "case_id",
    "sequence_id",
    "recording",
    "source_frame",
    "motion",
    "wind",
    "frame_count",
    "simulation_seed",
    "bias_deg",
    "pnp_seed",
    "retention",
    "weight_hash",
    "method",
    "frame",
    "timestamp_ns",
    "elapsed_s",
    "r00",
    "r01",
    "r02",
    "r10",
    "r11",
    "r12",
    "r20",
    "r21",
    "r22",
    "tx_m",
    "ty_m",
    "tz_m",
    "x_m",
    "y_m",
    "z_m",
    "reached",
    "position_error_m",
    "orientation_error_deg",
)
SUMMARY_COLUMNS = (
    "case_id",
    "sequence_id",
    "recording",
    "source_frame",
    "motion",
    "wind",
    "frame_count",
    "simulation_seed",
    "bias_deg",
    "pnp_seed",
    "retention",
    "weight_hash",
    "pair_count",
    "unfiltered_pair_success",
    "filtered_pair_success",
    "unfiltered_last_frame",
    "filtered_last_frame",
    "unfiltered_complete",
    "filtered_complete",
    "unfiltered_failed_frame",
    "filtered_failed_frame",
    "common_prefix_frame",
    "unfiltered_position_median_m",
    "filtered_position_median_m",
    "position_delta_m",
    "prefix_position_delta_m",
    "unfiltered_position_p95_m",
    "filtered_position_p95_m",
    "unfiltered_position_rmse_m",
    "filtered_position_rmse_m",
    "unfiltered_orientation_median_deg",
    "filtered_orientation_median_deg",
    "orientation_delta_deg",
    "unfiltered_end_position_m",
    "filtered_end_position_m",
    "unfiltered_end_orientation_deg",
    "filtered_end_orientation_deg",
    "outcome",
    "dynamic_fraction",
    "nominal_area_fraction",
    "support_radius_px",
    "mean_kept_scorable",
    "mean_scorable",
)
PREDICTION_COLUMNS = (
    "sequence_id",
    "pair_index",
    "bias_deg",
    "axis_x",
    "axis_y",
    "axis_z",
    "r00",
    "r01",
    "r02",
    "r10",
    "r11",
    "r12",
    "r20",
    "r21",
    "r22",
    "tx_m",
    "ty_m",
    "tz_m",
)
CASE_COLUMNS = (
    "case_id",
    "sequence_id",
    "recording",
    "source_frame",
    "motion",
    "wind",
    "frame_count",
    "simulation_seed",
    "bias_deg",
    "pnp_seed",
    "retention",
    "presentation",
)


@dataclass(frozen=True)
class Settings:
    profile: str
    frames: int
    motions: tuple[str, ...]
    winds: tuple[str, ...]
    biases: tuple[float, ...]
    simulation_seeds: tuple[int, ...]
    pnp_seeds: tuple[int, ...]
    retentions: tuple[float, ...]
    first_source_only: bool
    primary_retention: float
    border_px: int
    minimum_valid_fraction: float
    dynamic_motion_px: float
    tie_tolerance: float
    arc: ArcSpec
    presentation_motions: tuple[str, ...]
    presentation_winds: tuple[str, ...]
    presentation_biases: tuple[float, ...]
    presentation_retention: float
    weights_path: Path
    sources_experiment: str
    provenance: dict[str, object]
    metric_version: str
    interval_ns: int


@dataclass(frozen=True)
class SequenceTask:
    texture_path: str
    recording: str
    source_frame: int
    motion: str
    wind: str
    simulation_seed: int
    frames: int
    destination: str
    arc_radius_m: float
    arc_deg: float
    arc_yaw_deg: float
    border_px: int
    minimum_valid_fraction: float
    dynamic_motion_px: float
    tie_tolerance: float
    interval_ns: int
    biases: tuple[float, ...]
    retentions: tuple[float, ...]
    pnp_seeds: tuple[int, ...]
    weight_hash: str
    spatial: float
    deformation: float
    temporal: float
    persistence: float
    depth: float
    appearance: float
    baseline: float
    radius_px: float
    min_neighbors: int
    residual_scale_px: float
    spatial_scale_px: float
    deformation_scale_px: float
    temporal_scale_px: float
    force: bool


@dataclass(frozen=True)
class SolvedStep:
    step: RelativeStep
    inliers: int
    with_depth: int
    reprojection_px: float | None
    candidates: int
    scorable: int
    unscorable: int
    kept: int
    kept_scorable: int
    dynamic_matches: int
    dynamic_visible: int
    nominal_area_fraction: float
    support_radius_px: float


@dataclass(frozen=True)
class CaseSpec:
    recording: str
    source_frame: int
    motion: str
    wind: str
    simulation_seed: int
    frames: int
    bias: float
    pnp_seed: int
    retention: float

    @property
    def sequence(self) -> str:
        return sequence_id(
            self.recording,
            self.source_frame,
            self.motion,
            self.wind,
            self.simulation_seed,
            self.frames,
        )

    @property
    def case_id(self) -> str:
        return f"{self.sequence}_b{self.bias:.2f}_p{self.pnp_seed}_r{self.retention:.2f}"


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    try:
        settings = load_settings(args.config, args.profile, args.weights)
        sources = _sources(settings, args.sources, args.bag)
        _require_scales(load_weight_artifact(settings.weights_path))
        if args.list:
            for case in iter_cases(settings, sources):
                print(case.case_id)
        if args.dry_run or args.list:
            if args.dry_run:
                _print_plan(settings, sources, args)
            return 0
        execute(settings, sources, args)
    except (FeatureError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


def load_settings(path: Path, profile: str, weights: Path | None) -> Settings:
    """Merge one profile over the tracked experiment document."""
    document = json.loads(_resolve(path).read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise FeatureError(f"{path} must contain a JSON object")
    section = document.get(profile)
    if not isinstance(section, dict):
        raise FeatureError(f"{path} has no {profile} profile")
    merged: dict[str, object] = {
        key: value for key, value in document.items() if key not in {"smoke", "main", "retention"}
    }
    merged.update(section)
    arc_document = _object(merged.get("gentle_arc"), "gentle_arc")
    presentation = _object(merged.get("presentation"), "presentation")
    provenance = merged.get("provenance")
    if not isinstance(provenance, dict):
        provenance = {}
    weights_path = (
        _resolve(weights) if weights is not None else _resolve(Path(str(merged["weights"])))
    )
    if not weights_path.is_file():
        raise FeatureError(f"weights file not found: {weights_path}")
    interval = _integer(merged, "frame_interval_ns")
    if interval != FRAME_INTERVAL_NS:
        raise FeatureError(
            f"frame_interval_ns {interval} does not match the sequence writer {FRAME_INTERVAL_NS}"
        )
    settings = Settings(
        profile=profile,
        frames=_integer(merged, "frames"),
        motions=_strings(merged, "motion_profiles"),
        winds=_strings(merged, "wind_profiles"),
        biases=_floats(merged, "prediction_bias_deg"),
        simulation_seeds=_integers(merged, "simulation_seeds"),
        pnp_seeds=_integers(merged, "pnp_seeds"),
        retentions=_floats(merged, "retentions"),
        first_source_only=bool(merged.get("first_source_only")),
        primary_retention=_number(merged, "primary_retention"),
        border_px=_integer(merged, "border_px"),
        minimum_valid_fraction=_number(merged, "minimum_valid_fraction"),
        dynamic_motion_px=_number(merged, "dynamic_motion_px"),
        tie_tolerance=_number(merged, "tie_tolerance"),
        arc=ArcSpec(
            radius_m=_number(arc_document, "radius_m"),
            arc_deg=_number(arc_document, "arc_deg"),
            yaw_deg=_number(arc_document, "yaw_deg"),
        ),
        presentation_motions=_strings(presentation, "motions"),
        presentation_winds=_strings(presentation, "winds"),
        presentation_biases=_floats(presentation, "biases_deg"),
        presentation_retention=_number(presentation, "retention"),
        weights_path=weights_path,
        sources_experiment=str(merged.get("sources_experiment") or ""),
        provenance=cast("dict[str, object]", provenance),
        metric_version=str(merged.get("metric_version") or ""),
        interval_ns=interval,
    )
    _validate(settings)
    return settings


def iter_cases(
    settings: Settings,
    sources: list[tuple[str, int]],
) -> list[CaseSpec]:
    cases: list[CaseSpec] = []
    for recording, frame in sources:
        for motion in settings.motions:
            for wind in settings.winds:
                for simulation_seed in settings.simulation_seeds:
                    for bias in settings.biases:
                        for pnp_seed in settings.pnp_seeds:
                            for retention in settings.retentions:
                                cases.append(
                                    CaseSpec(
                                        recording,
                                        frame,
                                        motion,
                                        wind,
                                        simulation_seed,
                                        settings.frames,
                                        bias,
                                        pnp_seed,
                                        retention,
                                    )
                                )
    return cases


def execute(
    settings: Settings,
    sources: list[tuple[str, int]],
    args: argparse.Namespace,
) -> None:
    """Render, estimate, and write the current schedule. Caches that still match are reused."""
    artifact = load_weight_artifact(settings.weights_path)
    _require_scales(artifact)
    weight_hash = hashlib.sha256(settings.weights_path.read_bytes()).hexdigest()
    schedule = _schedule_hash(settings, sources, weight_hash)
    run_id = f"{settings.profile}-{schedule[:12]}"
    root = repo_root()
    out = args.out or (root / "out" / "analysis" / "rgbd" / "reliability" / "trajectory" / run_id)
    simulation = args.simulation_root or (
        root / "out" / "simulation" / "rgbd" / "reliability_trajectory" / _simulation_id(settings)
    )
    _reject_stale(out, schedule, bool(args.force))
    out.mkdir(parents=True, exist_ok=True)
    tasks = [
        _task(
            settings,
            recording,
            frame,
            motion,
            wind,
            simulation_seed,
            simulation,
            weight_hash,
            artifact.weights,
            artifact.radius_px,
            artifact.min_neighbors,
            artifact.residual_scale_px,
            artifact.spatial_scale_px,
            artifact.deformation_scale_px,
            artifact.temporal_scale_px,
            bool(args.force),
            args.source_root,
            args.data,
        )
        for recording, frame in sources
        for motion in settings.motions
        for wind in settings.winds
        for simulation_seed in settings.simulation_seeds
    ]
    print(
        f"run {run_id}: {len(tasks)} sequences, {len(iter_cases(settings, sources))} cases",
        flush=True,
    )
    worker = _worker_entry()
    if args.jobs < 1:
        raise FeatureError("--jobs must be at least 1")
    if args.jobs == 1:
        results = [worker(task) for task in tasks]
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            results = list(pool.map(worker, tasks))
    pairs: list[dict[str, str]] = []
    trajectories: list[dict[str, str]] = []
    summaries: list[dict[str, str]] = []
    predictions: list[dict[str, str]] = []
    for result in results:
        pairs.extend(result["pairs"])
        trajectories.extend(result["trajectories"])
        summaries.extend(result["summaries"])
        predictions.extend(result["predictions"])
    cases = [
        _case_row(case, _is_presentation(case, settings)) for case in iter_cases(settings, sources)
    ]
    _write_csv(out / "cases.csv", CASE_COLUMNS, cases)
    _write_csv(out / "pairs.csv", PAIR_COLUMNS, pairs)
    _write_csv(out / "trajectories.csv", TRAJECTORY_COLUMNS, trajectories)
    _write_csv(out / "summary.csv", SUMMARY_COLUMNS, summaries)
    _write_csv(out / "predictions.csv", PREDICTION_COLUMNS, predictions)
    subgroups = subgroup_rows(summaries)
    _write_csv(out / "subgroup_summary.csv", _subgroup_columns(subgroups), subgroups)
    retention = retention_rows(summaries)
    _write_csv(out / "retention_summary.csv", _retention_columns(retention), retention)
    _write_documents(out, settings, sources, schedule, weight_hash, run_id, simulation, args)
    report = _report(settings, summaries, retention, weight_hash, run_id)
    (out / "report.md").write_text(report, encoding="utf-8")
    plot_out = root / "out" / "plots" / "reliability_trajectory" / run_id
    command = (
        "python -m scripts.plot.reliability_trajectory "
        f"--input {shlex.quote(str(out))} --out {shlex.quote(str(plot_out))}"
    )
    (out / "commands.txt").write_text(_commands(out, plot_out), encoding="utf-8")
    from scripts.analysis.simulation_tables import publish_in_place

    publish_in_place(out / "trajectories.csv", "trajectory", simulation)
    print(f"analysis: {out}", flush=True)
    print(f"plot: {command}", flush=True)


def build_case_rows(
    identity: dict[str, str],
    truth_frames: tuple[AccumulatedFrame, ...],
    truth_steps: list[RelativeStep],
    unfiltered: list[SolvedStep],
    filtered: list[SolvedStep],
    interval_ns: int,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Pair rows stay independent. The accumulated path stops at the first failure."""
    if not (len(truth_steps) == len(unfiltered) == len(filtered)):
        raise ValueError("truth and both estimates need one step per adjacent pair")
    pair_rows: list[dict[str, str]] = []
    methods: tuple[tuple[str, list[RelativeStep], list[SolvedStep] | None], ...] = (
        ("ground_truth", truth_steps, None),
        ("unfiltered", [item.step for item in unfiltered], unfiltered),
        ("filtered", [item.step for item in filtered], filtered),
    )
    for name, steps, solved in methods:
        for index, step in enumerate(steps):
            facts = None if solved is None else solved[index]
            truth = truth_steps[index]
            pair_rows.append(_pair_row(identity, name, index, step, truth, facts, interval_ns))
    frame_rows: list[dict[str, str]] = []
    accumulated = {
        "ground_truth": truth_frames,
        "unfiltered": accumulate([item.step for item in unfiltered]),
        "filtered": accumulate([item.step for item in filtered]),
    }
    for name, frames in accumulated.items():
        for frame in frames:
            frame_rows.append(
                _frame_row(identity, name, frame, truth_frames[frame.index], interval_ns)
            )
    return pair_rows, frame_rows


def summarize_case(
    identity: dict[str, str],
    truth_frames: tuple[AccumulatedFrame, ...],
    unfiltered_steps: list[SolvedStep],
    filtered_steps: list[SolvedStep],
    tie_tolerance: float,
) -> dict[str, str]:
    """Decide the outcome from per-frame position error, not the endpoint.

    The position value is the median of the camera-center error at every frame
    after frame 0. Improved, unchanged, and degraded require both trajectories
    to reach the scheduled last frame. Orientation is recorded separately and
    does not choose the label.
    """
    unfiltered = accumulate([item.step for item in unfiltered_steps])
    filtered = accumulate([item.step for item in filtered_steps])
    scheduled = len(truth_frames)
    prefix = min(
        common_prefix(unfiltered, truth_frames),
        common_prefix(filtered, truth_frames),
        common_prefix(unfiltered, filtered),
    )
    unfiltered_position, unfiltered_angle = _accuracy(unfiltered, truth_frames, prefix)
    filtered_position, filtered_angle = _accuracy(filtered, truth_frames, prefix)
    unfiltered_median = quantile(unfiltered_position, 0.5)
    filtered_median = quantile(filtered_position, 0.5)
    unfiltered_angle_median = quantile(unfiltered_angle, 0.5)
    filtered_angle_median = quantile(filtered_angle, 0.5)
    prefix_delta = _subtract(filtered_median, unfiltered_median)
    both_complete = completed(unfiltered, scheduled) and completed(filtered, scheduled)
    position_delta = prefix_delta if both_complete else None
    orientation_delta = (
        _subtract(filtered_angle_median, unfiltered_angle_median) if both_complete else None
    )
    visible = [item.dynamic_visible for item in filtered_steps]
    moving = [item.dynamic_matches for item in filtered_steps]
    dynamic = None if sum(visible) == 0 else sum(moving) / sum(visible)
    row = dict(identity)
    row.update(
        {
            "pair_count": str(len(unfiltered_steps)),
            "unfiltered_pair_success": str(sum(item.step.ok for item in unfiltered_steps)),
            "filtered_pair_success": str(sum(item.step.ok for item in filtered_steps)),
            "unfiltered_last_frame": str(_last_reached(unfiltered)),
            "filtered_last_frame": str(_last_reached(filtered)),
            "unfiltered_complete": "yes" if completed(unfiltered, scheduled) else "no",
            "filtered_complete": "yes" if completed(filtered, scheduled) else "no",
            "unfiltered_failed_frame": _failed_frame(unfiltered),
            "filtered_failed_frame": _failed_frame(filtered),
            "common_prefix_frame": str(prefix),
            "unfiltered_position_median_m": _cell(unfiltered_median if both_complete else None),
            "filtered_position_median_m": _cell(filtered_median if both_complete else None),
            "position_delta_m": _cell(position_delta),
            "prefix_position_delta_m": _cell(prefix_delta),
            "unfiltered_position_p95_m": _cell(
                quantile(unfiltered_position, 0.95) if both_complete else None
            ),
            "filtered_position_p95_m": _cell(
                quantile(filtered_position, 0.95) if both_complete else None
            ),
            "unfiltered_position_rmse_m": _cell(
                position_rmse(unfiltered_position) if both_complete else None
            ),
            "filtered_position_rmse_m": _cell(
                position_rmse(filtered_position) if both_complete else None
            ),
            "unfiltered_orientation_median_deg": _cell(
                unfiltered_angle_median if both_complete else None
            ),
            "filtered_orientation_median_deg": _cell(
                filtered_angle_median if both_complete else None
            ),
            "orientation_delta_deg": _cell(orientation_delta),
            "unfiltered_end_position_m": _end_position(unfiltered, truth_frames),
            "filtered_end_position_m": _end_position(filtered, truth_frames),
            "unfiltered_end_orientation_deg": _end_orientation(unfiltered, truth_frames),
            "filtered_end_orientation_deg": _end_orientation(filtered, truth_frames),
            "outcome": _outcome(position_delta, both_complete, tie_tolerance),
            "dynamic_fraction": _cell(dynamic),
            "nominal_area_fraction": _cell(
                filtered_steps[0].nominal_area_fraction if filtered_steps else None
            ),
            "support_radius_px": _cell(
                filtered_steps[0].support_radius_px if filtered_steps else None
            ),
            "mean_kept_scorable": _cell(
                sum(item.kept_scorable for item in filtered_steps) / len(filtered_steps)
                if filtered_steps
                else None
            ),
            "mean_scorable": _cell(
                sum(item.scorable for item in filtered_steps) / len(filtered_steps)
                if filtered_steps
                else None
            ),
        }
    )
    return {key: row.get(key, "") for key in SUMMARY_COLUMNS}


def subgroup_rows(summaries: list[dict[str, str]]) -> list[dict[str, str]]:
    """Average one value per sequence. Wind and bias stay in separate rows."""
    grouped: dict[tuple[str, str, str, str], list[dict[str, str]]] = defaultdict(list)
    wind_groups: dict[tuple[str, str, str, str], list[dict[str, str]]] = defaultdict(list)
    for row in summaries:
        grouped[(row["motion"], row["wind"], row["bias_deg"], row["retention"])].append(row)
        wind_groups[("", row["wind"], row["bias_deg"], row["retention"])].append(row)
    rows = [_aggregate("cell", key, value) for key, value in sorted(grouped.items())]
    rows.extend(_aggregate("wind_bias", key, value) for key, value in sorted(wind_groups.items()))
    return rows


def retention_rows(summaries: list[dict[str, str]]) -> list[dict[str, str]]:
    """Retention sweep. A shorter failed path is counted as incomplete, not as a win."""
    grouped: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    for row in summaries:
        grouped[(row["retention"], row["wind"], row["bias_deg"])].append(row)
        grouped[(row["retention"], "", "")].append(row)
    table: list[dict[str, str]] = []
    for key in sorted(grouped):
        rows = grouped[key]
        deltas = [_optional(row["position_delta_m"]) for row in rows]
        angles = [_optional(row["orientation_delta_deg"]) for row in rows]
        usable = [value for value in deltas if value is not None]
        usable_angles = [value for value in angles if value is not None]
        table.append(
            {
                "retention": key[0],
                "wind": key[1],
                "bias_deg": key[2],
                "sequences": str(len({row["sequence_id"] for row in rows})),
                "cases": str(len(rows)),
                "both_complete": str(sum(row["outcome"] != "incomplete" for row in rows)),
                "improved": str(sum(row["outcome"] == "improved" for row in rows)),
                "unchanged": str(sum(row["outcome"] == "unchanged" for row in rows)),
                "degraded": str(sum(row["outcome"] == "degraded" for row in rows)),
                "incomplete": str(sum(row["outcome"] == "incomplete" for row in rows)),
                "median_position_delta_m": _cell(quantile(usable, 0.5)),
                "median_orientation_delta_deg": _cell(quantile(usable_angles, 0.5)),
                "filtered_completion": _rate(row["filtered_complete"] == "yes" for row in rows),
                "unfiltered_completion": _rate(row["unfiltered_complete"] == "yes" for row in rows),
            }
        )
    return table


def match_cache_key(
    image_a: np.ndarray,
    image_b: np.ndarray,
    mask_a: np.ndarray,
    mask_b: np.ndarray,
) -> str:
    return _digest(
        MATCH_VERSION.encode(),
        _array_bytes(image_a),
        _array_bytes(image_b),
        _array_bytes(mask_a),
        _array_bytes(mask_b),
    )


def cue_cache_key(
    match_key: str,
    depth_mm: np.ndarray,
    rotation: np.ndarray,
    translation: np.ndarray,
    radius_px: float,
    min_neighbors: int,
    scales: tuple[float, float, float, float],
) -> str:
    scale_text = ",".join(format_float64(value) for value in scales)
    return _digest(
        CUE_VERSION.encode(),
        match_key.encode(),
        _array_bytes(depth_mm),
        _array_bytes(rotation),
        _array_bytes(translation),
        f"{format_float64(radius_px)}:{min_neighbors}:{scale_text}".encode(),
    )


def pose_cache_key(
    match_key: str,
    depth_mm: np.ndarray,
    indexes: tuple[int, ...],
    seed: int,
    camera: np.ndarray,
) -> str:
    index_text = ",".join(str(index) for index in indexes)
    return _digest(
        SOLVER_VERSION.encode(),
        match_key.encode(),
        _array_bytes(depth_mm),
        index_text.encode(),
        str(seed).encode(),
        _array_bytes(camera),
    )


def run_sequence_task(task: SequenceTask) -> dict[str, list[dict[str, str]]]:
    print(f"sequence {Path(task.destination).name}", flush=True)
    texture = _read_color(Path(task.texture_path))
    rendered = render_sequence(
        texture_bgr=texture,
        recording=task.recording,
        source_frame=task.source_frame,
        motion=task.motion,
        wind=task.wind,
        simulation_seed=task.simulation_seed,
        frames=task.frames,
        destination=Path(task.destination),
        arc=ArcSpec(task.arc_radius_m, task.arc_deg, task.arc_yaw_deg),
        border_px=task.border_px,
        minimum_valid_fraction=task.minimum_valid_fraction,
        interval_ns=task.interval_ns,
        texture_hash=texture_hash(texture),
        force=task.force,
    )
    assert_truth_consistent(rendered.views)
    return _collect_sequence(
        task,
        rendered.views,
        rendered.homographies,
        rendered.field,
        float(rendered.field.area_fraction),
        float(rendered.field.radius_px),
    )


def _collect_sequence(
    task: SequenceTask,
    views: tuple[CameraView, ...],
    homographies: tuple[np.ndarray, ...],
    field: WindField,
    nominal_area: float,
    support_radius: float,
) -> dict[str, list[dict[str, str]]]:
    """Estimate every pair once, then expand the three series for each case."""
    camera = COLOR.matrix()
    weights = ReliabilityWeights(
        spatial=task.spatial,
        deformation=task.deformation,
        temporal=task.temporal,
        persistence=task.persistence,
        depth=task.depth,
        appearance=task.appearance,
        baseline=task.baseline,
    )
    pair_bank: list[dict[str, object]] = []
    predictions: list[dict[str, str]] = []
    sequence_name = sequence_id(
        task.recording,
        task.source_frame,
        task.motion,
        task.wind,
        task.simulation_seed,
        task.frames,
    )
    for index, (previous, current) in enumerate(zip(views, views[1:], strict=False)):
        matches, dynamic, visible, match_key, depth = _pair_inputs(
            task, Path(task.destination), homographies, field, previous, current, index
        )
        truth = truth_relative(previous, current)
        if truth.rotation is None or truth.translation is None:
            raise FeatureError("ground-truth relative pose is missing")
        unfiltered = {
            seed: _solve_cached(
                task,
                match_key,
                depth,
                matches,
                tuple(range(len(matches))),
                seed,
                camera,
                0,
                0,
                len(matches),
                len(matches),
                dynamic,
                visible,
                nominal_area,
                support_radius,
            )
            for seed in task.pnp_seeds
        }
        filtered: dict[tuple[float, float, int], SolvedStep] = {}
        for bias in task.biases:
            axis = np.asarray(bias_axis(task.simulation_seed, bias), dtype=np.float64)
            predicted_rotation, predicted_translation = prediction_motion(
                truth.rotation, truth.translation, bias, axis
            )
            predictions.append(
                _prediction_row(
                    sequence_name,
                    index,
                    bias,
                    axis,
                    predicted_rotation,
                    predicted_translation,
                )
            )
            cues = _cues_cached(
                task,
                match_key,
                depth,
                matches,
                predicted_rotation,
                predicted_translation,
                camera,
                task.radius_px,
            )
            scores = fuse_match_cues(cues, weights)
            for retention in task.retentions:
                decision = filter_scored_matches(matches, scores, "spatial", retention)
                indexes = _kept_indexes(matches, decision.kept)
                for seed in task.pnp_seeds:
                    if indexes == tuple(range(len(matches))):
                        base = unfiltered[seed]
                        filtered[(bias, retention, seed)] = SolvedStep(
                            base.step,
                            base.inliers,
                            base.with_depth,
                            base.reprojection_px,
                            decision.candidates,
                            decision.scorable,
                            decision.unscorable,
                            len(decision.kept),
                            decision.kept_scored,
                            sum(dynamic),
                            sum(visible),
                            nominal_area,
                            support_radius,
                        )
                    else:
                        filtered[(bias, retention, seed)] = _solve_cached(
                            task,
                            match_key,
                            depth,
                            matches,
                            indexes,
                            seed,
                            camera,
                            decision.scorable,
                            decision.unscorable,
                            len(decision.kept),
                            decision.kept_scored,
                            dynamic,
                            visible,
                            nominal_area,
                            support_radius,
                        )
        pair_bank.append(
            {
                "truth": truth,
                "unfiltered": unfiltered,
                "filtered": filtered,
            }
        )
    truth_frames = truth_trajectory(views)
    truth_steps = [cast("RelativeStep", item["truth"]) for item in pair_bank]
    pairs: list[dict[str, str]] = []
    trajectories: list[dict[str, str]] = []
    summaries: list[dict[str, str]] = []
    for bias in task.biases:
        for retention in task.retentions:
            for seed in task.pnp_seeds:
                identity = _identity(task, bias, seed, retention)
                unfiltered_steps = [
                    cast("dict[int, SolvedStep]", item["unfiltered"])[seed] for item in pair_bank
                ]
                filtered_steps = [
                    cast("dict[tuple[float, float, int], SolvedStep]", item["filtered"])[
                        (bias, retention, seed)
                    ]
                    for item in pair_bank
                ]
                pair_rows, frame_rows = build_case_rows(
                    identity,
                    truth_frames,
                    truth_steps,
                    unfiltered_steps,
                    filtered_steps,
                    task.interval_ns,
                )
                pairs.extend(pair_rows)
                trajectories.extend(frame_rows)
                summaries.append(
                    summarize_case(
                        identity,
                        truth_frames,
                        unfiltered_steps,
                        filtered_steps,
                        task.tie_tolerance,
                    )
                )
    return {
        "pairs": pairs,
        "trajectories": trajectories,
        "summaries": summaries,
        "predictions": predictions,
    }


def _parser() -> argparse.ArgumentParser:
    root = repo_root()
    parser = argparse.ArgumentParser(
        description="Evaluate frozen reliability filtering on known camera motion."
    )
    parser.add_argument("--profile", required=True, choices=("smoke", "main", "retention"))
    parser.add_argument(
        "--config",
        type=Path,
        default=root / "data" / "experiments" / "reliability_trajectory.json",
    )
    parser.add_argument(
        "--sources",
        type=Path,
        default=root / "data" / "experiments" / "sources.csv",
    )
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--bag", action="append", default=None)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--simulation-root", type=Path)
    parser.add_argument("--source-root", type=Path, default=root / "out" / "extract")
    parser.add_argument("--data", type=Path, default=root / "data")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser


def _validate(settings: Settings) -> None:
    if settings.frames < 2:
        raise FeatureError("frames must be at least 2")
    if any(not 0.0 <= value <= 1.0 for value in settings.retentions):
        raise FeatureError("retentions must be inside [0, 1]")
    if not 0.0 <= settings.minimum_valid_fraction <= 1.0:
        raise FeatureError("minimum_valid_fraction must be inside [0, 1]")
    if not settings.motions or not settings.winds or not settings.biases:
        raise FeatureError("motion, wind, and bias lists must not be empty")
    if not settings.sources_experiment:
        raise FeatureError("sources_experiment is required")


def _sources(
    settings: Settings,
    path: Path,
    bags: list[str] | None,
) -> list[tuple[str, int]]:
    rows = source_rows(settings.sources_experiment, _resolve(path))
    if bags:
        wanted = set(bags)
        rows = [row for row in rows if row[0] in wanted]
        missing = wanted.difference(row[0] for row in rows)
        if missing:
            names = ", ".join(sorted(missing))
            raise FeatureError(f"no {settings.sources_experiment} source for {names}")
    if not rows:
        raise FeatureError("no sources selected")
    if settings.first_source_only:
        return rows[:1]
    return rows


def _require_scales(artifact: object) -> None:
    from channels.rgbd.reliability.config import WeightArtifact

    if not isinstance(artifact, WeightArtifact):
        raise FeatureError("weights artifact is missing")
    checks = (
        ("min_neighbors", float(artifact.min_neighbors), float(MIN_NEIGHBORS)),
        ("residual scale", artifact.residual_scale_px, RESIDUAL_SCALE_PX),
        ("spatial scale", artifact.spatial_scale_px, SPATIAL_SCALE_PX),
        ("deformation scale", artifact.deformation_scale_px, DEFORMATION_SCALE_PX),
        ("temporal scale", artifact.temporal_scale_px, TEMPORAL_SCALE_PX),
    )
    for name, frozen, used in checks:
        if abs(frozen - used) > 1e-9:
            raise FeatureError(
                f"frozen {name} is {frozen}, but the scorer uses {used}. "
                "Refusing to evaluate a setting the scorer would ignore."
            )


def _print_plan(
    settings: Settings,
    sources: list[tuple[str, int]],
    args: argparse.Namespace,
) -> None:
    sequences = (
        len(sources) * len(settings.motions) * len(settings.winds) * len(settings.simulation_seeds)
    )
    pairs = sequences * (settings.frames - 1)
    cases = iter_cases(settings, sources)
    identical = sum(abs(value - 1.0) <= 1e-12 for value in settings.retentions)
    varied = len(settings.retentions) - identical
    unfiltered = pairs * len(settings.pnp_seeds)
    filtered = pairs * len(settings.pnp_seeds) * len(settings.biases) * varied
    presentation = sum(_is_presentation(case, settings) for case in cases)
    print(f"profile: {settings.profile}")
    print(f"frames: {settings.frames}")
    print(f"sources: {len(sources)}")
    print(f"sequences: {sequences}")
    print(f"pairs: {pairs}")
    print(f"cases: {len(cases)}")
    print(f"unfiltered solves: {unfiltered}")
    print(f"filtered solves: {filtered}")
    print(f"solves including retention 1.00 reused from unfiltered: {unfiltered + filtered}")
    print(f"presentation figures: {presentation}")
    print(f"weights: {settings.weights_path}")
    print(f"source root: {args.source_root}")
    print(f"simulation root: {args.simulation_root or '(default)'}")
    print(f"out: {args.out or '(default)'}")


def _schedule_hash(
    settings: Settings,
    sources: list[tuple[str, int]],
    weight_hash: str,
) -> str:
    payload = {
        "metric_version": settings.metric_version,
        "profile": settings.profile,
        "frames": settings.frames,
        "motions": list(settings.motions),
        "winds": list(settings.winds),
        "biases": [format_float64(value) for value in settings.biases],
        "simulation_seeds": list(settings.simulation_seeds),
        "pnp_seeds": list(settings.pnp_seeds),
        "retentions": [format_float64(value) for value in settings.retentions],
        "first_source_only": settings.first_source_only,
        "border_px": settings.border_px,
        "minimum_valid_fraction": format_float64(settings.minimum_valid_fraction),
        "dynamic_motion_px": format_float64(settings.dynamic_motion_px),
        "tie_tolerance": format_float64(settings.tie_tolerance),
        "arc": {
            "radius_m": format_float64(settings.arc.radius_m),
            "arc_deg": format_float64(settings.arc.arc_deg),
            "yaw_deg": format_float64(settings.arc.yaw_deg),
        },
        "interval_ns": settings.interval_ns,
        "sources": [[recording, frame] for recording, frame in sources],
        "weights_sha256": weight_hash,
        "solver": SOLVER_VERSION,
        "matcher": MATCH_VERSION,
        "cues": CUE_VERSION,
        "generator": GENERATOR_VERSION,
    }
    return document_hash(payload)


def _simulation_id(settings: Settings) -> str:
    payload = {
        "generator": GENERATOR_VERSION,
        "border_px": settings.border_px,
        "interval_ns": settings.interval_ns,
        "width": COLOR.width,
        "height": COLOR.height,
        "depth_scale": format_float64(DEPTH_SCALE),
        "arc": {
            "radius_m": format_float64(settings.arc.radius_m),
            "arc_deg": format_float64(settings.arc.arc_deg),
            "yaw_deg": format_float64(settings.arc.yaw_deg),
        },
    }
    return document_hash(payload)[:12]


def _reject_stale(path: Path, schedule: str, force: bool) -> None:
    marker = path / "inputs.json"
    if not marker.is_file():
        return
    saved = json.loads(marker.read_text(encoding="utf-8"))
    if saved.get("schedule_hash") == schedule or force:
        return
    raise FeatureError(
        f"{path} belongs to schedule {saved.get('schedule_hash')}; "
        f"the current schedule is {schedule}. Use a new --out or pass --force."
    )


def _task(
    settings: Settings,
    recording: str,
    frame: int,
    motion: str,
    wind: str,
    simulation_seed: int,
    simulation: Path,
    weight_hash: str,
    weights: ReliabilityWeights,
    radius_px: float,
    min_neighbors: int,
    residual_scale_px: float,
    spatial_scale_px: float,
    deformation_scale_px: float,
    temporal_scale_px: float,
    force: bool,
    source_root: Path,
    data_root: Path,
) -> SequenceTask:
    dataset = ensure_extract(recording, source_root, data_root)
    texture = dataset / "rgb" / filename(frame, 6)
    if not texture.is_file():
        bag = data_root / f"{recording}.db3"
        raise FeatureError(
            f"recording {recording} frame {frame} is missing at {texture}; bag path {bag}"
        )
    return SequenceTask(
        texture_path=str(texture),
        recording=recording,
        source_frame=frame,
        motion=motion,
        wind=wind,
        simulation_seed=simulation_seed,
        frames=settings.frames,
        destination=str(
            simulation
            / sequence_id(recording, frame, motion, wind, simulation_seed, settings.frames)
        ),
        arc_radius_m=settings.arc.radius_m,
        arc_deg=settings.arc.arc_deg,
        arc_yaw_deg=settings.arc.yaw_deg,
        border_px=settings.border_px,
        minimum_valid_fraction=settings.minimum_valid_fraction,
        dynamic_motion_px=settings.dynamic_motion_px,
        tie_tolerance=settings.tie_tolerance,
        interval_ns=settings.interval_ns,
        biases=settings.biases,
        retentions=settings.retentions,
        pnp_seeds=settings.pnp_seeds,
        weight_hash=weight_hash,
        spatial=weights.spatial,
        deformation=weights.deformation,
        temporal=weights.temporal,
        persistence=weights.persistence,
        depth=weights.depth,
        appearance=weights.appearance,
        baseline=weights.baseline,
        radius_px=radius_px,
        min_neighbors=min_neighbors,
        residual_scale_px=residual_scale_px,
        spatial_scale_px=spatial_scale_px,
        deformation_scale_px=deformation_scale_px,
        temporal_scale_px=temporal_scale_px,
        force=force,
    )


def _worker_entry():
    if __name__ == MODULE:
        return run_sequence_task
    from scripts.analysis.rgbd.reliability.trajectory import run_sequence_task as worker

    return worker


def _is_presentation(case: CaseSpec, settings: Settings) -> bool:
    return (
        case.motion in settings.presentation_motions
        and case.wind in settings.presentation_winds
        and any(abs(case.bias - value) <= 1e-9 for value in settings.presentation_biases)
        and abs(case.retention - settings.presentation_retention) <= 1e-9
        and case.simulation_seed == settings.simulation_seeds[0]
        and case.pnp_seed == settings.pnp_seeds[0]
    )


def _case_row(case: CaseSpec, presentation: bool) -> dict[str, str]:
    return {
        "case_id": case.case_id,
        "sequence_id": case.sequence,
        "recording": case.recording,
        "source_frame": str(case.source_frame),
        "motion": case.motion,
        "wind": case.wind,
        "frame_count": str(case.frames),
        "simulation_seed": str(case.simulation_seed),
        "bias_deg": format_float64(case.bias),
        "pnp_seed": str(case.pnp_seed),
        "retention": format_float64(case.retention),
        "presentation": "yes" if presentation else "no",
    }


def _identity(task: SequenceTask, bias: float, seed: int, retention: float) -> dict[str, str]:
    case = CaseSpec(
        task.recording,
        task.source_frame,
        task.motion,
        task.wind,
        task.simulation_seed,
        task.frames,
        bias,
        seed,
        retention,
    )
    row = _case_row(case, False)
    row["weight_hash"] = task.weight_hash
    return row


def _pair_inputs(
    task: SequenceTask,
    path: Path,
    homographies: tuple[np.ndarray, ...],
    field: WindField,
    previous: CameraView,
    current: CameraView,
    index: int,
) -> tuple[list[MatchPair], list[int], list[int], str, np.ndarray]:
    image_a = _read_color(path / "dataset" / "rgb" / filename(previous.index, 6))
    image_b = _read_color(path / "dataset" / "rgb" / filename(current.index, 6))
    mask_a = _read_mask(path / "dataset" / "valid" / filename(previous.index, 6))
    mask_b = _read_mask(path / "dataset" / "valid" / filename(current.index, 6))
    raw_depth = _read_depth(path / "dataset" / "depth" / filename(previous.index, 6))
    aligned = align_depth_to_color(raw_depth)
    key = match_cache_key(image_a, image_b, mask_a, mask_b)
    label_key = _digest(
        key.encode(),
        f"{format_float64(task.dynamic_motion_px)}:{task.border_px}".encode(),
    )
    cache = path / "cache" / "matches" / f"pair_{index:04d}.npz"
    loaded = None if task.force else _load_keyed(cache, key)
    if loaded is not None and str(loaded["label_key"]) == label_key:
        return (
            _pairs_from(loaded["x_a"], loaded["y_a"], loaded["x_b"], loaded["y_b"]),
            [int(value) for value in np.asarray(loaded["dynamic"]).reshape(-1)],
            [int(value) for value in np.asarray(loaded["visible"]).reshape(-1)],
            key,
            aligned,
        )
    if loaded is None:
        gray_a = np.asarray(cv2.cvtColor(image_a, cv2.COLOR_BGR2GRAY))
        gray_b = np.asarray(cv2.cvtColor(image_b, cv2.COLOR_BGR2GRAY))
        matched = match_method("sift", gray_a, gray_b)
        matches = [
            pair
            for pair in select_matches(list(matched["matches"])).ratio_kept
            if _inside(mask_a, float(pair["x_a"]), float(pair["y_a"]))
            and _inside(mask_b, float(pair["x_b"]), float(pair["y_b"]))
        ]
    else:
        matches = _pairs_from(loaded["x_a"], loaded["y_a"], loaded["x_b"], loaded["y_b"])
    dynamic, visible = _diagnose(
        matches,
        homographies[previous.index],
        homographies[current.index],
        field,
        previous.index,
        current.index,
        task.dynamic_motion_px,
        task.border_px,
    )
    _save_arrays(
        cache,
        {
            "key": np.array(key),
            "label_key": np.array(label_key),
            "x_a": np.array([float(pair["x_a"]) for pair in matches], dtype=np.float64),
            "y_a": np.array([float(pair["y_a"]) for pair in matches], dtype=np.float64),
            "x_b": np.array([float(pair["x_b"]) for pair in matches], dtype=np.float64),
            "y_b": np.array([float(pair["y_b"]) for pair in matches], dtype=np.float64),
            "dynamic": np.array(dynamic, dtype=np.uint8),
            "visible": np.array(visible, dtype=np.uint8),
        },
    )
    return matches, dynamic, visible, key, aligned


def _diagnose(
    matches: list[MatchPair],
    homography_a: np.ndarray,
    homography_b: np.ndarray,
    field: WindField,
    frame_a: int,
    frame_b: int,
    threshold_px: float,
    border_px: int,
) -> tuple[list[int], list[int]]:
    """Wind labels are diagnostic. They are not passed to scoring or PnP."""
    dynamic: list[int] = []
    visible: list[int] = []
    for pair in matches:
        shift, seen = material_shift_px(
            homography_a,
            homography_b,
            field,
            frame_a,
            frame_b,
            float(pair["x_a"]),
            float(pair["y_a"]),
            width=COLOR.width,
            height=COLOR.height,
            border_px=border_px,
        )
        visible.append(1 if seen else 0)
        dynamic.append(1 if seen and shift is not None and shift > threshold_px else 0)
    return dynamic, visible


def _cues_cached(
    task: SequenceTask,
    match_key: str,
    depth_mm: np.ndarray,
    matches: list[MatchPair],
    rotation: np.ndarray,
    translation: np.ndarray,
    camera: np.ndarray,
    radius_px: float,
) -> tuple[MatchCues, ...]:
    scales = (
        task.residual_scale_px,
        task.spatial_scale_px,
        task.deformation_scale_px,
        task.temporal_scale_px,
    )
    key = cue_cache_key(
        match_key,
        depth_mm,
        rotation,
        translation,
        radius_px,
        task.min_neighbors,
        scales,
    )
    path = Path(task.destination) / "cache" / "cues" / f"{key[:24]}.npz"
    loaded = None if task.force else _load_keyed(path, key)
    if loaded is not None:
        return _cues_from(loaded)
    motion = PredictedMotion(rotation=rotation, translation=translation)
    cues = match_cues(matches, depth_mm, motion, camera, radius_px)
    _save_arrays(
        path,
        {
            "key": np.array(key),
            "residual_only": _optional_numbers(cue.residual_only for cue in cues),
            "spatial_cue": _optional_numbers(cue.spatial_cue for cue in cues),
            "deformation_cue": _optional_numbers(cue.deformation_cue for cue in cues),
            "scorable": np.array([1 if cue.scorable else 0 for cue in cues], dtype=np.uint8),
        },
    )
    return cues


def _solve_cached(
    task: SequenceTask,
    match_key: str,
    depth_mm: np.ndarray,
    matches: list[MatchPair],
    indexes: tuple[int, ...],
    seed: int,
    camera: np.ndarray,
    scorable: int,
    unscorable: int,
    kept: int,
    kept_scorable: int,
    dynamic: list[int],
    visible: list[int],
    nominal_area: float,
    support_radius: float,
) -> SolvedStep:
    """Solve one kept subset. ``dynamic`` is stored for the report and is not a solver input."""
    key = pose_cache_key(match_key, depth_mm, indexes, seed, camera)
    path = Path(task.destination) / "cache" / "poses" / f"{key[:24]}.npz"
    loaded = None if task.force else _load_keyed(path, key)
    if loaded is None:
        subset = tuple(matches[index] for index in indexes)
        cv2.setRNGSeed(int(seed))
        pose = estimate_pose(subset, depth_mm, camera)
        rotation = None if pose.rotation is None else np.asarray(pose.rotation, dtype=np.float64)
        translation = (
            None if pose.translation is None else np.asarray(pose.translation, dtype=np.float64)
        )
        ok = (
            pose.ok
            and rotation is not None
            and translation is not None
            and bool(np.isfinite(rotation).all())
            and bool(np.isfinite(translation).all())
        )
        reprojection = pose.median_reprojection_px
        _save_arrays(
            path,
            {
                "key": np.array(key),
                "ok": np.array([1 if ok else 0], dtype=np.uint8),
                "rotation": np.zeros(9, dtype=np.float64)
                if rotation is None
                else rotation.reshape(9),
                "translation": np.zeros(3, dtype=np.float64)
                if translation is None
                else translation.reshape(3),
                "inliers": np.array([pose.inliers], dtype=np.int64),
                "with_depth": np.array([pose.with_depth], dtype=np.int64),
                "reprojection": np.array(
                    [math.nan if reprojection is None else float(reprojection)],
                    dtype=np.float64,
                ),
            },
        )
        step = RelativeStep(
            ok,
            None if not ok or rotation is None else rotation.reshape(3, 3).copy(),
            None if not ok or translation is None else translation.reshape(3).copy(),
        )
        inliers = int(pose.inliers)
        with_depth = int(pose.with_depth)
        reprojection_px = None if reprojection is None else float(reprojection)
    else:
        ok = bool(int(np.asarray(loaded["ok"]).reshape(-1)[0]))
        rotation = np.asarray(loaded["rotation"], dtype=np.float64).reshape(3, 3)
        translation = np.asarray(loaded["translation"], dtype=np.float64).reshape(3)
        step = RelativeStep(ok, rotation.copy() if ok else None, translation.copy() if ok else None)
        inliers = int(np.asarray(loaded["inliers"]).reshape(-1)[0])
        with_depth = int(np.asarray(loaded["with_depth"]).reshape(-1)[0])
        reprojection_value = float(np.asarray(loaded["reprojection"]).reshape(-1)[0])
        reprojection_px = None if not math.isfinite(reprojection_value) else reprojection_value
    return SolvedStep(
        step,
        inliers,
        with_depth,
        reprojection_px,
        len(matches),
        scorable,
        unscorable,
        kept,
        kept_scorable,
        sum(dynamic),
        sum(visible),
        nominal_area,
        support_radius,
    )


def _kept_indexes(matches: list[MatchPair], kept: tuple[MatchPair, ...]) -> tuple[int, ...]:
    positions = {id(pair): index for index, pair in enumerate(matches)}
    return tuple(positions[id(pair)] for pair in kept)


def _pairs_from(
    x_a: np.ndarray,
    y_a: np.ndarray,
    x_b: np.ndarray,
    y_b: np.ndarray,
) -> list[MatchPair]:
    pairs: list[MatchPair] = []
    for index, values in enumerate(
        zip(
            np.asarray(x_a, dtype=np.float64).reshape(-1),
            np.asarray(y_a, dtype=np.float64).reshape(-1),
            np.asarray(x_b, dtype=np.float64).reshape(-1),
            np.asarray(y_b, dtype=np.float64).reshape(-1),
            strict=True,
        )
    ):
        pairs.append(
            {
                "index_a": index,
                "index_b": index,
                "x_a": float(values[0]),
                "y_a": float(values[1]),
                "x_b": float(values[2]),
                "y_b": float(values[3]),
            }
        )
    return pairs


def _cues_from(loaded: dict[str, np.ndarray]) -> tuple[MatchCues, ...]:
    residual = np.asarray(loaded["residual_only"], dtype=np.float64).reshape(-1)
    spatial = np.asarray(loaded["spatial_cue"], dtype=np.float64).reshape(-1)
    deformation = np.asarray(loaded["deformation_cue"], dtype=np.float64).reshape(-1)
    scorable = np.asarray(loaded["scorable"], dtype=np.uint8).reshape(-1)
    rows: list[MatchCues] = []
    for index, flag in enumerate(scorable):
        rows.append(
            MatchCues(
                index,
                None,
                None,
                None,
                _finite(float(residual[index])),
                _finite(float(spatial[index])),
                _finite(float(deformation[index])),
                bool(flag),
            )
        )
    return tuple(rows)


def _optional_numbers(values: Iterable[float | None]) -> np.ndarray:
    return np.array(
        [math.nan if value is None else float(value) for value in values],
        dtype=np.float64,
    )


def _finite(value: float) -> float | None:
    if not math.isfinite(value):
        return None
    return value


def _pair_row(
    identity: dict[str, str],
    method: str,
    index: int,
    step: RelativeStep,
    truth: RelativeStep,
    facts: SolvedStep | None,
    interval_ns: int,
) -> dict[str, str]:
    row = dict(identity)
    row.update(
        {
            "method": method,
            "pair_index": str(index),
            "frame_a": str(index),
            "frame_b": str(index + 1),
            "timestamp_a_ns": str(index * interval_ns),
            "timestamp_b_ns": str((index + 1) * interval_ns),
            "elapsed_s": format_float64((index + 1) * interval_ns / 1e9),
            "success": "yes" if step.ok else "no",
            "reason": "" if step.ok else "pose failed",
        }
    )
    row.update(_pose_cells(step))
    if method == "ground_truth" or not step.ok:
        row["rotation_error_deg"] = ""
        row["displacement_error_m"] = ""
    else:
        angle, shift = pair_errors(step, truth)
        row["rotation_error_deg"] = _cell(angle)
        row["displacement_error_m"] = _cell(shift)
    if facts is None:
        for name in (
            "candidates",
            "with_depth",
            "scorable",
            "unscorable",
            "kept",
            "kept_scorable",
            "inliers",
            "reprojection_px",
            "dynamic_matches",
            "dynamic_visible",
            "nominal_area_fraction",
            "support_radius_px",
        ):
            row[name] = ""
    else:
        row.update(
            {
                "candidates": str(facts.candidates),
                "with_depth": str(facts.with_depth),
                "scorable": str(facts.scorable),
                "unscorable": str(facts.unscorable),
                "kept": str(facts.kept),
                "kept_scorable": str(facts.kept_scorable),
                "inliers": str(facts.inliers),
                "reprojection_px": _cell(facts.reprojection_px),
                "dynamic_matches": str(facts.dynamic_matches),
                "dynamic_visible": str(facts.dynamic_visible),
                "nominal_area_fraction": _cell(facts.nominal_area_fraction),
                "support_radius_px": _cell(facts.support_radius_px),
            }
        )
        if method == "unfiltered":
            row["scorable"] = ""
            row["unscorable"] = ""
            row["kept_scorable"] = ""
    return row


def _frame_row(
    identity: dict[str, str],
    method: str,
    frame: AccumulatedFrame,
    truth: AccumulatedFrame,
    interval_ns: int,
) -> dict[str, str]:
    row = dict(identity)
    row.update(
        {
            "method": method,
            "frame": str(frame.index),
            "timestamp_ns": str(frame.index * interval_ns),
            "elapsed_s": format_float64(frame.index * interval_ns / 1e9),
            "reached": "yes" if frame.reached else "no",
        }
    )
    if frame.reached and frame.rotation is not None and frame.translation is not None:
        row.update(_matrix_cells(frame.rotation, frame.translation))
        if frame.center is None:
            row["x_m"] = row["y_m"] = row["z_m"] = ""
        else:
            row["x_m"], row["y_m"], row["z_m"] = (
                format_float64(float(value)) for value in np.asarray(frame.center).reshape(3)
            )
        if method == "ground_truth":
            row["position_error_m"] = format_float64(0.0)
            row["orientation_error_deg"] = format_float64(0.0)
        else:
            position, angle = frame_errors(frame, truth)
            row["position_error_m"] = _cell(position)
            row["orientation_error_deg"] = _cell(angle)
    else:
        for name in (
            "r00",
            "r01",
            "r02",
            "r10",
            "r11",
            "r12",
            "r20",
            "r21",
            "r22",
            "tx_m",
            "ty_m",
            "tz_m",
            "x_m",
            "y_m",
            "z_m",
            "position_error_m",
            "orientation_error_deg",
        ):
            row[name] = ""
    return row


def _pose_cells(step: RelativeStep) -> dict[str, str]:
    cells = {
        name: ""
        for name in (
            "r00",
            "r01",
            "r02",
            "r10",
            "r11",
            "r12",
            "r20",
            "r21",
            "r22",
            "tx_m",
            "ty_m",
            "tz_m",
            "step_dx_m",
            "step_dy_m",
            "step_dz_m",
            "rotation_magnitude_deg",
            "displacement_mm",
        )
    }
    if not step.ok or step.rotation is None or step.translation is None:
        return cells
    cells.update(_matrix_cells(step.rotation, step.translation))
    displacement = step_displacement(step)
    if displacement is not None:
        cells["step_dx_m"], cells["step_dy_m"], cells["step_dz_m"] = (
            format_float64(float(value)) for value in np.asarray(displacement).reshape(3)
        )
    angle = rotation_magnitude_deg(step)
    distance = displacement_mm(step)
    cells["rotation_magnitude_deg"] = _cell(angle)
    cells["displacement_mm"] = _cell(distance)
    return cells


def _matrix_cells(rotation: np.ndarray, translation: np.ndarray) -> dict[str, str]:
    values = [float(item) for item in np.asarray(rotation, dtype=np.float64).reshape(9)]
    names = ("r00", "r01", "r02", "r10", "r11", "r12", "r20", "r21", "r22")
    cells = {name: format_float64(value) for name, value in zip(names, values, strict=True)}
    tx_m, ty_m, tz_m = (float(item) for item in np.asarray(translation).reshape(3))
    cells["tx_m"] = format_float64(tx_m)
    cells["ty_m"] = format_float64(ty_m)
    cells["tz_m"] = format_float64(tz_m)
    return cells


def _prediction_row(
    sequence_name: str,
    index: int,
    bias: float,
    axis: np.ndarray,
    rotation: np.ndarray,
    translation: np.ndarray,
) -> dict[str, str]:
    row = {
        "sequence_id": sequence_name,
        "pair_index": str(index),
        "bias_deg": format_float64(bias),
        "axis_x": format_float64(float(axis.reshape(3)[0])),
        "axis_y": format_float64(float(axis.reshape(3)[1])),
        "axis_z": format_float64(float(axis.reshape(3)[2])),
    }
    row.update(_matrix_cells(rotation, translation))
    return row


def _accuracy(
    frames: tuple[AccumulatedFrame, ...],
    truth: tuple[AccumulatedFrame, ...],
    prefix: int,
) -> tuple[list[float], list[float]]:
    positions: list[float] = []
    angles: list[float] = []
    for index in range(1, prefix + 1):
        position, angle = frame_errors(frames[index], truth[index])
        if position is None or angle is None:
            continue
        positions.append(position)
        angles.append(angle)
    return positions, angles


def _last_reached(frames: tuple[AccumulatedFrame, ...]) -> int:
    last = 0
    for frame in frames:
        if not frame.reached:
            break
        last = frame.index
    return last


def _failed_frame(frames: tuple[AccumulatedFrame, ...]) -> str:
    for frame in frames:
        if not frame.reached:
            return str(frame.index)
    return ""


def _end_position(
    frames: tuple[AccumulatedFrame, ...],
    truth: tuple[AccumulatedFrame, ...],
) -> str:
    if not completed(frames, len(truth)):
        return ""
    position, _angle = frame_errors(frames[-1], truth[-1])
    return _cell(position)


def _end_orientation(
    frames: tuple[AccumulatedFrame, ...],
    truth: tuple[AccumulatedFrame, ...],
) -> str:
    if not completed(frames, len(truth)):
        return ""
    _position, angle = frame_errors(frames[-1], truth[-1])
    return _cell(angle)


def _outcome(delta: float | None, both_complete: bool, tolerance: float) -> str:
    if not both_complete or delta is None:
        return "incomplete"
    if abs(delta) <= tolerance:
        return "unchanged"
    if delta < 0.0:
        return "improved"
    return "degraded"


def _subtract(left: float | None, right: float | None) -> float | None:
    if left is None or right is None:
        return None
    return left - right


def subgroup_rows_columns() -> tuple[str, ...]:
    return (
        "scope",
        "motion",
        "wind",
        "bias_deg",
        "retention",
        "cases",
        "both_complete",
        "improved",
        "unchanged",
        "degraded",
        "incomplete",
        "mean_position_delta_m",
        "mean_unfiltered_position_median_m",
        "mean_filtered_position_median_m",
        "mean_orientation_delta_deg",
        "filtered_completion",
        "unfiltered_completion",
    )


def _subgroup_columns(rows: list[dict[str, str]]) -> tuple[str, ...]:
    del rows
    return subgroup_rows_columns()


def _aggregate(
    scope: str,
    key: tuple[str, str, str, str],
    rows: list[dict[str, str]],
) -> dict[str, str]:
    motion, wind, bias, retention = key
    return {
        "scope": scope,
        "motion": motion,
        "wind": wind,
        "bias_deg": bias,
        "retention": retention,
        "cases": str(len(rows)),
        "both_complete": str(sum(row["outcome"] != "incomplete" for row in rows)),
        "improved": str(sum(row["outcome"] == "improved" for row in rows)),
        "unchanged": str(sum(row["outcome"] == "unchanged" for row in rows)),
        "degraded": str(sum(row["outcome"] == "degraded" for row in rows)),
        "incomplete": str(sum(row["outcome"] == "incomplete" for row in rows)),
        "mean_position_delta_m": _cell(_mean(rows, "position_delta_m")),
        "mean_unfiltered_position_median_m": _cell(_mean(rows, "unfiltered_position_median_m")),
        "mean_filtered_position_median_m": _cell(_mean(rows, "filtered_position_median_m")),
        "mean_orientation_delta_deg": _cell(_mean(rows, "orientation_delta_deg")),
        "filtered_completion": _rate(row["filtered_complete"] == "yes" for row in rows),
        "unfiltered_completion": _rate(row["unfiltered_complete"] == "yes" for row in rows),
    }


def _retention_columns(rows: list[dict[str, str]]) -> tuple[str, ...]:
    del rows
    return (
        "retention",
        "wind",
        "bias_deg",
        "sequences",
        "cases",
        "both_complete",
        "improved",
        "unchanged",
        "degraded",
        "incomplete",
        "median_position_delta_m",
        "median_orientation_delta_deg",
        "filtered_completion",
        "unfiltered_completion",
    )


def _mean(rows: list[dict[str, str]], column: str) -> float | None:
    values = [
        value for value in (_optional(row.get(column, "")) for row in rows) if value is not None
    ]
    if not values:
        return None
    return sum(values) / len(values)


def _rate(flags: object) -> str:
    values = list(cast("list[bool]", flags))
    if not values:
        return ""
    return format_float64(sum(1 for item in values if item) / len(values))


def _cell(value: float | None) -> str:
    if value is None or not math.isfinite(value):
        return ""
    return format_float64(float(value))


def _optional(value: str | None) -> float | None:
    if value is None or value == "":
        return None
    parsed = float(value)
    if not math.isfinite(parsed):
        return None
    return parsed


def _write_csv(path: Path, columns: tuple[str, ...], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in columns})
    temporary.replace(path)


def _write_documents(
    out: Path,
    settings: Settings,
    sources: list[tuple[str, int]],
    schedule: str,
    weight_hash: str,
    run_id: str,
    simulation: Path,
    args: argparse.Namespace,
) -> None:
    resolved = {
        "profile": settings.profile,
        "frames": settings.frames,
        "motion_profiles": list(settings.motions),
        "wind_profiles": list(settings.winds),
        "prediction_bias_deg": list(settings.biases),
        "simulation_seeds": list(settings.simulation_seeds),
        "pnp_seeds": list(settings.pnp_seeds),
        "retentions": list(settings.retentions),
        "primary_retention": settings.primary_retention,
        "border_px": settings.border_px,
        "minimum_valid_fraction": settings.minimum_valid_fraction,
        "dynamic_motion_px": settings.dynamic_motion_px,
        "tie_tolerance": settings.tie_tolerance,
        "gentle_arc": {
            "radius_m": settings.arc.radius_m,
            "arc_deg": settings.arc.arc_deg,
            "yaw_deg": settings.arc.yaw_deg,
        },
        "presentation": {
            "motions": list(settings.presentation_motions),
            "winds": list(settings.presentation_winds),
            "biases_deg": list(settings.presentation_biases),
            "retention": settings.presentation_retention,
        },
        "metric_version": settings.metric_version,
        "weights": str(settings.weights_path),
        "provenance": settings.provenance,
    }
    _write_json(out / "config.resolved.json", cast("dict[str, object]", resolved))
    frozen = out / "weights.frozen.json"
    temporary = frozen.with_suffix(".json.partial")
    temporary.write_bytes(settings.weights_path.read_bytes())
    temporary.replace(frozen)
    revision = _revision()
    _write_json(
        out / "inputs.json",
        {
            "schedule_hash": schedule,
            "run_id": run_id,
            "metric_version": settings.metric_version,
            "weights_sha256": weight_hash,
            "weights_path": str(settings.weights_path),
            "simulation_root": str(simulation),
            "simulation_id": _simulation_id(settings),
            "sources": [{"recording": recording, "frame": frame} for recording, frame in sources],
            "head": revision[0],
            "status_hash": revision[1],
            "solver_version": SOLVER_VERSION,
            "match_version": MATCH_VERSION,
            "cue_version": CUE_VERSION,
            "generator_version": GENERATOR_VERSION,
            "jobs": int(args.jobs),
        },
    )
    _write_json(
        out / "cache" / "index.json",
        {
            "note": (
                "Match, cue, and pose caches are stored beside each rendered sequence "
                "so a later retention run can reuse them through --simulation-root."
            ),
            "simulation_root": str(simulation),
        },
    )


def _report(
    settings: Settings,
    summaries: list[dict[str, str]],
    retention: list[dict[str, str]],
    weight_hash: str,
    run_id: str,
) -> str:
    outcomes = [row["outcome"] for row in summaries]
    lines = [
        f"# Reliability trajectory {run_id}",
        "",
        f"Profile `{settings.profile}` uses frozen weights `{weight_hash[:12]}`.",
        f"Weight file: `{settings.weights_path}`.",
        "",
        str(settings.provenance.get("note") or ""),
        "",
        (
            "The two-frame selector holds temporal, persistence, depth, and appearance cues at 1. "
            f"Validation previously selected alpha {settings.provenance.get('selected_alpha')}. "
            "The spatial and deformation weights in the frozen file are the values that change "
            "this selector. This run does not retune them."
        ),
        "",
        (
            "Unfiltered RGB-D VO does not use the prediction bias. The same unfiltered result is "
            "repeated beside each bias so the filtered result has a paired baseline. Those copies "
            "are not independent camera paths."
        ),
        "",
        (
            "Improved, unchanged, and degraded are decided by position error only. "
            "The outcome uses the median of the frame-by-frame position errors over the "
            "whole trajectory. Frame 0 is excluded. Both trajectories must be complete: "
            "each path must reach the scheduled last frame. This is not the endpoint error. "
            "Improved means the filtered median is smaller than the unfiltered median "
            "by more than the tie tolerance. Degraded means it is larger. "
            "Unchanged means the difference is within the tolerance. "
            "A smaller error on a path that stopped early is not an improvement. "
            "Orientation error is reported separately as the orientation delta and does not "
            "decide these labels. Negative position delta means the filtered median is closer "
            "to ground truth."
        ),
        "",
        "## Case outcomes",
        "",
        f"- Cases: {len(summaries)}",
        f"- Improved: {outcomes.count('improved')}",
        f"- Unchanged: {outcomes.count('unchanged')}",
        f"- Degraded: {outcomes.count('degraded')}",
        f"- Incomplete: {outcomes.count('incomplete')}",
        "",
        "## Retention, wind, and bias",
        "",
        (
            "| retention | wind | bias | complete | improved | degraded | incomplete "
            "| position delta m |"
        ),
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in retention:
        lines.append(
            (
                "| {retention} | {wind} | {bias} | {both} | {improved} | "
                "{degraded} | {incomplete} | {delta} |"
            ).format(
                retention=row["retention"],
                wind=row["wind"] or "all",
                bias=row["bias_deg"] or "all",
                both=row["both_complete"],
                improved=row["improved"],
                degraded=row["degraded"],
                incomplete=row["incomplete"],
                delta=row["median_position_delta_m"] or "unavailable",
            )
        )
    lines.extend(
        [
            "",
            (
                "These source textures were already used to choose the weights. "
                "This is a development trajectory check, not a new held-out test. "
                "No retention is selected by this command."
            ),
            "",
            (
                "Figures use three series: Ground truth, RGB-D VO — Unfiltered, and "
                "RGB-D VO — Reliability filtered. The motion figure is the single step from "
                "frame k to frame k+1. The trajectory figure is the camera center accumulated "
                "in the first camera frame. No similarity, scale, or endpoint alignment is applied."
            ),
            "",
        ]
    )
    return "\n".join(lines)


def _commands(out: Path, plot_out: Path) -> str:
    invoked = " ".join(shlex.quote(item) for item in sys.argv)
    plot = (
        "python -m scripts.plot.reliability_trajectory "
        f"--input {shlex.quote(str(out))} --out {shlex.quote(str(plot_out))}"
    )
    poe = (
        "poe plot-reliability-trajectory "
        f"--input {shlex.quote(str(out))} --out {shlex.quote(str(plot_out))}"
    )
    return f"{invoked}\n{plot}\n{poe}\n"


def _revision() -> tuple[str, str]:
    root = repo_root()

    def run(command: list[str]) -> str:
        try:
            return subprocess.check_output(
                command,
                cwd=root,
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            return "unknown"

    status = run(["git", "status", "--porcelain"])
    return run(["git", "rev-parse", "HEAD"]), hashlib.sha256(status.encode()).hexdigest()


def _write_json(path: Path, document: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _load_keyed(path: Path, key: str) -> dict[str, np.ndarray] | None:
    if not path.is_file():
        return None
    with np.load(path) as archive:
        if "key" not in archive.files or str(archive["key"]) != key:
            return None
        return {name: np.asarray(archive[name]) for name in archive.files if name != "key"}


def _save_arrays(path: Path, payload: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / f".{path.name}.partial.npz"
    np.savez_compressed(temporary, **payload)  # pyright: ignore[reportArgumentType]
    temporary.replace(path)


def _digest(*parts: bytes) -> str:
    hasher = hashlib.sha256()
    for part in parts:
        hasher.update(len(part).to_bytes(8, "little"))
        hasher.update(part)
    return hasher.hexdigest()


def _array_bytes(values: np.ndarray) -> bytes:
    array = np.asarray(values)
    return f"{array.shape}:{array.dtype}:".encode() + array.tobytes()


def _read_color(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FeatureError(f"unreadable image {path}")
    return image


def _read_mask(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FeatureError(f"unreadable mask {path}")
    return np.asarray(image) > 0


def _read_depth(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FeatureError(f"unreadable depth {path}")
    return image


def _inside(mask: np.ndarray, x: float, y: float) -> bool:
    column = int(round(x))
    row = int(round(y))
    height, width = mask.shape
    if not (0 <= column < width and 0 <= row < height):
        return False
    return bool(mask[row, column])


def _resolve(path: Path) -> Path:
    if path.is_absolute():
        return path
    return repo_root() / path


def _object(value: object, name: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise FeatureError(f"{name} must be an object")
    return cast("dict[str, object]", value)


def _number(document: dict[str, object], name: str) -> float:
    value = document.get(name)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise FeatureError(f"{name} must be a number")
    parsed = float(value)
    if not math.isfinite(parsed):
        raise FeatureError(f"{name} must be finite")
    return parsed


def _integer(document: dict[str, object], name: str) -> int:
    value = document.get(name)
    if isinstance(value, bool) or not isinstance(value, int):
        raise FeatureError(f"{name} must be an integer")
    return value


def _floats(document: dict[str, object], name: str) -> tuple[float, ...]:
    return tuple(_number({name: item}, name) for item in _list(document, name))


def _integers(document: dict[str, object], name: str) -> tuple[int, ...]:
    return tuple(_integer({name: item}, name) for item in _list(document, name))


def _strings(document: dict[str, object], name: str) -> tuple[str, ...]:
    values = _list(document, name)
    if any(not isinstance(item, str) or not item for item in values):
        raise FeatureError(f"{name} must be a list of strings")
    return tuple(cast("list[str]", values))


def _list(document: dict[str, object], name: str) -> list[object]:
    value = document.get(name)
    if not isinstance(value, list) or not value:
        raise FeatureError(f"{name} must be a non-empty list")
    return cast("list[object]", value)


if __name__ == "__main__":
    raise SystemExit(main())
