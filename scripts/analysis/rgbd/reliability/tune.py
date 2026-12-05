"""Search two-frame spatial weights against known synthetic camera motion.

The search changes only the spatial and deformation weights. Their sum stays
4.5. Temporal, persistence, depth, and appearance stay at the current values
because this selector holds those cues at 1. The retain fraction stays 0.90.
``off`` keeps every visible candidate. ``residual`` and ``random`` are controls.
Train ranks the grid, validation chooses once, and the test split is never an
input to that choice.
"""

# OpenCV and NumPy stubs leave image and solver values partially unknown.
# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false, reportUnknownVariableType=false

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import cast

import cv2
import numpy as np

from channels.calibration import COLOR
from channels.geometry import (
    camera_center,
    camera_pose_world,
    compose_pose,
    format_float64,
    relative_transform,
    rotation_angle_deg,
)
from channels.rgbd.method.errors import FeatureError
from channels.rgbd.method.registry import match_method
from channels.rgbd.method.selection import select_matches
from channels.rgbd.method.types import MatchPair
from channels.rgbd.pose.depth_alignment import align_depth_to_color
from channels.rgbd.pose.pnp import PoseEstimate, estimate_pose, pose_error
from channels.rgbd.reliability.config import default_artifact, document_hash, dump_weight_artifact
from channels.rgbd.reliability.matches import (
    MatchCues,
    filter_scored_matches,
    fuse_match_cues,
    match_cues,
)
from channels.rgbd.reliability.scoring import (
    DEFAULT_WEIGHTS,
    DEFORMATION_SCALE_PX,
    MIN_NEIGHBORS,
    NEIGHBORHOOD_PX,
    RESIDUAL_SCALE_PX,
    SPATIAL_SCALE_PX,
    TEMPORAL_SCALE_PX,
    PredictedMotion,
    ReliabilityWeights,
)
from channels.rgbd.simulation.files import (
    FRAME_INTERVAL_NS,
    filename,
    write_image,
    write_timestamps,
)
from channels.rgbd.simulation.loop_route import CameraView, render_unaligned_depth_mm
from channels.rgbd.simulation.wind_motion import (
    COHERENT_RIM_PX,
    MOTION_PROFILES,
    WIND_PROFILES,
    WindField,
    bias_axis,
    expected_pixel,
    material_shift_px,
    prediction_motion,
    realize_field,
    render_view,
    sequence_views,
    view_homography,
)
from extract.repo import repo_root
from scripts.analysis.support.inputs import source_rows

CODE_VERSION = "reliability-tuning-2"
_DEFORMATION = "signed-envelope-coherent-plateau"
_REPO = repo_root()
_DEFAULT_CONFIG = _REPO / "data" / "experiments" / "reliability_tuning.json"
_SPLIT_ORDER = ("train", "validation", "test")
_TRIAL_FIELDS = (
    "split",
    "recording",
    "source_frame",
    "motion",
    "wind",
    "simulation_seed",
    "pair_index",
    "frame_a",
    "frame_b",
    "prediction_bias_deg",
    "pnp_seed",
    "method",
    "weight_id",
    "alpha",
    "selection_seed",
    "status",
    "rotation_error_deg",
    "center_error_m",
    "translation_error_m",
    "direction_error_deg",
    "candidates",
    "scorable",
    "unscorable",
    "retained",
    "retained_fraction",
    "inliers",
    "valid_depth",
    "reprojection_px",
    "dynamic_retained",
    "dynamic_total",
    "dynamic_correct_retained",
    "dynamic_correct_total",
    "static_correct_retained",
    "static_correct_total",
    "mismatch_rejected",
    "mismatch_total",
    "context_hash",
    "cache_reference",
    "r00",
    "r01",
    "r02",
    "r10",
    "r11",
    "r12",
    "r20",
    "r21",
    "r22",
    "tx",
    "ty",
    "tz",
)

worker_depth: np.ndarray | None = None
worker_camera: np.ndarray | None = None


@dataclass(frozen=True)
class Experiment:
    """Resolved search settings. Smoke replaces only the fields it names."""

    profile: str
    sources_experiment: str
    splits: dict[str, tuple[str, ...]]
    frames: int
    border_px: int
    retain_fraction: float
    weight_sum: float
    current_alpha: float
    alphas: tuple[float, ...]
    failure_loss: float
    rotation_norm_deg: float
    position_norm_m: float
    tie_tolerance: float
    shortlist: int
    correspondence_px: float
    dynamic_px: float
    pnp_seeds: tuple[int, ...]
    simulation_seeds: tuple[int, ...]
    random_seeds: tuple[int, ...]
    prediction_bias_deg: tuple[float, ...]
    motions: tuple[str, ...]
    winds: tuple[str, ...]
    document: dict[str, object]


@dataclass(frozen=True)
class AssignedSource:
    split: str
    recording: str
    frame: int


@dataclass(frozen=True)
class SequenceSpec:
    split: str
    recording: str
    source_frame: int
    motion: str
    wind: str
    simulation_seed: int


@dataclass(frozen=True)
class MethodSpec:
    name: str
    alpha: float | None = None
    selection_seed: int | None = None

    @property
    def weight_id(self) -> str:
        if self.name == "candidate" and self.alpha is not None:
            return _alpha_text(self.alpha)
        if self.name == "spatial_default":
            return "default"
        return ""


@dataclass(frozen=True)
class Attempt:
    """One scheduled pose trial used by the declared loss."""

    motion: str
    wind: str
    bias: float
    pair_id: str
    pnp_seed: int
    success: bool
    rotation_deg: float | None
    center_m: float | None


@dataclass(frozen=True)
class CandidateScore:
    alpha: float
    loss: float
    eligible: bool
    failures: int
    no_wind_failures: int
    off_failures: int
    off_no_wind_failures: int


@dataclass(frozen=True)
class Choice:
    """The validation decision. Test losses are not an argument."""

    alpha: float
    status: str
    shortlist: tuple[float, ...]
    train: tuple[CandidateScore, ...]
    validation: tuple[CandidateScore, ...]


@dataclass(frozen=True)
class SolvedPose:
    ok: bool
    inliers: int
    with_depth: int
    reprojection_px: float | None
    rotation: np.ndarray | None
    translation: np.ndarray | None


@dataclass(frozen=True)
class Trial:
    split: str
    recording: str
    source_frame: int
    motion: str
    wind: str
    simulation_seed: int
    pair_index: int
    frame_a: int
    frame_b: int
    prediction_bias_deg: float
    pnp_seed: int
    method: str
    weight_id: str
    alpha: float | None
    selection_seed: int | None
    success: bool
    rotation_error_deg: float | None
    center_error_m: float | None
    translation_error_m: float | None
    direction_error_deg: float | None
    candidates: int
    scorable: int
    unscorable: int
    retained: int
    retained_fraction: float | None
    inliers: int
    valid_depth: int
    reprojection_px: float | None
    dynamic_retained: int
    dynamic_total: int
    dynamic_correct_retained: int
    dynamic_correct_total: int
    static_correct_retained: int
    static_correct_total: int
    mismatch_rejected: int
    mismatch_total: int
    context_hash: str
    cache_reference: str
    rotation: tuple[float, ...] | None
    translation: tuple[float, float, float] | None

    def identity(self) -> tuple[object, ...]:
        return (
            self.split,
            self.recording,
            self.source_frame,
            self.motion,
            self.wind,
            self.simulation_seed,
            self.pair_index,
            self.prediction_bias_deg,
            self.pnp_seed,
            self.method,
            self.weight_id,
            "" if self.selection_seed is None else self.selection_seed,
            self.context_hash,
        )

    def attempt(self) -> Attempt:
        return Attempt(
            self.motion,
            self.wind,
            self.prediction_bias_deg,
            f"{self.recording}:{self.simulation_seed}:{self.pair_index}",
            self.pnp_seed,
            self.success,
            self.rotation_error_deg,
            self.center_error_m,
        )


def alpha_grid(step: float, current: float, include_current: bool = True) -> tuple[float, ...]:
    """Alphas from 0 to 1 at ``step``, plus the current ratio when it is off the grid."""
    if step <= 0.0 or step > 1.0:
        raise ValueError("alpha step must be in (0, 1]")
    fraction = Fraction(step).limit_denominator(1000)
    count = int(round(1.0 / float(fraction)))
    if count < 1 or abs(float(Fraction(1, count)) - float(fraction)) > 1e-9:
        raise ValueError("alpha step must divide 1")
    values = [Fraction(index, count) for index in range(count + 1)]
    current_value = Fraction(current).limit_denominator(1_000_000)
    if include_current and all(abs(float(item - current_value)) > 1e-12 for item in values):
        values.append(current_value)
    return tuple(float(item) for item in sorted(values))


def weights_for_alpha(
    alpha: float,
    weight_sum: float = 4.5,
    base: ReliabilityWeights | None = None,
) -> ReliabilityWeights:
    """``w_s = total * alpha`` and ``w_d = total * (1 - alpha)``. The other cues stay put."""
    if alpha < 0.0 or alpha > 1.0:
        raise ValueError("alpha must be in [0, 1]")
    chosen = DEFAULT_WEIGHTS if base is None else base
    ratio = Fraction(alpha).limit_denominator(1_000_000)
    total = Fraction(weight_sum).limit_denominator(1000)
    return ReliabilityWeights(
        spatial=float(total * ratio),
        deformation=float(total * (1 - ratio)),
        temporal=chosen.temporal,
        persistence=chosen.persistence,
        depth=chosen.depth,
        appearance=chosen.appearance,
        baseline=chosen.baseline,
    )


def pair_loss(
    success: bool,
    rotation_deg: float | None,
    center_m: float | None,
    rotation_norm_deg: float,
    position_norm_m: float,
    failure_loss: float,
) -> float:
    """Successful pairs use the declared normalized error. A failed attempt is ``failure_loss``."""
    if (
        not success
        or rotation_deg is None
        or center_m is None
        or not math.isfinite(rotation_deg)
        or not math.isfinite(center_m)
    ):
        return failure_loss
    return 0.5 * (rotation_deg / rotation_norm_deg + center_m / position_norm_m)


def aggregate_loss(
    attempts: tuple[Attempt, ...] | list[Attempt],
    rotation_norm_deg: float,
    position_norm_m: float,
    failure_loss: float,
) -> float:
    """Average PnP trials, then pairs, then scenarios with equal scenario weight."""
    if not attempts:
        raise ValueError("aggregate loss needs at least one attempt")
    cases: dict[tuple[str, str, float, str], list[float]] = defaultdict(list)
    for attempt in attempts:
        value = pair_loss(
            attempt.success,
            attempt.rotation_deg,
            attempt.center_m,
            rotation_norm_deg,
            position_norm_m,
            failure_loss,
        )
        cases[(attempt.motion, attempt.wind, attempt.bias, attempt.pair_id)].append(value)
    scenarios: dict[tuple[str, str, float], list[float]] = defaultdict(list)
    for (motion, wind, bias, _pair), values in cases.items():
        scenarios[(motion, wind, bias)].append(sum(values) / len(values))
    scenario_means = [sum(values) / len(values) for values in scenarios.values()]
    return sum(scenario_means) / len(scenario_means)


def rank_candidates(
    by_alpha: dict[float, list[Attempt]],
    off: list[Attempt],
    current_alpha: float,
    rotation_norm_deg: float,
    position_norm_m: float,
    failure_loss: float,
    tie_tolerance: float,
) -> tuple[CandidateScore, ...]:
    """Rank by loss. A missing scheduled attempt counts as a failure."""
    if not off:
        raise ValueError("eligibility needs the off control on the same split")
    off_failures, off_still = _failure_counts(off)
    scored: list[CandidateScore] = []
    for alpha, attempts in by_alpha.items():
        aligned = _align_attempts(attempts, off)
        failures, still = _failure_counts(aligned)
        scored.append(
            CandidateScore(
                alpha,
                aggregate_loss(aligned, rotation_norm_deg, position_norm_m, failure_loss),
                failures <= off_failures and still <= off_still,
                failures,
                still,
                off_failures,
                off_still,
            )
        )
    return _break_ties(scored, current_alpha, tie_tolerance)


def choose_weights(
    train: dict[float, list[Attempt]],
    train_off: list[Attempt],
    validation: dict[float, list[Attempt]],
    validation_off: list[Attempt],
    *,
    current_alpha: float,
    shortlist: int,
    rotation_norm_deg: float,
    position_norm_m: float,
    failure_loss: float,
    tie_tolerance: float,
) -> Choice:
    """Choose on validation from the train shortlist. There is no test argument."""
    ranked = rank_candidates(
        train,
        train_off,
        current_alpha,
        rotation_norm_deg,
        position_norm_m,
        failure_loss,
        tie_tolerance,
    )
    eligible = tuple(item for item in ranked if item.eligible)
    if not eligible:
        return Choice(current_alpha, "no_eligible_candidate", (), ranked, ())
    chosen = eligible[:shortlist]
    allowed = {item.alpha for item in chosen}
    allowed.add(current_alpha)
    validation_ranked = rank_candidates(
        {alpha: rows for alpha, rows in validation.items() if alpha in allowed},
        validation_off,
        current_alpha,
        rotation_norm_deg,
        position_norm_m,
        failure_loss,
        tie_tolerance,
    )
    validation_eligible = tuple(
        item for item in validation_ranked if item.eligible and item.alpha in allowed
    )
    if not validation_eligible:
        return Choice(
            current_alpha,
            "no_eligible_candidate",
            tuple(item.alpha for item in chosen),
            ranked,
            validation_ranked,
        )
    winner = validation_eligible[0]
    return Choice(
        winner.alpha,
        "selected",
        tuple(item.alpha for item in chosen),
        ranked,
        validation_ranked,
    )


def match_cache_key(*blobs: bytes) -> str:
    """Identity of one SIFT candidate list. A changed image or mask misses the cache."""
    digest = hashlib.sha256()
    digest.update(CODE_VERSION.encode())
    digest.update(b"sift-mutual-lowe-0.8")
    for blob in blobs:
        digest.update(hashlib.sha256(blob).digest())
    return digest.hexdigest()


def label_cache_key(match_key: str, correspondence_px: float, dynamic_px: float) -> str:
    """Identity of the diagnostic labels stored with one candidate list.

    The retain fraction and the fused weights are not part of this key.
    """
    return document_hash(
        {
            "code": CODE_VERSION,
            "matches": match_key,
            "correspondence_px": format_float64(correspondence_px),
            "dynamic_px": format_float64(dynamic_px),
            "dynamic_definition": "camera-only-shift",
        }
    )


def cue_cache_key(
    match_key: str,
    bias_deg: float,
    axis: np.ndarray,
    rotation: np.ndarray,
    translation: np.ndarray,
) -> str:
    """Identity of one prediction. Weights are not part of it."""
    return document_hash(
        {
            "code": CODE_VERSION,
            "matches": match_key,
            "bias_deg": format_float64(bias_deg),
            "axis": [format_float64(float(value)) for value in np.asarray(axis).reshape(3)],
            "rotation": [format_float64(float(value)) for value in np.asarray(rotation).reshape(9)],
            "translation": [
                format_float64(float(value)) for value in np.asarray(translation).reshape(3)
            ],
            "radius_px": NEIGHBORHOOD_PX,
            "min_neighbors": MIN_NEIGHBORS,
            "residual_scale_px": format_float64(RESIDUAL_SCALE_PX),
            "spatial_scale_px": format_float64(SPATIAL_SCALE_PX),
            "deformation_scale_px": format_float64(DEFORMATION_SCALE_PX),
            "temporal_scale_px": format_float64(TEMPORAL_SCALE_PX),
        }
    )


def assigned_sources(
    experiment: Experiment,
    manifest: Path,
) -> tuple[AssignedSource, ...]:
    """Recording-level split. The same recording cannot appear in two splits."""
    rows = source_rows(experiment.sources_experiment, manifest)
    frames = {recording: frame for recording, frame in rows}
    if len(frames) != len(rows):
        raise FeatureError(f"{manifest} repeats a recording in {experiment.sources_experiment!r}.")
    owner: dict[str, str] = {}
    assigned: list[AssignedSource] = []
    for split in _SPLIT_ORDER:
        for recording in experiment.splits.get(split, ()):
            previous = owner.get(recording)
            if previous is not None:
                raise FeatureError(
                    f"{recording} is in both {previous!r} and {split!r}. "
                    "Splits must be disjoint recordings."
                )
            if recording not in frames:
                raise FeatureError(
                    f"{manifest} has no {experiment.sources_experiment!r} row for {recording}."
                )
            owner[recording] = split
            assigned.append(AssignedSource(split, recording, frames[recording]))
    missing = [recording for recording in frames if recording not in owner]
    if missing:
        raise FeatureError(
            "These manifest recordings are not in a split: " + ", ".join(missing) + "."
        )
    return tuple(assigned)


def source_image_path(root: Path, recording: str, frame: int) -> Path:
    return root / recording / "rgb" / filename(frame, 6)


def describe_sources(sources: tuple[AssignedSource, ...], root: Path) -> str:
    """Split membership and whether each source frame is on disk. This does not render."""
    lines = [f"source root: {root}", f"recordings: {len({item.recording for item in sources})}"]
    for item in sources:
        path = source_image_path(root, item.recording, item.frame)
        state = "present" if path.is_file() else "MISSING"
        lines.append(f"{item.split}\t{item.recording}\tframe {item.frame}\t{state}\t{path}")
    return "\n".join(lines)


def run_id_for(experiment: Experiment, sources: tuple[AssignedSource, ...]) -> str:
    payload = {
        "profile": experiment.profile,
        "settings": experiment.document,
        "sources": [
            {"split": item.split, "recording": item.recording, "frame": item.frame}
            for item in sources
        ],
        "code": CODE_VERSION,
    }
    return f"{experiment.profile}-{document_hash(payload)[:12]}"


def execute(
    experiment: Experiment,
    sources: tuple[AssignedSource, ...],
    analysis: Path,
    simulation: Path,
    source_root: Path,
    jobs: int,
    force: bool,
) -> Path:
    """Generate, search, choose, and evaluate. Returns the selected-weight artifact."""
    missing = [
        source_image_path(source_root, item.recording, item.frame)
        for item in sources
        if not source_image_path(source_root, item.recording, item.frame).is_file()
    ]
    if missing:
        raise FeatureError("missing source frames:\n" + "\n".join(str(path) for path in missing))
    analysis.mkdir(parents=True, exist_ok=True)
    simulation.mkdir(parents=True, exist_ok=True)
    sequences = _sequences(experiment, sources)
    fingerprints = {
        _sequence_name(spec): _prepare_sequence(spec, experiment, source_root, simulation, force)
        for spec in sequences
    }
    contexts = {
        name: _trial_context(fingerprint, experiment) for name, fingerprint in fingerprints.items()
    }
    _write_json(
        analysis / "config.json",
        {"run_id": analysis.name, "profile": experiment.profile, "settings": experiment.document},
    )
    _write_json(
        analysis / "manifest.json",
        {
            "profile": experiment.profile,
            "recordings": len({item.recording for item in sources}),
            "sources": [
                {"split": item.split, "recording": item.recording, "frame": item.frame}
                for item in sources
            ],
            "sequences": [
                {"id": _sequence_name(spec), "context_hash": contexts[_sequence_name(spec)]}
                for spec in sequences
            ],
        },
    )
    kept_rows = [] if force else _load_trials(analysis / "trials.csv")
    trials = _keep_scheduled(kept_rows, experiment, sources, contexts)
    if trials != kept_rows:
        _write_trials(analysis / "trials.csv", trials)
    done = {trial.identity() for trial in trials}
    print(f"sequences: {len(sequences)}; reused trials: {len(trials)}", flush=True)
    train_methods = _methods(experiment, "train", (), experiment.current_alpha)
    _evaluate_split(
        [spec for spec in sequences if spec.split == "train"],
        train_methods,
        experiment,
        simulation,
        analysis,
        contexts,
        done,
        jobs,
        force,
        trials,
        analysis / "trials.csv",
    )
    train_ranked = _rank_split(experiment, trials, "train")
    eligible = tuple(item.alpha for item in train_ranked if item.eligible)
    validation_alphas = eligible[: experiment.shortlist]
    validation_methods = _methods(
        experiment, "validation", validation_alphas, experiment.current_alpha
    )
    scheduled = _keep_scheduled(
        trials,
        experiment,
        sources,
        contexts,
        {"train": train_methods, "validation": validation_methods},
    )
    if scheduled != trials:
        _write_trials(analysis / "trials.csv", scheduled)
    trials = scheduled
    done = {trial.identity() for trial in trials}
    _evaluate_split(
        [spec for spec in sequences if spec.split == "validation"],
        validation_methods,
        experiment,
        simulation,
        analysis,
        contexts,
        done,
        jobs,
        force,
        trials,
        analysis / "trials.csv",
    )
    choice = _choose(experiment, trials)
    test_methods = _methods(experiment, "test", (choice.alpha,), experiment.current_alpha)
    scheduled = _keep_scheduled(
        trials,
        experiment,
        sources,
        contexts,
        {
            "train": train_methods,
            "validation": validation_methods,
            "test": test_methods,
        },
    )
    if scheduled != trials:
        _write_trials(analysis / "trials.csv", scheduled)
    trials = scheduled
    done = {trial.identity() for trial in trials}
    _evaluate_split(
        [spec for spec in sequences if spec.split == "test"],
        test_methods,
        experiment,
        simulation,
        analysis,
        contexts,
        done,
        jobs,
        force,
        trials,
        analysis / "trials.csv",
    )
    scheduled = _keep_scheduled(
        trials,
        experiment,
        sources,
        contexts,
        {
            "train": train_methods,
            "validation": validation_methods,
            "test": test_methods,
        },
    )
    if scheduled != trials:
        _write_trials(analysis / "trials.csv", scheduled)
    trials = scheduled
    _write_tables(analysis, experiment, sources, trials, choice)
    _write_trajectories(analysis, simulation, experiment, trials, choice)
    artifact_path = _write_artifact(analysis, experiment, sources, contexts, choice)
    from scripts.analysis.simulation_tables import publish_in_place

    publish_in_place(analysis / "trajectories.csv", "tuning", simulation)
    report = _report(experiment, sources, trials, choice)
    (analysis / "report.md").write_text(report, encoding="utf-8")
    print(report, flush=True)
    print(f"selected weights: {artifact_path}", flush=True)
    return artifact_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Search spatial and deformation weights on synthetic planar motion. "
            "The test split is evaluated after the choice is locked."
        )
    )
    parser.add_argument(
        "--list", action="store_true", help="Print splits and source files, then exit."
    )
    parser.add_argument("--profile", choices=("full", "smoke"), default="full")
    parser.add_argument("--config", type=Path, default=_DEFAULT_CONFIG)
    parser.add_argument(
        "--jobs", type=int, default=1, help="Worker processes for PnP. 1 stays in this process."
    )
    parser.add_argument(
        "--out", type=Path, default=None, help="Analysis directory. Default includes the run id."
    )
    parser.add_argument("--simulation-out", type=Path, default=None)
    parser.add_argument("--source-root", type=Path, default=_REPO / "out" / "extract")
    parser.add_argument("--data", type=Path, default=_REPO / "data" / "experiments" / "sources.csv")
    parser.add_argument(
        "--force", action="store_true", help="Recompute renders, matches, cues, and trials."
    )
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    try:
        if args.jobs < 1:
            raise FeatureError("--jobs must be >= 1")
        experiment = load_experiment(args.config, args.profile)
        sources = assigned_sources(experiment, args.data)
        if args.list:
            print(describe_sources(sources, args.source_root))
            print(f"config: {args.config.resolve()}")
            print(f"profile: {experiment.profile}")
            print(f"alphas: {len(experiment.alphas)}")
            return 0
        identifier = run_id_for(experiment, sources)
        analysis = args.out or (
            _REPO / "out" / "analysis" / "rgbd" / "reliability" / "tuning" / identifier
        )
        simulation = args.simulation_out or (
            _REPO / "out" / "simulation" / "rgbd" / "reliability_tuning" / identifier
        )
        print(f"run id: {identifier}", flush=True)
        print(f"analysis: {analysis.resolve()}", flush=True)
        print(f"simulation: {simulation.resolve()}", flush=True)
        print(f"sources: {args.source_root.resolve()}", flush=True)
        execute(
            experiment,
            sources,
            analysis,
            simulation,
            args.source_root,
            args.jobs,
            args.force,
        )
    except (FeatureError, ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


def load_experiment(path: Path, profile: str) -> Experiment:
    """Read the tracked config and apply the named profile."""
    if not path.is_file():
        raise FeatureError(f"config not found: {path}")
    loaded: object = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise FeatureError(f"{path} must be a JSON object")
    document = cast("dict[str, object]", loaded)
    if profile == "smoke":
        smoke = document.get("smoke")
        if not isinstance(smoke, dict):
            raise FeatureError(f"{path} has no smoke profile")
        document = dict(document)
        document.update(cast("dict[str, object]", smoke))
    splits = _splits(document)
    current = _fraction_value(document.get("current_alpha"), "current_alpha")
    step = _required_float(document, "alpha_step")
    include_current = document.get("include_current_ratio", True)
    if not isinstance(include_current, bool):
        raise FeatureError("include_current_ratio must be a boolean")
    experiment = Experiment(
        profile,
        _required_text(document, "sources_experiment"),
        splits,
        _required_int(document, "frames"),
        _required_int(document, "border_px"),
        _required_float(document, "retain_fraction"),
        _required_float(document, "weight_sum"),
        current,
        alpha_grid(step, current, include_current),
        _required_float(document, "failure_loss"),
        _required_float(document, "rotation_norm_deg"),
        _required_float(document, "position_norm_m"),
        _required_float(document, "tie_tolerance"),
        _required_int(document, "shortlist"),
        _required_float(document, "correspondence_tolerance_px"),
        _required_float(document, "dynamic_motion_px"),
        _int_tuple(document, "pnp_seeds"),
        _int_tuple(document, "simulation_seeds"),
        _int_tuple(document, "random_seeds"),
        _float_tuple(document, "prediction_bias_deg"),
        _text_tuple(document, "motion_profiles"),
        _text_tuple(document, "wind_profiles"),
        document,
    )
    _validate_experiment(experiment)
    return experiment


def init_pose_worker(depth_mm: np.ndarray, camera: np.ndarray) -> None:
    """Store the depth image once in a PnP worker."""
    global worker_depth, worker_camera
    worker_depth = depth_mm
    worker_camera = camera


def solve_pose_job(
    payload: tuple[int, list[float], list[float], list[float], list[float], tuple[int, ...]],
) -> tuple[
    bool, int, int, float | None, tuple[float, ...] | None, tuple[float, float, float] | None
]:
    """One PnP solve. The process seed is set immediately before the solve."""
    if worker_depth is None or worker_camera is None:
        raise RuntimeError("pose worker was not initialized")
    seed, x_a, y_a, x_b, y_b, indexes = payload
    solved = solve_kept(
        seed,
        _pairs_from_lists(x_a, y_a, x_b, y_b),
        indexes,
        worker_depth,
        worker_camera,
    )
    rotation = (
        None
        if solved.rotation is None
        else tuple(float(value) for value in solved.rotation.reshape(9))
    )
    translation = (
        None
        if solved.translation is None
        else (
            float(solved.translation[0]),
            float(solved.translation[1]),
            float(solved.translation[2]),
        )
    )
    return (
        solved.ok,
        solved.inliers,
        solved.with_depth,
        solved.reprojection_px,
        rotation,
        translation,
    )


def solve_kept(
    seed: int,
    matches: tuple[MatchPair, ...] | list[MatchPair],
    indexes: tuple[int, ...],
    depth_mm: np.ndarray,
    camera: np.ndarray,
) -> SolvedPose:
    """Solve the kept subset. Callers that share indexes and this seed share the result."""
    subset = tuple(matches[index] for index in indexes)
    cv2.setRNGSeed(int(seed))
    pose = estimate_pose(subset, depth_mm, camera)
    if pose.rotation is None or pose.translation is None or not pose.ok:
        return SolvedPose(
            False, pose.inliers, pose.with_depth, pose.median_reprojection_px, None, None
        )
    rotation = np.asarray(pose.rotation, dtype=np.float64).reshape(3, 3).copy()
    translation = np.asarray(pose.translation, dtype=np.float64).reshape(3).copy()
    if not np.isfinite(rotation).all() or not np.isfinite(translation).all():
        return SolvedPose(
            False, pose.inliers, pose.with_depth, pose.median_reprojection_px, None, None
        )
    return SolvedPose(
        True, pose.inliers, pose.with_depth, pose.median_reprojection_px, rotation, translation
    )


def _methods(
    experiment: Experiment,
    phase: str,
    shortlist: tuple[float, ...],
    current_alpha: float,
) -> tuple[MethodSpec, ...]:
    controls = [
        MethodSpec("off"),
        MethodSpec("residual"),
        MethodSpec("spatial_default", current_alpha),
        *[MethodSpec("random", selection_seed=seed) for seed in experiment.random_seeds],
    ]
    if phase == "train":
        alphas = experiment.alphas
    elif phase == "validation":
        alphas = tuple(dict.fromkeys((*shortlist, current_alpha)))
    else:
        alphas = tuple(dict.fromkeys((*shortlist, current_alpha)))
    candidates = [MethodSpec("candidate", alpha) for alpha in alphas]
    return tuple(controls + candidates)


def _sequences(
    experiment: Experiment, sources: tuple[AssignedSource, ...]
) -> tuple[SequenceSpec, ...]:
    specs: list[SequenceSpec] = []
    for source in sources:
        for motion in experiment.motions:
            for wind in experiment.winds:
                for seed in experiment.simulation_seeds:
                    specs.append(
                        SequenceSpec(
                            source.split, source.recording, source.frame, motion, wind, seed
                        )
                    )
    return tuple(specs)


def _prepare_sequence(
    spec: SequenceSpec,
    experiment: Experiment,
    source_root: Path,
    simulation: Path,
    force: bool,
) -> str:
    texture_path = source_image_path(source_root, spec.recording, spec.source_frame)
    fingerprint = _sequence_fingerprint(spec, experiment, texture_path.read_bytes())
    destination = simulation / _sequence_name(spec)
    recorded = destination / "truth" / "input.json"
    if not force and recorded.is_file() and _sequence_ready(destination, experiment.frames):
        loaded: object = json.loads(recorded.read_text(encoding="utf-8"))
        if isinstance(loaded, dict) and loaded.get("fingerprint") == fingerprint:
            print(f"reusing {_sequence_name(spec)}", flush=True)
            return fingerprint
    texture = cv2.imread(str(texture_path), cv2.IMREAD_COLOR)
    if texture is None:
        raise FeatureError(f"could not read {texture_path}")
    if texture.shape[1] != COLOR.width or texture.shape[0] != COLOR.height:
        raise FeatureError(
            f"{texture_path} is {texture.shape[1]}x{texture.shape[0]}; "
            f"the simulator expects {COLOR.width}x{COLOR.height}"
        )
    motion = MOTION_PROFILES[spec.motion]
    wind = WIND_PROFILES[spec.wind]
    views = sequence_views(motion, experiment.frames)
    field = realize_field(wind, spec.simulation_seed, (COLOR.height, COLOR.width))
    print(f"rendering {_sequence_name(spec)}", flush=True)
    _render_sequence(
        np.asarray(texture), views, field, destination, experiment.border_px, fingerprint, spec
    )
    return fingerprint


def _render_sequence(
    texture: np.ndarray,
    views: tuple[CameraView, ...],
    field: WindField,
    destination: Path,
    border_px: int,
    fingerprint: str,
    spec: SequenceSpec,
) -> None:
    dataset = destination / "dataset"
    truth = destination / "truth"
    for folder in (dataset / "rgb", dataset / "depth", dataset / "valid", truth):
        folder.mkdir(parents=True, exist_ok=True)
    reference = views[0]
    camera = COLOR.matrix()
    homographies = []
    with (truth / "poses.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["frame", "x_m", "y_m", "z_m", "roll_deg", "pitch_deg", "yaw_deg"])
        for view in views:
            rendered = render_view(texture, reference, view, field, border_px=border_px)
            homographies.append(view_homography(reference, view, camera))
            write_image(dataset / "rgb" / filename(view.index, 6), rendered.image)
            depth = render_unaligned_depth_mm(view.center, view.r_wc, rendered.visible)
            write_image(dataset / "depth" / filename(view.index, 6), depth)
            write_image(
                dataset / "valid" / filename(view.index, 6), rendered.visible.astype(np.uint8) * 255
            )
            center = np.asarray(view.center, dtype=np.float64).reshape(3)
            writer.writerow(
                [
                    view.index,
                    format_float64(float(center[0])),
                    format_float64(float(center[1])),
                    format_float64(float(center[2])),
                    format_float64(view.rpy_degrees[0]),
                    format_float64(view.rpy_degrees[1]),
                    format_float64(view.rpy_degrees[2]),
                ]
            )
    write_timestamps(dataset / "rgb_timestamps.csv", len(views), 6)
    write_timestamps(dataset / "depth_timestamps.csv", len(views), 6)
    _write_json(
        dataset / "metadata.json",
        {
            "scene": "planar_wind",
            "texture": f"{spec.recording}:{spec.source_frame}",
            "note": (
                "Planar camera motion with texture-coordinate deformation. "
                "Depth is unaligned depth-camera millimeters. "
                "depth_units 0.001 means meters per count."
            ),
            "streams": {"depth": {"depth_units": "0.001000", "camera": "depth"}},
        },
    )
    _save_arrays(
        truth / "homographies.npz",
        {f"h_{index}": matrix for index, matrix in enumerate(homographies)},
    )
    _write_json(
        truth / "field.json",
        {
            "profile": field.profile,
            "amplitude_px": field.amplitude_px,
            "wavelength_px": field.wavelength_px,
            "area_fraction": field.area_fraction,
            "coherent": field.coherent,
            "center_x": field.center_xy[0],
            "center_y": field.center_xy[1],
            "direction_rad": field.direction_rad,
            "phase": field.phase,
            "radius_px": field.radius_px,
            "interior_radius_px": field.interior_radius_px,
            "period_frames": field.period_frames,
        },
    )
    _write_json(truth / "input.json", {"fingerprint": fingerprint, "code": CODE_VERSION})


def _evaluate_split(
    specs: list[SequenceSpec],
    methods: tuple[MethodSpec, ...],
    experiment: Experiment,
    simulation: Path,
    analysis: Path,
    contexts: dict[str, str],
    done: set[tuple[object, ...]],
    jobs: int,
    force: bool,
    trials: list[Trial],
    csv_path: Path,
) -> None:
    for spec in specs:
        expected = _expected_identities(spec, methods, experiment, contexts[_sequence_name(spec)])
        if expected and expected <= done:
            print(f"reusing trials {_sequence_name(spec)}", flush=True)
            continue
        print(f"scoring {_sequence_name(spec)}", flush=True)
        fresh = _score_sequence(
            spec, methods, experiment, simulation, analysis, contexts, done, jobs, force
        )
        trials.extend(fresh)
        done.update(trial.identity() for trial in fresh)
        _write_trials(csv_path, trials)


def _score_sequence(
    spec: SequenceSpec,
    methods: tuple[MethodSpec, ...],
    experiment: Experiment,
    simulation: Path,
    analysis: Path,
    contexts: dict[str, str],
    done: set[tuple[object, ...]],
    jobs: int,
    force: bool,
) -> list[Trial]:
    destination = simulation / _sequence_name(spec)
    views = _load_views(destination / "truth" / "poses.csv")
    field = _load_field(destination / "truth" / "field.json")
    homographies = _load_homographies(destination / "truth" / "homographies.npz", len(views))
    context = contexts[_sequence_name(spec)]
    rows: list[Trial] = []
    camera = COLOR.matrix()
    for pair_index, (view_a, view_b) in enumerate(zip(views, views[1:], strict=False)):
        image_a = _read_color(destination / "dataset" / "rgb" / filename(view_a.index, 6))
        image_b = _read_color(destination / "dataset" / "rgb" / filename(view_b.index, 6))
        mask_a = _read_mask(destination / "dataset" / "valid" / filename(view_a.index, 6))
        mask_b = _read_mask(destination / "dataset" / "valid" / filename(view_b.index, 6))
        depth = align_depth_to_color(
            _read_depth(destination / "dataset" / "depth" / filename(view_a.index, 6))
        )
        matches, labels = _ensure_matches(
            analysis,
            spec,
            pair_index,
            image_a,
            image_b,
            mask_a,
            mask_b,
            field,
            homographies[view_a.index],
            homographies[view_b.index],
            view_a.index,
            view_b.index,
            experiment,
            force,
        )
        truth_rotation, truth_translation = relative_transform(
            view_a.center, view_a.r_wc, view_b.center, view_b.r_wc
        )
        print(
            f"  pair {view_a.index}->{view_b.index}: {len(matches)} visible candidates",
            flush=True,
        )
        rows.extend(
            _score_pair(
                spec,
                pair_index,
                view_a.index,
                view_b.index,
                matches,
                labels,
                depth,
                camera,
                truth_rotation,
                truth_translation,
                field,
                methods,
                experiment,
                analysis,
                context,
                done,
                jobs,
                force,
            )
        )
    return rows


def _score_pair(
    spec: SequenceSpec,
    pair_index: int,
    frame_a: int,
    frame_b: int,
    matches: list[MatchPair],
    labels: dict[str, np.ndarray],
    depth_mm: np.ndarray,
    camera: np.ndarray,
    truth_rotation: np.ndarray,
    truth_translation: np.ndarray,
    field: WindField,
    methods: tuple[MethodSpec, ...],
    experiment: Experiment,
    analysis: Path,
    context: str,
    done: set[tuple[object, ...]],
    jobs: int,
    force: bool,
) -> list[Trial]:
    del field
    x_a = [float(pair["x_a"]) for pair in matches]
    y_a = [float(pair["y_a"]) for pair in matches]
    x_b = [float(pair["x_b"]) for pair in matches]
    y_b = [float(pair["y_b"]) for pair in matches]
    pending: list[tuple[MethodSpec, float, int, tuple[int, ...], str]] = []
    pose_jobs: dict[tuple[object, ...], tuple[int, tuple[int, ...]]] = {}
    cues_by_bias: dict[float, tuple[MatchCues, ...]] = {}
    for bias in experiment.prediction_bias_deg:
        axis = bias_axis(_bias_seed(spec.simulation_seed, bias), bias)
        predicted_rotation, predicted_translation = prediction_motion(
            truth_rotation, truth_translation, bias, axis
        )
        cues_by_bias[bias] = _ensure_cues(
            analysis,
            spec,
            pair_index,
            matches,
            depth_mm,
            camera,
            bias,
            axis,
            predicted_rotation,
            predicted_translation,
            truth_rotation,
            truth_translation,
            force,
        )
        for method in methods:
            for pnp_seed in experiment.pnp_seeds:
                identity = _identity(spec, pair_index, bias, pnp_seed, method, context)
                if identity in done:
                    continue
                indexes = _kept_indexes(
                    method, matches, cues_by_bias[bias], experiment, frame_a, frame_b
                )
                reference = _cache_reference(
                    context,
                    pair_index,
                    None if method.name == "off" else bias,
                    pnp_seed,
                    indexes,
                )
                pending.append((method, bias, pnp_seed, indexes, reference))
                if method.name == "off":
                    pose_jobs[("off", pnp_seed, indexes)] = (pnp_seed, indexes)
                else:
                    pose_jobs[(bias, pnp_seed, indexes)] = (pnp_seed, indexes)
    solved = _solve_jobs(pose_jobs, x_a, y_a, x_b, y_b, depth_mm, camera, jobs)
    rows: list[Trial] = []
    for method, bias, pnp_seed, indexes, reference in pending:
        key = ("off", pnp_seed, indexes) if method.name == "off" else (bias, pnp_seed, indexes)
        rows.append(
            _trial_from_pose(
                spec,
                pair_index,
                frame_a,
                frame_b,
                bias,
                pnp_seed,
                method,
                indexes,
                cues_by_bias[bias],
                labels,
                solved[key],
                truth_rotation,
                truth_translation,
                context,
                reference,
            )
        )
    return rows


def _solve_jobs(
    pose_jobs: dict[tuple[object, ...], tuple[int, tuple[int, ...]]],
    x_a: list[float],
    y_a: list[float],
    x_b: list[float],
    y_b: list[float],
    depth_mm: np.ndarray,
    camera: np.ndarray,
    jobs: int,
) -> dict[tuple[object, ...], SolvedPose]:
    if not pose_jobs:
        return {}
    if jobs == 1:
        matches = _pairs_from_lists(x_a, y_a, x_b, y_b)
        return {
            key: solve_kept(seed, matches, indexes, depth_mm, camera)
            for key, (seed, indexes) in pose_jobs.items()
        }
    initializer, worker = _worker_entry()
    keys = list(pose_jobs)
    payloads = [
        (seed, x_a, y_a, x_b, y_b, indexes) for seed, indexes in (pose_jobs[key] for key in keys)
    ]
    with ProcessPoolExecutor(
        max_workers=jobs,
        initializer=initializer,
        initargs=(depth_mm, camera),
    ) as pool:
        results = list(pool.map(worker, payloads))
    return {key: _solved_from_tuple(result) for key, result in zip(keys, results, strict=True)}


def _worker_entry():
    if __name__ == "scripts.analysis.rgbd.reliability.tune":
        return init_pose_worker, solve_pose_job
    from scripts.analysis.rgbd.reliability.tune import init_pose_worker as initializer
    from scripts.analysis.rgbd.reliability.tune import solve_pose_job as worker

    return initializer, worker


def _solved_from_tuple(
    result: tuple[
        bool, int, int, float | None, tuple[float, ...] | None, tuple[float, float, float] | None
    ],
) -> SolvedPose:
    ok, inliers, with_depth, reprojection, rotation, translation = result
    rotation_matrix = (
        None if rotation is None else np.asarray(rotation, dtype=np.float64).reshape(3, 3)
    )
    translation_vector = None if translation is None else np.asarray(translation, dtype=np.float64)
    return SolvedPose(ok, inliers, with_depth, reprojection, rotation_matrix, translation_vector)


def _pairs_from_lists(
    x_a: list[float] | np.ndarray,
    y_a: list[float] | np.ndarray,
    x_b: list[float] | np.ndarray,
    y_b: list[float] | np.ndarray,
) -> list[MatchPair]:
    pairs: list[MatchPair] = []
    for index, (xa, ya, xb, yb) in enumerate(zip(x_a, y_a, x_b, y_b, strict=True)):
        pairs.append(
            {
                "index_a": index,
                "index_b": index,
                "x_a": float(xa),
                "y_a": float(ya),
                "x_b": float(xb),
                "y_b": float(yb),
            }
        )
    return pairs


def _kept_indexes(
    method: MethodSpec,
    matches: list[MatchPair],
    cues: tuple[MatchCues, ...],
    experiment: Experiment,
    frame_a: int,
    frame_b: int,
) -> tuple[int, ...]:
    if method.name == "off":
        return tuple(range(len(matches)))
    weights = None
    if method.name in ("candidate", "spatial_default"):
        if method.alpha is None:
            raise FeatureError(f"{method.name} is missing alpha")
        weights = weights_for_alpha(method.alpha, experiment.weight_sum)
    mode = "spatial" if method.name in ("candidate", "spatial_default") else method.name
    decision = filter_scored_matches(
        matches,
        fuse_match_cues(cues, weights),
        mode,
        experiment.retain_fraction,
        seed=0 if method.selection_seed is None else method.selection_seed,
        source_index=frame_a,
        target_index=frame_b,
    )
    by_identity = {id(pair): index for index, pair in enumerate(matches)}
    return tuple(by_identity[id(pair)] for pair in decision.kept)


def _trial_from_pose(
    spec: SequenceSpec,
    pair_index: int,
    frame_a: int,
    frame_b: int,
    bias: float,
    pnp_seed: int,
    method: MethodSpec,
    indexes: tuple[int, ...],
    cues: tuple[MatchCues, ...],
    labels: dict[str, np.ndarray],
    pose: SolvedPose,
    truth_rotation: np.ndarray,
    truth_translation: np.ndarray,
    context: str,
    reference: str,
) -> Trial:
    scorable = {cue.index for cue in cues if cue.scorable}
    kept = set(indexes)
    kept_scored = sum(index in scorable for index in indexes)
    fraction = None if not scorable else kept_scored / len(scorable)
    dynamic = labels["dynamic"].astype(bool)
    correct = labels["correct"].astype(bool)
    valid = labels["valid"].astype(bool)
    invisible = labels["invisible"].astype(bool)
    counts = _label_counts(kept, dynamic, correct, valid, invisible)
    success = False
    rotation_error = None
    center_error = None
    translation_error = None
    direction_error = None
    rotation_values = None
    translation_values = None
    if pose.ok and pose.rotation is not None and pose.translation is not None:
        estimate_rotation = pose.rotation
        estimate_translation = pose.translation
        center_gap = camera_center(estimate_rotation, estimate_translation) - camera_center(
            truth_rotation, truth_translation
        )
        rotation_gap = rotation_angle_deg(estimate_rotation @ np.asarray(truth_rotation).T)
        center_distance = float(np.linalg.norm(center_gap))
        if math.isfinite(rotation_gap) and math.isfinite(center_distance):
            success = True
            rotation_error = float(rotation_gap)
            center_error = center_distance
            rotation_values = tuple(float(value) for value in estimate_rotation.reshape(9))
            translation_values = (
                float(estimate_translation[0]),
                float(estimate_translation[1]),
                float(estimate_translation[2]),
            )
            compared = pose_error(
                PoseEstimate(
                    len(indexes),
                    pose.with_depth,
                    pose.inliers,
                    pose.rotation,
                    pose.translation,
                    pose.reprojection_px,
                    None,
                ),
                truth_rotation,
                truth_translation,
            )
            if compared is not None:
                translation_error = compared.translation_m
                direction_error = compared.direction_deg
    return Trial(
        spec.split,
        spec.recording,
        spec.source_frame,
        spec.motion,
        spec.wind,
        spec.simulation_seed,
        pair_index,
        frame_a,
        frame_b,
        bias,
        pnp_seed,
        method.name,
        method.weight_id,
        method.alpha,
        method.selection_seed,
        success,
        rotation_error,
        center_error,
        translation_error,
        direction_error,
        len(cues),
        len(scorable),
        len(cues) - len(scorable),
        len(indexes),
        fraction,
        pose.inliers,
        pose.with_depth,
        pose.reprojection_px,
        counts[0],
        counts[1],
        counts[2],
        counts[3],
        counts[4],
        counts[5],
        counts[6],
        counts[7],
        context,
        reference,
        rotation_values,
        translation_values,
    )


def _label_counts(
    kept: set[int],
    dynamic: np.ndarray,
    correct: np.ndarray,
    valid: np.ndarray,
    invisible: np.ndarray,
) -> tuple[int, int, int, int, int, int, int, int]:
    chosen = np.zeros(len(dynamic), dtype=bool)
    if kept:
        chosen[np.fromiter(kept, dtype=np.intp, count=len(kept))] = True

    def totals(mask: np.ndarray) -> tuple[int, int]:
        return int(np.count_nonzero(mask & chosen)), int(np.count_nonzero(mask))

    moving = dynamic & ~invisible
    dynamic_kept, dynamic_total = totals(moving)
    correct_dynamic_kept, correct_dynamic_total = totals(moving & correct)
    static_kept, static_total = totals(~dynamic & ~invisible & correct)
    mismatch = valid & ~correct
    mismatch_kept, mismatch_total = totals(mismatch)
    return (
        dynamic_kept,
        dynamic_total,
        correct_dynamic_kept,
        correct_dynamic_total,
        static_kept,
        static_total,
        mismatch_total - mismatch_kept,
        mismatch_total,
    )


def _ensure_matches(
    analysis: Path,
    spec: SequenceSpec,
    pair_index: int,
    image_a: np.ndarray,
    image_b: np.ndarray,
    mask_a: np.ndarray,
    mask_b: np.ndarray,
    field: WindField,
    homography_a: np.ndarray,
    homography_b: np.ndarray,
    frame_a: int,
    frame_b: int,
    experiment: Experiment,
    force: bool,
) -> tuple[list[MatchPair], dict[str, np.ndarray]]:
    path = analysis / "matches" / f"{_sequence_name(spec)}_{pair_index}.npz"
    images = match_cache_key(
        _array_bytes(image_a),
        _array_bytes(image_b),
        _array_bytes(mask_a),
        _array_bytes(mask_b),
    )
    key = label_cache_key(images, experiment.correspondence_px, experiment.dynamic_px)
    if not force:
        loaded = _load_array_cache(path, key)
        if loaded is not None:
            return _pairs_from_lists(loaded["x_a"], loaded["y_a"], loaded["x_b"], loaded["y_b"]), {
                "error_px": np.asarray(loaded["error_px"], dtype=np.float64),
                "dynamic": np.asarray(loaded["dynamic"], dtype=np.uint8),
                "correct": np.asarray(loaded["correct"], dtype=np.uint8),
                "valid": np.asarray(loaded["valid"], dtype=np.uint8),
                "invisible": np.asarray(loaded["invisible"], dtype=np.uint8),
            }
    gray_a = _gray(image_a)
    gray_b = _gray(image_b)
    matched = match_method("sift", gray_a, gray_b)
    visible = [
        pair
        for pair in select_matches(list(matched["matches"])).ratio_kept
        if _inside_mask(mask_a, float(pair["x_a"]), float(pair["y_a"]))
        and _inside_mask(mask_b, float(pair["x_b"]), float(pair["y_b"]))
    ]
    error = np.full(len(visible), np.nan, dtype=np.float64)
    dynamic = np.zeros(len(visible), dtype=np.uint8)
    correct = np.zeros(len(visible), dtype=np.uint8)
    valid = np.zeros(len(visible), dtype=np.uint8)
    invisible = np.zeros(len(visible), dtype=np.uint8)
    for index, pair in enumerate(visible):
        x_a, y_a = float(pair["x_a"]), float(pair["y_a"])
        x_b, y_b = float(pair["x_b"]), float(pair["y_b"])
        shift, seen = material_shift_px(
            homography_a,
            homography_b,
            field,
            frame_a,
            frame_b,
            x_a,
            y_a,
            width=COLOR.width,
            height=COLOR.height,
            border_px=experiment.border_px,
        )
        if not seen:
            invisible[index] = 1
        elif shift is not None and shift > experiment.dynamic_px:
            dynamic[index] = 1
        expected = expected_pixel(
            homography_a,
            homography_b,
            field,
            frame_a,
            frame_b,
            x_a,
            y_a,
            width=COLOR.width,
            height=COLOR.height,
            border_px=experiment.border_px,
        )
        if expected is None:
            continue
        valid[index] = 1
        error[index] = math.hypot(expected[0] - x_b, expected[1] - y_b)
        if error[index] <= experiment.correspondence_px:
            correct[index] = 1
    x_a = np.array([float(pair["x_a"]) for pair in visible], dtype=np.float64)
    y_a = np.array([float(pair["y_a"]) for pair in visible], dtype=np.float64)
    x_b = np.array([float(pair["x_b"]) for pair in visible], dtype=np.float64)
    y_b = np.array([float(pair["y_b"]) for pair in visible], dtype=np.float64)
    _save_arrays(
        path,
        {
            "key": np.array(key),
            "x_a": x_a,
            "y_a": y_a,
            "x_b": x_b,
            "y_b": y_b,
            "error_px": error,
            "dynamic": dynamic,
            "correct": correct,
            "valid": valid,
            "invisible": invisible,
        },
    )
    return _pairs_from_lists(x_a, y_a, x_b, y_b), {
        "error_px": error,
        "dynamic": dynamic,
        "correct": correct,
        "valid": valid,
        "invisible": invisible,
    }


def _ensure_cues(
    analysis: Path,
    spec: SequenceSpec,
    pair_index: int,
    matches: list[MatchPair],
    depth_mm: np.ndarray,
    camera: np.ndarray,
    bias: float,
    axis: np.ndarray,
    predicted_rotation: np.ndarray,
    predicted_translation: np.ndarray,
    truth_rotation: np.ndarray,
    truth_translation: np.ndarray,
    force: bool,
) -> tuple[MatchCues, ...]:
    del truth_rotation, truth_translation
    path = analysis / "cues" / f"{_sequence_name(spec)}_{pair_index}_{int(round(bias * 1000))}.npz"
    coordinates = np.array(
        [
            [float(pair["x_a"]), float(pair["y_a"]), float(pair["x_b"]), float(pair["y_b"])]
            for pair in matches
        ],
        dtype=np.float64,
    )
    key = cue_cache_key(
        match_cache_key(coordinates.tobytes()),
        bias,
        axis,
        predicted_rotation,
        predicted_translation,
    )
    if not force:
        loaded = _load_array_cache(path, key)
        if loaded is not None:
            return _cues_from_cache(loaded)
    cues = match_cues(
        matches, depth_mm, PredictedMotion(predicted_rotation, predicted_translation), camera
    )
    _save_arrays(path, {"key": np.array(key), **_cue_arrays(cues)})
    return cues


def _cue_arrays(cues: tuple[MatchCues, ...]) -> dict[str, np.ndarray]:
    def column(values: list[float | None]) -> np.ndarray:
        return np.array([np.nan if value is None else value for value in values], dtype=np.float64)

    return {
        "residual_px": column([cue.residual_px for cue in cues]),
        "innovation_px": column([cue.innovation_px for cue in cues]),
        "neighborhood_px": column([cue.neighborhood_px for cue in cues]),
        "residual_only": column([cue.residual_only for cue in cues]),
        "spatial_cue": column([cue.spatial_cue for cue in cues]),
        "deformation_cue": column([cue.deformation_cue for cue in cues]),
        "scorable": np.array([1 if cue.scorable else 0 for cue in cues], dtype=np.uint8),
    }


def _cues_from_cache(loaded: dict[str, np.ndarray]) -> tuple[MatchCues, ...]:
    count = len(loaded["scorable"])
    rows: list[MatchCues] = []
    for index in range(count):
        rows.append(
            MatchCues(
                index,
                _optional_array(loaded["residual_px"], index),
                _optional_array(loaded["innovation_px"], index),
                _optional_array(loaded["neighborhood_px"], index),
                _optional_array(loaded["residual_only"], index),
                _optional_array(loaded["spatial_cue"], index),
                _optional_array(loaded["deformation_cue"], index),
                bool(loaded["scorable"][index]),
            )
        )
    return tuple(rows)


def _optional_array(values: np.ndarray, index: int) -> float | None:
    value = float(values[index])
    if not math.isfinite(value):
        return None
    return value


def _load_array_cache(path: Path, key: str) -> dict[str, np.ndarray] | None:
    if not path.is_file():
        return None
    with np.load(path) as data:
        if str(data["key"]) != key:
            return None
        return {name: np.asarray(data[name]) for name in data.files if name != "key"}


def _array_bytes(values: np.ndarray) -> bytes:
    array = np.asarray(values)
    return f"{array.shape}:{array.dtype}:".encode() + array.tobytes()


def _gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    return np.asarray(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))


def _inside_mask(mask: np.ndarray, x: float, y: float) -> bool:
    column = int(round(x))
    row = int(round(y))
    height, width = mask.shape
    if not (0 <= column < width and 0 <= row < height):
        return False
    return bool(mask[row, column])


def _keep_scheduled(
    trials: list[Trial],
    experiment: Experiment,
    sources: tuple[AssignedSource, ...],
    contexts: dict[str, str],
    phase_methods: dict[str, tuple[MethodSpec, ...]] | None = None,
) -> list[Trial]:
    """Trials that belong to the current sources, seeds, biases, and phase methods.

    ``phase_methods`` limits a split to the candidates and controls that phase runs.
    Omitting it keeps every current control and every candidate on the alpha grid,
    which is what a resumed file may already contain before the shortlist is known.
    """
    assigned = {(item.split, item.recording, item.frame) for item in sources}
    kept: list[Trial] = []
    for trial in trials:
        if not _scheduled_trial(trial, experiment, assigned, contexts):
            continue
        if phase_methods is not None:
            methods = phase_methods.get(trial.split)
            if methods is not None and not any(
                _matches_method(trial, method) for method in methods
            ):
                continue
        kept.append(trial)
    return kept


def _scheduled_trial(
    trial: Trial,
    experiment: Experiment,
    assigned: set[tuple[str, str, int]],
    contexts: dict[str, str],
) -> bool:
    if (trial.split, trial.recording, trial.source_frame) not in assigned:
        return False
    if trial.motion not in experiment.motions or trial.wind not in experiment.winds:
        return False
    if trial.simulation_seed not in experiment.simulation_seeds:
        return False
    if not 0 <= trial.pair_index < experiment.frames - 1:
        return False
    if trial.pnp_seed not in experiment.pnp_seeds:
        return False
    if not _matches_float(trial.prediction_bias_deg, experiment.prediction_bias_deg):
        return False
    if trial.context_hash != contexts.get(_sequence_name(_spec_of(trial))):
        return False
    if trial.method in ("off", "residual"):
        return trial.alpha is None and trial.selection_seed is None
    if trial.method == "spatial_default":
        return (
            trial.weight_id == "default"
            and trial.selection_seed is None
            and _matches_float(trial.alpha, (experiment.current_alpha,))
        )
    if trial.method == "random":
        return (
            trial.alpha is None
            and trial.selection_seed is not None
            and trial.selection_seed in experiment.random_seeds
        )
    if trial.method == "candidate":
        allowed = experiment.alphas
        if not any(abs(item - experiment.current_alpha) <= 1e-9 for item in allowed):
            allowed = (*allowed, experiment.current_alpha)
        return trial.selection_seed is None and _matches_float(trial.alpha, allowed)
    return False


def _matches_method(trial: Trial, method: MethodSpec) -> bool:
    if trial.method != method.name:
        return False
    if method.name == "candidate":
        return _matches_float(trial.alpha, () if method.alpha is None else (method.alpha,))
    if method.name == "random":
        return trial.selection_seed == method.selection_seed
    if method.name == "spatial_default":
        return trial.weight_id == "default" and _matches_float(
            trial.alpha, () if method.alpha is None else (method.alpha,)
        )
    return trial.alpha is None and trial.selection_seed is None


def _matches_float(value: float | None, allowed: tuple[float, ...]) -> bool:
    if value is None:
        return False
    return any(abs(value - item) <= 1e-9 for item in allowed)


def _identity(
    spec: SequenceSpec,
    pair_index: int,
    bias: float,
    pnp_seed: int,
    method: MethodSpec,
    context: str,
) -> tuple[object, ...]:
    return (
        spec.split,
        spec.recording,
        spec.source_frame,
        spec.motion,
        spec.wind,
        spec.simulation_seed,
        pair_index,
        bias,
        pnp_seed,
        method.name,
        method.weight_id,
        "" if method.selection_seed is None else method.selection_seed,
        context,
    )


def _expected_identities(
    spec: SequenceSpec,
    methods: tuple[MethodSpec, ...],
    experiment: Experiment,
    context: str,
) -> set[tuple[object, ...]]:
    return {
        _identity(spec, pair_index, bias, pnp_seed, method, context)
        for pair_index in range(experiment.frames - 1)
        for bias in experiment.prediction_bias_deg
        for method in methods
        for pnp_seed in experiment.pnp_seeds
    }


def _cache_reference(
    context: str,
    pair_index: int,
    bias: float | None,
    pnp_seed: int,
    indexes: tuple[int, ...],
) -> str:
    payload = {
        "context": context,
        "pair": pair_index,
        "bias": None if bias is None else format_float64(bias),
        "pnp_seed": pnp_seed,
        "indexes": list(indexes),
    }
    return document_hash(payload)[:16]


def _bias_seed(simulation_seed: int, bias: float) -> int:
    return int(simulation_seed) + int(round(bias * 1000.0))


def _sequence_name(spec: SequenceSpec) -> str:
    return (
        f"{spec.recording}_f{spec.source_frame:06d}_{spec.motion}_"
        f"{spec.wind}_s{spec.simulation_seed}"
    )


def _spec_of(trial: Trial) -> SequenceSpec:
    return SequenceSpec(
        trial.split,
        trial.recording,
        trial.source_frame,
        trial.motion,
        trial.wind,
        trial.simulation_seed,
    )


def _evaluation_document(experiment: Experiment) -> dict[str, object]:
    """Settings that change a trial row without changing the rendered images."""
    return {
        "retain_fraction": format_float64(experiment.retain_fraction),
        "correspondence_px": format_float64(experiment.correspondence_px),
        "dynamic_px": format_float64(experiment.dynamic_px),
        "weight_sum": format_float64(experiment.weight_sum),
        "current_alpha": format_float64(experiment.current_alpha),
        "neighborhood_px": format_float64(NEIGHBORHOOD_PX),
        "min_neighbors": MIN_NEIGHBORS,
        "residual_scale_px": format_float64(RESIDUAL_SCALE_PX),
        "spatial_scale_px": format_float64(SPATIAL_SCALE_PX),
        "deformation_scale_px": format_float64(DEFORMATION_SCALE_PX),
        "temporal_scale_px": format_float64(TEMPORAL_SCALE_PX),
        "baseline_logit": format_float64(DEFAULT_WEIGHTS.baseline),
    }


def _trial_context(sequence_hash: str, experiment: Experiment) -> str:
    """Trial identity. Scoring settings are included; image bytes stay in the sequence hash."""
    return document_hash(
        {"sequence": sequence_hash, "evaluation": _evaluation_document(experiment)}
    )


def _sequence_fingerprint(spec: SequenceSpec, experiment: Experiment, texture: bytes) -> str:
    return document_hash(
        {
            "code": CODE_VERSION,
            "deformation": _DEFORMATION,
            "coherent_rim_px": format_float64(COHERENT_RIM_PX),
            "texture": hashlib.sha256(texture).hexdigest(),
            "recording": spec.recording,
            "frame": spec.source_frame,
            "motion": spec.motion,
            "wind": spec.wind,
            "seed": spec.simulation_seed,
            "frames": experiment.frames,
            "border_px": experiment.border_px,
            "interval_ns": FRAME_INTERVAL_NS,
            "width": COLOR.width,
            "height": COLOR.height,
            "fx": format_float64(COLOR.fx),
            "fy": format_float64(COLOR.fy),
            "cx": format_float64(COLOR.cx),
            "cy": format_float64(COLOR.cy),
            "timestamps_ns": [index * FRAME_INTERVAL_NS for index in range(experiment.frames)],
        }
    )


def _sequence_ready(destination: Path, frames: int) -> bool:
    dataset = destination / "dataset"
    truth = destination / "truth"
    needed = [
        truth / "poses.csv",
        truth / "field.json",
        truth / "homographies.npz",
        truth / "input.json",
    ]
    needed.extend(dataset / "rgb" / filename(index, 6) for index in range(frames))
    needed.extend(dataset / "depth" / filename(index, 6) for index in range(frames))
    needed.extend(dataset / "valid" / filename(index, 6) for index in range(frames))
    return all(path.is_file() for path in needed)


def _failure_counts(attempts: list[Attempt] | tuple[Attempt, ...]) -> tuple[int, int]:
    failures = sum(not item.success for item in attempts)
    still = sum(not item.success and item.wind == "none" for item in attempts)
    return failures, still


def _align_attempts(attempts: list[Attempt], schedule: list[Attempt]) -> list[Attempt]:
    found = {
        (item.motion, item.wind, item.bias, item.pair_id, item.pnp_seed): item for item in attempts
    }
    aligned: list[Attempt] = []
    for item in schedule:
        key = (item.motion, item.wind, item.bias, item.pair_id, item.pnp_seed)
        aligned.append(
            found.get(
                key,
                Attempt(
                    item.motion,
                    item.wind,
                    item.bias,
                    item.pair_id,
                    item.pnp_seed,
                    False,
                    None,
                    None,
                ),
            )
        )
    return aligned


def _break_ties(
    scored: list[CandidateScore],
    current_alpha: float,
    tolerance: float,
) -> tuple[CandidateScore, ...]:
    ordered = sorted(scored, key=lambda item: item.loss)
    ranked: list[CandidateScore] = []
    index = 0
    while index < len(ordered):
        group = [ordered[index]]
        nxt = index + 1
        while nxt < len(ordered) and ordered[nxt].loss - group[0].loss <= tolerance:
            group.append(ordered[nxt])
            nxt += 1
        group.sort(key=lambda item: (abs(item.alpha - current_alpha), item.alpha))
        ranked.extend(group)
        index = nxt
    return tuple(ranked)


def _alpha_text(alpha: float) -> str:
    return format_float64(float(Fraction(alpha).limit_denominator(1_000_000)))


def _nearest(alpha: float, grid: tuple[float, ...]) -> float | None:
    if not grid:
        return None
    chosen = min(grid, key=lambda item: abs(item - alpha))
    if abs(chosen - alpha) > 1e-6:
        return None
    return chosen


def _split_attempts(
    trials: list[Trial],
    split: str,
    alphas: tuple[float, ...],
) -> tuple[dict[float, list[Attempt]], list[Attempt]]:
    grouped: dict[float, list[Attempt]] = {}
    off: list[Attempt] = []
    for trial in trials:
        if trial.split != split:
            continue
        if trial.method == "off":
            off.append(trial.attempt())
        elif trial.method == "candidate" and trial.alpha is not None:
            alpha = _nearest(trial.alpha, alphas)
            if alpha is not None:
                grouped.setdefault(alpha, []).append(trial.attempt())
    return grouped, off


def _rank_split(
    experiment: Experiment, trials: list[Trial], split: str
) -> tuple[CandidateScore, ...]:
    grouped, off = _split_attempts(trials, split, experiment.alphas)
    if not off or not grouped:
        return ()
    return rank_candidates(
        grouped,
        off,
        experiment.current_alpha,
        experiment.rotation_norm_deg,
        experiment.position_norm_m,
        experiment.failure_loss,
        experiment.tie_tolerance,
    )


def _choose(experiment: Experiment, trials: list[Trial]) -> Choice:
    train, train_off = _split_attempts(trials, "train", experiment.alphas)
    validation, validation_off = _split_attempts(trials, "validation", experiment.alphas)
    return choose_weights(
        train,
        train_off,
        validation,
        validation_off,
        current_alpha=experiment.current_alpha,
        shortlist=experiment.shortlist,
        rotation_norm_deg=experiment.rotation_norm_deg,
        position_norm_m=experiment.position_norm_m,
        failure_loss=experiment.failure_loss,
        tie_tolerance=experiment.tie_tolerance,
    )


def _write_tables(
    analysis: Path,
    experiment: Experiment,
    sources: tuple[AssignedSource, ...],
    trials: list[Trial],
    choice: Choice,
) -> None:
    del sources
    _write_csv(analysis / "summary.csv", _SUMMARY_FIELDS, _summary_rows(experiment, trials))
    _write_csv(
        analysis / "subgroup_summary.csv", _SUBGROUP_FIELDS, _subgroup_rows(experiment, trials)
    )
    _write_csv(analysis / "selection.csv", _SELECTION_FIELDS, _selection_rows(choice))
    _write_csv(
        analysis / "candidate_weights.csv",
        _CANDIDATE_FIELDS,
        _candidate_rows(experiment, choice),
    )


def _write_trajectories(
    analysis: Path,
    simulation: Path,
    experiment: Experiment,
    trials: list[Trial],
    choice: Choice,
) -> None:
    rows: list[dict[str, object]] = []
    grouped: dict[tuple[str, str, str, int | None, float, int], list[Trial]] = defaultdict(list)
    for trial in trials:
        if not _trajectory_trial(trial, choice.alpha):
            continue
        grouped[_trajectory_key(trial)].append(trial)
    for key, members in grouped.items():
        spec = _spec_of(members[0])
        views = _load_views(simulation / _sequence_name(spec) / "truth" / "poses.csv")
        rows.extend(_chain_rows(key, members, views))
    _write_csv(analysis / "trajectories.csv", _TRAJECTORY_FIELDS, rows)


def _write_artifact(
    analysis: Path,
    experiment: Experiment,
    sources: tuple[AssignedSource, ...],
    contexts: dict[str, str],
    choice: Choice,
) -> Path:
    weights = weights_for_alpha(choice.alpha, experiment.weight_sum)
    artifact = default_artifact(
        weights,
        selected_alpha=choice.alpha,
        selection_status=choice.status,
        split_hash=document_hash(
            {split: list(recordings) for split, recordings in experiment.splits.items()}
        ),
        config_hash=document_hash(experiment.document),
        input_hash=document_hash(contexts),
        source_revision=_revision(),
        retain_fraction=experiment.retain_fraction,
        profile=experiment.profile,
    )
    path = analysis / "selected_weights.json"
    dump_weight_artifact(path, artifact)
    del sources
    return path


def _report(
    experiment: Experiment,
    sources: tuple[AssignedSource, ...],
    trials: list[Trial],
    choice: Choice,
) -> str:
    recordings = len({item.recording for item in sources})
    weights = weights_for_alpha(choice.alpha, experiment.weight_sum)
    lines = [
        "# Reliability weight search",
        "",
        f"Profile: `{experiment.profile}`. Recordings: {recordings}.",
        f"Selection status: `{choice.status}`.",
        (
            f"Selected alpha: {choice.alpha:.6g}. "
            f"Weights spatial {weights.spatial:.6g}, deformation {weights.deformation:.6g}, "
            f"temporal {weights.temporal:.6g}, persistence {weights.persistence:.6g}, "
            f"depth {weights.depth:.6g}, appearance {weights.appearance:.6g}, "
            f"baseline {weights.baseline:.6g}."
        ),
        (
            "The two-frame selector holds temporal, persistence, depth, and appearance at 1, "
            "so those four weights stay at their current values. "
            "Translation in the predicted motion is the true translation; "
            "this search does not add a translation-prediction error."
        ),
        (
            "A coherent wind profile moves a large region together. "
            "That region can still receive a high score."
        ),
        "Test losses were not an input to the choice.",
        "",
        "## Choice",
        "",
    ]
    if choice.status == "no_eligible_candidate":
        lines.append(
            "No filtered candidate kept a pose-failure count at or below `off` "
            "on the selection split and on its no-wind subgroup. "
            "The exported weights are the current defaults."
        )
    else:
        lines.append(
            f"Train forwarded the best eligible alphas. Validation chose alpha {choice.alpha:.6g}."
        )
        lines.append(
            "Train shortlist: " + ", ".join(f"{alpha:.6g}" for alpha in choice.shortlist) + "."
        )
    lines.extend(["", "## Test comparison", ""])
    lines.append(_comparison_table(experiment, trials, choice.alpha))
    lines.extend(
        ["", "## Test by prediction bias", "", _bias_table(experiment, trials, choice.alpha)]
    )
    lines.extend(["", "## Test without wind", "", _still_table(experiment, trials, choice.alpha)])
    worst = _worst_group(experiment, trials, choice.alpha)
    lines.extend(["", "## Worst test group", "", worst, ""])
    return "\n".join(lines)


_SUMMARY_FIELDS = (
    "split",
    "method",
    "weight_id",
    "alpha",
    "selection_seed",
    "recordings",
    "attempts",
    "successes",
    "loss",
    "median_rotation_deg",
    "p95_rotation_deg",
    "median_center_m",
    "p95_center_m",
)
_SUBGROUP_FIELDS = (
    "split",
    "method",
    "weight_id",
    "selection_seed",
    "motion",
    "wind",
    "prediction_bias_deg",
    "attempts",
    "successes",
    "loss",
    "median_rotation_deg",
    "median_center_m",
)
_SELECTION_FIELDS = (
    "stage",
    "rank",
    "alpha",
    "loss",
    "eligible",
    "failures",
    "no_wind_failures",
    "off_failures",
    "off_no_wind_failures",
)
_CANDIDATE_FIELDS = (
    "alpha",
    "spatial",
    "deformation",
    "temporal",
    "persistence",
    "depth",
    "appearance",
    "baseline",
    "train_loss",
    "train_eligible",
    "validation_loss",
    "validation_eligible",
    "selected",
)
_TRAJECTORY_FIELDS = (
    "sequence_id",
    "split",
    "recording",
    "motion",
    "wind",
    "simulation_seed",
    "method",
    "weight_id",
    "selection_seed",
    "prediction_bias_deg",
    "pnp_seed",
    "frame",
    "reached",
    "x_m",
    "y_m",
    "z_m",
    "truth_x_m",
    "truth_y_m",
    "truth_z_m",
    "rotation_error_deg",
)


def _summary_rows(experiment: Experiment, trials: list[Trial]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for key, members in _trial_groups(trials).items():
        split, method, weight_id, alpha, selection_seed = key
        attempts = _scheduled(members, trials, split)
        stats = _loss_stats(experiment, attempts)
        rows.append(
            {
                "split": split,
                "method": method,
                "weight_id": weight_id,
                "alpha": "" if alpha is None else _alpha_text(alpha),
                "selection_seed": "" if selection_seed is None else selection_seed,
                "recordings": len({trial.recording for trial in members}),
                **stats,
            }
        )
    return rows


def _subgroup_rows(experiment: Experiment, trials: list[Trial]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    grouped: dict[tuple[str, str, str, float | None, int | None, str, str, float], list[Trial]] = (
        defaultdict(list)
    )
    for trial in trials:
        grouped[
            (
                trial.split,
                trial.method,
                trial.weight_id,
                trial.alpha,
                trial.selection_seed,
                trial.motion,
                trial.wind,
                trial.prediction_bias_deg,
            )
        ].append(trial)
    for key, members in grouped.items():
        split, method, weight_id, _alpha, selection_seed, motion, wind, bias = key
        attempts = [trial.attempt() for trial in members]
        stats = _loss_stats(experiment, attempts)
        rows.append(
            {
                "split": split,
                "method": method,
                "weight_id": weight_id,
                "selection_seed": "" if selection_seed is None else selection_seed,
                "motion": motion,
                "wind": wind,
                "prediction_bias_deg": format_float64(float(bias)),
                "attempts": stats["attempts"],
                "successes": stats["successes"],
                "loss": stats["loss"],
                "median_rotation_deg": stats["median_rotation_deg"],
                "median_center_m": stats["median_center_m"],
            }
        )
    return rows


def _selection_rows(choice: Choice) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for stage, ranked in (("train", choice.train), ("validation", choice.validation)):
        for rank, item in enumerate(ranked, start=1):
            rows.append(
                {
                    "stage": stage,
                    "rank": rank,
                    "alpha": _alpha_text(item.alpha),
                    "loss": format_float64(item.loss),
                    "eligible": "yes" if item.eligible else "no",
                    "failures": item.failures,
                    "no_wind_failures": item.no_wind_failures,
                    "off_failures": item.off_failures,
                    "off_no_wind_failures": item.off_no_wind_failures,
                }
            )
    return rows


def _candidate_rows(experiment: Experiment, choice: Choice) -> list[dict[str, object]]:
    validation = {item.alpha: item for item in choice.validation}
    rows: list[dict[str, object]] = []
    for item in choice.train:
        weights = weights_for_alpha(item.alpha, experiment.weight_sum)
        other = validation.get(item.alpha)
        rows.append(
            {
                "alpha": _alpha_text(item.alpha),
                "spatial": format_float64(weights.spatial),
                "deformation": format_float64(weights.deformation),
                "temporal": format_float64(weights.temporal),
                "persistence": format_float64(weights.persistence),
                "depth": format_float64(weights.depth),
                "appearance": format_float64(weights.appearance),
                "baseline": format_float64(weights.baseline),
                "train_loss": format_float64(item.loss),
                "train_eligible": "yes" if item.eligible else "no",
                "validation_loss": "" if other is None else format_float64(other.loss),
                "validation_eligible": "" if other is None else ("yes" if other.eligible else "no"),
                "selected": "yes"
                if abs(item.alpha - choice.alpha) <= 1e-9 and choice.status == "selected"
                else "no",
            }
        )
    return rows


def _comparison_table(experiment: Experiment, trials: list[Trial], alpha: float) -> str:
    header = (
        "| method | weight | attempts | successes | loss "
        "| median rotation deg | median position m |"
    )
    rule = "|---|---|---:|---:|---:|---:|---:|"
    lines = [header, rule]
    for label, members in _comparison_groups(trials, alpha):
        stats = _loss_stats(experiment, _scheduled(members, trials, "test"))
        lines.append(
            "| "
            + " | ".join(
                [
                    label,
                    members[0].weight_id if members else "",
                    str(stats["attempts"]),
                    str(stats["successes"]),
                    _short(stats["loss"]),
                    _short(stats["median_rotation_deg"]),
                    _short(stats["median_center_m"]),
                ]
            )
            + " |"
        )
    return "\n".join(lines)


def _bias_table(experiment: Experiment, trials: list[Trial], alpha: float) -> str:
    lines = [
        "| bias deg | successes | attempts | loss | median rotation deg | median position m |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    selected = _selected_test(trials, alpha)
    for bias in experiment.prediction_bias_deg:
        members = [trial for trial in selected if trial.prediction_bias_deg == bias]
        stats = _loss_stats(experiment, [trial.attempt() for trial in members])
        lines.append(
            f"| {bias:.3g} | {stats['successes']} | {stats['attempts']} | "
            f"{_short(stats['loss'])} | "
            f"{_short(stats['median_rotation_deg'])} | {_short(stats['median_center_m'])} |"
        )
    return "\n".join(lines)


def _still_table(experiment: Experiment, trials: list[Trial], alpha: float) -> str:
    lines = [
        "| method | successes | attempts | loss | median rotation deg | median position m |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label, members in _comparison_groups(trials, alpha):
        still = [trial for trial in members if trial.wind == "none"]
        stats = _loss_stats(experiment, [trial.attempt() for trial in still])
        lines.append(
            f"| {label} | {stats['successes']} | {stats['attempts']} | {_short(stats['loss'])} | "
            f"{_short(stats['median_rotation_deg'])} | {_short(stats['median_center_m'])} |"
        )
    return "\n".join(lines)


def _loss_number(experiment: Experiment, attempts: list[Attempt]) -> float:
    value = _loss_stats(experiment, attempts)["loss_value"]
    if isinstance(value, bool) or not isinstance(value, int | float):
        return experiment.failure_loss
    return float(value)


def _worst_group(experiment: Experiment, trials: list[Trial], alpha: float) -> str:
    selected = _selected_test(trials, alpha)
    grouped: dict[tuple[str, str, float], list[Attempt]] = defaultdict(list)
    for trial in selected:
        grouped[(trial.motion, trial.wind, trial.prediction_bias_deg)].append(trial.attempt())
    if not grouped:
        return "The test split has no selected trials."
    worst_key = max(grouped, key=lambda key: _loss_number(experiment, grouped[key]))
    stats = _loss_stats(experiment, grouped[worst_key])
    motion, wind, bias = worst_key
    return (
        f"{motion}, {wind}, prediction bias {bias:.3g} deg: "
        f"loss {_short(stats['loss'])}, successes {stats['successes']}/{stats['attempts']}."
    )


def _comparison_groups(trials: list[Trial], alpha: float) -> list[tuple[str, list[Trial]]]:
    groups: list[tuple[str, list[Trial]]] = []
    selected = _selected_test(trials, alpha)
    if selected:
        groups.append(("selected", selected))
    for method in ("off", "residual", "spatial_default"):
        members = [trial for trial in trials if trial.split == "test" and trial.method == method]
        if members:
            groups.append((method, members))
    seeds = sorted(
        {
            trial.selection_seed
            for trial in trials
            if trial.method == "random" and trial.selection_seed is not None
        }
    )
    for seed in seeds:
        members = [
            trial
            for trial in trials
            if trial.split == "test" and trial.method == "random" and trial.selection_seed == seed
        ]
        if members:
            groups.append((f"random seed {seed}", members))
    return groups


def _selected_test(trials: list[Trial], alpha: float) -> list[Trial]:
    return [
        trial
        for trial in trials
        if trial.split == "test"
        and trial.method == "candidate"
        and trial.alpha is not None
        and abs(trial.alpha - alpha) <= 1e-6
    ]


def _trajectory_trial(trial: Trial, alpha: float) -> bool:
    if trial.method in ("off", "residual", "spatial_default", "random"):
        return True
    return (
        trial.method == "candidate" and trial.alpha is not None and abs(trial.alpha - alpha) <= 1e-6
    )


def _trajectory_key(trial: Trial) -> tuple[str, str, str, int | None, float, int]:
    return (
        _sequence_name(_spec_of(trial)),
        trial.method,
        trial.weight_id,
        trial.selection_seed,
        trial.prediction_bias_deg,
        trial.pnp_seed,
    )


def _chain_rows(
    key: tuple[str, str, str, int | None, float, int],
    members: list[Trial],
    views: tuple[CameraView, ...],
) -> list[dict[str, object]]:
    sequence_id, method, weight_id, selection_seed, bias, pnp_seed = key
    by_pair = {trial.pair_index: trial for trial in members}
    spec = _spec_of(members[0])
    rotation = np.eye(3)
    translation = np.zeros(3)
    truth_rotation = np.eye(3)
    truth_translation = np.zeros(3)
    reached = True
    rows: list[dict[str, object]] = []
    for frame, view in enumerate(views):
        if frame > 0:
            relative_rotation, relative_translation = relative_transform(
                views[frame - 1].center,
                views[frame - 1].r_wc,
                view.center,
                view.r_wc,
            )
            truth_rotation, truth_translation = compose_pose(
                relative_rotation, relative_translation, truth_rotation, truth_translation
            )
        truth_center = camera_center(truth_rotation, truth_translation)
        if frame == 0:
            center = np.zeros(3)
            error = 0.0
        elif not reached or frame - 1 not in by_pair or not by_pair[frame - 1].success:
            reached = False
            center = None
            error = None
        else:
            trial = by_pair[frame - 1]
            if trial.rotation is None or trial.translation is None:
                reached = False
                center = None
                error = None
            else:
                step_rotation = np.asarray(trial.rotation, dtype=np.float64).reshape(3, 3)
                step_translation = np.asarray(trial.translation, dtype=np.float64)
                rotation, translation = compose_pose(
                    step_rotation, step_translation, rotation, translation
                )
                center = camera_center(rotation, translation)
                error = float(rotation_angle_deg(rotation @ truth_rotation.T))
        rows.append(
            {
                "sequence_id": sequence_id,
                "split": spec.split,
                "recording": spec.recording,
                "motion": spec.motion,
                "wind": spec.wind,
                "simulation_seed": spec.simulation_seed,
                "method": method,
                "weight_id": weight_id,
                "selection_seed": "" if selection_seed is None else selection_seed,
                "prediction_bias_deg": format_float64(float(bias)),
                "pnp_seed": pnp_seed,
                "frame": frame,
                "reached": "yes" if reached else "no",
                "x_m": "" if center is None else format_float64(float(center[0])),
                "y_m": "" if center is None else format_float64(float(center[1])),
                "z_m": "" if center is None else format_float64(float(center[2])),
                "truth_x_m": format_float64(float(truth_center[0])),
                "truth_y_m": format_float64(float(truth_center[1])),
                "truth_z_m": format_float64(float(truth_center[2])),
                "rotation_error_deg": "" if error is None else format_float64(error),
            }
        )
    return rows


def _trial_groups(
    trials: list[Trial],
) -> dict[tuple[str, str, str, float | None, int | None], list[Trial]]:
    grouped: dict[tuple[str, str, str, float | None, int | None], list[Trial]] = defaultdict(list)
    for trial in trials:
        grouped[
            (trial.split, trial.method, trial.weight_id, trial.alpha, trial.selection_seed)
        ].append(trial)
    return grouped


def _scheduled(members: list[Trial], trials: list[Trial], split: str) -> list[Attempt]:
    attempts = [trial.attempt() for trial in members]
    if not members or members[0].method == "off":
        return attempts
    off = [trial.attempt() for trial in trials if trial.split == split and trial.method == "off"]
    if not off:
        return attempts
    return _align_attempts(attempts, off)


def _loss_stats(experiment: Experiment, attempts: list[Attempt]) -> dict[str, object]:
    if not attempts:
        empty: dict[str, object] = {
            "attempts": 0,
            "successes": 0,
            "loss": "",
            "loss_value": experiment.failure_loss,
            "median_rotation_deg": "",
            "p95_rotation_deg": "",
            "median_center_m": "",
            "p95_center_m": "",
        }
        return empty
    loss = aggregate_loss(
        attempts,
        experiment.rotation_norm_deg,
        experiment.position_norm_m,
        experiment.failure_loss,
    )
    rotations = [
        item.rotation_deg for item in attempts if item.success and item.rotation_deg is not None
    ]
    centers = [item.center_m for item in attempts if item.success and item.center_m is not None]
    filled: dict[str, object] = {
        "attempts": len(attempts),
        "successes": sum(item.success for item in attempts),
        "loss": format_float64(loss),
        "loss_value": loss,
        "median_rotation_deg": _stat(rotations, 0.5),
        "p95_rotation_deg": _stat(rotations, 0.95),
        "median_center_m": _stat(centers, 0.5),
        "p95_center_m": _stat(centers, 0.95),
    }
    return filled


def _stat(values: list[float], fraction: float) -> str:
    if not values:
        return ""
    ordered = sorted(values)
    if fraction == 0.5:
        midpoint = len(ordered) // 2
        if len(ordered) % 2:
            chosen = ordered[midpoint]
        else:
            chosen = 0.5 * (ordered[midpoint - 1] + ordered[midpoint])
        return format_float64(chosen)
    index = min(len(ordered) - 1, max(0, math.ceil(fraction * len(ordered)) - 1))
    return format_float64(ordered[index])


def _short(value: object) -> str:
    if isinstance(value, bool) or not isinstance(value, int | float | str) or value == "":
        return ""
    return f"{float(value):.6g}"


def _write_trials(path: Path, trials: list[Trial]) -> None:
    _write_csv(path, _TRIAL_FIELDS, [_trial_row(trial) for trial in trials])


def _trial_row(trial: Trial) -> dict[str, object]:
    rotation = ("",) * 9 if trial.rotation is None else trial.rotation
    translation = ("", "", "") if trial.translation is None else trial.translation
    values: dict[str, object] = {
        "split": trial.split,
        "recording": trial.recording,
        "source_frame": trial.source_frame,
        "motion": trial.motion,
        "wind": trial.wind,
        "simulation_seed": trial.simulation_seed,
        "pair_index": trial.pair_index,
        "frame_a": trial.frame_a,
        "frame_b": trial.frame_b,
        "prediction_bias_deg": format_float64(trial.prediction_bias_deg),
        "pnp_seed": trial.pnp_seed,
        "method": trial.method,
        "weight_id": trial.weight_id,
        "alpha": "" if trial.alpha is None else format_float64(trial.alpha),
        "selection_seed": "" if trial.selection_seed is None else trial.selection_seed,
        "status": "success" if trial.success else "failure",
        "rotation_error_deg": _optional_text(trial.rotation_error_deg),
        "center_error_m": _optional_text(trial.center_error_m),
        "translation_error_m": _optional_text(trial.translation_error_m),
        "direction_error_deg": _optional_text(trial.direction_error_deg),
        "candidates": trial.candidates,
        "scorable": trial.scorable,
        "unscorable": trial.unscorable,
        "retained": trial.retained,
        "retained_fraction": _optional_text(trial.retained_fraction),
        "inliers": trial.inliers,
        "valid_depth": trial.valid_depth,
        "reprojection_px": _optional_text(trial.reprojection_px),
        "dynamic_retained": trial.dynamic_retained,
        "dynamic_total": trial.dynamic_total,
        "dynamic_correct_retained": trial.dynamic_correct_retained,
        "dynamic_correct_total": trial.dynamic_correct_total,
        "static_correct_retained": trial.static_correct_retained,
        "static_correct_total": trial.static_correct_total,
        "mismatch_rejected": trial.mismatch_rejected,
        "mismatch_total": trial.mismatch_total,
        "context_hash": trial.context_hash,
        "cache_reference": trial.cache_reference,
    }
    for index, name in enumerate(("r00", "r01", "r02", "r10", "r11", "r12", "r20", "r21", "r22")):
        values[name] = "" if rotation[index] == "" else format_float64(float(rotation[index]))
    values["tx"] = "" if translation[0] == "" else format_float64(float(translation[0]))
    values["ty"] = "" if translation[1] == "" else format_float64(float(translation[1]))
    values["tz"] = "" if translation[2] == "" else format_float64(float(translation[2]))
    return values


def _load_trials(path: Path) -> list[Trial]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return [_trial_from_row(row) for row in csv.DictReader(handle)]


def _trial_from_row(row: dict[str, str]) -> Trial:
    rotation_text = [
        row[name] for name in ("r00", "r01", "r02", "r10", "r11", "r12", "r20", "r21", "r22")
    ]
    rotation = (
        None
        if any(item == "" for item in rotation_text)
        else tuple(float(item) for item in rotation_text)
    )
    translation = None
    if row["tx"] and row["ty"] and row["tz"]:
        translation = (float(row["tx"]), float(row["ty"]), float(row["tz"]))
    alpha = None if row["alpha"] == "" else float(row["alpha"])
    selection = None if row["selection_seed"] == "" else int(row["selection_seed"])
    return Trial(
        row["split"],
        row["recording"],
        int(row["source_frame"]),
        row["motion"],
        row["wind"],
        int(row["simulation_seed"]),
        int(row["pair_index"]),
        int(row["frame_a"]),
        int(row["frame_b"]),
        float(row["prediction_bias_deg"]),
        int(row["pnp_seed"]),
        row["method"],
        row["weight_id"],
        alpha,
        selection,
        row["status"] == "success",
        _optional_float(row["rotation_error_deg"]),
        _optional_float(row["center_error_m"]),
        _optional_float(row["translation_error_m"]),
        _optional_float(row["direction_error_deg"]),
        int(row["candidates"]),
        int(row["scorable"]),
        int(row["unscorable"]),
        int(row["retained"]),
        _optional_float(row["retained_fraction"]),
        int(row["inliers"]),
        int(row["valid_depth"]),
        _optional_float(row["reprojection_px"]),
        int(row["dynamic_retained"]),
        int(row["dynamic_total"]),
        int(row["dynamic_correct_retained"]),
        int(row["dynamic_correct_total"]),
        int(row["static_correct_retained"]),
        int(row["static_correct_total"]),
        int(row["mismatch_rejected"]),
        int(row["mismatch_total"]),
        row["context_hash"],
        row["cache_reference"],
        rotation,
        translation,
    )


def _write_csv(path: Path, fields: tuple[str, ...], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name, "") for name in fields})
    temporary.replace(path)


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _save_arrays(path: Path, payload: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / f".{path.name}.partial.npz"
    np.savez_compressed(temporary, **payload)  # pyright: ignore[reportArgumentType]
    temporary.replace(path)


def _optional_text(value: float | None) -> str:
    if value is None:
        return ""
    return format_float64(value)


def _optional_float(value: str) -> float | None:
    if value == "":
        return None
    return float(value)


def _read_color(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FeatureError(f"could not read {path}")
    return np.asarray(image)


def _read_mask(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FeatureError(f"could not read {path}")
    return np.asarray(image) > 0


def _read_depth(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FeatureError(f"could not read {path}")
    return np.asarray(image)


def _load_views(path: Path) -> tuple[CameraView, ...]:
    views: list[CameraView] = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            center = (float(row["x_m"]), float(row["y_m"]), float(row["z_m"]))
            rpy = (float(row["roll_deg"]), float(row["pitch_deg"]), float(row["yaw_deg"]))
            world, rotation = camera_pose_world(center, rpy)
            views.append(CameraView(int(row["frame"]), world, rpy, rotation))
    return tuple(views)


def _load_field(path: Path) -> WindField:
    loaded: object = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise FeatureError(f"{path} is not a wind field")
    document = cast("dict[str, object]", loaded)
    return WindField(
        str(document["profile"]),
        float(cast("float", document["amplitude_px"])),
        float(cast("float", document["wavelength_px"])),
        float(cast("float", document["area_fraction"])),
        bool(document["coherent"]),
        (float(cast("float", document["center_x"])), float(cast("float", document["center_y"]))),
        float(cast("float", document["direction_rad"])),
        float(cast("float", document["phase"])),
        float(cast("float", document["radius_px"])),
        int(cast("int", document["period_frames"])),
        interior_radius_px=float(cast("float", document["interior_radius_px"])),
    )


def _load_homographies(path: Path, count: int) -> list[np.ndarray]:
    with np.load(path) as data:
        return [np.asarray(data[f"h_{index}"], dtype=np.float64) for index in range(count)]


def _revision() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=_REPO,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _splits(document: dict[str, object]) -> dict[str, tuple[str, ...]]:
    raw = document.get("splits")
    if not isinstance(raw, dict):
        raise FeatureError("splits must be an object")
    parsed: dict[str, tuple[str, ...]] = {}
    for name in _SPLIT_ORDER:
        recordings = raw.get(name)
        if (
            not isinstance(recordings, list)
            or not recordings
            or not all(isinstance(item, str) for item in recordings)
        ):
            raise FeatureError(f"splits.{name} must be a non-empty list of recording ids")
        parsed[name] = tuple(str(item) for item in recordings)
    return parsed


def _fraction_value(value: object, name: str) -> float:
    if isinstance(value, str):
        return float(Fraction(value))
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise FeatureError(f"{name} must be a number or a fraction")
    return float(value)


def _required_float(document: dict[str, object], name: str) -> float:
    value = document.get(name)
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise FeatureError(f"{name} must be a number")
    return float(value)


def _required_int(document: dict[str, object], name: str) -> int:
    value = document.get(name)
    if isinstance(value, bool) or not isinstance(value, int):
        raise FeatureError(f"{name} must be an integer")
    return value


def _required_text(document: dict[str, object], name: str) -> str:
    value = document.get(name)
    if not isinstance(value, str) or not value:
        raise FeatureError(f"{name} must be text")
    return value


def _int_tuple(document: dict[str, object], name: str) -> tuple[int, ...]:
    value = document.get(name)
    if not isinstance(value, list) or not value:
        raise FeatureError(f"{name} must be a non-empty list")
    if any(isinstance(item, bool) or not isinstance(item, int) for item in value):
        raise FeatureError(f"{name} must contain integers")
    return tuple(int(item) for item in value)


def _float_tuple(document: dict[str, object], name: str) -> tuple[float, ...]:
    value = document.get(name)
    if not isinstance(value, list) or not value:
        raise FeatureError(f"{name} must be a non-empty list")
    if any(isinstance(item, bool) or not isinstance(item, int | float) for item in value):
        raise FeatureError(f"{name} must contain numbers")
    return tuple(float(item) for item in value)


def _text_tuple(document: dict[str, object], name: str) -> tuple[str, ...]:
    value = document.get(name)
    if not isinstance(value, list) or not value or any(not isinstance(item, str) for item in value):
        raise FeatureError(f"{name} must be a non-empty list of names")
    return tuple(str(item) for item in value)


def _validate_experiment(experiment: Experiment) -> None:
    if experiment.frames < 2:
        raise FeatureError("frames must be at least 2")
    if not 0.0 <= experiment.retain_fraction <= 1.0:
        raise FeatureError("retain_fraction must be in [0, 1]")
    if (
        experiment.weight_sum <= 0
        or experiment.rotation_norm_deg <= 0
        or experiment.position_norm_m <= 0
    ):
        raise FeatureError("weight sum and loss norms must be positive")
    if experiment.failure_loss <= 0 or experiment.shortlist < 1 or experiment.border_px < 0:
        raise FeatureError("failure loss, shortlist, and border are out of range")
    unknown_motion = [name for name in experiment.motions if name not in MOTION_PROFILES]
    unknown_wind = [name for name in experiment.winds if name not in WIND_PROFILES]
    if unknown_motion or unknown_wind:
        raise FeatureError(f"unknown profiles: {unknown_motion + unknown_wind}")
    if (
        len(set(experiment.splits["train"]) & set(experiment.splits["validation"]))
        or len(set(experiment.splits["train"]) & set(experiment.splits["test"]))
        or len(set(experiment.splits["validation"]) & set(experiment.splits["test"]))
    ):
        raise FeatureError("train, validation, and test recordings must be disjoint")


if __name__ == "__main__":
    raise SystemExit(main())
