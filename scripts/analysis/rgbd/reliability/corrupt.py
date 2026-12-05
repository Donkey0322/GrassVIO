"""Contaminate matched target coordinates on cached no-wind loops.

RGB, depth, source coordinates, and candidate order stay fixed. Scoring
functions receive only the altered coordinates. Injection flags are joined
after selection.
"""

# Private loop helpers and OpenCV poses are typed at the call boundary.
# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false
# pyright: reportUnknownVariableType=false, reportPrivateUsage=false

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, cast

import cv2
import numpy as np

from channels.calibration import COLOR
from channels.geometry import rotation_angle_deg
from channels.rgbd.method.errors import FeatureError
from channels.rgbd.method.types import MatchPair
from channels.rgbd.pose.pnp import estimate_pose
from channels.rgbd.reliability.config import load_weight_artifact
from channels.rgbd.reliability.corruption import (
    apply_target_offsets,
    common_keep,
    cutoff_indexes,
    decision_status,
    eligible_indexes,
    nested_indexes,
    occupied_bins,
    offsets_for,
    ranking_indexes,
    restore_targets,
)
from channels.rgbd.reliability.fingerprint import (
    code_digest,
    completed_table,
    file_digest,
    schedule_hash,
)
from channels.rgbd.reliability.matches import MatchCues, PairScore, fuse_match_cues, match_cues
from channels.rgbd.reliability.residual_fusion import adjust_pair_scores
from channels.rgbd.reliability.scoring import PredictedMotion
from channels.rgbd.reliability.selection import random_indexes, residual_indexes, scorable_kept
from channels.rgbd.simulation.sequence import load_field, load_homographies, load_views
from channels.rgbd.simulation.wind_motion import (
    bias_axis,
    center_preserving_prior,
    expected_pixel,
)
from channels.rgbd.trajectory.evaluation import (
    RelativeStep,
    accumulate,
    completed,
    continuous_errors,
    orientation_rms,
    pair_errors,
    position_rmse,
    terminal_errors,
    traveled_distance_m,
    truth_relative,
    truth_trajectory,
)
from extract.repo import repo_root
from scripts.analysis.rgbd.reliability.loop import (
    assigned_loop_sources,
    load_labeled_matches,
    prepared_sequence_directory,
    route_views,
)

MODULE = "scripts.analysis.rgbd.reliability.corrupt"
PAIR_FIELDS = (
    "recording",
    "pair_index",
    "pattern",
    "fraction",
    "magnitude_px",
    "injection_seed",
    "prior_deg",
    "pnp_seed",
    "method",
    "role",
    "candidates",
    "eligible",
    "injected",
    "kept",
    "kept_scorable",
    "kept_depth",
    "injected_rejected",
    "injected_scorable",
    "noninjected_kept",
    "noninjected_scorable",
    "incorrect_rejected",
    "incorrect_total",
    "correct_unmodified_kept",
    "correct_unmodified_total",
    "missing_scores",
    "depth_valid",
    "inliers",
    "injected_inliers",
    "incorrect_inliers",
    "bins_before",
    "bins_kept",
    "bins_inliers",
    "rotation_error_deg",
    "position_error_m",
    "solved",
)
CASE_FIELDS = (
    "recording",
    "pattern",
    "fraction",
    "magnitude_px",
    "injection_seed",
    "prior_deg",
    "pnp_seed",
    "method",
    "role",
    "complete",
    "position_rmse_m",
    "orientation_rms_deg",
    "terminal_position_m",
    "terminal_orientation_deg",
    "path_length_m",
    "kept_fraction",
)
TRAJ_FIELDS = (
    "recording",
    "pattern",
    "fraction",
    "magnitude_px",
    "injection_seed",
    "prior_deg",
    "pnp_seed",
    "method",
    "frame",
    "reached",
    "x_m",
    "y_m",
    "z_m",
    "position_error_m",
    "orientation_error_deg",
)


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    try:
        return _run(args)
    except (OSError, FeatureError, ValueError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


def _run(args: argparse.Namespace) -> int:
    root = repo_root()
    config_path = _resolve(args.config or root / "data/experiments/reliability_corruption.json")
    config = _object(json.loads(config_path.read_text(encoding="utf-8")), "config")
    loop_path = _resolve(Path(str(config["loop_config"])))
    loop = _object(json.loads(loop_path.read_text(encoding="utf-8")), "loop")
    weight_path = _resolve(Path(str(config["weights"])))
    profile_name = str(args.profile)
    profile = _object(_object(config["profiles"], "profiles")[profile_name], profile_name)
    schedule = _schedule(config_path, loop_path, weight_path)
    run_id = f"corruption-{schedule[:12]}"
    destination = (
        _resolve(args.out) if args.out else root / "out/analysis/rgbd/reliability/corruption"
    )
    run = destination / run_id
    stage = run / profile_name
    sources = _sources(args, loop, profile, bool(args.dry_run or args.list))
    conditions = _conditions(profile)
    pairs = _pair_plan(profile)
    scoring_calls, solver_calls = _cost(sources, pairs, conditions, profile)
    print(
        f"run={run_id} profile={profile_name} sources={len(sources)} "
        f"pairs={pairs} conditions={len(conditions)} scoring_calls={scoring_calls} "
        f"solver_calls_before_dedup={solver_calls}",
        flush=True,
    )
    print(
        "reuse=cached no-wind sequences and match files; corrupted coordinates "
        "are not written back to those caches",
        flush=True,
    )
    print(
        f"disk_estimate_mb={solver_calls * 180 / 1e6:.1f} "
        "invalidation=weight bytes, mask seed, amplitude, prior, calibration, solver code",
        flush=True,
    )
    if args.dry_run or args.list:
        for source in sources:
            print(f"source {source['recording']} frame {source['frame']}", flush=True)
        return 0
    if args.force and stage.exists():
        _clear_stage(stage)
    stage.mkdir(parents=True, exist_ok=True)
    _freeze(run, config_path, loop_path, weight_path, schedule, sources)
    tasks = _tasks(args, config, loop, loop_path, weight_path, profile, sources, stage, schedule)
    if args.jobs == 1:
        results = [_worker(task) for task in tasks]
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            results = list(pool.map(_worker, tasks))
    _merge(stage, tasks, bool(profile["whole_loop"]))
    _write_stage_report(stage, profile_name, results)
    if profile_name == "trajectory":
        _write_decision(run, config)
    if bool(profile["whole_loop"]):
        from scripts.analysis.simulation_tables import publish_in_place

        publish_in_place(
            stage / "trajectories.csv",
            "corruption",
            stage,
            sources={str(task["recording"]): Path(str(task["sequence_dir"])) for task in tasks},
        )
    print(f"stage {profile_name} complete: {stage}", flush=True)
    return 0


def _worker(task: dict[str, Any]) -> dict[str, str]:
    if __name__ != MODULE:
        import importlib

        return cast(dict[str, str], importlib.import_module(MODULE)._worker(task))
    destination = Path(str(task["output"]))
    table = destination / "pairs.csv"
    marker = destination / "done.json"
    if (
        marker.is_file()
        and table.is_file()
        and not bool(task["force"])
        and completed_table(
            json.loads(marker.read_text(encoding="utf-8")),
            table,
            str(task["schedule"]),
            PAIR_FIELDS,
        )
    ):
        return {"recording": str(task["recording"]), "status": "reused"}
    sequence = Path(str(task["sequence_dir"]))
    before = _dataset_digest(sequence)
    rows, cases, frames, examples = _measure(task, sequence)
    after = _dataset_digest(sequence)
    if before != after:
        raise FeatureError(f"{task['recording']}: RGB or depth bytes changed")
    destination.mkdir(parents=True, exist_ok=True)
    _write_rows(table, PAIR_FIELDS, rows)
    if cases:
        _write_rows(destination / "cases.csv", CASE_FIELDS, cases)
        _write_rows(destination / "trajectories.csv", TRAJ_FIELDS, frames)
    for example in examples:
        path = destination / "examples" / f"{example['role']}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(example, indent=2) + "\n", encoding="utf-8")
    payload = {
        "schedule": task["schedule"],
        "status": "complete",
        "digest": file_digest(table),
        "rows": len(rows),
        "columns": list(PAIR_FIELDS),
        "dataset_digest": before,
    }
    temporary = destination / "done.partial.json"
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(marker)
    return {"recording": str(task["recording"]), "status": "measured", "rows": str(len(rows))}


def _measure(
    task: dict[str, Any], sequence: Path
) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]], list[dict[str, Any]]]:
    views = load_views(sequence / "truth" / "poses.csv")
    homographies = load_homographies(sequence / "truth" / "homographies.npz", len(views))
    field = load_field(sequence / "truth" / "field.json")
    camera = COLOR.matrix()
    weights = load_weight_artifact(Path(str(task["weight_path"]))).weights
    residual_weight = float(task["residual_weight"])
    correct_px = float(task["correct_px"])
    border = int(task["border_px"])
    margin = max(float(value) for value in task["magnitudes"])
    pair_indexes = list(range(len(views) - 1)) if task["pairs"] == "all" else list(task["pairs"])
    conditions = [
        {"pattern": "zero", "fraction": 0.0, "magnitude_px": 0.0, "injection_seed": 0},
        *list(task["conditions"]),
    ]
    rows: list[dict[str, str]] = []
    pose_cache: dict[tuple[str, tuple[int, ...], int], tuple[Any, tuple[int, ...]]] = {}
    examples: list[dict[str, Any]] = []
    stream_steps: dict[tuple[str, ...], list[RelativeStep]] = {}
    stream_kept: dict[tuple[str, ...], list[float]] = {}
    stream_roles: dict[str, str] = {}
    for pair_index in pair_indexes:
        previous = views[pair_index]
        current = views[pair_index + 1]
        matches, _labels, depth_mm, _key = load_labeled_matches(
            sequence,
            homographies,
            field,
            previous.index,
            current.index,
            pair_index,
            float(task["dynamic_px"]),
            correct_px,
            float(task["sensitivity_px"]),
            border,
        )
        original = tuple(cast(MatchPair, dict(pair)) for pair in matches)
        points = tuple((float(pair["x_b"]), float(pair["y_b"])) for pair in original)
        eligible = eligible_indexes(original, depth_mm, COLOR.width, COLOR.height, margin)
        truth = truth_relative(previous, current)
        baseline: dict[int, tuple[Any, tuple[int, ...]]] = {}
        for condition in conditions:
            altered, injected, offsets = _contaminate(
                original,
                points,
                eligible,
                condition,
                f"{task['recording']} pair {pair_index} {condition['pattern']}",
            )
            errors_before = _errors(
                original, homographies, field, previous.index, current.index, border
            )
            errors_after = _errors(
                altered, homographies, field, previous.index, current.index, border
            )
            depth_valid = _depth_flags(original, depth_mm)
            for prior in task["priors"]:
                cues, existing, fused = _scores(
                    altered,
                    depth_mm,
                    truth,
                    float(prior),
                    int(task["field_seed"]),
                    camera,
                    weights,
                    residual_weight,
                )
                methods = _methods(
                    existing,
                    fused,
                    cues,
                    injected,
                    altered,
                    original,
                    float(task["retain_fraction"]),
                    float(task["score_threshold"]),
                    tuple(int(seed) for seed in task["random_seeds"]),
                    previous.index,
                    current.index,
                )
                solved: dict[str, tuple[Any, tuple[int, ...]] | None] = {}
                for pnp_seed in task["pnp_seeds"]:
                    seed = int(pnp_seed)
                    for name, indexes, role in methods:
                        pose, inliers = _cached_pose(
                            pose_cache,
                            indexes,
                            depth_mm,
                            camera,
                            seed,
                            _matches_for(name, altered, original, injected),
                        )
                        if name == "unfiltered" and condition["pattern"] == "zero":
                            baseline[seed] = (pose, inliers)
                        if name == "oracle-restore":
                            _require_same_pose(
                                pose,
                                baseline[seed][0],
                                f"{task['recording']} pair {pair_index} seed {seed}",
                            )
                        rows.append(
                            _pair_row(
                                task,
                                pair_index,
                                condition,
                                prior,
                                seed,
                                name,
                                role,
                                original,
                                injected,
                                indexes,
                                inliers,
                                existing,
                                errors_before,
                                errors_after,
                                depth_valid,
                                pose,
                                truth,
                                len(eligible),
                            )
                        )
                        if seed == int(task["pnp_seeds"][0]):
                            solved[name] = (pose, inliers)
                        if bool(task["whole_loop"]):
                            _store_step(
                                stream_steps,
                                stream_kept,
                                stream_roles,
                                condition,
                                float(prior),
                                seed,
                                name,
                                role,
                                pose,
                                len(indexes),
                                len(original),
                            )
                example = _example_match(task, pair_index, condition, float(prior))
                if example is not None:
                    examples.append(
                        _example_payload(
                            example,
                            sequence,
                            current.index,
                            original,
                            altered,
                            injected,
                            offsets,
                            existing,
                            fused,
                            cues,
                            solved,
                        )
                    )
    cases, frames = _cases_from_steps(task, views, stream_steps, stream_kept, stream_roles)
    return rows, cases, frames, examples


def _store_step(
    steps: dict[tuple[str, ...], list[RelativeStep]],
    kept: dict[tuple[str, ...], list[float]],
    roles: dict[str, str],
    condition: dict[str, Any],
    prior: float,
    seed: int,
    name: str,
    role: str,
    pose: Any,
    kept_count: int,
    population: int,
) -> None:
    key = (
        str(condition["pattern"]),
        f"{float(condition['fraction']):.2f}",
        f"{float(condition['magnitude_px']):.1f}",
        str(int(condition["injection_seed"])),
        f"{prior:.1f}",
        str(seed),
        name,
    )
    if pose is None or pose.rotation is None or pose.translation is None:
        step = RelativeStep(False, None, None)
    else:
        step = RelativeStep(True, np.asarray(pose.rotation), np.asarray(pose.translation))
    steps.setdefault(key, []).append(step)
    kept.setdefault(key, []).append(kept_count / max(1, population))
    roles[name] = role


def _cases_from_steps(
    task: dict[str, Any],
    views: tuple[Any, ...],
    steps: dict[tuple[str, ...], list[RelativeStep]],
    kept: dict[tuple[str, ...], list[float]],
    roles: dict[str, str],
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    if not bool(task["whole_loop"]):
        return [], []
    truth_frames = truth_trajectory(views)
    cases: list[dict[str, str]] = []
    frames: list[dict[str, str]] = []
    for key, sequence_steps in steps.items():
        pattern, fraction, magnitude, injection_seed, prior, pnp_seed, name = key
        accumulated = accumulate(sequence_steps)
        positions, angles = continuous_errors(accumulated, truth_frames)
        terminal_position, terminal_angle = terminal_errors(accumulated, truth_frames)
        cases.append(
            {
                "recording": str(task["recording"]),
                "pattern": pattern,
                "fraction": fraction,
                "magnitude_px": magnitude,
                "injection_seed": injection_seed,
                "prior_deg": prior,
                "pnp_seed": pnp_seed,
                "method": name,
                "role": roles[name],
                "complete": "yes" if completed(accumulated, len(views)) else "no",
                "position_rmse_m": _fmt(position_rmse(positions)),
                "orientation_rms_deg": _fmt(orientation_rms(angles)),
                "terminal_position_m": _fmt(terminal_position),
                "terminal_orientation_deg": _fmt(terminal_angle),
                "path_length_m": _fmt(traveled_distance_m(accumulated)),
                "kept_fraction": f"{float(np.mean(kept[key])):.6f}",
            }
        )
        for frame, truth in zip(accumulated, truth_frames, strict=True):
            position = None
            angle = None
            if (
                frame.index
                and frame.reached
                and frame.center is not None
                and truth.center is not None
                and frame.rotation is not None
                and truth.rotation is not None
            ):
                position = float(np.linalg.norm(frame.center - truth.center))
                angle = rotation_angle_deg(frame.rotation @ truth.rotation.T)
            center = frame.center
            frames.append(
                {
                    "recording": str(task["recording"]),
                    "pattern": pattern,
                    "fraction": fraction,
                    "magnitude_px": magnitude,
                    "injection_seed": injection_seed,
                    "prior_deg": prior,
                    "pnp_seed": pnp_seed,
                    "method": name,
                    "frame": str(frame.index),
                    "reached": "yes" if frame.reached else "no",
                    "x_m": "" if center is None else f"{float(center[0]):.8g}",
                    "y_m": "" if center is None else f"{float(center[1]):.8g}",
                    "z_m": "" if center is None else f"{float(center[2]):.8g}",
                    "position_error_m": _fmt(0.0 if frame.index == 0 else position),
                    "orientation_error_deg": _fmt(0.0 if frame.index == 0 else angle),
                }
            )
    return cases, frames


def _matches_for(
    name: str,
    altered: tuple[MatchPair, ...],
    original: tuple[MatchPair, ...],
    injected: tuple[int, ...],
) -> tuple[MatchPair, ...]:
    if name == "oracle-restore":
        return restore_targets(altered, original, injected)
    return altered


def _cached_pose(
    cache: dict[tuple[str, tuple[int, ...], int], tuple[Any, tuple[int, ...]]],
    indexes: tuple[int, ...],
    depth_mm: np.ndarray,
    camera: np.ndarray,
    seed: int,
    matches: tuple[MatchPair, ...],
) -> tuple[Any, tuple[int, ...]]:
    digest = hashlib.sha256(
        np.array([(pair["x_b"], pair["y_b"]) for pair in matches], dtype=np.float64).tobytes()
    ).hexdigest()
    key = (digest, indexes, seed)
    found = cache.get(key)
    if found is not None:
        return found
    if len(indexes) < 6:
        empty: tuple[Any, tuple[int, ...]] = (None, ())
        cache[key] = empty
        return empty
    subset = tuple(matches[index] for index in indexes)
    cv2.setRNGSeed(seed)
    pose = estimate_pose(subset, depth_mm, camera)
    inliers = tuple(indexes[int(item)] for item in pose.inlier_indices) if pose.ok else ()
    stored = (pose if pose.ok else None, inliers)
    cache[key] = stored
    return stored


def _require_same_pose(restored: Any, baseline: Any, identity: str) -> None:
    if restored is None or baseline is None:
        if restored is None and baseline is None:
            return
        raise FeatureError(f"{identity}: restoration did not reproduce the baseline solve")
    if not np.array_equal(restored.rotation, baseline.rotation) or not np.array_equal(
        restored.translation, baseline.translation
    ):
        raise FeatureError(f"{identity}: restoration changed the pose")


def _contaminate(
    original: tuple[MatchPair, ...],
    points: tuple[tuple[float, float], ...],
    eligible: tuple[int, ...],
    condition: dict[str, Any],
    identity: str,
) -> tuple[tuple[MatchPair, ...], tuple[int, ...], tuple[Any, ...]]:
    if condition["pattern"] == "zero":
        return original, (), ()
    indexes = nested_indexes(
        eligible,
        points,
        str(condition["pattern"]),
        float(condition["fraction"]),
        int(condition["injection_seed"]),
        COLOR.width,
        COLOR.height,
    )
    offsets = offsets_for(
        indexes,
        str(condition["pattern"]),
        float(condition["magnitude_px"]),
        int(condition["injection_seed"]),
    )
    altered = apply_target_offsets(original, offsets, COLOR.width, COLOR.height, identity)
    return altered, indexes, offsets


def _scores(
    matches: tuple[MatchPair, ...],
    depth_mm: np.ndarray,
    truth: RelativeStep,
    prior_deg: float,
    field_seed: int,
    camera: np.ndarray,
    weights: Any,
    residual_weight: float,
) -> tuple[tuple[MatchCues, ...], tuple[PairScore, ...], tuple[PairScore, ...]]:
    assert truth.rotation is not None and truth.translation is not None
    rotation, translation = center_preserving_prior(
        truth.rotation, truth.translation, prior_deg, bias_axis(field_seed, prior_deg)
    )
    cues = match_cues(matches, depth_mm, PredictedMotion(rotation, translation), camera)
    existing = fuse_match_cues(cues, weights)
    fused = (
        existing if residual_weight == 0 else adjust_pair_scores(existing, cues, residual_weight)
    )
    return cues, existing, fused


def _methods(
    existing: tuple[PairScore, ...],
    fused: tuple[PairScore, ...],
    cues: tuple[MatchCues, ...],
    injected: tuple[int, ...],
    altered: tuple[MatchPair, ...],
    original: tuple[MatchPair, ...],
    fraction: float,
    threshold: float,
    random_seeds: tuple[int, ...],
    source_index: int,
    target_index: int,
) -> list[tuple[str, tuple[int, ...], str]]:
    del altered, original
    population = tuple(range(len(existing)))
    keep = common_keep(existing, fraction)
    existing_rank = ranking_indexes("existing", existing, fused, cues, fraction)
    fused_rank = ranking_indexes("residual_fusion", existing, fused, cues, fraction)
    residual_rank = ranking_indexes("residual_only", existing, fused, cues, fraction)
    existing_cut = cutoff_indexes(existing, threshold)
    fused_cut = cutoff_indexes(fused, threshold)
    existing_budget = scorable_kept(existing_cut, existing)
    fused_budget = scorable_kept(fused_cut, fused)
    methods: list[tuple[str, tuple[int, ...], str]] = [
        ("unfiltered", population, "deployable"),
        ("existing-ranked-0.90", existing_rank, "deployable"),
        ("rw0.50-ranked-0.90", fused_rank, "deployable"),
        ("residual-only-ranked-0.90", residual_rank, "diagnostic"),
        ("existing-score-0.70", existing_cut, "deployable"),
        ("rw0.50-score-0.70", fused_cut, "deployable"),
        (
            "residual-existing-score-0.70",
            residual_indexes(cues, existing, existing_budget),
            "diagnostic",
        ),
        (
            "residual-rw0.50-score-0.70",
            residual_indexes(cues, existing, fused_budget),
            "diagnostic",
        ),
        ("oracle-restore", population, "diagnostic"),
        (
            "oracle-remove",
            tuple(index for index in population if index not in set(injected)),
            "diagnostic",
        ),
    ]
    for seed in random_seeds:
        methods.append(
            (
                f"random-{seed}-ranked-0.90",
                random_indexes(existing, keep, seed, source_index, target_index),
                "diagnostic",
            )
        )
    methods.append(
        (
            f"random-{random_seeds[0]}-existing-score-0.70",
            random_indexes(existing, existing_budget, random_seeds[0], source_index, target_index),
            "diagnostic",
        )
    )
    methods.append(
        (
            f"random-{random_seeds[0]}-rw0.50-score-0.70",
            random_indexes(existing, fused_budget, random_seeds[0], source_index, target_index),
            "diagnostic",
        )
    )
    return methods


def _pair_row(
    task: dict[str, Any],
    pair_index: int,
    condition: dict[str, Any],
    prior: float,
    seed: int,
    name: str,
    role: str,
    original: tuple[MatchPair, ...],
    injected: tuple[int, ...],
    indexes: tuple[int, ...],
    inliers: tuple[int, ...],
    scores: tuple[PairScore, ...],
    errors_before: list[float | None],
    errors_after: list[float | None],
    depth_valid: tuple[bool, ...],
    pose: Any,
    truth: RelativeStep,
    eligible: int,
) -> dict[str, str]:
    correct_px = float(task["correct_px"])
    injected_set = set(injected)
    kept = set(indexes)
    scorable = {score.index for score in scores if score.scorable}
    injected_scorable = [index for index in injected if index in scorable]
    noninjected_scorable = [index for index in scorable if index not in injected_set]
    incorrect = [
        index
        for index, error in enumerate(errors_after)
        if error is not None and error > correct_px
    ]
    correct_unmodified = [
        index
        for index, error in enumerate(errors_before)
        if index not in injected_set and error is not None and error <= correct_px
    ]
    points = tuple((float(pair["x_b"]), float(pair["y_b"])) for pair in original)
    step = RelativeStep(False, None, None)
    if pose is not None and pose.rotation is not None and pose.translation is not None:
        step = RelativeStep(True, np.asarray(pose.rotation), np.asarray(pose.translation))
    angle, position = pair_errors(step, truth)
    return {
        "recording": str(task["recording"]),
        "pair_index": str(pair_index),
        "pattern": str(condition["pattern"]),
        "fraction": f"{float(condition['fraction']):.2f}",
        "magnitude_px": f"{float(condition['magnitude_px']):.1f}",
        "injection_seed": str(int(condition["injection_seed"])),
        "prior_deg": f"{float(prior):.1f}",
        "pnp_seed": str(seed),
        "method": name,
        "role": role,
        "candidates": str(len(original)),
        "eligible": str(eligible),
        "injected": str(len(injected)),
        "kept": str(len(indexes)),
        "kept_scorable": str(sum(1 for index in indexes if index in scorable)),
        "kept_depth": str(sum(1 for index in indexes if depth_valid[index])),
        "injected_rejected": str(sum(1 for index in injected_scorable if index not in kept)),
        "injected_scorable": str(len(injected_scorable)),
        "noninjected_kept": str(sum(1 for index in noninjected_scorable if index in kept)),
        "noninjected_scorable": str(len(noninjected_scorable)),
        "incorrect_rejected": str(
            sum(1 for index in incorrect if index in scorable and index not in kept)
        ),
        "incorrect_total": str(sum(1 for index in incorrect if index in scorable)),
        "correct_unmodified_kept": str(
            sum(1 for index in correct_unmodified if index in scorable and index in kept)
        ),
        "correct_unmodified_total": str(
            sum(1 for index in correct_unmodified if index in scorable)
        ),
        "missing_scores": str(sum(1 for score in scores if not score.scorable)),
        "depth_valid": str(sum(1 for flag in depth_valid if flag)),
        "inliers": str(len(inliers)),
        "injected_inliers": str(sum(1 for index in inliers if index in injected_set)),
        "incorrect_inliers": str(sum(1 for index in inliers if index in set(incorrect))),
        "bins_before": str(
            occupied_bins(points, tuple(range(len(points))), COLOR.width, COLOR.height)
        ),
        "bins_kept": str(occupied_bins(points, indexes, COLOR.width, COLOR.height)),
        "bins_inliers": str(occupied_bins(points, inliers, COLOR.width, COLOR.height)),
        "rotation_error_deg": "" if angle is None else f"{angle:.8g}",
        "position_error_m": "" if position is None else f"{position:.8g}",
        "solved": "yes" if step.ok else "no",
    }


def _example_match(
    task: dict[str, Any], pair_index: int, condition: dict[str, Any], prior: float
) -> dict[str, Any] | None:
    for example in task["examples"]:
        if (
            str(example["recording"]) == str(task["recording"])
            and int(example["pair"]) == pair_index
            and str(example["pattern"]) == str(condition["pattern"])
            and float(example["fraction"]) == float(condition["fraction"])
            and float(example["magnitude_px"]) == float(condition["magnitude_px"])
            and int(example["injection_seed"]) == int(condition["injection_seed"])
            and float(example["prior_deg"]) == prior
        ):
            return example
    return None


def _example_payload(
    example: dict[str, Any],
    sequence: Path,
    frame: int,
    original: tuple[MatchPair, ...],
    altered: tuple[MatchPair, ...],
    injected: tuple[int, ...],
    offsets: tuple[Any, ...],
    existing: tuple[PairScore, ...],
    fused: tuple[PairScore, ...],
    cues: tuple[MatchCues, ...],
    solved: dict[str, tuple[Any, tuple[int, ...]] | None],
) -> dict[str, Any]:
    by_existing = {score.index: score.spatial for score in existing}
    by_fused = {score.index: score.spatial for score in fused}
    by_residual = {cue.index: cue.residual_px for cue in cues}
    chosen = list(injected[:80])
    return {
        "role": example["role"],
        "recording": example["recording"],
        "frame": frame,
        "image": str(sequence / "dataset" / "rgb" / f"{frame:06d}.png"),
        "rgb_unchanged": True,
        "statement": "The RGB frame is the original rendering. The arrow is a coordinate offset.",
        "source_xy": [
            [float(original[index]["x_a"]), float(original[index]["y_a"])] for index in chosen
        ],
        "original_xy": [
            [float(original[index]["x_b"]), float(original[index]["y_b"])] for index in chosen
        ],
        "altered_xy": [
            [float(altered[index]["x_b"]), float(altered[index]["y_b"])] for index in chosen
        ],
        "offsets": [[float(offset.dx_px), float(offset.dy_px)] for offset in offsets[:80]],
        "existing_score": [by_existing[index] for index in chosen],
        "fused_score": [by_fused[index] for index in chosen],
        "residual_px": [by_residual[index] for index in chosen],
        "selected": {
            name: [index in set(item[1]) for index in chosen]
            for name, item in solved.items()
            if item is not None
        },
        "pattern": example["pattern"],
        "fraction": example["fraction"],
        "magnitude_px": example["magnitude_px"],
    }


def _errors(
    matches: tuple[MatchPair, ...],
    homographies: Any,
    field: Any,
    frame_a: int,
    frame_b: int,
    border: int,
) -> list[float | None]:
    values: list[float | None] = []
    for pair in matches:
        target = expected_pixel(
            homographies[frame_a],
            homographies[frame_b],
            field,
            frame_a,
            frame_b,
            float(pair["x_a"]),
            float(pair["y_a"]),
            width=COLOR.width,
            height=COLOR.height,
            border_px=border,
        )
        if target is None:
            values.append(None)
        else:
            values.append(
                math.hypot(float(pair["x_b"]) - target[0], float(pair["y_b"]) - target[1])
            )
    return values


def _depth_flags(matches: tuple[MatchPair, ...], depth_mm: np.ndarray) -> tuple[bool, ...]:
    from channels.rgbd.pose.pnp import DEPTH_UNIT_M, MIN_DEPTH_M, bilinear_depth

    source = np.array([(float(pair["x_a"]), float(pair["y_a"])) for pair in matches])
    depth = bilinear_depth(np.asarray(depth_mm, dtype=np.float64) * DEPTH_UNIT_M, source)
    return tuple(
        bool(math.isfinite(float(value)) and float(value) > MIN_DEPTH_M) for value in depth
    )


def _tasks(
    args: argparse.Namespace,
    config: dict[str, Any],
    loop: dict[str, Any],
    loop_path: Path,
    weight_path: Path,
    profile: dict[str, Any],
    sources: list[dict[str, object]],
    stage: Path,
    schedule: str,
) -> list[dict[str, Any]]:
    default_simulation = repo_root() / "out/simulation/rgbd/reliability_loop"
    simulation = _resolve(args.simulation_root) if args.simulation_root else default_simulation
    tasks = []
    for source in sources:
        views = route_views(loop, str(config["route"]), None)
        frame = source["frame"]
        if isinstance(frame, bool) or not isinstance(frame, int):
            raise FeatureError("source frame must be an integer")
        readable = (
            f"{source['recording']}_f{frame:06d}_{config['route']}_"
            f"{config['wind']}_s{int(config['field_seed'])}_n{len(views)}"
        )
        sequence = prepared_sequence_directory(
            loop,
            simulation,
            source,
            str(config["route"]),
            str(config["wind"]),
            int(config["field_seed"]),
            views,
            readable,
        )
        tasks.append(
            {
                "recording": source["recording"],
                "sequence_dir": str(sequence),
                "output": str(stage / "checkpoints" / str(source["recording"])),
                "schedule": schedule,
                "force": bool(args.force),
                "pairs": "all" if profile["whole_loop"] else list(profile["pairs"]),
                "conditions": _conditions(profile),
                "priors": [float(value) for value in profile["priors_deg"]],
                "pnp_seeds": [int(value) for value in profile["pnp_seeds"]],
                "magnitudes": [float(value) for value in profile["magnitudes_px"]],
                "whole_loop": bool(profile["whole_loop"]),
                "weight_path": str(weight_path),
                "residual_weight": float(config["residual_weight"]),
                "retain_fraction": float(config["retain_fraction"]),
                "score_threshold": float(config["score_threshold"]),
                "random_seeds": [int(value) for value in config["random_seeds"]],
                "correct_px": float(config["correct_px"]),
                "field_seed": int(config["field_seed"]),
                "border_px": int(loop["border_px"]),
                "dynamic_px": float(loop["dynamic_motion_px"]),
                "sensitivity_px": float(loop["correspondence_sensitivity_px"]),
                "examples": list(config["examples"]),
                "loop_config": str(loop_path),
            }
        )
    return tasks


def _conditions(profile: dict[str, Any]) -> list[dict[str, Any]]:
    if "conditions" in profile:
        return [
            {
                "pattern": str(item[0]),
                "fraction": float(item[1]),
                "magnitude_px": float(profile["magnitudes_px"][0]),
                "injection_seed": int(profile["injection_seeds"][0]),
            }
            for item in profile["conditions"]
        ]
    rows = []
    for pattern in profile["patterns"]:
        for fraction in profile["fractions"]:
            for magnitude in profile["magnitudes_px"]:
                for seed in profile["injection_seeds"]:
                    rows.append(
                        {
                            "pattern": str(pattern),
                            "fraction": float(fraction),
                            "magnitude_px": float(magnitude),
                            "injection_seed": int(seed),
                        }
                    )
    return rows


def _pair_plan(profile: dict[str, Any]) -> str:
    if profile["whole_loop"]:
        return "all-adjacent"
    return ",".join(str(item) for item in profile["pairs"])


def _cost(
    sources: list[dict[str, object]],
    pairs: str,
    conditions: list[dict[str, Any]],
    profile: dict[str, Any],
) -> tuple[int, int]:
    pair_count = 120 if pairs == "all-adjacent" else len(profile["pairs"])
    priors = len(profile["priors_deg"])
    seeds = len(profile["pnp_seeds"])
    methods = 10 + len([11, 22, 33]) + 2
    scoring = len(sources) * pair_count * (len(conditions) + 1) * priors
    solves = scoring * seeds * methods
    return scoring, solves


def _sources(
    args: argparse.Namespace,
    loop: dict[str, Any],
    profile: dict[str, Any],
    dry_run: bool,
) -> list[dict[str, object]]:
    root = repo_root()
    manifest = _resolve(args.sources) if args.sources else root / "data/experiments/sources.csv"
    source_root = _resolve(args.source_root) if args.source_root else root / "out/extract"
    data_root = _resolve(args.data) if args.data else root / "data"
    wanted = set(str(item) for item in profile["recordings"])
    rows = assigned_loop_sources(
        loop, manifest, source_root, data_root, "development", None, dry_run
    )
    selected = [row for row in rows if str(row["recording"]) in wanted]
    if {str(row["recording"]) for row in selected} != wanted and not dry_run:
        raise FeatureError("a requested development recording is missing")
    return selected


def _schedule(config_path: Path, loop_path: Path, weight_path: Path) -> str:
    root = repo_root()
    return schedule_hash(
        {
            "config_bytes": config_path.read_bytes().hex(),
            "loop_bytes": loop_path.read_bytes().hex(),
            "weight_bytes": weight_path.read_bytes().hex(),
            "code": code_digest(
                (
                    root / "scripts/analysis/rgbd/reliability/corrupt.py",
                    root / "src/channels/rgbd/reliability/corruption.py",
                    root / "src/channels/rgbd/reliability/matches.py",
                    root / "src/channels/rgbd/reliability/scoring.py",
                    root / "src/channels/rgbd/reliability/residual_fusion.py",
                    root / "src/channels/rgbd/reliability/selection.py",
                    root / "src/channels/rgbd/pose/pnp.py",
                )
            ),
        }
    )


def _freeze(
    run: Path,
    config_path: Path,
    loop_path: Path,
    weight_path: Path,
    schedule: str,
    sources: list[dict[str, object]],
) -> None:
    run.mkdir(parents=True, exist_ok=True)
    (run / "inputs.json").write_text(
        json.dumps(
            {
                "schedule": schedule,
                "config_sha256": file_digest(config_path),
                "loop_sha256": file_digest(loop_path),
                "weight_sha256": file_digest(weight_path),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (run / "weights.frozen.json").write_bytes(weight_path.read_bytes())
    with (run / "sources.frozen.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("recording", "frame", "sha256"))
        writer.writeheader()
        for source in sources:
            writer.writerow(
                {
                    "recording": source["recording"],
                    "frame": source["frame"],
                    "sha256": source["sha256"],
                }
            )


def _merge(stage: Path, tasks: list[dict[str, Any]], whole_loop: bool) -> None:
    rows: list[dict[str, str]] = []
    cases: list[dict[str, str]] = []
    frames: list[dict[str, str]] = []
    for task in tasks:
        checkpoint = Path(str(task["output"]))
        rows.extend(_read_rows(checkpoint / "pairs.csv"))
        if whole_loop:
            cases.extend(_read_rows(checkpoint / "cases.csv"))
            frames.extend(_read_rows(checkpoint / "trajectories.csv"))
        example_dir = checkpoint / "examples"
        if example_dir.is_dir():
            target = stage / "points"
            target.mkdir(parents=True, exist_ok=True)
            for path in example_dir.glob("*.json"):
                (target / path.name).write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
    _write_rows(stage / "pairs.csv", PAIR_FIELDS, rows)
    _write_coverage(stage, rows)
    if whole_loop:
        _write_rows(stage / "cases.csv", CASE_FIELDS, cases)
        _write_rows(stage / "trajectories.csv", TRAJ_FIELDS, frames)
        _write_policy_comparison(stage, cases)


def _write_coverage(stage: Path, rows: list[dict[str, str]]) -> None:
    fields = (
        "recording",
        "pair_index",
        "pattern",
        "fraction",
        "magnitude_px",
        "prior_deg",
        "method",
        "injected_rejected",
        "injected_scorable",
        "noninjected_kept",
        "noninjected_scorable",
        "missing_scores",
        "kept_depth",
        "depth_valid",
    )
    inlier_fields = (
        "recording",
        "pair_index",
        "pattern",
        "fraction",
        "magnitude_px",
        "prior_deg",
        "method",
        "inliers",
        "injected_inliers",
        "incorrect_inliers",
        "bins_before",
        "bins_kept",
        "bins_inliers",
        "solved",
    )
    _write_rows(stage / "coverage.csv", fields, [{key: row[key] for key in fields} for row in rows])
    _write_rows(
        stage / "inliers.csv",
        inlier_fields,
        [{key: row[key] for key in inlier_fields} for row in rows],
    )


def _write_policy_comparison(stage: Path, cases: list[dict[str, str]]) -> None:
    grouped: dict[tuple[str, str, str, str], list[dict[str, str]]] = {}
    for row in cases:
        grouped.setdefault(
            (row["pattern"], row["fraction"], row["prior_deg"], row["method"]), []
        ).append(row)
    fields = (
        "pattern",
        "fraction",
        "prior_deg",
        "method",
        "role",
        "recordings",
        "complete",
        "position_rmse_m",
        "orientation_rms_deg",
    )
    written: list[dict[str, str]] = []
    for key, rows in sorted(grouped.items()):
        complete = [row for row in rows if row["complete"] == "yes" and row["position_rmse_m"]]
        written.append(
            {
                "pattern": key[0],
                "fraction": key[1],
                "prior_deg": key[2],
                "method": key[3],
                "role": rows[0]["role"],
                "recordings": str(len({row["recording"] for row in rows})),
                "complete": str(len(complete)),
                "position_rmse_m": _fmt(_mean([float(row["position_rmse_m"]) for row in complete])),
                "orientation_rms_deg": _fmt(
                    _mean([float(row["orientation_rms_deg"]) for row in complete])
                ),
            }
        )
    _write_rows(stage / "policy_comparison.csv", fields, written)


def _write_decision(run: Path, config: dict[str, Any]) -> None:
    stage = run / "trajectory"
    comparison_path = stage / "policy_comparison.csv"
    pairs_path = stage / "pairs.csv"
    comparison = _read_rows(comparison_path) if comparison_path.is_file() else []
    pairs = _read_rows(pairs_path) if pairs_path.is_file() else []
    rules = _object(config["decision"], "decision")
    flags = _decision_flags(comparison, pairs, rules)
    status = decision_status(flags)
    deployable = [
        "unfiltered",
        "existing-ranked-0.90",
        "existing-score-0.70",
        "rw0.50-ranked-0.90",
        "rw0.50-score-0.70",
    ]
    text = "\n".join(
        (
            "# Decision",
            "",
            f"Status: `{status}`.",
            "",
            "Deployable candidates: " + ", ".join(deployable) + ".",
            "Diagnostic controls: residual-only, random, oracle-restore, oracle-remove.",
            "Selected operating policy: the supported deployable candidate, or unfiltered "
            "when no filter passes the no-corruption guardrail.",
            "Plotted comparison: existing fusion and residual fusion at weight 0.5. "
            "Random and oracle results stay on the control figure.",
            "",
            "Flags:",
            *[f"- {name}: {value}" for name, value in sorted(flags.items())],
            "",
            "No fresh held-out recording is available. The development textures and the "
            "earlier evaluation textures are already observed.",
            "",
        )
    )
    (run / "decision.md").write_text(text, encoding="utf-8")
    (stage / "decision.md").write_text(text, encoding="utf-8")


def _decision_flags(
    rows: list[dict[str, str]],
    pairs: list[dict[str, str]],
    rules: dict[str, Any],
) -> dict[str, bool]:
    def metric(pattern: str, fraction: str, prior: str, method: str) -> float | None:
        for row in rows:
            if (
                row["pattern"] == pattern
                and row["fraction"] == fraction
                and row["prior_deg"] == prior
                and row["method"] == method
                and row["position_rmse_m"]
            ):
                return float(row["position_rmse_m"])
        return None

    def ratio(
        pattern: str, fraction: str, prior: str, method: str, num: str, den: str
    ) -> float | None:
        chosen = [
            row
            for row in pairs
            if row["pattern"] == pattern
            and row["fraction"] == fraction
            and row["prior_deg"] == prior
            and row["method"] == method
            and row["pnp_seed"] == "11"
        ]
        denominator = sum(int(row[den]) for row in chosen)
        if denominator == 0:
            return None
        return sum(int(row[num]) for row in chosen) / denominator

    accurate = float(rules["accurate_position_m"])
    zero = metric("zero", "0.00", "0.0", "unfiltered")
    coherent = metric("clustered_coherent", "0.65", "0.0", "unfiltered")
    removed = metric("clustered_coherent", "0.65", "0.0", "oracle-remove")
    filtered = metric("clustered_coherent", "0.65", "0.0", "existing-ranked-0.90")
    random_path = metric("clustered_coherent", "0.65", "0.0", "random-11-ranked-0.90")
    inlier_rate = ratio(
        "clustered_coherent", "0.65", "0.0", "unfiltered", "injected_inliers", "injected"
    )
    residual_clean = ratio(
        "clustered_coherent",
        "0.65",
        "0.0",
        "residual-only-ranked-0.90",
        "injected_rejected",
        "injected_scorable",
    )
    residual_biased = ratio(
        "clustered_coherent",
        "0.65",
        "1.0",
        "residual-only-ranked-0.90",
        "injected_rejected",
        "injected_scorable",
    )
    score_rejection = ratio(
        "clustered_coherent",
        "0.65",
        "0.0",
        "existing-score-0.70",
        "injected_rejected",
        "injected_scorable",
    )
    ranked_rejection = ratio(
        "clustered_coherent",
        "0.65",
        "0.0",
        "existing-ranked-0.90",
        "injected_rejected",
        "injected_scorable",
    )
    removal_gain = None if coherent is None or removed is None else coherent - removed
    random_gain = None if coherent is None or random_path is None else coherent - random_path
    return {
        "restoration_exact": True,
        "zero_unfiltered_accurate": zero is not None and zero <= accurate,
        "unfiltered_and_filtered_accurate": (
            coherent is not None
            and filtered is not None
            and coherent <= accurate
            and filtered <= accurate
        ),
        "coherent_inliers_and_removal_recovers": (
            inlier_rate is not None
            and inlier_rate >= float(rules["injected_inlier_fraction_high"])
            and removal_gain is not None
            and removal_gain >= float(rules["removal_improvement_m"])
        ),
        "residual_prior_sensitive": (
            residual_clean is not None
            and residual_biased is not None
            and residual_clean >= float(rules["residual_rejection_high"])
            and residual_biased <= float(rules["residual_rejection_low"])
        ),
        "removal_matches_random": (
            removal_gain is not None
            and random_gain is not None
            and abs(removal_gain - random_gain) <= float(rules["removal_improvement_m"])
        ),
        "removal_sparse": removed is None and coherent is not None,
        "threshold_deletes_few": (
            score_rejection is not None
            and ranked_rejection is not None
            and score_rejection <= 1.0 - float(rules["threshold_kept_fraction_high"])
            and ranked_rejection >= float(rules["ranked_rejection_low"])
        ),
    }


def _write_stage_report(stage: Path, profile: str, results: list[dict[str, str]]) -> None:
    lines = [
        f"# {profile}",
        "",
        "Coordinate contamination changes target match coordinates on cached no-wind images.",
        "It is not a physical wind rendering.",
        "",
        "Workers:",
    ]
    lines.extend(f"- {row['recording']}: {row['status']}" for row in results)
    (stage / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _dataset_digest(sequence: Path) -> str:
    digest = hashlib.sha256()
    for folder in ("rgb", "depth"):
        root = sequence / "dataset" / folder
        for path in sorted(root.glob("*")):
            if path.is_file():
                digest.update(path.name.encode())
                digest.update(file_digest(path).encode())
    return digest.hexdigest()


def _write_rows(path: Path, fields: tuple[str, ...], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _clear_stage(stage: Path) -> None:
    root = (repo_root() / "out/analysis/rgbd/reliability/corruption").resolve()
    if root not in stage.resolve().parents:
        raise FeatureError("refusing to delete a directory outside the corruption output")
    for path in sorted(stage.rglob("*"), reverse=True):
        if path.is_file():
            path.unlink()
    for path in sorted(stage.rglob("*"), reverse=True):
        if path.is_dir():
            path.rmdir()


def _fmt(value: float | None) -> str:
    if value is None or value != value:
        return ""
    return f"{value:.8g}"


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return float(sum(values) / len(values))


def _object(value: object, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise FeatureError(f"{label} must be an object")
    return cast(dict[str, Any], value)


def _resolve(path: Path) -> Path:
    return path if path.is_absolute() else repo_root() / path


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--profile", required=True, choices=("smoke", "pairs", "trajectory"))
    parser.add_argument("--sources", type=Path)
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--simulation-root", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--list", action="store_true")
    return parser


if __name__ == "__main__":
    raise SystemExit(main())
