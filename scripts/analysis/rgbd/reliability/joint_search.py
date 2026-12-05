"""Search one fixed reliability weight on contaminated match coordinates.

Each holdout fold screens, ranks, and selects from its own training recordings.
The development choice is made afterward with the same procedure on every
development recording, and the stress test does not change that choice. A zero
prior is the true relative pose; it is an idealized input, not a measured IMU.
"""

# OpenCV poses and NumPy reductions are typed at the call boundary.
# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false
# pyright: reportUnknownVariableType=false, reportPrivateUsage=false

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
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
    eligible_indexes,
    nested_indexes,
    offsets_for,
    restore_targets,
)
from channels.rgbd.reliability.fingerprint import code_digest, file_digest, schedule_hash
from channels.rgbd.reliability.joint_weights import (
    BASELINE,
    Policy,
    assert_training_only,
    causal_tracks,
    control_policies,
    cue_search_flags,
    deduplicate,
    fuse_scores,
    historical_scores,
    link_predecessors,
    matched_random_kept,
    matched_rank_kept,
    mean_objective,
    objective_or_penalty,
    passes_engineering,
    passes_guardrail,
    quantile_summary,
    scorable_budget,
    screen_score,
    select_kept,
    sobol_policies,
    threshold_kept,
)
from channels.rgbd.reliability.matches import match_cues
from channels.rgbd.reliability.scoring import PredictedMotion, ReliabilityWeights
from channels.rgbd.simulation.sequence import load_field, load_homographies, load_views
from channels.rgbd.simulation.wind_motion import bias_axis, center_preserving_prior
from channels.rgbd.trajectory.evaluation import (
    RelativeStep,
    accumulate,
    completed,
    continuous_errors,
    orientation_rms,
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
from scripts.analysis.rgbd.reliability.source_selection import (
    apply_source_override,
    cache_identity,
    remember_execution_sources,
    resolve_execution_sources,
)

MODULE = "scripts.analysis.rgbd.reliability.joint_search"
FULL_RECORDINGS = ("20260926_102608b", "20260926_155419", "20261007_075947")
CASE_FIELDS = (
    "recording",
    "condition",
    "prior_deg",
    "method",
    "role",
    "view_count",
    "complete",
    "position_rmse_m",
    "orientation_rms_deg",
    "terminal_position_m",
    "terminal_orientation_deg",
    "path_length_m",
    "kept_fraction",
    "objective",
    "injected_scorable",
    "injected_rejected",
)
FRAME_FIELDS = (
    "recording",
    "condition",
    "prior_deg",
    "method",
    "view_count",
    "frame",
    "reached",
    "x_m",
    "y_m",
    "z_m",
    "position_error_m",
    "orientation_error_deg",
    "kept_fraction",
)


@dataclass
class PairTable:
    """One frame pair after cues and causal tracks have been stored."""

    recording: str
    condition: str
    prior_deg: float
    pair_index: int
    source_index: int
    target_index: int
    spatial: np.ndarray
    deformation: np.ndarray
    temporal: np.ndarray
    persistence: np.ndarray
    residual_only: np.ndarray
    innovation: np.ndarray
    scorable: np.ndarray
    injected: np.ndarray
    predecessor: np.ndarray
    history_count: np.ndarray

    @property
    def candidates(self) -> int:
        return int(len(self.scorable))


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
    config_path = _resolve(args.config or root / "data/experiments/reliability_joint_search.json")
    config = _object(json.loads(config_path.read_text(encoding="utf-8")))
    config, fingerprint = apply_source_override(
        config,
        recordings=args.recordings,
        sources=args.source,
        demo_recording=args.demo_recording,
    )
    args.source_override = fingerprint
    config["source_override"] = fingerprint
    loop_path = _resolve(Path(str(config["loop_config"])))
    loop = _object(json.loads(loop_path.read_text(encoding="utf-8")))
    weight_path = _resolve(Path(str(config["weights"])))
    _validate(config, allow_recording_override=fingerprint is not None)
    schedule = _schedule(config_path, loop_path, weight_path, fingerprint)
    destination = (
        _resolve(args.out) if args.out else root / "out/analysis/rgbd/reliability/joint_search"
    )
    run = destination / f"joint-{schedule[:12]}"
    profiles = ["smoke", "full"] if args.profile == "all" else [str(args.profile)]
    for name in profiles:
        profile = _object(_object(config["profiles"])[name])
        _print_cost(name, profile, loop, config)
    if args.dry_run:
        _print_sources(args, loop, config, profiles)
        print(
            f"schedule={schedule[:12]} workers={min(4, int(args.jobs))} "
            f"source_override={fingerprint is not None}",
            flush=True,
        )
        if fingerprint is not None and args.out is not None:
            resolved = _resolve(args.out)
            _refuse_historical(resolved)
            resolved.mkdir(parents=True, exist_ok=True)
            (resolved / "resolved_config.json").write_text(
                json.dumps({"config": config, "sources": fingerprint}, indent=2) + "\n",
                encoding="utf-8",
            )
        return 0
    started = time.perf_counter()
    for name in profiles:
        profile = _object(_object(config["profiles"])[name])
        _run_profile(
            args,
            config,
            loop,
            loop_path,
            weight_path,
            name,
            profile,
            run,
            schedule,
        )
    print(f"elapsed_s={time.perf_counter() - started:.1f} run={run}", flush=True)
    return 0


def _run_profile(
    args: argparse.Namespace,
    config: dict[str, Any],
    loop: dict[str, Any],
    loop_path: Path,
    weight_path: Path,
    name: str,
    profile: dict[str, Any],
    run: Path,
    schedule: str,
) -> None:
    stage = run / name
    if args.force and stage.exists():
        _clear(stage)
    stage.mkdir(parents=True, exist_ok=True)
    (run / "pose_cache").mkdir(parents=True, exist_ok=True)
    sources = _sources(args, loop, profile, False)
    override = getattr(args, "source_override", None)
    remember_execution_sources(
        config,
        sources,
        bind=isinstance(override, dict) and override.get("mode") == "source-frames",
    )
    sequences = {
        str(source["recording"]): _sequence_directory(loop, config, source, args)
        for source in sources
    }
    recordings = [str(source["recording"]) for source in sources]
    view_count = _view_count(loop, config, profile)
    decision_path = stage / "decision.json"
    if not (decision_path.is_file() and _saved_schedule(decision_path) == schedule):
        _build_selection_cues(args, config, loop, schedule, stage, sequences, profile, view_count)
        folds = _folds(recordings)
        fold_reports = [
            _run_fold(
                args,
                config,
                loop,
                weight_path,
                schedule,
                stage,
                run,
                sequences,
                fold,
                profile,
                view_count,
            )
            for fold in folds
        ]
        decision = _decision(config, name, schedule, view_count, fold_reports, time.perf_counter())
        _write_json(decision_path, decision)
        print(f"{name} froze {decision['searched_policy_id']}", flush=True)
    else:
        decision = _object(json.loads(decision_path.read_text(encoding="utf-8")))
        print(f"{name} reuses {decision['searched_policy_id']}", flush=True)
    if name == "full" or bool(profile["run_stress"]):
        _run_followups(
            args,
            config,
            loop,
            weight_path,
            schedule,
            stage,
            run,
            sequences,
            profile,
            view_count,
            decision,
        )
    _merge_tables(stage)
    _write_report(stage, decision, schedule, name)
    from scripts.analysis.simulation_tables import publish_in_place

    publish_in_place(
        stage / "frames.csv",
        "joint_search",
        stage,
        sources={recording: Path(path) for recording, path in sequences.items()},
    )
    if name == "full":
        from scripts.plot.reliability_joint_search import plot_stage

        plot_root = repo_root() / "out/plots/reliability_joint_search" / run.name
        written = plot_stage(stage, plot_root)
        print(f"plots={len(written)} directory={plot_root}", flush=True)
    print(f"stage {name} complete: {stage}", flush=True)


def _build_selection_cues(
    args: argparse.Namespace,
    config: dict[str, Any],
    loop: dict[str, Any],
    schedule: str,
    stage: Path,
    sequences: dict[str, str],
    profile: dict[str, Any],
    view_count: int,
) -> None:
    entries = [_with_prior(config["clean"], 0.0), _with_prior(config["primary"], 0.0)]
    _map(
        int(args.jobs),
        _cue_tasks(config, loop, schedule, stage, sequences, profile, view_count, entries, True),
    )


def _run_followups(
    args: argparse.Namespace,
    config: dict[str, Any],
    loop: dict[str, Any],
    weight_path: Path,
    schedule: str,
    stage: Path,
    run: Path,
    sequences: dict[str, str],
    profile: dict[str, Any],
    view_count: int,
    decision: dict[str, Any],
) -> None:
    policy = _policy_from(decision["policy"])
    recordings = list(decision["recordings"])
    historical = decision["historical_weights"]
    comparison = [
        _method("unfiltered", "unfiltered", "reference"),
        _method(policy.policy_id, "policy", "searched", policy),
        _method("existing-score-0.70", "threshold", "reference", threshold=0.70),
        _method(f"{policy.policy_id}__temporal0", "policy", "ablation", _zero_temporal(policy)),
        _method(
            f"{policy.policy_id}__residual-matched", "residual-matched", "matched-budget", policy
        ),
        *[
            _method(
                f"{policy.policy_id}__random-{seed}", "random", "matched-budget", policy, seed=seed
            )
            for seed in config["random_seeds"]
        ],
        _method("oracle-remove", "oracle-remove", "diagnostic"),
        _method("oracle-restore", "oracle-restore", "diagnostic"),
    ]
    _pose_conditions(
        args,
        config,
        loop,
        schedule,
        stage,
        run,
        sequences,
        recordings,
        [_with_prior(config["clean"], 0.0), _with_prior(config["primary"], 0.0)],
        comparison,
        view_count,
        historical,
        profile,
    )
    if not bool(profile["run_stress"]):
        return
    extra = [_stress_entry(item) for item in [*config["contrasts"], *config["stress"]]]
    _map(
        int(args.jobs),
        _cue_tasks(config, loop, schedule, stage, sequences, profile, view_count, extra, False),
    )
    stress_methods = [
        _method("unfiltered", "unfiltered", "reference"),
        _method(policy.policy_id, "policy", "searched", policy),
        _method("existing-score-0.70", "threshold", "reference", threshold=0.70),
    ]
    _pose_conditions(
        args,
        config,
        loop,
        schedule,
        stage,
        run,
        sequences,
        recordings,
        extra,
        stress_methods,
        view_count,
        historical,
        profile,
    )


def _run_fold(
    args: argparse.Namespace,
    config: dict[str, Any],
    loop: dict[str, Any],
    weight_path: Path,
    schedule: str,
    stage: Path,
    run: Path,
    sequences: dict[str, str],
    fold: dict[str, Any],
    profile: dict[str, Any],
    view_count: int,
) -> dict[str, Any]:
    path = stage / "folds" / f"{_fold_slug(fold['name'])}.json"
    if path.is_file() and _saved_schedule(path) == schedule and not args.force:
        return _object(json.loads(path.read_text(encoding="utf-8")))
    train = list(fold["train"])
    clean = {recording: _load_condition(stage, recording, "clean", 0.0) for recording in train}
    primary = {recording: _load_condition(stage, recording, "primary", 0.0) for recording in train}
    assert_training_only([*clean, *primary], train)
    flags = _flags([table for tables in clean.values() for table in tables])
    policies = _candidate_policies(profile, int(config["sobol_seed"]), flags)
    unique, screened = _screen(policies, clean, primary, train)
    shortlist = screened[: int(profile["shortlist"])]
    historical = _historical_document(weight_path)
    short_views = int(profile["short_steps"]) + 1
    print(
        f"fold {fold['name']} unique={len(unique)} shortlist={len(shortlist)} "
        f"temporal={flags['search_temporal']} persistence={flags['search_persistence']}",
        flush=True,
    )
    _pose_conditions(
        args,
        config,
        loop,
        schedule,
        stage,
        run,
        sequences,
        train,
        [_with_prior(config["clean"], 0.0), _with_prior(config["primary"], 0.0)],
        [_method("unfiltered", "unfiltered", "reference"), *_policy_methods(shortlist)],
        short_views,
        historical,
        profile,
    )
    ranked = _rank_policies(stage, shortlist, train, "primary", 0.0, short_views)
    finalists = [item[1] for item in ranked[: int(profile["finalists"])]]
    _pose_conditions(
        args,
        config,
        loop,
        schedule,
        stage,
        run,
        sequences,
        train,
        [_with_prior(config["clean"], 0.0), _with_prior(config["primary"], 0.0)],
        [_method("unfiltered", "unfiltered", "reference"), *_policy_methods(finalists)],
        view_count,
        historical,
        profile,
    )
    full_ranked = _rank_policies(stage, finalists, train, "primary", 0.0, view_count)
    chosen, eligible = _choose(stage, full_ranked, train, view_count)
    holdout = _holdout(
        args,
        config,
        loop,
        schedule,
        stage,
        run,
        sequences,
        fold["test"],
        chosen,
        view_count,
        historical,
        profile,
    )
    report = {
        "schedule": schedule,
        "name": fold["name"],
        "train": train,
        "test": list(fold["test"]),
        "flags": flags,
        "generated": len(policies),
        "unique": len(unique),
        "shortlist": [policy.as_dict() for policy in shortlist],
        "finalists": [policy.as_dict() for policy in finalists],
        "selected": chosen.as_dict(),
        "eligible": eligible,
        "train_primary": _metric_rows(stage, train, "primary", 0.0, view_count, chosen.policy_id),
        "train_clean": _metric_rows(stage, train, "clean", 0.0, view_count, chosen.policy_id),
        "train_unfiltered_primary": _metric_rows(
            stage, train, "primary", 0.0, view_count, "unfiltered"
        ),
        "train_unfiltered_clean": _metric_rows(
            stage, train, "clean", 0.0, view_count, "unfiltered"
        ),
        "holdout": holdout,
        "historical_weights": historical,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_json(path, report)
    return report


def _engineering_rows(fold: dict[str, Any]) -> list[dict[str, Any]]:
    filtered = {str(row["recording"]): row for row in fold["train_primary"]}
    reference = {str(row["recording"]): row for row in fold["train_unfiltered_primary"]}
    rows = []
    for recording, row in filtered.items():
        baseline = reference[recording]
        passed = passes_engineering(
            _optional_float(row["position_rmse_m"]),
            _optional_float(row["orientation_rms_deg"]),
            _optional_float(row["terminal_position_m"]),
            _optional_float(baseline["position_rmse_m"]),
            row["complete"] == "yes",
            baseline["complete"] == "yes",
        )
        rows.append(
            {
                "recording": recording,
                "passed": passed,
                "position_rmse_m": row["position_rmse_m"],
                "reference_position_rmse_m": baseline["position_rmse_m"],
                "orientation_rms_deg": row["orientation_rms_deg"],
                "terminal_position_m": row["terminal_position_m"],
            }
        )
    return rows


def _decision(
    config: dict[str, Any],
    profile_name: str,
    schedule: str,
    view_count: int,
    folds: list[dict[str, Any]],
    clock: float,
) -> dict[str, Any]:
    del clock
    chosen_fold = next(fold for fold in folds if fold["name"] == "development")
    policy = _policy_from(chosen_fold["selected"])
    recordings = list(chosen_fold["train"])
    engineering = _engineering_rows(chosen_fold)
    engineering_passed = bool(chosen_fold["eligible"]) and all(row["passed"] for row in engineering)
    return {
        "schedule": schedule,
        "profile": profile_name,
        "status": "selected" if engineering_passed else "fallback_unfiltered",
        "recordings": recordings,
        "view_count": view_count,
        "demo_recording": str(config["demo_recording"]),
        "demo_condition": "primary",
        "demo_prior_deg": 0.0,
        "searched_policy_id": policy.policy_id,
        "policy": policy.as_dict(),
        "eligible": bool(chosen_fold["eligible"]),
        "engineering": engineering,
        "engineering_passed": engineering_passed,
        "operating_policy_id": policy.policy_id if engineering_passed else "unfiltered",
        "flags": chosen_fold["flags"],
        "generated": chosen_fold["generated"],
        "unique": chosen_fold["unique"],
        "folds": [
            {
                "name": fold["name"],
                "train": fold["train"],
                "test": fold["test"],
                "selected": fold["selected"]["policy_id"],
                "eligible": fold["eligible"],
                "flags": fold["flags"],
                "unique": fold["unique"],
            }
            for fold in folds
        ],
        "historical_weights": chosen_fold["historical_weights"],
        "idealized_prior": (
            "A 0 degree prior is the true relative pose from the known route. "
            "It is an idealized controlled input."
        ),
    }


def _holdout(
    args: argparse.Namespace,
    config: dict[str, Any],
    loop: dict[str, Any],
    schedule: str,
    stage: Path,
    run: Path,
    sequences: dict[str, str],
    recordings: Sequence[str],
    policy: Policy,
    view_count: int,
    historical: dict[str, float],
    profile: dict[str, Any],
) -> list[dict[str, Any]]:
    if not recordings:
        return []
    methods = [
        _method("unfiltered", "unfiltered", "reference"),
        _method(policy.policy_id, "policy", "searched", policy),
    ]
    _pose_conditions(
        args,
        config,
        loop,
        schedule,
        stage,
        run,
        sequences,
        list(recordings),
        [_with_prior(config["clean"], 0.0), _with_prior(config["primary"], 0.0)],
        methods,
        view_count,
        historical,
        profile,
    )
    rows = []
    for recording in recordings:
        for condition in ("clean", "primary"):
            for method in ("unfiltered", policy.policy_id):
                rows.append(_case_metrics(stage, recording, condition, 0.0, view_count, method))
    return rows


def _screen(
    policies: Sequence[Policy],
    clean: dict[str, list[PairTable]],
    primary: dict[str, list[PairTable]],
    recordings: Sequence[str],
) -> tuple[tuple[Policy, ...], list[Policy]]:
    digests: list[str] = []
    scored: list[tuple[float, str, Policy]] = []
    for policy in policies:
        groups: list[np.ndarray] = []
        rates: list[float] = []
        for recording in recordings:
            rejection = _rejection(policy, primary[recording])
            retention = _retention(policy, clean[recording])
            rates.append(screen_score(rejection, retention))
            for table in [*clean[recording], *primary[recording]]:
                groups.append(_kept(policy, table))
        digests.append(_digest_indexes(groups))
        scored.append((mean_objective(rates), policy.policy_id, policy))
    unique = deduplicate(policies, digests)
    unique_ids = {policy.policy_id for policy in unique}
    ranked = sorted(
        (item for item in scored if item[2].policy_id in unique_ids),
        key=lambda item: (-item[0], item[1]),
    )
    return unique, [item[2] for item in ranked]


def _rank_policies(
    stage: Path,
    policies: Sequence[Policy],
    recordings: Sequence[str],
    condition: str,
    prior: float,
    view_count: int,
) -> list[tuple[float, Policy]]:
    ranked: list[tuple[float, float, str, Policy]] = []
    for policy in policies:
        objectives = []
        kept = []
        for recording in recordings:
            metrics = _case_metrics(
                stage, recording, condition, prior, view_count, policy.policy_id
            )
            objectives.append(float(metrics["objective"]))
            kept.append(float(metrics["kept_fraction"] or 0.0))
        ranked.append((mean_objective(objectives), -mean_objective(kept), policy.policy_id, policy))
    ranked.sort()
    return [(item[0], item[3]) for item in ranked]


def _choose(
    stage: Path,
    ranked: Sequence[tuple[float, Policy]],
    recordings: Sequence[str],
    view_count: int,
) -> tuple[Policy, bool]:
    if not ranked:
        raise FeatureError("the full-path shortlist is empty")
    eligible: list[tuple[float, float, str, Policy]] = []
    for objective, policy in ranked:
        guards = [
            _guard_pair(stage, recording, view_count, policy.policy_id) for recording in recordings
        ]
        if all(guards):
            kept = mean_objective(
                [
                    float(
                        _case_metrics(
                            stage, recording, "primary", 0.0, view_count, policy.policy_id
                        )["kept_fraction"]
                        or 0.0
                    )
                    for recording in recordings
                ]
            )
            eligible.append((objective, -kept, policy.policy_id, policy))
    if eligible:
        eligible.sort()
        return eligible[0][3], True
    return ranked[0][1], False


def _guard_pair(stage: Path, recording: str, view_count: int, method: str) -> bool:
    filtered = _case_metrics(stage, recording, "clean", 0.0, view_count, method)
    reference = _case_metrics(stage, recording, "clean", 0.0, view_count, "unfiltered")
    return passes_guardrail(
        _optional_float(filtered["position_rmse_m"]),
        _optional_float(filtered["orientation_rms_deg"]),
        _optional_float(reference["position_rmse_m"]),
        _optional_float(reference["orientation_rms_deg"]),
        filtered["complete"] == "yes",
        reference["complete"] == "yes",
    )


def _pose_conditions(
    args: argparse.Namespace,
    config: dict[str, Any],
    loop: dict[str, Any],
    schedule: str,
    stage: Path,
    run: Path,
    sequences: dict[str, str],
    recordings: Sequence[str],
    conditions: Sequence[dict[str, Any]],
    methods: Sequence[dict[str, Any]],
    view_count: int,
    historical: dict[str, float],
    profile: dict[str, Any],
) -> None:
    tasks = []
    for recording in recordings:
        for condition in conditions:
            tasks.append(
                {
                    "kind": "pose",
                    "recording": recording,
                    "sequence_dir": sequences[recording],
                    "condition": condition,
                    "methods": list(methods),
                    "view_count": view_count,
                    "frame_limit": profile["frame_limit"],
                    "schedule": schedule,
                    "stage": str(stage),
                    "cache": str(run / "pose_cache"),
                    "historical": historical,
                    "margin_px": float(config["margin_px"]),
                    "solver_seed": int(config["solver_seed"]),
                    "field_seed": int(config["field_seed"]),
                    "correct_px": float(config["correct_px"]),
                    "border_px": int(loop["border_px"]),
                    "dynamic_px": float(loop["dynamic_motion_px"]),
                    "sensitivity_px": float(loop["correspondence_sensitivity_px"]),
                    "force": bool(args.force),
                    **cache_identity(config, recording),
                }
            )
    if tasks:
        print(
            f"pose recordings={len(recordings)} conditions={len(conditions)} "
            f"methods={len(methods)} views={view_count}",
            flush=True,
        )
        _map(int(args.jobs), tasks)


def _cue_tasks(
    config: dict[str, Any],
    loop: dict[str, Any],
    schedule: str,
    stage: Path,
    sequences: dict[str, str],
    profile: dict[str, Any],
    view_count: int,
    entries: Sequence[dict[str, Any]],
    verify: bool,
) -> list[dict[str, Any]]:
    grouped: dict[str, dict[str, Any]] = {}
    for entry in entries:
        slot = grouped.setdefault(str(entry["name"]), dict(entry))
        priors = set(slot.get("priors", []))
        priors.add(float(entry["prior_deg"]))
        slot["priors"] = sorted(priors)
    tasks = []
    for index, recording in enumerate(sequences):
        tasks.append(
            {
                "kind": "cues",
                "recording": recording,
                "sequence_dir": sequences[recording],
                "conditions": list(grouped.values()),
                "view_count": view_count,
                "frame_limit": profile["frame_limit"],
                "schedule": schedule,
                "stage": str(stage),
                "margin_px": float(config["margin_px"]),
                "link_px": float(config["link_px"]),
                "solver_seed": int(config["solver_seed"]),
                "field_seed": int(config["field_seed"]),
                "correct_px": float(config["correct_px"]),
                "border_px": int(loop["border_px"]),
                "dynamic_px": float(loop["dynamic_motion_px"]),
                "sensitivity_px": float(loop["correspondence_sensitivity_px"]),
                "verify": verify and index == 0,
                **cache_identity(config, recording),
            }
        )
    return tasks


def _worker(task: dict[str, Any]) -> dict[str, str]:
    if __name__ != MODULE:
        import importlib

        return cast(dict[str, str], importlib.import_module(MODULE)._worker(task))
    cv2.setNumThreads(1)
    if task["kind"] == "cues":
        return _cue_worker(task)
    if task["kind"] == "pose":
        return _pose_worker(task)
    raise FeatureError(f"unknown task {task['kind']}")


def _cue_worker(task: dict[str, Any]) -> dict[str, str]:
    missing = [
        condition
        for condition in task["conditions"]
        if any(
            not _cue_ready(
                Path(str(task["stage"])),
                str(task["recording"]),
                str(condition["name"]),
                float(prior),
                str(task["schedule"]),
            )
            for prior in condition["priors"]
        )
    ]
    if not missing:
        return {"recording": str(task["recording"]), "status": "cached"}
    sequence = Path(str(task["sequence_dir"]))
    views = _slice_views(load_views(sequence / "truth" / "poses.csv"), task["frame_limit"])
    if len(views) != int(task["view_count"]):
        raise FeatureError(
            f"{task['recording']} has {len(views)} views, expected {task['view_count']}"
        )
    homographies = load_homographies(sequence / "truth" / "homographies.npz", len(views))
    field = load_field(sequence / "truth" / "field.json")
    camera = COLOR.matrix()
    stored: dict[str, dict[str, Any]] = {}
    depth_valid = 0
    candidates = 0
    for pair_index in range(len(views) - 1):
        previous = views[pair_index]
        current = views[pair_index + 1]
        _require_match_cache(sequence, pair_index)
        matches, _labels, depth_mm, _key = load_labeled_matches(
            sequence,
            homographies,
            field,
            previous.index,
            current.index,
            pair_index,
            float(task["dynamic_px"]),
            float(task["correct_px"]),
            float(task["sensitivity_px"]),
            int(task["border_px"]),
        )
        original = tuple(cast(MatchPair, dict(pair)) for pair in matches)
        points = tuple((float(pair["x_b"]), float(pair["y_b"])) for pair in original)
        eligible = eligible_indexes(
            original, depth_mm, COLOR.width, COLOR.height, float(task["margin_px"])
        )
        truth = truth_relative(previous, current)
        sources = np.array(
            [(float(pair["x_a"]), float(pair["y_a"])) for pair in original], dtype=np.float64
        )
        candidates += len(original)
        depth_valid += _depth_valid_count(original, depth_mm)
        for condition in missing:
            block = stored.setdefault(
                str(condition["name"]),
                {"sources": [], "targets": [], "injected": [], "meta": [], "priors": {}},
            )
            altered, injected, _offsets = _contaminate(
                original,
                points,
                eligible,
                condition,
                f"{task['recording']} pair {pair_index} {condition['name']}",
            )
            if [float(pair["x_a"]) for pair in altered] != [
                float(pair["x_a"]) for pair in original
            ]:
                raise FeatureError(f"{task['recording']} pair {pair_index} changed source order")
            flags = np.zeros(len(original), dtype=np.uint8)
            if injected:
                flags[list(injected)] = 1
            block["sources"].append(sources)
            block["targets"].append(
                np.array(
                    [(float(pair["x_b"]), float(pair["y_b"])) for pair in altered], dtype=np.float64
                )
            )
            block["injected"].append(flags)
            block["meta"].append((pair_index, int(previous.index), int(current.index)))
            for prior in condition["priors"]:
                prior_rows = block["priors"].setdefault(
                    float(prior),
                    {
                        "spatial": [],
                        "deformation": [],
                        "residual": [],
                        "innovation": [],
                        "scorable": [],
                    },
                )
                cues = _pair_cues(
                    altered, depth_mm, truth, float(prior), int(task["field_seed"]), camera
                )
                prior_rows["spatial"].append(_cue_column(cues, "spatial_cue"))
                prior_rows["deformation"].append(_cue_column(cues, "deformation_cue"))
                prior_rows["residual"].append(_cue_column(cues, "residual_only"))
                prior_rows["innovation"].append(_cue_column(cues, "innovation_px"))
                prior_rows["scorable"].append(
                    np.asarray([cue.scorable for cue in cues], dtype=np.uint8)
                )
            if bool(task["verify"]) and pair_index == 0 and condition["name"] == "primary":
                _verify_pair(
                    original, altered, injected, depth_mm, camera, int(task["solver_seed"]), task
                )
        if pair_index % 20 == 0:
            print(f"cues {task['recording']} pair {pair_index}", flush=True)
    for name, block in stored.items():
        predecessors = _predecessors(block["sources"], block["targets"], float(task["link_px"]))
        for prior, rows in block["priors"].items():
            temporal, persistence, counts = causal_tracks(rows["innovation"], predecessors)
            _write_cues(
                Path(str(task["stage"])),
                str(task["recording"]),
                name,
                float(prior),
                str(task["schedule"]),
                block,
                rows,
                predecessors,
                temporal,
                persistence,
                counts,
            )
    population = {
        "schedule": str(task["schedule"]),
        "recording": str(task["recording"]),
        "candidates": candidates,
        "depth_valid": depth_valid,
        "appearance": "absent",
    }
    _write_json(
        Path(str(task["stage"])) / "cues" / str(task["recording"]) / "population.json", population
    )
    return {"recording": str(task["recording"]), "status": "measured"}


def _pose_worker(task: dict[str, Any]) -> dict[str, str]:
    condition = task["condition"]
    pending = [
        method
        for method in task["methods"]
        if not _case_ready(
            Path(str(task["stage"])),
            str(task["recording"]),
            str(condition["name"]),
            float(condition["prior_deg"]),
            str(method["name"]),
            int(task["view_count"]),
            str(task["schedule"]),
        )
    ]
    _write_truth(task)
    if not pending:
        return {"recording": str(task["recording"]), "status": "cached"}
    sequence = Path(str(task["sequence_dir"]))
    views = _slice_views(load_views(sequence / "truth" / "poses.csv"), task["frame_limit"])
    views = views[: int(task["view_count"])]
    homographies = load_homographies(sequence / "truth" / "homographies.npz", len(views))
    field = load_field(sequence / "truth" / "field.json")
    camera = COLOR.matrix()
    weights = _weights(task["historical"])
    tables = _load_condition(
        Path(str(task["stage"])),
        str(task["recording"]),
        str(condition["name"]),
        float(condition["prior_deg"]),
    )
    if len(tables) < len(views) - 1:
        raise FeatureError(f"{task['recording']} {condition['name']} is missing cue rows")
    steps: dict[str, list[RelativeStep]] = {str(method["name"]): [] for method in pending}
    kept_rates: dict[str, list[float]] = {str(method["name"]): [] for method in pending}
    rejected = {str(method["name"]): 0 for method in pending}
    injected_total = {str(method["name"]): 0 for method in pending}
    for pair_index in range(len(views) - 1):
        previous = views[pair_index]
        current = views[pair_index + 1]
        table = tables[pair_index]
        matches, _labels, depth_mm, _key = load_labeled_matches(
            sequence,
            homographies,
            field,
            previous.index,
            current.index,
            pair_index,
            float(task["dynamic_px"]),
            float(task["correct_px"]),
            float(task["sensitivity_px"]),
            int(task["border_px"]),
        )
        original = tuple(cast(MatchPair, dict(pair)) for pair in matches)
        points = tuple((float(pair["x_b"]), float(pair["y_b"])) for pair in original)
        eligible = eligible_indexes(
            original, depth_mm, COLOR.width, COLOR.height, float(task["margin_px"])
        )
        altered, _injected, _offsets = _contaminate(
            original,
            points,
            eligible,
            condition,
            f"{task['recording']} pair {pair_index} {condition['name']}",
        )
        for method in pending:
            name = str(method["name"])
            indexes = _indexes_for(method, table, weights)
            used = original if method["kind"] == "oracle-restore" else altered
            solved = _cached_pose(
                Path(str(task["cache"])),
                str(task["recording"]),
                pair_index,
                used,
                indexes,
                depth_mm,
                camera,
                int(task["solver_seed"]),
                source_frame=_optional_int(task.get("source_frame")),
                source_sha256=_optional_text(task.get("source_sha256")),
            )
            steps[name].append(solved)
            kept_rates[name].append(len(indexes) / max(1, len(original)))
            injected = table.injected.astype(bool) & table.scorable
            injected_total[name] += int(np.count_nonzero(injected))
            keep = np.zeros(len(original), dtype=bool)
            if len(indexes):
                keep[indexes] = True
            rejected[name] += int(np.count_nonzero(injected & ~keep))
    truth = truth_trajectory(views)
    for method in pending:
        name = str(method["name"])
        _write_case(
            task,
            name,
            str(method["role"]),
            steps[name],
            kept_rates[name],
            truth,
            rejected[name],
            injected_total[name],
        )
    print(
        f"pose {task['recording']} {condition['name']} prior {condition['prior_deg']} "
        f"methods={len(pending)}",
        flush=True,
    )
    return {"recording": str(task["recording"]), "status": "measured"}


def _indexes_for(
    method: dict[str, Any],
    table: PairTable,
    weights: ReliabilityWeights,
) -> np.ndarray:
    kind = str(method["kind"])
    count = table.candidates
    if kind in ("unfiltered", "oracle-restore"):
        return np.arange(count, dtype=np.int64)
    if kind == "oracle-remove":
        return np.flatnonzero(~table.injected.astype(bool)).astype(np.int64)
    if kind == "threshold":
        scores = historical_scores(table.spatial, table.deformation, weights)
        return threshold_kept(scores, table.scorable, float(method["threshold"]))
    policy = _policy_from(method["policy"])
    scores = fuse_scores(
        table.spatial,
        table.deformation,
        table.temporal,
        table.persistence,
        table.residual_only,
        policy,
    )
    if kind == "policy":
        return select_kept(scores, table.scorable, policy.threshold, policy.retain)
    kept = select_kept(scores, table.scorable, policy.threshold, policy.retain)
    budget = scorable_budget(kept, table.scorable)
    if kind == "residual-matched":
        return matched_rank_kept(table.residual_only, table.scorable, budget)
    if kind == "random":
        return matched_random_kept(
            table.scorable,
            budget,
            int(method["seed"]),
            table.source_index,
            table.target_index,
        )
    raise FeatureError(f"unknown method {kind}")


def _optional_int(value: object) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    return None


def _optional_text(value: object) -> str | None:
    if isinstance(value, str) and value:
        return value
    return None


def _cached_pose(
    cache: Path,
    recording: str,
    pair_index: int,
    matches: tuple[MatchPair, ...],
    indexes: np.ndarray,
    depth_mm: np.ndarray,
    camera: np.ndarray,
    seed: int,
    *,
    source_frame: int | None = None,
    source_sha256: str | None = None,
) -> RelativeStep:
    chosen = np.asarray(indexes, dtype=np.int64)
    digest = hashlib.sha256()
    digest.update(recording.encode())
    digest.update(str(pair_index).encode())
    digest.update(str(seed).encode())
    digest.update(cv2.__version__.encode())
    digest.update(chosen.tobytes())
    if len(chosen):
        coords = np.array(
            [
                (
                    float(matches[int(index)]["x_a"]),
                    float(matches[int(index)]["y_a"]),
                    float(matches[int(index)]["x_b"]),
                    float(matches[int(index)]["y_b"]),
                )
                for index in chosen
            ],
            dtype=np.float64,
        )
        digest.update(coords.tobytes())
    if source_sha256:
        digest.update(b"|")
        digest.update(str(source_frame).encode())
        digest.update(b"|")
        digest.update(source_sha256.encode())
    path = cache / f"{digest.hexdigest()}.npz"
    if path.is_file():
        with np.load(path) as archive:
            if int(archive["ok"]) == 0:
                return RelativeStep(False, None, None)
            return RelativeStep(
                True, np.asarray(archive["rotation"]), np.asarray(archive["translation"])
            )
    if len(chosen) < 6:
        solved = RelativeStep(False, None, None)
    else:
        subset = tuple(matches[int(index)] for index in chosen)
        cv2.setRNGSeed(seed)
        pose = estimate_pose(subset, depth_mm, camera)
        if pose.ok and pose.rotation is not None and pose.translation is not None:
            solved = RelativeStep(True, np.asarray(pose.rotation), np.asarray(pose.translation))
        else:
            solved = RelativeStep(False, None, None)
    temporary = path.with_name(f".{path.stem}.{os.getpid()}.npz")
    if solved.ok and solved.rotation is not None and solved.translation is not None:
        np.savez(temporary, ok=np.int8(1), rotation=solved.rotation, translation=solved.translation)
    else:
        np.savez(temporary, ok=np.int8(0), rotation=np.eye(3), translation=np.zeros(3))
    temporary.replace(path)
    return solved


def _write_case(
    task: dict[str, Any],
    method: str,
    role: str,
    steps: Sequence[RelativeStep],
    kept: Sequence[float],
    truth: tuple[Any, ...],
    injected_rejected: int,
    injected_scorable: int,
) -> None:
    condition = task["condition"]
    accumulated = accumulate(list(steps))
    positions, angles = continuous_errors(accumulated, truth)
    terminal_position, terminal_angle = terminal_errors(accumulated, truth)
    complete = completed(accumulated, len(truth))
    position = position_rmse(positions)
    orientation = orientation_rms(angles)
    payload = {
        "schedule": str(task["schedule"]),
        "recording": str(task["recording"]),
        "condition": str(condition["name"]),
        "prior_deg": float(condition["prior_deg"]),
        "method": method,
        "role": role,
        "view_count": int(task["view_count"]),
        "complete": "yes" if complete else "no",
        "position_rmse_m": position,
        "orientation_rms_deg": orientation,
        "terminal_position_m": terminal_position,
        "terminal_orientation_deg": terminal_angle,
        "path_length_m": traveled_distance_m(accumulated),
        "kept_fraction": float(np.mean(kept)) if kept else 0.0,
        "objective": objective_or_penalty(position, orientation, terminal_position, complete),
        "injected_scorable": injected_scorable,
        "injected_rejected": injected_rejected,
        "frames": _frames(accumulated, truth, kept),
    }
    path = _case_path(
        Path(str(task["stage"])),
        str(task["recording"]),
        str(condition["name"]),
        float(condition["prior_deg"]),
        method,
        int(task["view_count"]),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_json(path, payload)


def _write_truth(task: dict[str, Any]) -> None:
    path = (
        Path(str(task["stage"]))
        / "poses"
        / str(task["recording"])
        / "ground-truth"
        / f"n{int(task['view_count'])}.json"
    )
    if path.is_file():
        return
    sequence = Path(str(task["sequence_dir"]))
    views = _slice_views(load_views(sequence / "truth" / "poses.csv"), task["frame_limit"])
    views = views[: int(task["view_count"])]
    truth = truth_trajectory(views)
    payload = {
        "schedule": str(task["schedule"]),
        "recording": str(task["recording"]),
        "condition": "reference",
        "prior_deg": 0.0,
        "method": "ground-truth",
        "role": "reference",
        "view_count": int(task["view_count"]),
        "complete": "yes",
        "position_rmse_m": 0.0,
        "orientation_rms_deg": 0.0,
        "terminal_position_m": 0.0,
        "terminal_orientation_deg": 0.0,
        "path_length_m": traveled_distance_m(truth),
        "kept_fraction": 1.0,
        "objective": 0.0,
        "injected_scorable": 0,
        "injected_rejected": 0,
        "frames": _frames(truth, truth, [1.0 for _frame in truth[1:]]),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_json(path, payload)


def _frames(
    estimate: Sequence[Any], truth: Sequence[Any], kept: Sequence[float]
) -> list[dict[str, Any]]:
    rows = []
    for frame, truth_frame in zip(estimate, truth, strict=True):
        position = None
        angle = None
        if (
            frame.index
            and frame.reached
            and frame.center is not None
            and truth_frame.center is not None
            and frame.rotation is not None
            and truth_frame.rotation is not None
        ):
            position = float(np.linalg.norm(frame.center - truth_frame.center))
            angle = rotation_angle_deg(frame.rotation @ truth_frame.rotation.T)
        center = frame.center
        rate = (
            None
            if frame.index == 0 or frame.index - 1 >= len(kept)
            else float(kept[frame.index - 1])
        )
        rows.append(
            {
                "frame": int(frame.index),
                "reached": "yes" if frame.reached else "no",
                "x_m": None if center is None else float(center[0]),
                "y_m": None if center is None else float(center[1]),
                "z_m": None if center is None else float(center[2]),
                "position_error_m": 0.0 if frame.index == 0 else position,
                "orientation_error_deg": 0.0 if frame.index == 0 else angle,
                "kept_fraction": rate,
            }
        )
    return rows


def _verify_pair(
    original: tuple[MatchPair, ...],
    altered: tuple[MatchPair, ...],
    injected: tuple[int, ...],
    depth_mm: np.ndarray,
    camera: np.ndarray,
    seed: int,
    task: dict[str, Any],
) -> None:
    restored = restore_targets(altered, original, injected)
    cv2.setRNGSeed(seed)
    baseline = estimate_pose(original, depth_mm, camera)
    cv2.setRNGSeed(seed)
    again = estimate_pose(restored, depth_mm, camera)
    if baseline.ok != again.ok:
        raise FeatureError(f"{task['recording']} restoration changed pose availability")
    if baseline.ok and again.ok:
        if (
            baseline.rotation is None
            or again.rotation is None
            or baseline.translation is None
            or again.translation is None
        ):
            raise FeatureError(f"{task['recording']} restoration returned an empty pose")
        rotation_gap = float(np.max(np.abs(baseline.rotation - again.rotation)))
        translation_gap = float(np.max(np.abs(baseline.translation - again.translation)))
        if rotation_gap > 1e-8 or translation_gap > 1e-8:
            raise FeatureError(
                f"{task['recording']} restoration changed the pose "
                f"by {rotation_gap} and {translation_gap}"
            )
    zero = Policy("zero-check", 0.0, 0.0, 0.0, 0.0, 0.0, 0.70, 0.90, "control")
    cues = match_cues(original, depth_mm, None, camera)
    if cues:
        scores = fuse_scores(
            _cue_column(cues, "spatial_cue"),
            _cue_column(cues, "deformation_cue"),
            np.ones(len(cues)),
            np.ones(len(cues)),
            _cue_column(cues, "residual_only"),
            zero,
        )
        expected = 1.0 / (1.0 + math.exp(-BASELINE))
        if not np.allclose(scores, expected):
            raise FeatureError(f"{task['recording']} zero weights changed the neutral score")
    payload = {
        "schedule": str(task["schedule"]),
        "recording": str(task["recording"]),
        "restoration": "matched",
    }
    path = Path(str(task["stage"])) / "checks" / f"{task['recording']}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_json(path, payload)


def _write_cues(
    stage: Path,
    recording: str,
    condition: str,
    prior: float,
    schedule: str,
    block: dict[str, Any],
    rows: dict[str, list[np.ndarray]],
    predecessors: list[np.ndarray],
    temporal: list[np.ndarray],
    persistence: list[np.ndarray],
    counts: list[np.ndarray],
) -> None:
    path = _cue_path(stage, recording, condition, prior)
    path.parent.mkdir(parents=True, exist_ok=True)
    count, spatial = _pack(rows["spatial"], np.nan, np.float64)
    _count, deformation = _pack(rows["deformation"], np.nan, np.float64)
    _count, residual = _pack(rows["residual"], np.nan, np.float64)
    _count, innovation = _pack(rows["innovation"], np.nan, np.float64)
    _count, scorable = _pack(rows["scorable"], 0, np.uint8)
    _count, injected = _pack(block["injected"], 0, np.uint8)
    _count, predecessor = _pack(predecessors, -1, np.int64)
    _count, time_cue = _pack(temporal, 1.0, np.float64)
    _count, persist = _pack(persistence, 1.0, np.float64)
    _count, history = _pack(counts, 0.0, np.float64)
    meta = np.asarray(block["meta"], dtype=np.int32)
    temporary = path.with_name(f".{path.stem}.{os.getpid()}.npz")
    np.savez_compressed(
        temporary,
        count=count,
        spatial=spatial,
        deformation=deformation,
        residual_only=residual,
        innovation=innovation,
        scorable=scorable,
        injected=injected,
        predecessor=predecessor,
        temporal=time_cue,
        persistence=persist,
        history_count=history,
        meta=meta,
    )
    temporary.replace(path)
    _write_json(
        path.with_suffix(".json"),
        {
            "schedule": schedule,
            "status": "complete",
            "pairs": int(len(count)),
            "digest": file_digest(path),
        },
    )


def _load_condition(stage: Path, recording: str, condition: str, prior: float) -> list[PairTable]:
    path = _cue_path(stage, recording, condition, prior)
    with np.load(path) as archive:
        count = np.asarray(archive["count"], dtype=np.int32)
        meta = np.asarray(archive["meta"], dtype=np.int32)
        columns = {
            name: np.asarray(archive[name])
            for name in (
                "spatial",
                "deformation",
                "temporal",
                "persistence",
                "residual_only",
                "innovation",
                "scorable",
                "injected",
                "predecessor",
                "history_count",
            )
        }
    tables: list[PairTable] = []
    for index, width in enumerate(count):
        limit = int(width)
        tables.append(
            PairTable(
                recording,
                condition,
                prior,
                int(meta[index, 0]),
                int(meta[index, 1]),
                int(meta[index, 2]),
                columns["spatial"][index, :limit].astype(np.float64),
                columns["deformation"][index, :limit].astype(np.float64),
                columns["temporal"][index, :limit].astype(np.float64),
                columns["persistence"][index, :limit].astype(np.float64),
                columns["residual_only"][index, :limit].astype(np.float64),
                columns["innovation"][index, :limit].astype(np.float64),
                columns["scorable"][index, :limit].astype(bool),
                columns["injected"][index, :limit].astype(bool),
                columns["predecessor"][index, :limit].astype(np.int64),
                columns["history_count"][index, :limit].astype(np.float64),
            )
        )
    return tables


def _kept(policy: Policy, table: PairTable) -> np.ndarray:
    scores = fuse_scores(
        table.spatial,
        table.deformation,
        table.temporal,
        table.persistence,
        table.residual_only,
        policy,
    )
    return select_kept(scores, table.scorable, policy.threshold, policy.retain)


def _rejection(policy: Policy, tables: Sequence[PairTable]) -> float:
    rejected = 0
    total = 0
    for table in tables:
        kept = np.zeros(table.candidates, dtype=bool)
        chosen = _kept(policy, table)
        if len(chosen):
            kept[chosen] = True
        injected = table.injected & table.scorable
        total += int(np.count_nonzero(injected))
        rejected += int(np.count_nonzero(injected & ~kept))
    if total == 0:
        raise FeatureError("primary contamination has no scorable injected match")
    return rejected / total


def _retention(policy: Policy, tables: Sequence[PairTable]) -> float:
    kept_count = 0
    total = 0
    for table in tables:
        chosen = _kept(policy, table)
        total += int(np.count_nonzero(table.scorable))
        if len(chosen):
            kept_count += int(np.count_nonzero(table.scorable[chosen]))
    if total == 0:
        raise FeatureError("clean cues have no scorable match")
    return kept_count / total


def _flags(tables: Sequence[PairTable]) -> dict[str, float | bool]:
    flags = cue_search_flags(
        [table.temporal for table in tables],
        [table.persistence for table in tables],
        [table.history_count for table in tables],
        [table.scorable for table in tables],
    )
    scorable = (
        np.concatenate([table.scorable for table in tables]) if tables else np.zeros(0, dtype=bool)
    )
    linked = 0
    scored = int(np.count_nonzero(scorable))
    neutral = 0
    for table in tables:
        mask = table.scorable
        linked += int(np.count_nonzero(mask & (table.predecessor >= 0)))
        neutral += int(np.count_nonzero(mask & (table.history_count < 2)))
    flags["link_rate"] = 0.0 if scored == 0 else linked / scored
    flags["temporal_neutral_fraction"] = 0.0 if scored == 0 else neutral / scored
    for name, column in (
        ("spatial", "spatial"),
        ("deformation", "deformation"),
        ("temporal", "temporal"),
        ("persistence", "persistence"),
        ("residual_only", "residual_only"),
        ("history_count", "history_count"),
    ):
        values = [
            getattr(table, column)[table.scorable] for table in tables if np.any(table.scorable)
        ]
        summary = quantile_summary(np.concatenate(values) if values else np.zeros(0))
        for key, value in summary.items():
            flags[f"{name}_{key}"] = value
    flags["depth_searched"] = False
    flags["appearance_searched"] = False
    return flags


def _candidate_policies(
    profile: dict[str, Any],
    seed: int,
    flags: dict[str, float | bool],
) -> tuple[Policy, ...]:
    temporal = bool(flags["search_temporal"])
    persistence = bool(flags["search_persistence"])
    return (
        *control_policies(search_temporal=temporal, search_persistence=persistence),
        *sobol_policies(
            int(profile["sobol_count"]),
            seed,
            search_temporal=temporal,
            search_persistence=persistence,
        ),
    )


def _merge_tables(stage: Path) -> None:
    cases: list[dict[str, str]] = []
    frames: list[dict[str, str]] = []
    for path in sorted(stage.glob("poses/**/*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if "frames" not in payload:
            continue
        cases.append({field: _cell(payload.get(field)) for field in CASE_FIELDS})
        for frame in payload["frames"]:
            row = {field: _cell(payload.get(field)) for field in CASE_FIELDS if field in payload}
            row.update(
                {
                    "view_count": _cell(payload.get("view_count")),
                    "method": _cell(payload.get("method")),
                    "condition": _cell(payload.get("condition")),
                    "prior_deg": _cell(payload.get("prior_deg")),
                    "recording": _cell(payload.get("recording")),
                }
            )
            for field in FRAME_FIELDS:
                if field in frame:
                    row[field] = _cell(frame[field])
            frames.append({field: row.get(field, "") for field in FRAME_FIELDS})
    _write_csv(stage / "cases.csv", CASE_FIELDS, cases)
    _write_csv(stage / "frames.csv", FRAME_FIELDS, frames)


def _write_report(stage: Path, decision: dict[str, Any], schedule: str, profile_name: str) -> None:
    view_count = int(decision["view_count"])
    policy = _policy_from(decision["policy"])
    recordings = [str(recording) for recording in decision["recordings"]]
    lines = [
        "# Joint weight search",
        "",
        f"Profile `{profile_name}` schedule `{schedule[:12]}`.",
        "",
        decision["idealized_prior"],
        "",
        "## Status",
        "",
        f"- Pipeline: completed for profile `{profile_name}`.",
        (
            "- This profile is a pipeline check and is not the reported result."
            if profile_name != "full"
            else "- This profile is the reported result."
        ),
        f"- Decision status: `{decision['status']}`.",
        f"- Operating policy: `{decision['operating_policy_id']}`.",
        f"- Searched policy: `{decision['searched_policy_id']}`.",
        "",
        "## Cues",
        "",
        _cue_paragraph(decision["flags"]),
        "",
        f"Generated {decision['generated']} policies and kept "
        f"{decision['unique']} unique training selections.",
        "",
        "## Selected weights",
        "",
        _policy_paragraph(policy),
        "",
        "The keep rule ranks scorable matches and then drops any ranked match "
        "below the score threshold. Unscorable matches stay.",
        "",
        "## Full-path primary condition",
        "",
        "The primary condition is clustered coherent contamination of 65 percent "
        "at 3 px, injection seed 11, and the idealized 0 degree prior.",
        "",
        _metric_table(
            stage,
            recordings,
            "primary",
            0.0,
            view_count,
            ["unfiltered", policy.policy_id, "existing-score-0.70"],
        ),
        "",
        "## Clean guardrails",
        "",
        _guardrail_paragraph(stage, recordings, view_count, policy.policy_id),
        "",
        "## Engineering target",
        "",
        _engineering_paragraph(stage, recordings, view_count, policy.policy_id, decision),
        "",
        "## Temporal ablation",
        "",
        _comparison_paragraph(stage, recordings, view_count, policy),
        "",
        "## Grouped folds",
        "",
        _fold_paragraph(decision),
        "",
        "## Stress and contrasts",
        "",
        _stress_paragraph(stage, recordings, view_count, policy.policy_id),
        "",
        "## Controls",
        "",
        "- Unfiltered keeps every candidate.",
        "- `existing-score-0.70` is the published two-frame score at 0.70, "
        "with the time term held neutral.",
        "- Residual-matched and three random seeds keep the same scorable count "
        "as the searched policy.",
        "- Oracle-remove and oracle-restore read the injection labels and are diagnostic.",
        "",
        "## Rerun",
        "",
        "```",
        "python -m scripts.analysis.rgbd.reliability.joint_search --profile full",
        "python -m scripts.plot.reliability_joint_search --stage "
        "out/analysis/rgbd/reliability/joint_search/joint-" + schedule[:12] + "/full",
        "```",
        "",
    ]
    (stage / "report.md").write_text("\n".join(lines), encoding="utf-8")
    (stage / "commands.txt").write_text(
        "\n".join(
            [
                "python -m scripts.analysis.rgbd.reliability.joint_search --profile full",
                "python -m scripts.plot.reliability_joint_search --stage "
                + f"out/analysis/rgbd/reliability/joint_search/joint-{schedule[:12]}/full",
                "",
            ]
        ),
        encoding="utf-8",
    )


def _cue_paragraph(flags: dict[str, Any]) -> str:
    temporal = "searched" if flags["search_temporal"] else "not searched"
    persistence = "searched" if flags["search_persistence"] else "not searched"
    neutral = float(flags["temporal_neutral_fraction"])
    active = float(flags["temporal_active_fraction"])
    spread = float(flags["persistence_median_within_frame_std"])
    link_rate = float(flags["link_rate"])
    return (
        "Spatial and deformation are searched. Residual is searched on the "
        "existing residual-only scale. "
        f"Temporal is {temporal}; its neutral fraction on scorable clean matches is "
        f"{neutral:.4f} and its active fraction is {active:.4f}. "
        f"Persistence is {persistence}; the median within-frame standard deviation "
        f"is {spread:.4f}. The clean scorable link rate is {link_rate:.4f}. "
        "Depth and appearance are not searched: appearance is absent, and depth "
        "does not vary inside the scorable population."
    )


def _policy_paragraph(policy: Policy) -> str:
    return (
        f"`{policy.policy_id}` from `{policy.origin}` uses spatial {policy.spatial:.6g}, "
        f"deformation {policy.deformation:.6g}, temporal {policy.temporal:.6g}, "
        f"persistence {policy.persistence:.6g}, residual {policy.residual:.6g}, "
        f"threshold {policy.threshold:.2f}, and retain {policy.retain:.2f}. "
        f"The baseline stays {BASELINE}."
    )


def _metric_table(
    stage: Path,
    recordings: Sequence[str],
    condition: str,
    prior: float,
    view_count: int,
    methods: Sequence[str],
) -> str:
    header = (
        "| recording | method | complete | position RMSE mm | "
        "orientation RMS deg | endpoint mm | objective |"
    )
    rule = "| --- | --- | --- | ---: | ---: | ---: | ---: |"
    rows = [header, rule]
    for recording in recordings:
        for method in methods:
            path = _case_path(stage, recording, condition, prior, method, view_count)
            if not path.is_file():
                continue
            metrics = _case_metrics(stage, recording, condition, prior, view_count, method)
            rows.append(
                "| "
                + " | ".join(
                    [
                        recording,
                        method,
                        str(metrics["complete"]),
                        _milli(metrics["position_rmse_m"]),
                        _number(metrics["orientation_rms_deg"]),
                        _milli(metrics["terminal_position_m"]),
                        _number(metrics["objective"]),
                    ]
                )
                + " |"
            )
    return "\n".join(rows)


def _guardrail_paragraph(
    stage: Path, recordings: Sequence[str], view_count: int, method: str
) -> str:
    rows = [
        "| recording | passed | clean position extra mm | clean orientation extra deg |",
        "| --- | --- | ---: | ---: |",
    ]
    for recording in recordings:
        filtered = _case_metrics(stage, recording, "clean", 0.0, view_count, method)
        reference = _case_metrics(stage, recording, "clean", 0.0, view_count, "unfiltered")
        passed = _guard_pair(stage, recording, view_count, method)
        position = _delta(filtered["position_rmse_m"], reference["position_rmse_m"]) * 1000.0
        orientation = _delta(filtered["orientation_rms_deg"], reference["orientation_rms_deg"])
        rows.append(
            f"| {recording} | {'yes' if passed else 'no'} | {position:.4f} | {orientation:.4f} |"
        )
    return "\n".join(rows)


def _engineering_paragraph(
    stage: Path,
    recordings: Sequence[str],
    view_count: int,
    method: str,
    decision: dict[str, Any],
) -> str:
    del stage, recordings, view_count, method
    lines = [
        "The target asks for an 80 percent lower position RMSE than unfiltered, "
        "position RMSE at most 5 mm, orientation RMS at most 0.1 deg, and "
        "endpoint error at most 5 mm on every recording.",
        "",
    ]
    for row in decision["engineering"]:
        reduction = _reduction(row["position_rmse_m"], row["reference_position_rmse_m"])
        lines.append(
            f"- `{row['recording']}`: {'passed' if row['passed'] else 'failed'}, "
            f"position reduction {reduction}, filtered {_milli(row['position_rmse_m'])} mm versus "
            f"unfiltered {_milli(row['reference_position_rmse_m'])} mm."
        )
    lines.append("")
    if decision["engineering_passed"]:
        lines.append("The operating policy is the searched policy.")
    else:
        lines.append(
            f"The operating policy is `{decision['operating_policy_id']}`. "
            "A finite search that misses the guardrail or the engineering target "
            "does not show that every weight is impossible."
        )
    return "\n".join(lines)


def _comparison_paragraph(
    stage: Path, recordings: Sequence[str], view_count: int, policy: Policy
) -> str:
    methods = [
        policy.policy_id,
        f"{policy.policy_id}__temporal0",
        f"{policy.policy_id}__residual-matched",
        *[f"{policy.policy_id}__random-{seed}" for seed in (11, 22, 33)],
        "oracle-remove",
        "oracle-restore",
    ]
    present = [
        method
        for method in methods
        if _case_path(stage, recordings[0], "primary", 0.0, method, view_count).is_file()
    ]
    if not present:
        return "Comparison poses are not in this profile."
    return _metric_table(stage, recordings, "primary", 0.0, view_count, present)


def _fold_paragraph(decision: dict[str, Any]) -> str:
    lines = [
        "Holdout folds select only on their training recordings. The development "
        "row repeats the procedure on all development recordings and is the "
        "policy that is stress-tested.",
        "",
        "| fold | train | test | selected | eligible | unique | temporal | persistence |",
        "| --- | --- | --- | --- | --- | ---: | --- | --- |",
    ]
    for fold in decision["folds"]:
        flags = fold["flags"]
        lines.append(
            "| "
            + " | ".join(
                [
                    str(fold["name"]),
                    ",".join(fold["train"]),
                    ",".join(fold["test"]) if fold["test"] else "-",
                    str(fold["selected"]),
                    "yes" if fold["eligible"] else "no",
                    str(fold["unique"]),
                    "yes" if flags["search_temporal"] else "no",
                    "yes" if flags["search_persistence"] else "no",
                ]
            )
            + " |"
        )
    return "\n".join(lines)


def _stress_paragraph(stage: Path, recordings: Sequence[str], view_count: int, method: str) -> str:
    rows = []
    for path in sorted(stage.glob("poses/**/*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("method") not in {method, "unfiltered"}:
            continue
        if int(payload.get("view_count", 0)) != view_count:
            continue
        if (
            payload.get("condition") in {"primary", "clean", "reference"}
            and float(payload.get("prior_deg", 0)) == 0
        ):
            continue
        rows.append(payload)
    if not rows:
        return "Stress poses are not in this profile."
    lines = [
        "Exact-prior recovery is the primary 0 degree table above. The rows here "
        "are previously observed offsets, the reserved seed 33, or a 0.5 and 1 "
        "degree prior error. They did not retune the weights.",
        "",
        "| recording | condition | prior | method | complete | "
        "position RMSE mm | orientation RMS deg | endpoint mm |",
        "| --- | --- | ---: | --- | --- | ---: | ---: | ---: |",
    ]
    for payload in rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(payload["recording"]),
                    str(payload["condition"]),
                    f"{float(payload['prior_deg']):.1f}",
                    str(payload["method"]),
                    str(payload["complete"]),
                    _milli(payload["position_rmse_m"]),
                    _number(payload["orientation_rms_deg"]),
                    _milli(payload["terminal_position_m"]),
                ]
            )
            + " |"
        )
    return "\n".join(lines)


def _print_cost(
    name: str, profile: dict[str, Any], loop: dict[str, Any], config: dict[str, Any]
) -> None:
    views = route_views(loop, str(config["route"]), profile["frame_limit"])
    pairs = len(views) - 1
    recordings = len(profile["recordings"])
    print(
        f"profile={name} recordings={recordings} pairs={pairs} sobol={profile['sobol_count']} "
        f"shortlist={profile['shortlist']} finalists={profile['finalists']} "
        f"short_steps={profile['short_steps']} stress={profile['run_stress']}",
        flush=True,
    )


def _sources(
    args: argparse.Namespace,
    loop: dict[str, Any],
    profile: dict[str, Any],
    dry_run: bool,
) -> list[dict[str, object]]:
    override = getattr(args, "source_override", None)
    if isinstance(override, dict) and override.get("mode") == "source-frames":
        extract = getattr(args, "extract_root", None)
        root = Path(extract) if extract else repo_root() / "out" / "extract"
        return resolve_execution_sources(list(override["sources"]), root)
    root = repo_root()
    manifest = root / "data/experiments/sources.csv"
    rows = assigned_loop_sources(
        loop,
        manifest,
        root / "out/extract",
        root / "data",
        "development",
        None,
        dry_run,
    )
    wanted = [str(item) for item in profile["recordings"]]
    selected = [row for row in rows if str(row["recording"]) in set(wanted)]
    order = {recording: index for index, recording in enumerate(wanted)}
    selected.sort(key=lambda row: order[str(row["recording"])])
    if [str(row["recording"]) for row in selected] != wanted and not dry_run:
        raise FeatureError("a requested development recording is missing")
    return selected


def _print_sources(
    args: argparse.Namespace, loop: dict[str, Any], config: dict[str, Any], profiles: list[str]
) -> None:
    for name in profiles:
        profile = _object(_object(config["profiles"])[name])
        for row in _sources(args, loop, profile, True):
            print(
                f"source recording={row['recording']} frame={row['frame']} sha256={row['sha256']}",
                flush=True,
            )


def _sequence_directory(
    loop: dict[str, Any],
    config: dict[str, Any],
    source: dict[str, object],
    args: argparse.Namespace,
) -> str:
    root = repo_root()
    simulation = (
        _resolve(args.simulation_root)
        if args.simulation_root
        else root / "out/simulation/rgbd/reliability_loop"
    )
    views = route_views(loop, str(config["route"]), None)
    frame = source["frame"]
    if isinstance(frame, bool) or not isinstance(frame, int):
        raise FeatureError("source frame must be an integer")
    readable = (
        f"{source['recording']}_f{frame:06d}_{config['route']}_"
        f"{config['wind']}_s{int(config['field_seed'])}_n{len(views)}"
    )
    return str(
        prepared_sequence_directory(
            loop,
            simulation,
            source,
            str(config["route"]),
            str(config["wind"]),
            int(config["field_seed"]),
            views,
            readable,
        )
    )


def _folds(recordings: Sequence[str]) -> list[dict[str, Any]]:
    folds: list[dict[str, Any]] = []
    if len(recordings) > 1:
        for held in recordings:
            train = [recording for recording in recordings if recording != held]
            folds.append({"name": f"holdout-{held}", "train": train, "test": [held]})
    folds.append({"name": "development", "train": list(recordings), "test": []})
    return folds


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


def _pair_cues(
    matches: tuple[MatchPair, ...],
    depth_mm: np.ndarray,
    truth: RelativeStep,
    prior_deg: float,
    field_seed: int,
    camera: np.ndarray,
) -> tuple[Any, ...]:
    if truth.rotation is None or truth.translation is None:
        raise FeatureError("the route is missing a relative pose")
    rotation, translation = center_preserving_prior(
        truth.rotation,
        truth.translation,
        prior_deg,
        bias_axis(field_seed, prior_deg),
    )
    return match_cues(matches, depth_mm, PredictedMotion(rotation, translation), camera)


def _predecessors(
    sources: list[np.ndarray], targets: list[np.ndarray], radius: float
) -> list[np.ndarray]:
    rows = [np.full(len(sources[0]), -1, dtype=np.int64)] if sources else []
    for index in range(1, len(sources)):
        rows.append(link_predecessors(targets[index - 1], sources[index], radius))
    return rows


def _cue_column(cues: Sequence[Any], name: str) -> np.ndarray:
    values = np.full(len(cues), np.nan, dtype=np.float64)
    for cue in cues:
        value = getattr(cue, name)
        if value is not None:
            values[int(cue.index)] = float(value)
    return values


def _depth_valid_count(matches: tuple[MatchPair, ...], depth_mm: np.ndarray) -> int:
    from channels.rgbd.pose.pnp import DEPTH_UNIT_M, MIN_DEPTH_M, bilinear_depth

    if not matches:
        return 0
    source = np.array(
        [(float(pair["x_a"]), float(pair["y_a"])) for pair in matches], dtype=np.float64
    )
    depth = bilinear_depth(np.asarray(depth_mm, dtype=np.float64) * DEPTH_UNIT_M, source)
    return int(np.count_nonzero(np.isfinite(depth) & (depth > MIN_DEPTH_M)))


def _pack(rows: list[np.ndarray], fill: float, dtype: Any) -> tuple[np.ndarray, np.ndarray]:
    count = np.asarray([len(row) for row in rows], dtype=np.int32)
    width = 0 if len(count) == 0 else int(count.max())
    packed = np.full((len(rows), width), fill, dtype=dtype)
    for index, row in enumerate(rows):
        packed[index, : len(row)] = np.asarray(row, dtype=dtype)
    return count, packed


def _digest_indexes(groups: Sequence[np.ndarray]) -> str:
    digest = hashlib.sha256()
    digest.update(np.int64(len(groups)).tobytes())
    for indexes in groups:
        array = np.asarray(indexes, dtype=np.int64)
        digest.update(np.int64(len(array)).tobytes())
        digest.update(array.tobytes())
    return digest.hexdigest()


def _method(
    name: str,
    kind: str,
    role: str,
    policy: Policy | None = None,
    *,
    threshold: float | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {"name": name, "kind": kind, "role": role}
    if policy is not None:
        payload["policy"] = policy.as_dict()
    if threshold is not None:
        payload["threshold"] = threshold
    if seed is not None:
        payload["seed"] = seed
    return payload


def _policy_methods(policies: Sequence[Policy]) -> list[dict[str, Any]]:
    return [_method(policy.policy_id, "policy", "searched", policy) for policy in policies]


def _zero_temporal(policy: Policy) -> Policy:
    return Policy(
        policy.policy_id,
        policy.spatial,
        policy.deformation,
        0.0,
        policy.persistence,
        policy.residual,
        policy.threshold,
        policy.retain,
        policy.origin,
    )


def _policy_from(document: dict[str, Any]) -> Policy:
    return Policy(
        str(document["policy_id"]),
        float(document["spatial"]),
        float(document["deformation"]),
        float(document["temporal"]),
        float(document["persistence"]),
        float(document["residual"]),
        float(document["threshold"]),
        float(document["retain"]),
        str(document["origin"]),
    )


def _weights(document: dict[str, float]) -> ReliabilityWeights:
    return ReliabilityWeights(
        spatial=float(document["spatial"]),
        deformation=float(document["deformation"]),
        temporal=float(document["temporal"]),
        persistence=float(document["persistence"]),
        depth=float(document["depth"]),
        appearance=float(document["appearance"]),
        baseline=float(document["baseline"]),
    )


def _historical_document(path: Path) -> dict[str, float]:
    weights = load_weight_artifact(path).weights
    return {
        "spatial": weights.spatial,
        "deformation": weights.deformation,
        "temporal": weights.temporal,
        "persistence": weights.persistence,
        "depth": weights.depth,
        "appearance": weights.appearance,
        "baseline": weights.baseline,
    }


def _with_prior(condition: dict[str, Any], prior: float) -> dict[str, Any]:
    payload = dict(condition)
    payload["prior_deg"] = prior
    return payload


def _stress_entry(condition: dict[str, Any]) -> dict[str, Any]:
    payload = dict(condition)
    payload["prior_deg"] = float(condition["prior_deg"])
    return payload


def _metric_rows(
    stage: Path,
    recordings: Sequence[str],
    condition: str,
    prior: float,
    view_count: int,
    method: str,
) -> list[dict[str, Any]]:
    return [
        _case_metrics(stage, recording, condition, prior, view_count, method)
        for recording in recordings
    ]


def _case_metrics(
    stage: Path,
    recording: str,
    condition: str,
    prior: float,
    view_count: int,
    method: str,
) -> dict[str, Any]:
    path = _case_path(stage, recording, condition, prior, method, view_count)
    if not path.is_file():
        raise FeatureError(f"missing pose result {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload.pop("frames", None)
    return payload


def _case_ready(
    stage: Path,
    recording: str,
    condition: str,
    prior: float,
    method: str,
    view_count: int,
    schedule: str,
) -> bool:
    path = _case_path(stage, recording, condition, prior, method, view_count)
    return path.is_file() and _saved_schedule(path) == schedule


def _cue_ready(stage: Path, recording: str, condition: str, prior: float, schedule: str) -> bool:
    path = _cue_path(stage, recording, condition, prior)
    marker = path.with_suffix(".json")
    return path.is_file() and marker.is_file() and _saved_schedule(marker) == schedule


def _case_path(
    stage: Path,
    recording: str,
    condition: str,
    prior: float,
    method: str,
    view_count: int,
) -> Path:
    return (
        stage
        / "poses"
        / recording
        / condition
        / f"prior_{prior:.1f}"
        / method
        / f"n{view_count}.json"
    )


def _cue_path(stage: Path, recording: str, condition: str, prior: float) -> Path:
    return stage / "cues" / recording / condition / f"prior_{prior:.1f}.npz"


def _saved_schedule(path: Path) -> str:
    if path.suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        schedule = payload.get("schedule")
        return str(schedule) if isinstance(schedule, str) else ""
    return ""


def _view_count(loop: dict[str, Any], config: dict[str, Any], profile: dict[str, Any]) -> int:
    return len(route_views(loop, str(config["route"]), profile["frame_limit"]))


def _slice_views(views: tuple[Any, ...], frame_limit: int | None) -> tuple[Any, ...]:
    if frame_limit is None:
        return views
    return views[: int(frame_limit)]


def _require_match_cache(sequence: Path, pair_index: int) -> None:
    path = sequence / "cache" / "matches" / f"pair_{pair_index:04d}.npz"
    if not path.is_file():
        raise FeatureError(f"missing match cache {path}")


def _validate(config: dict[str, Any], *, allow_recording_override: bool = False) -> None:
    primary = config["primary"]
    if (
        primary["pattern"] != "clustered_coherent"
        or float(primary["fraction"]) != 0.65
        or float(primary["magnitude_px"]) != 3.0
        or int(primary["injection_seed"]) != 11
    ):
        raise FeatureError("the primary condition is fixed")
    if float(config["baseline"]) != BASELINE or float(config["link_px"]) != 2.0:
        raise FeatureError("baseline and link radius are fixed")
    full = config["profiles"]["full"]
    if (
        int(full["sobol_count"]) != 512
        or int(full["shortlist"]) != 32
        or int(full["finalists"]) != 8
        or int(full["short_steps"]) != 30
        or (not allow_recording_override and list(full["recordings"]) != list(FULL_RECORDINGS))
    ):
        raise FeatureError("the full profile does not match the declared search budget")


def _schedule(
    config_path: Path,
    loop_path: Path,
    weight_path: Path,
    fingerprint: dict[str, Any] | None = None,
) -> str:
    root = repo_root()
    code = code_digest(
        (
            root / "src/channels/rgbd/reliability/joint_weights.py",
            root / "src/channels/rgbd/reliability/corruption.py",
            root / "src/channels/rgbd/reliability/scoring.py",
            root / "src/channels/rgbd/reliability/matches.py",
            root / "src/channels/rgbd/pose/pnp.py",
            root / "scripts/analysis/rgbd/reliability/joint_search.py",
        )
    )
    payload: dict[str, Any] = {
        "config": file_digest(config_path),
        "loop": file_digest(loop_path),
        "weights": file_digest(weight_path),
        "code": code,
        "opencv": cv2.__version__,
        "calibration": np.asarray(COLOR.matrix(), dtype=np.float64).tobytes().hex(),
    }
    if fingerprint is not None:
        payload["sources"] = fingerprint
    return schedule_hash(payload)


def _map(jobs: int, tasks: list[dict[str, Any]]) -> list[dict[str, str]]:
    if not tasks:
        return []
    workers = max(1, min(4, jobs))
    if workers == 1:
        return [_worker(task) for task in tasks]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(_worker, tasks))


def _fold_slug(name: str) -> str:
    return name.replace("/", "-")


def _optional_float(value: object) -> float | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if not math.isfinite(number):
        return None
    return number


def _delta(left: object, right: object) -> float:
    first = _optional_float(left)
    second = _optional_float(right)
    if first is None or second is None:
        return float("nan")
    return first - second


def _reduction(filtered: object, reference: object) -> str:
    first = _optional_float(filtered)
    second = _optional_float(reference)
    if first is None or second is None or second == 0:
        return "unavailable"
    return f"{(1.0 - first / second) * 100.0:.2f} percent"


def _milli(value: object) -> str:
    number = _optional_float(value)
    if number is None:
        return ""
    return f"{number * 1000.0:.4f}"


def _number(value: object) -> str:
    number = _optional_float(value)
    if number is None:
        return ""
    return f"{number:.6g}"


def _cell(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        if not math.isfinite(value):
            return ""
        return f"{value:.8g}"
    return str(value)


def _write_csv(path: Path, fields: tuple[str, ...], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _refuse_historical(path: Path) -> None:
    blocked = ("joint-8b97b9a71985", "prior-91adebc541e5", "prior-62a45e7f009b")
    if any(name in path.parts for name in blocked):
        raise FeatureError(f"refusing to write into historical run {path}")


def _clear(path: Path) -> None:
    import shutil

    shutil.rmtree(path)


def _resolve(path: Path) -> Path:
    return path if path.is_absolute() else repo_root() / path


def _object(value: object) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise FeatureError("expected an object")
    return cast(dict[str, Any], value)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Search fixed reliability weights on contaminated matches."
    )
    parser.add_argument("--profile", choices=("all", "smoke", "full"), default="all")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--simulation-root", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--recordings", nargs="+", help="Subset of declared recordings.")
    parser.add_argument(
        "--source",
        action="append",
        help="RECORDING:FRAME texture source. Repeatable. Exclusive with --recordings.",
    )
    parser.add_argument("--demo-recording", help="Recording used for the saved demo fields.")
    return parser


if __name__ == "__main__":
    raise SystemExit(main())
