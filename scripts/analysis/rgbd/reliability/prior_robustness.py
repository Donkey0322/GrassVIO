"""Prior-bias guard and rotation-correction study.

Stage A adds a depth-valid coverage guard around the frozen sobol-0218
policy. Stage B tests one shared rotation correction on predeclared pairs.
Stage C searches a limited policy set on the mixed matrix. Completion and
accuracy stay separate: a fallback that finishes the path is not a recovered
trajectory.

Scoring, the rotation fit, and the guard do not read the true bias angle, the
bias axis, an injection flag, the pre-injection target, or a future frame.
Those values are used only for offline gate checks and for the report.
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
import shutil
import sys
import time
from collections.abc import Sequence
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
from channels.rgbd.reliability.corruption import (
    apply_target_offsets,
    eligible_indexes,
    nested_indexes,
    offsets_for,
)
from channels.rgbd.reliability.fingerprint import code_digest, file_digest, schedule_hash
from channels.rgbd.reliability.joint_weights import (
    Policy,
    assert_training_only,
    causal_tracks,
    cue_search_flags,
    deduplicate,
    fuse_scores,
    link_predecessors,
    matched_random_kept,
    matched_rank_kept,
    objective_or_penalty,
    passes_engineering,
    passes_guardrail,
    scorable_budget,
    screen_score,
    select_kept,
    sobol_policies,
)
from channels.rgbd.reliability.matches import match_cues
from channels.rgbd.reliability.prior_correction import (
    angle_error_deg,
    center_preserving_update,
    correction_gate,
    fit_rotation,
    flow_absorbed,
    loss_cap_px,
)
from channels.rgbd.reliability.prior_guard import (
    BOTH,
    KEPT,
    RANKED_OUT,
    SOLVER_ID,
    THRESHOLD,
    UNSCORABLE,
    CandidateRank,
    cell_ids,
    depth_valid_mask,
    exclusion_codes,
    guard_trigger,
    normalized_error,
    occupied_cells,
    penalty_terms,
    pose_cache_token,
    rank_candidates,
    residual_ceiling_px,
    resolve_guard,
    selection_counts,
)
from channels.rgbd.reliability.scoring import PredictedMotion, predict_pixels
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

MODULE = "scripts.analysis.rgbd.reliability.prior_robustness"
FULL_RECORDINGS = ("20260926_102608b", "20260926_155419", "20261007_075947")
FROZEN_ID = "sobol-0218"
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
    "schema_version",
    "kept_fraction",
    "requested_kept_fraction",
    "used_kept_fraction",
    "fallback_rate",
    "fallback_count",
    "mean_kept_valid",
    "requested_valid_mean",
    "used_valid_mean",
    "requested_coverage_mean",
    "used_coverage_mean",
    "objective",
    "injected_scorable",
    "injected_rejected",
    "used_injected_rejected",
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
    "requested_kept_fraction",
    "used_kept_fraction",
    "branch",
    "trigger",
    "kept_valid",
    "coverage",
    "requested_valid",
    "used_valid",
    "requested_coverage",
    "used_coverage",
    "requested_scorable",
    "used_scorable",
    "requested_injected_rejected",
    "used_injected_rejected",
    "truth_x_m",
    "truth_y_m",
    "truth_z_m",
)


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    try:
        return _run(args)
    except (OSError, FeatureError, ValueError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prior robustness of frozen reliability weights")
    parser.add_argument("--profile", choices=("all", "smoke", "full", "repair"), default="all")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--simulation-root", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--recordings", nargs="+")
    parser.add_argument("--source", action="append")
    parser.add_argument("--demo-recording")
    parser.add_argument(
        "--parent-stage",
        type=Path,
        help="Existing decision directory that already covers a repair source override.",
    )
    parser.add_argument(
        "--smoke-recording",
        help="Recording used for the short repair pose check. Required when it is ambiguous.",
    )
    return parser


def _run(args: argparse.Namespace) -> int:
    root = repo_root()
    config_path = _resolve(
        args.config or root / "data/experiments/reliability_prior_robustness.json"
    )
    config = _object(json.loads(config_path.read_text(encoding="utf-8")))
    config, fingerprint = apply_source_override(
        config,
        recordings=args.recordings,
        sources=args.source,
        demo_recording=args.demo_recording,
    )
    args.source_override = fingerprint
    config["source_override"] = fingerprint
    _validate(config, allow_recording_override=fingerprint is not None)
    if args.parent_stage is not None or (
        fingerprint is not None and str(args.profile) in {"repair", "all"}
    ):
        _require_repair_parent(args.parent_stage, config)
        provenance = config["bound_parent"]["provenance"]
        fingerprint = {**(fingerprint or {"mode": "historical"}), "parent": provenance}
    loop_path = _resolve(Path(str(config["loop_config"])))
    loop = _object(json.loads(loop_path.read_text(encoding="utf-8")))
    weight_path = _resolve(Path(str(config["weights"])))
    frozen_path = _resolve(Path(str(config["frozen_decision"])))
    frozen = _frozen_policy(frozen_path)
    schedule = _schedule(config_path, loop_path, weight_path, frozen_path, fingerprint)
    destination = (
        _resolve(args.out) if args.out else root / "out/analysis/rgbd/reliability/prior_robustness"
    )
    if "joint-8b97b9a71985" in str(destination) or "prior-91adebc541e5" in str(destination):
        raise FeatureError("refusing to write into a frozen historical run")
    run = destination / f"prior-{schedule[:12]}"
    _check_axes(config)
    if args.profile == "repair":
        _print_repair_cost(config, loop)
        _print_sources(args, loop, config, ["repair"])
        if args.dry_run:
            _run_repair(args, config, loop, frozen, run, schedule)
            print(f"schedule={schedule[:12]} workers={min(4, int(args.jobs))}", flush=True)
            return 0
        started = time.perf_counter()
        _run_repair(args, config, loop, frozen, run, schedule)
        print(f"elapsed_s={time.perf_counter() - started:.1f} run={run}", flush=True)
        return 0
    profiles = ["smoke", "full"] if args.profile == "all" else [str(args.profile)]
    for name in profiles:
        _print_cost(name, _object(_object(config["profiles"])[name]), loop, config)
    if args.dry_run:
        _print_sources(args, loop, config, profiles)
        print(f"schedule={schedule[:12]} workers={min(4, int(args.jobs))}", flush=True)
        return 0
    started = time.perf_counter()
    for name in profiles:
        profile = _object(_object(config["profiles"])[name])
        _run_profile(args, config, loop, frozen, name, profile, run, schedule, weight_path)
    print(f"elapsed_s={time.perf_counter() - started:.1f} run={run}", flush=True)
    return 0


def _run_profile(
    args: argparse.Namespace,
    config: dict[str, Any],
    loop: dict[str, Any],
    frozen: Policy,
    name: str,
    profile: dict[str, Any],
    run: Path,
    schedule: str,
    weight_path: Path,
) -> None:
    stage = run / name
    if args.force and stage.exists():
        _clear(stage)
    stage.mkdir(parents=True, exist_ok=True)
    (run / "pose_cache").mkdir(parents=True, exist_ok=True)
    sources = _sources(args, loop, profile, False)
    _bind_execution_sources(args, config, sources)
    sequences = {
        str(source["recording"]): _sequence_directory(loop, config, source, args)
        for source in sources
    }
    recordings = [str(source["recording"]) for source in sources]
    view_count = len(route_views(loop, str(config["route"]), profile["frame_limit"]))
    conditions = [_matrix_condition(row, config) for row in config["matrix"]]
    decision_path = stage / "decision.json"
    if not (decision_path.is_file() and _saved_schedule(decision_path) == schedule):
        _build_cues(args, config, loop, schedule, stage, sequences, conditions, view_count)
        _diagnose(config, loop, frozen, stage, sequences, conditions, schedule)
        if name == "smoke":
            _require_deletion(stage, str(profile["recordings"][0]))
        reference_methods = [
            _method("unfiltered", "unfiltered", "reference", None),
            _method(FROZEN_ID, "policy", "frozen", frozen),
            _method(f"{FROZEN_ID}-guard", "policy-guard", "guard", frozen),
        ]
        _pose_matrix(
            args,
            config,
            loop,
            schedule,
            stage,
            run,
            sequences,
            conditions,
            reference_methods,
            view_count,
        )
        if name == "smoke":
            _require_primary_guard(stage, str(profile["recordings"][0]), view_count)
        folds = _folds(recordings)
        reports = [
            _run_fold(
                args,
                config,
                loop,
                frozen,
                schedule,
                stage,
                run,
                sequences,
                conditions,
                fold,
                view_count,
                profile,
            )
            for fold in folds
        ]
        _write_decision(stage, schedule, config, frozen, recordings, view_count, reports, name)
    if bool(profile["run_stress"]) and name == "full":
        _run_followups(args, config, loop, frozen, schedule, stage, run, sequences, view_count)
    _merge_tables(stage, view_count)
    _write_report(stage, config, name, schedule)
    from scripts.analysis.simulation_tables import publish_in_place

    publish_in_place(
        stage / "frames.csv",
        "prior_robustness",
        stage,
        sources={recording: Path(path) for recording, path in sequences.items()},
    )
    if name == "full":
        from scripts.plot.reliability_prior_robustness import plot_stage

        plotted = plot_stage(
            stage,
            repo_root() / "out/plots/reliability_prior_robustness" / run.name,
            recording=str(config["demo_recording"]),
        )
        print(f"plots={plotted} directory={plotted.parent}", flush=True)
    print(f"stage {name} complete: {stage}", flush=True)


def _build_cues(
    args: argparse.Namespace,
    config: dict[str, Any],
    loop: dict[str, Any],
    schedule: str,
    stage: Path,
    sequences: dict[str, str],
    conditions: list[dict[str, Any]],
    view_count: int,
) -> None:
    tasks = [
        _common_task(config, loop, schedule, stage, recording, sequence, view_count, args)
        | {"kind": "cues", "conditions": conditions}
        for recording, sequence in sequences.items()
    ]
    _map(int(args.jobs), tasks)


def _pose_matrix(
    args: argparse.Namespace,
    config: dict[str, Any],
    loop: dict[str, Any],
    schedule: str,
    stage: Path,
    run: Path,
    sequences: dict[str, str],
    conditions: list[dict[str, Any]],
    methods: list[dict[str, Any]],
    view_count: int,
    budget_source: str | None = None,
) -> None:
    tasks = []
    for recording, sequence in sequences.items():
        for condition in conditions:
            if _condition_ready(stage, recording, condition, methods, view_count, schedule):
                continue
            tasks.append(
                _common_task(config, loop, schedule, stage, recording, sequence, view_count, args)
                | {
                    "kind": "pose",
                    "cache": str(run / "pose_cache"),
                    "condition": condition,
                    "methods": methods,
                    "cue_root": "cues",
                    "budget_source": budget_source,
                }
            )
    if tasks:
        print(
            f"pose recordings={len(sequences)} conditions={len(conditions)} "
            f"methods={len(methods)} views={view_count}",
            flush=True,
        )
    _map(int(args.jobs), tasks)


def _run_fold(
    args: argparse.Namespace,
    config: dict[str, Any],
    loop: dict[str, Any],
    frozen: Policy,
    schedule: str,
    stage: Path,
    run: Path,
    sequences: dict[str, str],
    conditions: list[dict[str, Any]],
    fold: dict[str, Any],
    view_count: int,
    profile: dict[str, Any],
) -> dict[str, Any]:
    train = [str(item) for item in fold["train"]]
    test = [str(item) for item in fold["test"]]
    assert_training_only(train, train)
    slug = str(fold["name"]).replace("/", "-")
    fold_path = stage / "folds" / f"{slug}.json"
    if fold_path.is_file() and _saved_schedule(fold_path) == schedule:
        return _object(json.loads(fold_path.read_text(encoding="utf-8")))
    scale = _loss_scale(stage, train, _check_pairs(profile, view_count), config)
    _fit_fold(args, config, schedule, stage, train, conditions, scale, profile, view_count)
    summaries = _fit_summaries(stage, train, conditions, scale, _check_pairs(profile, view_count))
    gate = correction_gate(
        summaries,
        train,
        min_clean_reduction=float(config["min_clean_reduction"]),
        max_angle_fraction=float(config["max_angle_fraction"]),
        max_exact_deg=float(config["max_exact_deg"]),
        max_scattered_deg=float(config["max_scattered_deg"]),
    )
    print(f"fold {fold['name']} correction_expand={gate['expand']}", flush=True)
    flags = _search_flags(stage, train)
    policies = _candidate_policies(
        frozen, int(profile["sobol_count"]), int(config["sobol_seed"]), flags
    )
    caches = _cue_caches(stage, train, conditions)
    policies = _dedup_policies(
        policies, caches, train, conditions, _check_pairs(profile, view_count)
    )
    shortlist = _shortlist(
        policies,
        caches,
        train,
        conditions,
        _check_pairs(profile, view_count),
        int(profile["shortlist"]),
        stage,
    )
    short_count = min(view_count, int(profile["short_steps"]) + 1)
    short_methods = [
        _method(f"{policy.policy_id}-guard", "policy-guard", "searched", policy)
        for policy in shortlist
    ]
    short_methods.insert(0, _method("unfiltered", "unfiltered", "reference", None))
    train_sequences = {recording: sequences[recording] for recording in train}
    _pose_matrix(
        args,
        config,
        loop,
        schedule,
        stage,
        run,
        train_sequences,
        conditions,
        short_methods,
        short_count,
    )
    finalists = _choose_short(
        stage, shortlist, train, conditions, short_count, int(profile["finalists"])
    )
    full_methods = [
        _method(f"{policy.policy_id}-guard", "policy-guard", "searched", policy)
        for policy in finalists
    ]
    _pose_matrix(
        args,
        config,
        loop,
        schedule,
        stage,
        run,
        train_sequences,
        conditions,
        full_methods,
        view_count,
    )
    ranked = _rank_methods(
        stage,
        [policy.policy_id + "-guard" for policy in finalists],
        train,
        conditions,
        view_count,
    )
    chosen = ranked[0] if ranked else None
    if test and chosen is not None:
        policy = _policy_by_id(finalists, chosen.name.removesuffix("-guard"))
        _pose_matrix(
            args,
            config,
            loop,
            schedule,
            stage,
            run,
            {recording: sequences[recording] for recording in test},
            conditions,
            [_method(chosen.name, "policy-guard", "holdout", policy)],
            view_count,
        )
    payload = {
        "schedule": schedule,
        "name": fold["name"],
        "train": train,
        "test": test,
        "loss_c_px": scale,
        "search_flags": flags,
        "generated": len(policies),
        "shortlist": [policy.as_dict() for policy in shortlist],
        "finalists": [policy.as_dict() for policy in finalists],
        "gate": gate,
        "fit_summaries": summaries,
        "ranked": [row.__dict__ for row in ranked],
        "selected": None if chosen is None else chosen.name,
        "correction_expanded": bool(gate["expand"]),
    }
    _write_json(fold_path, payload)
    return payload


def _write_decision(
    stage: Path,
    schedule: str,
    config: dict[str, Any],
    frozen: Policy,
    recordings: list[str],
    view_count: int,
    reports: list[dict[str, Any]],
    profile_name: str,
) -> None:
    development = next(report for report in reports if report["name"] == "development")
    conditions = [_matrix_condition(row, config) for row in config["matrix"]]
    guard_name = f"{FROZEN_ID}-guard"
    guard_rank = _rank_methods(stage, [guard_name], recordings, conditions, view_count)
    searched_name = development.get("selected")
    searched_rank = (
        []
        if not isinstance(searched_name, str)
        else _rank_methods(stage, [searched_name], recordings, conditions, view_count)
    )
    operating = _operating(guard_rank, searched_rank)
    ceiling = residual_ceiling_px(frozen.residual, frozen.threshold, float(config["baseline"]))
    payload = {
        "schedule": schedule,
        "profile": profile_name,
        "status": operating["status"],
        "operating_method": operating["method"],
        "operating_reason": operating["reason"],
        "correction_expanded": bool(development["correction_expanded"]),
        "guard": {
            "min_valid_points": int(config["min_valid_points"]),
            "min_grid_cells": int(config["min_grid_cells"]),
        },
        "frozen_policy": frozen.as_dict(),
        "residual_ceiling_px": ceiling,
        "loss_c_px": development["loss_c_px"],
        "gate": development["gate"],
        "selected_method": searched_name,
        "recordings": recordings,
        "view_count": view_count,
        "folds": [
            {
                "name": report["name"],
                "train": report["train"],
                "test": report["test"],
                "selected": report["selected"],
                "correction_expanded": report["correction_expanded"],
                "loss_c_px": report["loss_c_px"],
            }
            for report in reports
        ],
        "idealized_prior": (
            "A 0 degree prior is the true relative pose. "
            "The controlled bias keeps the camera-center step and is not a full IMU error."
        ),
        "ranking_rule": (
            "Incomplete and guardrail failures are ineligible. "
            "The failure penalty is not a rank key. "
            "Robust status also requires the biased primary engineering target "
            "and scattered non-inferiority on every recording."
        ),
    }
    _write_json(stage / "decision.json", payload)
    print(
        f"{profile_name} status={payload['status']} method={payload['operating_method']}",
        flush=True,
    )


def _operating(
    guard_rank: list[CandidateRank], searched_rank: list[CandidateRank]
) -> dict[str, str]:
    searched = searched_rank[0] if searched_rank else None
    guard = guard_rank[0] if guard_rank else None
    if searched is not None and searched.eligible_robust:
        return {
            "status": "robust",
            "method": searched.name,
            "reason": "mixed-matrix engineering passed",
        }
    if guard is not None and guard.eligible_robust:
        return {
            "status": "robust",
            "method": guard.name,
            "reason": "frozen guard passed the mixed matrix",
        }
    if searched is not None and searched.eligible_completion:
        return {
            "status": "completion_only",
            "method": searched.name,
            "reason": "path completion improved without the biased-prior accuracy target",
        }
    if guard is not None and guard.eligible_completion:
        return {
            "status": "completion_only",
            "method": guard.name,
            "reason": "fallback finishes paths; biased-prior accuracy is not recovered",
        }
    return {
        "status": "unsolved",
        "method": "unfiltered",
        "reason": "no guarded policy passed completion and the exact-prior target together",
    }


def _worker(task: dict[str, Any]) -> dict[str, str]:
    if __name__ != MODULE:
        import importlib

        return cast(dict[str, str], importlib.import_module(MODULE)._worker(task))
    cv2.setNumThreads(1)
    kind = str(task["kind"])
    if kind == "cues":
        return _cue_worker(task)
    if kind == "pose":
        return _pose_worker(task)
    if kind == "fit":
        return _fit_worker(task)
    if kind == "oracle":
        return _oracle_worker(task)
    raise FeatureError(f"unknown task {kind}")


def _cue_worker(task: dict[str, Any]) -> dict[str, str]:
    pending = [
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
    if not pending:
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
        if truth.rotation is None or truth.translation is None:
            raise FeatureError("the route is missing a relative pose")
        sources = np.array(
            [(float(pair["x_a"]), float(pair["y_a"])) for pair in original], dtype=np.float64
        )
        valid, depth_m = depth_valid_mask(sources, depth_mm)
        for condition in pending:
            altered, injected, _offsets = _contaminate(
                original, points, eligible, condition, f"{task['recording']} {pair_index}"
            )
            targets = np.array(
                [(float(pair["x_b"]), float(pair["y_b"])) for pair in altered], dtype=np.float64
            )
            clean = np.array(
                [(float(pair["x_b"]), float(pair["y_b"])) for pair in original], dtype=np.float64
            )
            flags = np.zeros(len(original), dtype=np.uint8)
            if injected:
                flags[list(injected)] = 1
            block = stored.setdefault(
                str(condition["name"]),
                {
                    "condition": condition,
                    "sources": [],
                    "targets": [],
                    "clean": [],
                    "valid": [],
                    "depth": [],
                    "injected": [],
                    "meta": [],
                    "truth_r": [],
                    "truth_t": [],
                    "priors": {},
                },
            )
            block["sources"].append(sources)
            block["targets"].append(targets)
            block["clean"].append(clean)
            block["valid"].append(valid.astype(np.uint8))
            block["depth"].append(depth_m)
            block["injected"].append(flags)
            block["meta"].append((pair_index, int(previous.index), int(current.index)))
            block["truth_r"].append(np.asarray(truth.rotation, dtype=np.float64))
            block["truth_t"].append(np.asarray(truth.translation, dtype=np.float64))
            for prior in condition["priors"]:
                axis = _nominal_axis(condition, int(task["field_seed"]), float(prior))
                rotation, translation = center_preserving_prior(
                    truth.rotation, truth.translation, float(prior), axis
                )
                cues = match_cues(altered, depth_mm, PredictedMotion(rotation, translation), camera)
                rows = block["priors"].setdefault(
                    float(prior),
                    {
                        "axis": axis,
                        "spatial": [],
                        "deformation": [],
                        "residual": [],
                        "innovation": [],
                        "residual_px": [],
                        "scorable": [],
                        "rotation": [],
                        "translation": [],
                    },
                )
                rows["spatial"].append(_cue_column(cues, "spatial_cue"))
                rows["deformation"].append(_cue_column(cues, "deformation_cue"))
                rows["residual"].append(_cue_column(cues, "residual_only"))
                rows["innovation"].append(_cue_column(cues, "innovation_px"))
                rows["residual_px"].append(_cue_column(cues, "residual_px"))
                rows["scorable"].append(np.asarray([cue.scorable for cue in cues], dtype=np.uint8))
                rows["rotation"].append(np.asarray(rotation, dtype=np.float64))
                rows["translation"].append(np.asarray(translation, dtype=np.float64))
        if pair_index % 20 == 0:
            print(f"cues {task['recording']} pair {pair_index}", flush=True)
    for name, block in stored.items():
        predecessors = _predecessors(block["sources"], block["targets"], float(task["link_px"]))
        _write_offline(
            Path(str(task["stage"])), str(task["recording"]), name, str(task["schedule"]), block
        )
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
    return {"recording": str(task["recording"]), "status": "measured"}


def _pose_worker(task: dict[str, Any]) -> dict[str, str]:
    condition = task["condition"]
    sequence = Path(str(task["sequence_dir"]))
    views = _slice_views(load_views(sequence / "truth" / "poses.csv"), task["frame_limit"])
    views = views[: int(task["view_count"])]
    homographies = load_homographies(sequence / "truth" / "homographies.npz", len(views))
    field = load_field(sequence / "truth" / "field.json")
    camera = COLOR.matrix()
    cue_sets = {
        float(prior): _load_cues(
            Path(str(task["stage"])),
            str(task["recording"]),
            str(condition["name"]),
            float(prior),
            str(task["cue_root"]),
        )
        for prior in condition["priors"]
    }
    offline = _load_offline(
        Path(str(task["stage"])), str(task["recording"]), str(condition["name"])
    )
    pair_count = len(views) - 1
    results: dict[tuple[str, float], dict[str, Any]] = {}
    for method in task["methods"]:
        for prior in condition["priors"]:
            key = (str(method["name"]), float(prior))
            if _case_ready(
                Path(str(task["stage"])),
                str(task["recording"]),
                str(condition["name"]),
                float(prior),
                str(method["name"]),
                int(task["view_count"]),
                str(task["schedule"]),
            ):
                continue
            results[key] = _empty_bucket()
    if not results:
        return {"recording": str(task["recording"]), "status": "cached"}
    for pair_index in range(pair_count):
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
            original, points, eligible, condition, f"{task['recording']} {pair_index}"
        )
        for prior in condition["priors"]:
            table = _pair_table(cue_sets[float(prior)], pair_index)
            injected = np.asarray(offline["injected"][pair_index], dtype=bool)
            table["injected"] = injected[: int(table["count"])]
            operating_used: dict[str, np.ndarray] = {}
            direct = [
                method
                for method in task["methods"]
                if str(method["kind"]) not in ("budget-residual", "budget-random")
            ]
            budgets = [
                method
                for method in task["methods"]
                if str(method["kind"]) in ("budget-residual", "budget-random")
            ]
            for method in direct:
                key = (str(method["name"]), float(prior))
                need_used = bool(budgets) and str(method["name"]) == str(task.get("budget_source"))
                if key not in results and not need_used:
                    continue
                indexes = _select_indexes(method, table)
                guarded = _guarded_pose(
                    method,
                    altered if str(method["kind"]) != "oracle-restore" else original,
                    indexes,
                    depth_mm,
                    camera,
                    int(task["solver_seed"]),
                    Path(str(task["cache"])),
                    str(task["recording"]),
                    pair_index,
                    int(task["min_valid_points"]),
                    int(task["min_grid_cells"]),
                    table,
                    source_frame=_optional_int(task.get("source_frame")),
                    source_sha256=_optional_text(task.get("source_sha256")),
                )
                if need_used:
                    operating_used[str(method["name"])] = guarded["used_indexes"]
                if key in results:
                    _store_pose(results[key], guarded)
            source_name = task.get("budget_source")
            if budgets and source_name not in operating_used:
                raise FeatureError("same-budget controls need the operating used set")
            for method in budgets:
                key = (str(method["name"]), float(prior))
                if key not in results:
                    continue
                budget = scorable_budget(operating_used[str(source_name)], table["scorable"])
                if str(method["kind"]) == "budget-residual":
                    indexes = matched_rank_kept(table["residual_only"], table["scorable"], budget)
                else:
                    indexes = matched_random_kept(
                        table["scorable"],
                        budget,
                        int(method["seed"]),
                        int(table["source_index"]),
                        int(table["target_index"]),
                    )
                guarded = _guarded_pose(
                    {**method, "guard": False, "kind": "budget"},
                    altered,
                    indexes,
                    depth_mm,
                    camera,
                    int(task["solver_seed"]),
                    Path(str(task["cache"])),
                    str(task["recording"]),
                    pair_index,
                    int(task["min_valid_points"]),
                    int(task["min_grid_cells"]),
                    table,
                    source_frame=_optional_int(task.get("source_frame")),
                    source_sha256=_optional_text(task.get("source_sha256")),
                )
                _store_pose(results[key], guarded)
    truth = truth_trajectory(views)
    for (method_name, prior), bucket in results.items():
        method = next(item for item in task["methods"] if str(item["name"]) == method_name)
        _write_case(task, method_name, str(method["role"]), float(prior), bucket, truth)
    print(
        f"pose {task['recording']} {condition['name']} methods={len(task['methods'])}",
        flush=True,
    )
    return {"recording": str(task["recording"]), "status": "measured"}


def _fit_worker(task: dict[str, Any]) -> dict[str, str]:
    stage = Path(str(task["stage"]))
    recording = str(task["recording"])
    camera = COLOR.matrix()
    rules = task["rules"]
    for condition in task["conditions"]:
        for prior in condition["priors"]:
            cues = _load_cues(stage, recording, str(condition["name"]), float(prior), "cues")
            for pair_index in task["pairs"]:
                path = _fit_path(
                    stage,
                    float(task["loss_c_px"]),
                    recording,
                    str(condition["name"]),
                    float(prior),
                    int(pair_index),
                )
                if path.is_file() and _saved_schedule(path) == str(task["schedule"]):
                    continue
                table = _pair_table(cues, int(pair_index))
                estimate = fit_rotation(
                    table["source"],
                    table["target"],
                    table["depth"],
                    table["valid"],
                    table["rotation"],
                    table["translation"],
                    camera,
                    loss_c_px=float(task["loss_c_px"]),
                    width=COLOR.width,
                    height=COLOR.height,
                    max_deg=float(rules["max_correction_deg"]),
                    starts=int(rules["max_starts"]),
                    iterations=int(rules["max_iterations"]),
                    start_magnitude_deg=float(rules["start_magnitude_deg"]),
                    min_check_reduction=float(rules["min_check_reduction"]),
                    min_check_cells=int(rules["min_check_cells"]),
                    max_disagreement_deg=float(rules["max_disagreement_deg"]),
                    bound_margin_deg=float(rules["bound_margin_deg"]),
                )
                _write_json(
                    path,
                    {
                        "schedule": str(task["schedule"]),
                        "omega_deg": estimate.omega_deg.tolist(),
                        "proposed_omega_deg": estimate.proposed_omega_deg.tolist(),
                        "accepted": estimate.accepted,
                        "reason": estimate.reason,
                        "correction_deg": estimate.correction_deg,
                        "on_bound": estimate.on_bound,
                        "disagreement_deg": estimate.disagreement_deg,
                        "converged": estimate.converged,
                        "check_median_px": estimate.check_median_px,
                        "zero_check_median_px": estimate.zero_check_median_px,
                        "check_reduction": estimate.check_reduction,
                        "fit_cells": estimate.fit_cells,
                        "check_cells": estimate.check_cells,
                        "nominal_loss": estimate.zero_loss,
                        "start_loss": estimate.start_loss,
                        "proposed_correction_deg": float(
                            np.linalg.norm(estimate.proposed_omega_deg)
                        ),
                    },
                )
    return {"recording": recording, "status": "measured"}


def _select_indexes(method: dict[str, Any], table: dict[str, Any]) -> np.ndarray:
    """Choose candidates from cues. Injection flags are not an argument."""
    kind = str(method["kind"])
    count = int(table["count"])
    if kind in ("unfiltered", "oracle-restore"):
        return np.arange(count, dtype=np.int64)
    if kind == "oracle-remove":
        injected = np.asarray(table["injected"], dtype=bool)
        return np.flatnonzero(~injected).astype(np.int64)
    policy = _policy_from(method["policy"])
    scores = fuse_scores(
        table["spatial"],
        table["deformation"],
        table["temporal"],
        table["persistence"],
        table["residual_only"],
        policy,
    )
    if kind in ("policy", "policy-guard"):
        return select_kept(scores, table["scorable"], policy.threshold, policy.retain)
    kept = select_kept(scores, table["scorable"], policy.threshold, policy.retain)
    budget = scorable_budget(kept, table["scorable"])
    if kind == "residual-matched":
        return matched_rank_kept(table["residual_only"], table["scorable"], budget)
    if kind == "random":
        return matched_random_kept(
            table["scorable"],
            budget,
            int(method["seed"]),
            int(table["source_index"]),
            int(table["target_index"]),
        )
    raise FeatureError(f"unknown method {kind}")


def _empty_bucket() -> dict[str, Any]:
    return {
        "steps": [],
        "requested_kept": [],
        "used_kept": [],
        "branches": [],
        "triggers": [],
        "requested_valid": [],
        "used_valid": [],
        "requested_coverage": [],
        "used_coverage": [],
        "requested_scorable": [],
        "used_scorable": [],
        "requested_rejected": [],
        "used_rejected": [],
        "requested_injected": [],
        "used_injected": [],
        "attempts": [],
        "rejected": 0,
        "used_rejected_total": 0,
        "injected": 0,
    }


def _store_pose(bucket: dict[str, Any], guarded: dict[str, Any]) -> None:
    requested = guarded["requested"]
    used = guarded["used"]
    bucket["steps"].append(guarded["step"])
    bucket["requested_kept"].append(float(requested["kept_fraction"]))
    bucket["used_kept"].append(float(used["kept_fraction"]))
    bucket["branches"].append(str(guarded["branch"]))
    bucket["triggers"].append(str(guarded["trigger"]))
    bucket["requested_valid"].append(int(requested["valid_count"]))
    bucket["used_valid"].append(int(used["valid_count"]))
    bucket["requested_coverage"].append(int(requested["coverage"]))
    bucket["used_coverage"].append(int(used["coverage"]))
    bucket["requested_scorable"].append(int(requested["scorable_count"]))
    bucket["used_scorable"].append(int(used["scorable_count"]))
    bucket["requested_rejected"].append(int(requested["injected_rejected"]))
    bucket["used_rejected"].append(int(used["injected_rejected"]))
    bucket["requested_injected"].append(int(requested["injected_scorable"]))
    bucket["used_injected"].append(int(used["injected_scorable"]))
    bucket["attempts"].append(guarded["attempts"])
    bucket["rejected"] += int(requested["injected_rejected"])
    bucket["used_rejected_total"] += int(used["injected_rejected"])
    bucket["injected"] += int(requested["injected_scorable"])


def _guarded_pose(
    method: dict[str, Any],
    matches: tuple[MatchPair, ...],
    indexes: np.ndarray,
    depth_mm: np.ndarray,
    camera: np.ndarray,
    seed: int,
    cache: Path,
    recording: str,
    pair_index: int,
    min_valid: int,
    min_cells: int,
    table: dict[str, Any],
    *,
    source_frame: int | None = None,
    source_sha256: str | None = None,
) -> dict[str, Any]:
    """Solve one pair. ``used_indexes`` are solver inputs, not RANSAC inliers."""
    source = np.array(
        [(float(pair["x_a"]), float(pair["y_a"])) for pair in matches], dtype=np.float64
    )
    valid, _depth = depth_valid_mask(source, depth_mm)
    requested = np.asarray(indexes, dtype=np.int64)
    injected = table.get("injected")
    scorable = np.asarray(table["scorable"], dtype=bool)
    requested_stats = selection_counts(
        requested, valid, source, scorable, injected, COLOR.width, COLOR.height
    )
    kind = str(method["kind"])
    uses_guard = bool(method.get("guard", kind == "policy-guard"))
    reference = kind == "unfiltered"
    fallback = np.arange(len(matches), dtype=np.int64)
    attempts: list[dict[str, Any]] = []
    precheck = guard_trigger(
        int(requested_stats["valid_count"]),
        int(requested_stats["coverage"]),
        True,
        min_valid=min_valid,
        min_cells=min_cells,
    )
    solved = RelativeStep(False, None, None)
    used = requested
    used_stats = requested_stats
    branch = "diagnostic"
    trigger = "none"
    if not uses_guard:
        solved = _cached_pose(
            cache,
            recording,
            pair_index,
            matches,
            requested,
            depth_mm,
            camera,
            seed,
            source_frame=source_frame,
            source_sha256=source_sha256,
        )
        attempts.append(_attempt("requested", requested, requested_stats, solved.ok))
        branch, trigger, _chosen = resolve_guard(
            uses_guard=False,
            reference=reference,
            requested_valid=int(requested_stats["valid_count"]),
            requested_coverage=int(requested_stats["coverage"]),
            requested_solver_ok=solved.ok,
            fallback_solver_ok=None,
            min_valid=min_valid,
            min_cells=min_cells,
        )
    elif precheck != "none":
        solved = _cached_pose(
            cache,
            recording,
            pair_index,
            matches,
            fallback,
            depth_mm,
            camera,
            seed,
            source_frame=source_frame,
            source_sha256=source_sha256,
        )
        branch, trigger, _chosen = resolve_guard(
            uses_guard=True,
            reference=False,
            requested_valid=int(requested_stats["valid_count"]),
            requested_coverage=int(requested_stats["coverage"]),
            requested_solver_ok=None,
            fallback_solver_ok=solved.ok,
            min_valid=min_valid,
            min_cells=min_cells,
        )
        used = fallback
        used_stats = selection_counts(
            used, valid, source, scorable, injected, COLOR.width, COLOR.height
        )
        attempts.append(_attempt("fallback", used, used_stats, solved.ok))
    else:
        solved = _cached_pose(
            cache,
            recording,
            pair_index,
            matches,
            requested,
            depth_mm,
            camera,
            seed,
            source_frame=source_frame,
            source_sha256=source_sha256,
        )
        attempts.append(_attempt("requested", requested, requested_stats, solved.ok))
        if solved.ok:
            branch, trigger, _chosen = "keep", "none", "requested"
            used = requested
        else:
            solved = _cached_pose(
                cache,
                recording,
                pair_index,
                matches,
                fallback,
                depth_mm,
                camera,
                seed,
                source_frame=source_frame,
                source_sha256=source_sha256,
            )
            branch, trigger, _chosen = resolve_guard(
                uses_guard=True,
                reference=False,
                requested_valid=int(requested_stats["valid_count"]),
                requested_coverage=int(requested_stats["coverage"]),
                requested_solver_ok=False,
                fallback_solver_ok=solved.ok,
                min_valid=min_valid,
                min_cells=min_cells,
            )
            used = fallback
            used_stats = selection_counts(
                used, valid, source, scorable, injected, COLOR.width, COLOR.height
            )
            attempts.append(_attempt("fallback", used, used_stats, solved.ok))
    return {
        "step": solved,
        "branch": branch,
        "trigger": trigger,
        "requested_indexes": requested,
        "used_indexes": used,
        "requested": requested_stats,
        "used": used_stats,
        "attempts": attempts,
    }


def _attempt(
    name: str, indexes: np.ndarray, stats: dict[str, float], solver_ok: bool
) -> dict[str, Any]:
    return {
        "set": name,
        "solver_input_count": int(len(indexes)),
        "valid_count": int(stats["valid_count"]),
        "coverage": int(stats["coverage"]),
        "solver_ok": bool(solver_ok),
    }


def _optional_int(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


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
    coords = np.zeros((len(chosen), 4), dtype=np.float64)
    for slot, index in enumerate(chosen):
        pair = matches[int(index)]
        coords[slot] = (
            float(pair["x_a"]),
            float(pair["y_a"]),
            float(pair["x_b"]),
            float(pair["y_b"]),
        )
    token = pose_cache_token(
        recording=recording,
        pair_index=pair_index,
        seed=seed,
        opencv_version=cv2.__version__,
        solver_id=SOLVER_ID,
        indexes=chosen,
        coordinates=coords,
        depth_mm=np.asarray(depth_mm, dtype=np.float64),
        camera=np.asarray(camera, dtype=np.float64),
    )
    if source_sha256:
        token = hashlib.sha256(f"{token}|{source_frame}|{source_sha256}".encode()).hexdigest()
    path = cache / f"{token}.npz"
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


def _diagnose(
    config: dict[str, Any],
    loop: dict[str, Any],
    frozen: Policy,
    stage: Path,
    sequences: dict[str, str],
    conditions: list[dict[str, Any]],
    schedule: str,
) -> None:
    del loop
    ceiling = residual_ceiling_px(frozen.residual, frozen.threshold, float(config["baseline"]))
    for recording, _sequence in sequences.items():
        for condition in conditions:
            for prior in condition["priors"]:
                path = (
                    stage
                    / "diagnosis"
                    / recording
                    / str(condition["name"])
                    / f"prior_{float(prior):.1f}.json"
                )
                if path.is_file() and _saved_schedule(path) == schedule:
                    continue
                cues = _load_cues(stage, recording, str(condition["name"]), float(prior), "cues")
                offline = _load_offline(stage, recording, str(condition["name"]))
                table = _pair_table(cues, 0)
                injected = np.asarray(offline["injected"][0], dtype=bool)
                _write_pair_diagnosis(
                    path,
                    schedule,
                    recording,
                    condition,
                    float(prior),
                    frozen,
                    table,
                    injected,
                    ceiling,
                )


def _write_pair_diagnosis(
    path: Path,
    schedule: str,
    recording: str,
    condition: dict[str, Any],
    prior: float,
    policy: Policy,
    table: dict[str, Any],
    injected: np.ndarray,
    ceiling: float | None,
) -> None:
    scores = fuse_scores(
        table["spatial"],
        table["deformation"],
        table["temporal"],
        table["persistence"],
        table["residual_only"],
        policy,
    )
    codes = exclusion_codes(scores, table["scorable"], policy.threshold, policy.retain)
    valid = np.asarray(table["valid"], dtype=bool)
    kept = codes == KEPT
    kept_valid = int(np.count_nonzero(kept & valid))
    payload: dict[str, Any] = {
        "schedule": schedule,
        "recording": recording,
        "condition": str(condition["name"]),
        "prior_deg": prior,
        "candidates": int(table["count"]),
        "scorable": int(np.count_nonzero(table["scorable"])),
        "depth_valid": int(np.count_nonzero(valid)),
        "kept_scorable": int(np.count_nonzero(kept)),
        "kept_valid": kept_valid,
        "coverage": occupied_cells(
            cell_ids(table["source"][kept & valid], COLOR.width, COLOR.height)
        )
        if kept_valid
        else 0,
        "temporal_neutral_fraction": float(np.mean(np.asarray(table["temporal"]) >= 0.999)),
        "exclusion": {
            "kept": int(np.count_nonzero(codes == KEPT)),
            "ranked_out": int(np.count_nonzero(codes == RANKED_OUT)),
            "threshold": int(np.count_nonzero(codes == THRESHOLD)),
            "both": int(np.count_nonzero(codes == BOTH)),
            "unscorable": int(np.count_nonzero(codes == UNSCORABLE)),
        },
        "residual_ceiling_px": ceiling,
        "injected_for_diagnosis_only": int(np.count_nonzero(injected)),
    }
    terms = penalty_terms(
        policy,
        table["spatial"],
        table["deformation"],
        table["temporal"],
        table["persistence"],
        table["residual_only"],
    )
    payload["penalty_median"] = {
        name: float(np.nanmedian(values)) for name, values in terms.items() if name != "score"
    }
    finite = np.asarray(table["residual_px"], dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    payload["residual_px_p50"] = float(np.median(finite)) if len(finite) else None
    _write_json(path, payload)


def _require_deletion(stage: Path, recording: str) -> None:
    for condition, prior in (("clean", 0.5), ("primary", 0.5), ("scattered", 0.0)):
        path = stage / "diagnosis" / recording / condition / f"prior_{prior:.1f}.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        if int(payload["kept_scorable"]) != 0:
            kept = payload["kept_scorable"]
            raise FeatureError(f"{recording} {condition} prior {prior} kept {kept} scorable points")


def _require_primary_guard(stage: Path, recording: str, view_count: int) -> None:
    frozen = _case_metrics(stage, recording, "primary", 0.0, view_count, FROZEN_ID)
    guard = _case_metrics(stage, recording, "primary", 0.0, view_count, f"{FROZEN_ID}-guard")
    if int(guard["fallback_count"]) != 0:
        raise FeatureError("the guard changed the exact-prior primary path")
    if frozen["complete"] != "yes" or guard["complete"] != "yes":
        raise FeatureError("the exact-prior primary smoke path did not complete")
    if abs(float(frozen["position_rmse_m"]) - float(guard["position_rmse_m"])) > 1e-9:
        raise FeatureError("the guard changed the exact-prior primary error")


def _fit_fold(
    args: argparse.Namespace,
    config: dict[str, Any],
    schedule: str,
    stage: Path,
    recordings: list[str],
    conditions: list[dict[str, Any]],
    scale: float,
    profile: dict[str, Any],
    view_count: int,
) -> None:
    rules = {
        "max_correction_deg": float(config["max_correction_deg"]),
        "max_starts": int(config["max_starts"]),
        "max_iterations": int(config["max_iterations"]),
        "start_magnitude_deg": float(config["start_magnitude_deg"]),
        "min_check_reduction": float(config["min_check_reduction"]),
        "min_check_cells": int(config["min_grid_cells"]),
        "max_disagreement_deg": float(config["max_disagreement_deg"]),
        "bound_margin_deg": float(config["bound_margin_deg"]),
    }
    tasks = [
        {
            "kind": "fit",
            "stage": str(stage),
            "recording": recording,
            "schedule": schedule,
            "conditions": conditions,
            "pairs": _check_pairs(profile, view_count),
            "loss_c_px": scale,
            "rules": rules,
        }
        for recording in recordings
    ]
    _map(int(args.jobs), tasks)


def _fit_summaries(
    stage: Path,
    recordings: list[str],
    conditions: list[dict[str, Any]],
    scale: float,
    pairs: list[int],
) -> list[dict[str, float | str | bool]]:
    rows: list[dict[str, float | str | bool]] = []
    for recording in recordings:
        for condition in conditions:
            if condition["name"] not in ("clean", "primary", "scattered"):
                continue
            for prior in condition["priors"]:
                if condition["name"] == "scattered" and float(prior) != 0.0:
                    continue
                if condition["name"] == "primary" and float(prior) not in (0.0, 0.5, 1.0):
                    continue
                if condition["name"] == "clean" and float(prior) not in (0.5, 1.0):
                    continue
                rows.append(
                    _aggregate_fit(
                        stage, recording, str(condition["name"]), float(prior), scale, pairs
                    )
                )
    return rows


def _aggregate_fit(
    stage: Path,
    recording: str,
    condition: str,
    prior: float,
    scale: float,
    pairs: list[int],
) -> dict[str, float | str | bool]:
    reductions: list[float] = []
    magnitudes: list[float] = []
    errors: list[float] = []
    absorbed_flags: list[bool] = []
    cues = _load_cues(stage, recording, condition, prior, "cues")
    offline = _load_offline(stage, recording, condition)
    camera = COLOR.matrix()
    for pair in pairs:
        if pair >= int(cues["count"].shape[0]):
            continue
        path = _fit_path(stage, scale, recording, condition, prior, pair)
        estimate = json.loads(path.read_text(encoding="utf-8"))
        reductions.append(float(estimate["check_reduction"]))
        magnitudes.append(float(estimate["correction_deg"]))
        omega = np.asarray(estimate["omega_deg"], dtype=np.float64)
        axis = _axis_from_offline(offline, prior)
        errors.append(angle_error_deg(omega, axis, prior))
        table = _pair_table(cues, pair)
        updated_r, updated_t = center_preserving_update(
            table["rotation"], table["translation"], np.radians(omega)
        )
        nominal = predict_pixels(
            table["source"], table["depth"], table["rotation"], table["translation"], camera
        )
        corrected = predict_pixels(table["source"], table["depth"], updated_r, updated_t, camera)
        truth_r = np.asarray(offline["truth_rotation"][pair], dtype=np.float64)
        truth_t = np.asarray(offline["truth_translation"][pair], dtype=np.float64)
        truth = predict_pixels(table["source"], table["depth"], truth_r, truth_t, camera)
        absorbed_flags.append(
            flow_absorbed(
                corrected - nominal,
                truth - nominal,
                table["target"]
                - np.asarray(offline["clean"][pair][: table["count"]], dtype=np.float64),
                np.asarray(offline["injected"][pair][: table["count"]], dtype=bool),
                float(estimate["correction_deg"]),
            )
        )
    return {
        "recording": recording,
        "condition": condition,
        "prior_deg": prior,
        "check_reduction": float(np.median(reductions)) if reductions else 0.0,
        "correction_deg": float(np.median(magnitudes)) if magnitudes else 0.0,
        "angle_error_deg": float(np.median(errors)) if errors else 0.0,
        "absorbed": bool(absorbed_flags)
        and sum(1 for flag in absorbed_flags if flag) > len(absorbed_flags) / 2.0,
    }


def _loss_scale(
    stage: Path, recordings: list[str], pairs: list[int], config: dict[str, Any]
) -> float:
    values: list[np.ndarray] = []
    for recording in recordings:
        cues = _load_cues(stage, recording, "clean", 0.0, "cues")
        for pair in pairs:
            if pair >= int(cues["count"].shape[0]):
                continue
            table = _pair_table(cues, pair)
            residual = np.asarray(table["residual_px"], dtype=np.float64)
            valid = np.asarray(table["valid"], dtype=bool) & np.isfinite(residual)
            if np.any(valid):
                values.append(residual[valid])
    stacked = np.concatenate(values) if values else np.array([1.0])
    median = float(np.median(stacked))
    return loss_cap_px(median, float(COLOR.matrix()[0, 0]), float(config["max_correction_deg"]))


def _search_flags(stage: Path, recordings: list[str]) -> dict[str, float | bool]:
    temporal_rows = []
    persistence_rows = []
    history_rows = []
    scorable_rows = []
    for recording in recordings:
        cues = _load_cues(stage, recording, "clean", 0.0, "cues")
        count = cues["count"]
        for pair in range(len(count)):
            table = _pair_table(cues, pair)
            temporal_rows.append(table["temporal"])
            persistence_rows.append(table["persistence"])
            history_rows.append(table["history"])
            scorable_rows.append(table["scorable"])
    flags = cue_search_flags(temporal_rows, persistence_rows, history_rows, scorable_rows)
    flags["search_temporal"] = bool(flags["search_temporal"])
    flags["search_persistence"] = bool(flags["search_persistence"])
    return flags


def _candidate_policies(
    frozen: Policy, count: int, seed: int, flags: dict[str, float | bool]
) -> list[Policy]:
    searched = sobol_policies(
        count,
        seed,
        search_temporal=bool(flags["search_temporal"]),
        search_persistence=bool(flags["search_persistence"]),
    )
    controls = [
        Policy(
            frozen.policy_id,
            frozen.spatial,
            frozen.deformation,
            frozen.temporal,
            frozen.persistence,
            frozen.residual,
            frozen.threshold,
            frozen.retain,
            "control",
        ),
        Policy(
            "frozen-zero-residual",
            frozen.spatial,
            frozen.deformation,
            frozen.temporal,
            frozen.persistence,
            0.0,
            frozen.threshold,
            frozen.retain,
            "control",
        ),
        Policy(
            "frozen-zero-deformation",
            frozen.spatial,
            0.0,
            frozen.temporal,
            frozen.persistence,
            frozen.residual,
            frozen.threshold,
            frozen.retain,
            "control",
        ),
        Policy("residual-only", 0.0, 0.0, 0.0, 0.0, 8.0, 0.5, 0.9, "control"),
    ]
    return controls + list(searched)


def _cue_caches(
    stage: Path, recordings: list[str], conditions: list[dict[str, Any]]
) -> dict[tuple[str, str, float], dict[str, Any]]:
    return {
        (recording, str(condition["name"]), float(prior)): _load_cues(
            stage, recording, str(condition["name"]), float(prior), "cues"
        )
        for recording in recordings
        for condition in conditions
        for prior in condition["priors"]
    }


def _dedup_policies(
    policies: list[Policy],
    caches: dict[tuple[str, str, float], dict[str, Any]],
    recordings: list[str],
    conditions: list[dict[str, Any]],
    pairs: list[int],
) -> tuple[Policy, ...]:
    digests = [
        _selection_digest(policy, caches, recordings, conditions, pairs) for policy in policies
    ]
    return deduplicate(policies, digests)


def _selection_digest(
    policy: Policy,
    caches: dict[tuple[str, str, float], dict[str, Any]],
    recordings: list[str],
    conditions: list[dict[str, Any]],
    pairs: list[int],
) -> str:
    import hashlib

    digest = hashlib.sha256()
    for recording in recordings:
        for condition in conditions:
            for prior in condition["priors"]:
                cues = caches[(recording, str(condition["name"]), float(prior))]
                for pair in pairs:
                    if pair >= len(cues["count"]):
                        continue
                    table = _pair_table(cues, pair)
                    indexes = _select_indexes({"kind": "policy", "policy": policy.as_dict()}, table)
                    digest.update(np.asarray(indexes, dtype=np.int64).tobytes())
    return digest.hexdigest()


def _shortlist(
    policies: Sequence[Policy],
    caches: dict[tuple[str, str, float], dict[str, Any]],
    recordings: list[str],
    conditions: list[dict[str, Any]],
    pairs: list[int],
    limit: int,
    stage: Path,
) -> list[Policy]:
    offline = {
        (recording, str(condition["name"])): _load_offline(stage, recording, str(condition["name"]))
        for recording in recordings
        for condition in conditions
    }
    controls = [policy for policy in policies if policy.origin == "control"]
    ranked = sorted(
        (
            (
                _policy_screen(policy, caches, offline, recordings, conditions, pairs),
                policy,
            )
            for policy in policies
        ),
        key=lambda item: (-item[0], item[1].policy_id),
    )
    chosen: list[Policy] = []
    seen: set[str] = set()
    for policy in controls + [policy for _score, policy in ranked]:
        if policy.policy_id in seen:
            continue
        chosen.append(policy)
        seen.add(policy.policy_id)
        if len(chosen) >= limit:
            break
    return chosen


def _policy_screen(
    policy: Policy,
    caches: dict[tuple[str, str, float], dict[str, Any]],
    offline_cache: dict[tuple[str, str], dict[str, Any]],
    recordings: list[str],
    conditions: list[dict[str, Any]],
    pairs: list[int],
) -> float:
    scores: list[float] = []
    for recording in recordings:
        for condition in conditions:
            for prior in condition["priors"]:
                cues = caches[(recording, str(condition["name"]), float(prior))]
                offline = offline_cache[(recording, str(condition["name"]))]
                for pair in pairs:
                    if pair >= len(cues["count"]):
                        continue
                    table = _pair_table(cues, pair)
                    indexes = _select_indexes({"kind": "policy", "policy": policy.as_dict()}, table)
                    keep = np.zeros(int(table["count"]), dtype=bool)
                    if len(indexes):
                        keep[indexes] = True
                    injected = np.asarray(
                        offline["injected"][pair][: int(table["count"])], dtype=bool
                    )
                    scorable = np.asarray(table["scorable"], dtype=bool)
                    clean = scorable & ~injected
                    dirty = scorable & injected
                    retention = (
                        1.0
                        if not np.any(clean)
                        else float(np.count_nonzero(keep & clean) / np.count_nonzero(clean))
                    )
                    if condition["name"] == "clean":
                        scores.append(retention)
                    else:
                        rejection = (
                            0.0
                            if not np.any(dirty)
                            else float(np.count_nonzero(~keep & dirty) / np.count_nonzero(dirty))
                        )
                        scores.append(screen_score(rejection, retention))
    return 0.0 if not scores else float(np.mean(scores))


def _choose_short(
    stage: Path,
    policies: list[Policy],
    recordings: list[str],
    conditions: list[dict[str, Any]],
    view_count: int,
    limit: int,
) -> list[Policy]:
    ranked = _rank_methods(
        stage,
        [f"{policy.policy_id}-guard" for policy in policies],
        recordings,
        conditions,
        view_count,
    )
    names = [row.name.removesuffix("-guard") for row in ranked[:limit]]
    return [_policy_by_id(policies, name) for name in names]


def _rank_methods(
    stage: Path,
    methods: list[str],
    recordings: list[str],
    conditions: list[dict[str, Any]],
    view_count: int,
) -> list[CandidateRank]:
    rows: list[CandidateRank] = []
    for method in methods:
        robust, completion, worst, mean = _method_eligibility(
            stage, method, recordings, conditions, view_count
        )
        rows.append(CandidateRank(method, robust, completion, worst, mean))
    return rank_candidates(rows)


def _method_eligibility(
    stage: Path,
    method: str,
    recordings: list[str],
    conditions: list[dict[str, Any]],
    view_count: int,
) -> tuple[bool, bool, float, float]:
    errors: list[float] = []
    robust = True
    completion = True
    for recording in recordings:
        for condition in conditions:
            for prior in condition["priors"]:
                row = _case_metrics(
                    stage, recording, str(condition["name"]), float(prior), view_count, method
                )
                reference = _case_metrics(
                    stage, recording, str(condition["name"]), float(prior), view_count, "unfiltered"
                )
                complete = row["complete"] == "yes" and reference["complete"] == "yes"
                if not complete:
                    robust = False
                    completion = False
                    errors.append(math.inf)
                    continue
                position = float(row["position_rmse_m"])
                orientation = float(row["orientation_rms_deg"])
                endpoint = float(row["terminal_position_m"])
                errors.append(normalized_error(position, orientation, endpoint))
                name = str(condition["name"])
                if name == "clean":
                    passed = passes_guardrail(
                        position,
                        orientation,
                        float(reference["position_rmse_m"]),
                        float(reference["orientation_rms_deg"]),
                        True,
                        True,
                    )
                    robust = robust and passed
                    completion = completion and passed
                elif name == "primary" and float(prior) == 0.0:
                    passed = passes_engineering(
                        position,
                        orientation,
                        endpoint,
                        float(reference["position_rmse_m"]),
                        True,
                        True,
                    )
                    robust = robust and passed
                    completion = completion and passed
                elif name == "primary":
                    passed = passes_engineering(
                        position,
                        orientation,
                        endpoint,
                        float(reference["position_rmse_m"]),
                        True,
                        True,
                    )
                    robust = robust and passed
                elif name == "scattered":
                    position_ok = position <= float(reference["position_rmse_m"]) + 0.0005
                    orientation_ok = orientation <= float(reference["orientation_rms_deg"]) + 0.02
                    robust = robust and position_ok and orientation_ok
                    completion = completion and position_ok and orientation_ok
    finite = [value for value in errors if math.isfinite(value)]
    worst = max(errors) if errors else math.inf
    mean = float(np.mean(finite)) if finite else math.inf
    return robust, completion, worst, mean


def _run_followups(
    args: argparse.Namespace,
    config: dict[str, Any],
    loop: dict[str, Any],
    frozen: Policy,
    schedule: str,
    stage: Path,
    run: Path,
    sequences: dict[str, str],
    view_count: int,
) -> None:
    decision = _object(json.loads((stage / "decision.json").read_text(encoding="utf-8")))
    operating = str(decision["operating_method"])
    policy = frozen if operating.startswith(FROZEN_ID) else _policy_from(decision["frozen_policy"])
    if operating not in (FROZEN_ID, f"{FROZEN_ID}-guard", "unfiltered"):
        selected = operating.removesuffix("-guard")
        for report_path in (stage / "folds").glob("development.json"):
            document = _object(json.loads(report_path.read_text(encoding="utf-8")))
            for row in document["finalists"]:
                if str(row["policy_id"]) == selected:
                    policy = _policy_from(row)
    guard_method = _method(
        operating
        if operating.endswith("guard") or operating == "unfiltered"
        else f"{policy.policy_id}-guard",
        "policy-guard" if operating != "unfiltered" else "unfiltered",
        "operating",
        None if operating == "unfiltered" else policy,
    )
    comparisons = [
        guard_method,
        _method(f"{policy.policy_id}-residual-matched", "residual-matched", "matched", policy),
        _method(f"{policy.policy_id}-random-11", "random", "random", policy, seed=11),
        _method(f"{policy.policy_id}-random-22", "random", "random", policy, seed=22),
        _method(f"{policy.policy_id}-random-33", "random", "random", policy, seed=33),
    ]
    matrix = [_matrix_condition(row, config) for row in config["matrix"]]
    _pose_matrix(
        args, config, loop, schedule, stage, run, sequences, matrix, comparisons, view_count
    )
    oracles = [
        _method("oracle-remove", "oracle-remove", "oracle", frozen),
        _method("oracle-restore", "oracle-restore", "oracle", None),
    ]
    oracle_conditions = [
        condition for condition in matrix if condition["name"] in ("clean", "primary", "scattered")
    ]
    _pose_matrix(
        args, config, loop, schedule, stage, run, sequences, oracle_conditions, oracles, view_count
    )
    stress = _stress_conditions(config)
    _build_cues(args, config, loop, schedule, stage, sequences, stress, view_count)
    _pose_matrix(
        args,
        config,
        loop,
        schedule,
        stage,
        run,
        sequences,
        stress,
        [_method("unfiltered", "unfiltered", "reference", None), guard_method],
        view_count,
    )
    _pose_matrix_seed(
        args,
        config,
        loop,
        schedule,
        stage,
        run,
        sequences,
        [_matrix_condition(config["matrix"][2], config)],
        [guard_method],
        view_count,
        int(config["sensitivity_solver_seed"]),
    )


def _pose_matrix_seed(
    args: argparse.Namespace,
    config: dict[str, Any],
    loop: dict[str, Any],
    schedule: str,
    stage: Path,
    run: Path,
    sequences: dict[str, str],
    conditions: list[dict[str, Any]],
    methods: list[dict[str, Any]],
    view_count: int,
    seed: int,
) -> None:
    renamed = []
    for method in methods:
        copy = dict(method)
        copy["name"] = f"{method['name']}-solver{seed}"
        renamed.append(copy)
    tasks = []
    for recording, sequence in sequences.items():
        for condition in conditions:
            tasks.append(
                _common_task(config, loop, schedule, stage, recording, sequence, view_count, args)
                | {
                    "kind": "pose",
                    "cache": str(run / "pose_cache"),
                    "condition": condition,
                    "methods": renamed,
                    "cue_root": "cues",
                    "solver_seed": seed,
                }
            )
    _map(int(args.jobs), tasks)


def _stress_conditions(config: dict[str, Any]) -> list[dict[str, Any]]:
    primary = next(row for row in config["matrix"] if row["name"] == "primary")
    rows = [
        _matrix_condition({**primary, "name": "stress6", "magnitude_px": 6.0}, config),
        _matrix_condition({**primary, "name": "stress_seed22", "injection_seed": 22}, config),
        _matrix_condition({**primary, "name": "stress_seed33", "injection_seed": 33}, config),
    ]
    for axis in config["stress_axes"]:
        for prior in (0.5, 1.0):
            rows.append(
                {
                    "name": f"stress_{axis['name']}_{prior:.1f}",
                    "pattern": primary["pattern"],
                    "fraction": primary["fraction"],
                    "magnitude_px": primary["magnitude_px"],
                    "injection_seed": primary["injection_seed"],
                    "priors": [prior],
                    "axis": axis["xyz"],
                }
            )
    return rows


def _merge_tables(stage: Path, view_count: int) -> None:
    cases: list[dict[str, Any]] = []
    frames: list[dict[str, Any]] = []
    pose_root = stage / "poses"
    paths = sorted(pose_root.rglob("n*.json")) if pose_root.exists() else []
    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if int(payload["view_count"]) != view_count:
            continue
        row = {field: payload.get(field) for field in CASE_FIELDS}
        cases.append(row)
        for frame in payload.get("frames", []):
            frames.append(
                {
                    field: frame.get(field) if field in frame else payload.get(field)
                    for field in FRAME_FIELDS
                }
            )
    _write_csv(stage / "cases.csv", CASE_FIELDS, cases)
    _write_csv(stage / "frames.csv", FRAME_FIELDS, frames)


def _write_report(stage: Path, config: dict[str, Any], profile_name: str, schedule: str) -> None:
    decision_path = stage / "decision.json"
    if not decision_path.is_file():
        return
    decision = json.loads(decision_path.read_text(encoding="utf-8"))
    lines = [
        "# Prior robustness",
        "",
        f"Profile `{profile_name}` schedule `{schedule[:12]}`.",
        "",
        str(decision["idealized_prior"]),
        "",
        f"Status: `{decision['status']}`. Operating method: `{decision['operating_method']}`.",
        str(decision["operating_reason"]),
        "",
        "Completion and accuracy are separate. A fallback that finishes a path",
        "is not a recovered trajectory.",
        "",
        f"Frozen policy `{FROZEN_ID}`: {json.dumps(decision['frozen_policy'])}.",
        f"Residual ceiling with other cues neutral: `{decision['residual_ceiling_px']}` px.",
        f"Correction branch expanded: `{decision['correction_expanded']}`.",
        f"Loss cap: `{decision['loss_c_px']}` px.",
        "",
        "## Pair 0 deletion",
        "",
        _diagnosis_table(stage),
        "",
        "## Path metrics",
        "",
        _case_table(stage / "cases.csv", decision),
        "",
        "## Gate",
        "",
        "```",
        json.dumps(decision.get("gate"), indent=2),
        "```",
        "",
        "## Rerun",
        "",
        "```",
        "python -m scripts.analysis.rgbd.reliability.prior_robustness --profile full",
        "python -m scripts.plot.reliability_prior_robustness --stage "
        f"out/analysis/rgbd/reliability/prior_robustness/prior-{schedule[:12]}/full",
        "```",
        "",
    ]
    text = "\n".join(lines)
    (stage / "report.md").write_text(text, encoding="utf-8")
    (stage / "commands.txt").write_text(
        "python -m scripts.analysis.rgbd.reliability.prior_robustness --profile full\n"
        "python -m scripts.plot.reliability_prior_robustness --stage "
        f"out/analysis/rgbd/reliability/prior_robustness/prior-{schedule[:12]}/full\n",
        encoding="utf-8",
    )
    del config


def _diagnosis_table(stage: Path) -> str:
    rows = []
    for path in (
        sorted((stage / "diagnosis").rglob("*.json")) if (stage / "diagnosis").exists() else []
    ):
        payload = json.loads(path.read_text(encoding="utf-8"))
        rows.append(
            "| {recording} | {condition} | {prior_deg} | {candidates} | {scorable} | "
            "{kept_scorable} | {depth_valid} | {kept_valid} | {coverage} |".format(**payload)
        )
    if not rows:
        return "No pair-0 diagnosis was written."
    header = (
        "| recording | condition | prior | candidates | scorable | kept scorable | "
        "depth valid | kept valid | coverage |\n"
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    )
    return header + "\n" + "\n".join(rows)


def _case_table(path: Path, decision: dict[str, Any]) -> str:
    if not path.is_file():
        return "No case table was written."
    wanted = {
        "unfiltered",
        FROZEN_ID,
        f"{FROZEN_ID}-guard",
        str(decision.get("operating_method")),
        str(decision.get("selected_method")),
    }
    lines = [
        "| recording | condition | prior | method | complete | RMSE mm | "
        "orientation deg | endpoint mm | fallback |",
        "| --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["method"] not in wanted and not str(row["method"]).startswith("oracle"):
                continue
            if row["condition"] not in (
                "clean",
                "primary",
                "scattered",
                "coherent10",
                "clustered_random",
            ) and not str(row["condition"]).startswith("stress"):
                continue
            position = _milli_text(row["position_rmse_m"])
            orientation = _number_text(row["orientation_rms_deg"])
            endpoint = _milli_text(row["terminal_position_m"])
            lines.append(
                f"| {row['recording']} | {row['condition']} | {row['prior_deg']} | "
                f"{row['method']} | {row['complete']} | {position} | {orientation} | "
                f"{endpoint} | {row['fallback_rate']} |"
            )
    return "\n".join(lines)


def _milli_text(value: str) -> str:
    if value in ("", "None", "nan"):
        return ""
    try:
        return f"{float(value) * 1000:.4f}"
    except ValueError:
        return ""


def _number_text(value: str) -> str:
    if value in ("", "None", "nan"):
        return ""
    try:
        return f"{float(value):.6f}"
    except ValueError:
        return ""


def _write_case(
    task: dict[str, Any],
    method: str,
    role: str,
    prior: float,
    bucket: dict[str, Any],
    truth: tuple[Any, ...],
) -> None:
    steps = bucket["steps"]
    accumulated = accumulate(list(steps))
    positions, angles = continuous_errors(accumulated, truth)
    terminal_position, terminal_angle = terminal_errors(accumulated, truth)
    complete = completed(accumulated, len(truth))
    position = position_rmse(positions)
    orientation = orientation_rms(angles)
    fallback_count = sum(1 for branch in bucket["branches"] if branch == "fallback")
    requested_kept = bucket["requested_kept"]
    payload = {
        "schedule": str(task["schedule"]),
        "schema_version": 2,
        "kept_fraction_meaning": "requested",
        "recording": str(task["recording"]),
        "condition": str(task["condition"]["name"]),
        "prior_deg": prior,
        "method": method,
        "role": role,
        "view_count": int(task["view_count"]),
        "complete": "yes" if complete else "no",
        "position_rmse_m": position,
        "orientation_rms_deg": orientation,
        "terminal_position_m": terminal_position,
        "terminal_orientation_deg": terminal_angle,
        "path_length_m": traveled_distance_m(accumulated),
        "kept_fraction": float(np.mean(requested_kept)) if requested_kept else 0.0,
        "requested_kept_fraction": float(np.mean(requested_kept)) if requested_kept else 0.0,
        "used_kept_fraction": float(np.mean(bucket["used_kept"])) if bucket["used_kept"] else 0.0,
        "fallback_rate": fallback_count / max(1, len(bucket["branches"])),
        "fallback_count": fallback_count,
        "mean_kept_valid": float(np.mean(bucket["requested_valid"]))
        if bucket["requested_valid"]
        else 0.0,
        "requested_valid_mean": float(np.mean(bucket["requested_valid"]))
        if bucket["requested_valid"]
        else 0.0,
        "used_valid_mean": float(np.mean(bucket["used_valid"])) if bucket["used_valid"] else 0.0,
        "requested_coverage_mean": float(np.mean(bucket["requested_coverage"]))
        if bucket["requested_coverage"]
        else 0.0,
        "used_coverage_mean": float(np.mean(bucket["used_coverage"]))
        if bucket["used_coverage"]
        else 0.0,
        "objective": objective_or_penalty(position, orientation, terminal_position, complete),
        "injected_scorable": int(bucket["injected"]),
        "injected_rejected": int(bucket["rejected"]),
        "used_injected_rejected": int(bucket["used_rejected_total"]),
        "frames": _frames(accumulated, truth, bucket),
    }
    path = _case_path(
        Path(str(task["stage"])),
        str(task["recording"]),
        str(task["condition"]["name"]),
        prior,
        method,
        int(task["view_count"]),
    )
    _write_json(path, payload)


def _slot(values: list[float], slot: int) -> float | None:
    if slot < 0 or slot >= len(values):
        return None
    return float(values[slot])


def _slot_int(values: list[int], slot: int) -> int | None:
    if slot < 0 or slot >= len(values):
        return None
    return int(values[slot])


def _frames(
    estimate: Sequence[Any], truth: Sequence[Any], bucket: dict[str, Any]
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
        slot = frame.index - 1
        center = frame.center
        truth_center = truth_frame.center
        rows.append(
            {
                "frame": int(frame.index),
                "reached": "yes" if frame.reached else "no",
                "x_m": None if center is None else float(center[0]),
                "y_m": None if center is None else float(center[1]),
                "z_m": None if center is None else float(center[2]),
                "truth_x_m": None if truth_center is None else float(truth_center[0]),
                "truth_y_m": None if truth_center is None else float(truth_center[1]),
                "truth_z_m": None if truth_center is None else float(truth_center[2]),
                "position_error_m": 0.0 if frame.index == 0 else position,
                "orientation_error_deg": 0.0 if frame.index == 0 else angle,
                "kept_fraction": _slot(bucket["requested_kept"], slot),
                "requested_kept_fraction": _slot(bucket["requested_kept"], slot),
                "used_kept_fraction": _slot(bucket["used_kept"], slot),
                "branch": ""
                if slot < 0 or slot >= len(bucket["branches"])
                else str(bucket["branches"][slot]),
                "trigger": ""
                if slot < 0 or slot >= len(bucket["triggers"])
                else str(bucket["triggers"][slot]),
                "kept_valid": _slot_int(bucket["requested_valid"], slot),
                "coverage": _slot_int(bucket["requested_coverage"], slot),
                "requested_valid": _slot_int(bucket["requested_valid"], slot),
                "used_valid": _slot_int(bucket["used_valid"], slot),
                "requested_coverage": _slot_int(bucket["requested_coverage"], slot),
                "used_coverage": _slot_int(bucket["used_coverage"], slot),
                "requested_scorable": _slot_int(bucket["requested_scorable"], slot),
                "used_scorable": _slot_int(bucket["used_scorable"], slot),
                "requested_injected_rejected": _slot_int(bucket["requested_rejected"], slot),
                "used_injected_rejected": _slot_int(bucket["used_rejected"], slot),
                "attempts": []
                if slot < 0 or slot >= len(bucket["attempts"])
                else bucket["attempts"][slot],
            }
        )
    return rows


def _common_task(
    config: dict[str, Any],
    loop: dict[str, Any],
    schedule: str,
    stage: Path,
    recording: str,
    sequence: str,
    view_count: int,
    args: argparse.Namespace,
) -> dict[str, Any]:
    profile_limit = None
    return {
        "schedule": schedule,
        "stage": str(stage),
        "recording": recording,
        "sequence_dir": sequence,
        "view_count": view_count,
        "frame_limit": view_count,
        "field_seed": int(config["field_seed"]),
        "link_px": float(config["link_px"]),
        "margin_px": float(config["margin_px"]),
        "solver_seed": int(config["solver_seed"]),
        "correct_px": float(config["correct_px"]),
        "border_px": int(loop["border_px"]),
        "dynamic_px": float(loop["dynamic_motion_px"]),
        "sensitivity_px": float(loop["correspondence_sensitivity_px"]),
        "min_valid_points": int(config["min_valid_points"]),
        "min_grid_cells": int(config["min_grid_cells"]),
        "jobs": int(args.jobs),
        **cache_identity(config, recording),
    } | {"frame_limit": view_count if profile_limit is None else profile_limit}


def _matrix_condition(row: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    payload = {
        "name": str(row["name"]),
        "pattern": str(row["pattern"]),
        "fraction": float(row["fraction"]),
        "magnitude_px": float(row["magnitude_px"]),
        "injection_seed": int(row["injection_seed"]),
        "priors": [float(prior) for prior in row.get("priors", config["matrix_priors"])],
        "axis": row.get("axis"),
    }
    return payload


def _nominal_axis(condition: dict[str, Any], field_seed: int, prior: float) -> np.ndarray:
    if condition.get("axis") is None:
        return np.asarray(bias_axis(field_seed, prior), dtype=np.float64)
    axis = np.asarray(condition["axis"], dtype=np.float64).reshape(3)
    length = float(np.linalg.norm(axis))
    if length == 0.0:
        raise FeatureError("a stress axis must be nonzero")
    return axis / length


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


def _write_cues(
    stage: Path,
    recording: str,
    condition: str,
    prior: float,
    schedule: str,
    block: dict[str, Any],
    rows: dict[str, Any],
    predecessors: list[np.ndarray],
    temporal: list[np.ndarray],
    persistence: list[np.ndarray],
    history: list[np.ndarray],
) -> None:
    count, source = _pack(block["sources"], np.nan, np.float64)
    _count, target = _pack(block["targets"], np.nan, np.float64)
    _count, valid = _pack(block["valid"], 0, np.uint8)
    _count, depth = _pack(block["depth"], np.nan, np.float64)
    _count, spatial = _pack(rows["spatial"], np.nan, np.float64)
    _count, deformation = _pack(rows["deformation"], np.nan, np.float64)
    _count, residual = _pack(rows["residual"], np.nan, np.float64)
    _count, innovation = _pack(rows["innovation"], np.nan, np.float64)
    _count, residual_px = _pack(rows["residual_px"], np.nan, np.float64)
    _count, scorable = _pack(rows["scorable"], 0, np.uint8)
    _count, time_cue = _pack(temporal, np.nan, np.float64)
    _count, persist = _pack(persistence, np.nan, np.float64)
    _count, history_count = _pack(history, np.nan, np.float64)
    _count, links = _pack(predecessors, -1, np.int64)
    meta = np.asarray(block["meta"], dtype=np.int32)
    path = _cue_path(stage, recording, condition, prior)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.npz")
    np.savez(
        temporary,
        count=count,
        source=source,
        target=target,
        valid=valid,
        depth=depth,
        spatial=spatial,
        deformation=deformation,
        residual_only=residual,
        innovation=innovation,
        residual_px=residual_px,
        scorable=scorable,
        temporal=time_cue,
        persistence=persist,
        history=history_count,
        predecessor=links,
        source_index=meta[:, 1],
        target_index=meta[:, 2],
        nominal_rotation=np.stack(rows["rotation"]),
        nominal_translation=np.stack(rows["translation"]),
    )
    temporary.replace(path)
    _write_json(
        path.with_suffix(".json"),
        {
            "schedule": schedule,
            "recording": recording,
            "condition": condition,
            "prior_deg": prior,
            "content": _array_digest(
                source, depth, np.stack(rows["rotation"]), np.stack(rows["translation"])
            ),
            "calibration": _calibration_token(),
        },
    )


def _write_offline(
    stage: Path, recording: str, condition: str, schedule: str, block: dict[str, Any]
) -> None:
    count, injected = _pack(block["injected"], 0, np.uint8)
    _count, clean = _pack(block["clean"], np.nan, np.float64)
    path = stage / "offline" / recording / f"{condition}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    priors = sorted(block["priors"])
    axes = np.stack(
        [np.asarray(block["priors"][prior]["axis"], dtype=np.float64) for prior in priors]
    )
    temporary = path.with_name(f".{path.name}.{os.getpid()}.npz")
    np.savez(
        temporary,
        count=count,
        injected=injected,
        clean=clean,
        truth_rotation=np.stack(block["truth_r"]),
        truth_translation=np.stack(block["truth_t"]),
        priors=np.asarray(priors, dtype=np.float64),
        axis=axes,
    )
    temporary.replace(path)
    _write_json(path.with_suffix(".json"), {"schedule": schedule})


def _load_cues(
    stage: Path, recording: str, condition: str, prior: float, root: str
) -> dict[str, Any]:
    path = stage / root / recording / condition / f"prior_{prior:.1f}.npz"
    with np.load(path) as archive:
        return {name: archive[name] for name in archive.files}


def _load_offline(stage: Path, recording: str, condition: str) -> dict[str, Any]:
    path = stage / "offline" / recording / f"{condition}.npz"
    with np.load(path) as archive:
        return {name: archive[name] for name in archive.files}


def _pair_table(cues: dict[str, Any], pair_index: int) -> dict[str, Any]:
    count = int(cues["count"][pair_index])
    table: dict[str, Any] = {
        name: np.asarray(cues[name][pair_index, :count])
        for name in (
            "source",
            "target",
            "valid",
            "depth",
            "spatial",
            "deformation",
            "residual_only",
            "innovation",
            "residual_px",
            "scorable",
            "temporal",
            "persistence",
            "history",
        )
        if name in cues
    }
    table["count"] = count
    table["source_index"] = int(cues["source_index"][pair_index])
    table["target_index"] = int(cues["target_index"][pair_index])
    table["rotation"] = np.asarray(cues["nominal_rotation"][pair_index], dtype=np.float64)
    table["translation"] = np.asarray(cues["nominal_translation"][pair_index], dtype=np.float64)
    table["scorable"] = np.asarray(table["scorable"], dtype=bool)
    table["valid"] = np.asarray(table["valid"], dtype=bool)
    return table


def _axis_from_offline(offline: dict[str, Any], prior: float) -> np.ndarray:
    priors = [float(value) for value in np.asarray(offline["priors"]).reshape(-1)]
    index = priors.index(prior)
    return np.asarray(offline["axis"][index], dtype=np.float64)


def _pack(rows: list[np.ndarray], fill: float, dtype: Any) -> tuple[np.ndarray, np.ndarray]:
    count = np.asarray([len(row) for row in rows], dtype=np.int32)
    width = 0 if len(count) == 0 else int(count.max())
    packed = np.full(
        (len(rows), width)
        if rows and np.asarray(rows[0]).ndim == 1
        else (len(rows), width, np.asarray(rows[0]).shape[-1]),
        fill,
        dtype=dtype,
    )
    for index, row in enumerate(rows):
        array = np.asarray(row, dtype=dtype)
        if array.ndim == 1:
            packed[index, : len(array)] = array
        else:
            packed[index, : len(array)] = array
    return count, packed


def _case_metrics(
    stage: Path, recording: str, condition: str, prior: float, view_count: int, method: str
) -> dict[str, Any]:
    path = _case_path(stage, recording, condition, prior, method, view_count)
    if not path.is_file():
        raise FeatureError(f"missing case {path}")
    return cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))


def _case_path(
    stage: Path, recording: str, condition: str, prior: float, method: str, view_count: int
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


def _fit_path(
    stage: Path, scale: float, recording: str, condition: str, prior: float, pair: int
) -> Path:
    token = f"{scale:.6f}"
    return (
        stage
        / "fits"
        / token
        / recording
        / condition
        / f"prior_{prior:.1f}"
        / f"pair_{pair:04d}.json"
    )


def _cue_ready(stage: Path, recording: str, condition: str, prior: float, schedule: str) -> bool:
    path = _cue_path(stage, recording, condition, prior)
    sidecar = path.with_suffix(".json")
    if not path.is_file() or _saved_schedule(sidecar) != schedule:
        return False
    payload = json.loads(sidecar.read_text(encoding="utf-8"))
    if "content" not in payload:
        return True
    with np.load(path) as archive:
        digest = _array_digest(
            archive["source"],
            archive["depth"],
            archive["nominal_rotation"],
            archive["nominal_translation"],
        )
    return digest == payload["content"] and payload.get("calibration") == _calibration_token()


def _array_digest(*arrays: np.ndarray) -> str:
    digest = hashlib.sha256()
    for array in arrays:
        digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def _calibration_token() -> str:
    return np.asarray(COLOR.matrix(), dtype=np.float64).tobytes().hex()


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


def _condition_ready(
    stage: Path,
    recording: str,
    condition: dict[str, Any],
    methods: list[dict[str, Any]],
    view_count: int,
    schedule: str,
) -> bool:
    return all(
        _case_ready(
            stage,
            recording,
            str(condition["name"]),
            float(prior),
            str(method["name"]),
            view_count,
            schedule,
        )
        for method in methods
        for prior in condition["priors"]
    )


def _method(
    name: str,
    kind: str,
    role: str,
    policy: Policy | None,
    *,
    seed: int | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {"name": name, "kind": kind, "role": role}
    if policy is not None:
        payload["policy"] = policy.as_dict()
    if seed is not None:
        payload["seed"] = seed
    return payload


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


def _policy_by_id(policies: Sequence[Policy], policy_id: str) -> Policy:
    for policy in policies:
        if policy.policy_id == policy_id:
            return policy
    raise FeatureError(f"missing policy {policy_id}")


def _frozen_policy(path: Path) -> Policy:
    document = _object(json.loads(path.read_text(encoding="utf-8")))
    policy = _policy_from(_object(document["policy"]))
    expected = {
        "spatial": 0.18293,
        "deformation": 7.058279,
        "temporal": 5.992345,
        "persistence": 0.496469,
        "residual": 7.270398,
        "threshold": 0.5,
        "retain": 0.9,
    }
    actual = policy.as_dict()
    for key, value in expected.items():
        if abs(float(actual[key]) - value) > 1e-9:
            raise FeatureError(f"frozen policy {key} does not match the published decision")
    if policy.policy_id != FROZEN_ID:
        raise FeatureError("frozen policy id changed")
    return policy


def _check_axes(config: dict[str, Any]) -> None:
    reference = bias_axis(int(config["field_seed"]), 1.0)
    for axis in config["stress_axes"]:
        vector = np.asarray(axis["xyz"], dtype=np.float64)
        vector = vector / np.linalg.norm(vector)
        cosine = abs(float(np.dot(vector, reference)))
        if cosine > math.cos(math.radians(20.0)):
            raise FeatureError(f"stress axis {axis['name']} is too close to the existing bias axis")


def _check_pairs(profile: dict[str, Any], view_count: int) -> list[int]:
    pairs = [int(pair) for pair in profile["check_pairs"]]
    if any(pair < 0 or pair >= view_count - 1 for pair in pairs):
        raise FeatureError("a check pair is outside this profile")
    return pairs


def _folds(recordings: Sequence[str]) -> list[dict[str, Any]]:
    folds = []
    if len(recordings) > 1:
        for held in recordings:
            train = [recording for recording in recordings if recording != held]
            folds.append({"name": f"holdout-{held}", "train": train, "test": [held]})
    folds.append({"name": "development", "train": list(recordings), "test": []})
    return folds


def _sources(
    args: argparse.Namespace, loop: dict[str, Any], profile: dict[str, Any], dry_run: bool
) -> list[dict[str, object]]:
    override = getattr(args, "source_override", None)
    if isinstance(override, dict) and override.get("mode") == "source-frames":
        extract = getattr(args, "extract_root", None)
        root = Path(extract) if extract else repo_root() / "out" / "extract"
        return resolve_execution_sources(list(override["sources"]), root)
    root = repo_root()
    rows = assigned_loop_sources(
        loop,
        root / "data/experiments/sources.csv",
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


def _schedule(
    config_path: Path,
    loop_path: Path,
    weight_path: Path,
    frozen_path: Path,
    fingerprint: dict[str, Any] | None = None,
) -> str:
    root = repo_root()
    code = code_digest(
        (
            root / "src/channels/rgbd/reliability/prior_guard.py",
            root / "src/channels/rgbd/reliability/prior_correction.py",
            root / "src/channels/rgbd/reliability/joint_weights.py",
            root / "src/channels/rgbd/reliability/corruption.py",
            root / "src/channels/rgbd/reliability/scoring.py",
            root / "src/channels/rgbd/reliability/matches.py",
            root / "src/channels/rgbd/pose/pnp.py",
            root / "scripts/analysis/rgbd/reliability/prior_robustness.py",
        )
    )
    return schedule_hash(
        {
            "config": file_digest(config_path),
            "loop": file_digest(loop_path),
            "weights": file_digest(weight_path),
            "frozen": file_digest(frozen_path),
            "code": code,
            "opencv": cv2.__version__,
            "calibration": np.asarray(COLOR.matrix(), dtype=np.float64).tobytes().hex(),
            "solver": SOLVER_ID,
            **({} if fingerprint is None else {"sources": fingerprint}),
        }
    )


def _validate(config: dict[str, Any], *, allow_recording_override: bool = False) -> None:
    primary = next(row for row in config["matrix"] if row["name"] == "primary")
    if (
        primary["pattern"] != "clustered_coherent"
        or float(primary["fraction"]) != 0.65
        or float(primary["magnitude_px"]) != 3.0
        or int(primary["injection_seed"]) != 11
    ):
        raise FeatureError("the primary condition is fixed")
    full = config["profiles"]["full"]
    if (
        int(full["sobol_count"]) != 128
        or int(full["shortlist"]) != 16
        or int(full["finalists"]) != 4
        or list(full["check_pairs"]) != [0, 15, 45, 75, 105]
    ):
        raise FeatureError("the full profile does not match the declared budget")
    if not allow_recording_override and list(full["recordings"]) != list(FULL_RECORDINGS):
        raise FeatureError("the full profile recordings changed")
    if int(config["min_valid_points"]) != 20 or int(config["min_grid_cells"]) != 6:
        raise FeatureError("the guard floors are fixed")
    if (
        float(config["max_correction_deg"]) != 1.5
        or int(config["max_starts"]) != 32
        or int(config["max_iterations"]) != 40
    ):
        raise FeatureError("the rotation search caps are fixed")


def _require_repair_parent(parent_stage: Path | None, config: dict[str, Any]) -> None:
    if parent_stage is None:
        raise FeatureError(
            "repair with a new recording needs --parent-stage whose decision covers those sources"
        )
    config["bound_parent"] = _load_repair_parent(parent_stage, config)


def _load_repair_parent(parent_stage: Path, config: dict[str, Any]) -> dict[str, Any]:
    parent_path = parent_stage if parent_stage.is_absolute() else repo_root() / parent_stage
    decision_path = parent_path / "decision.json" if parent_path.is_dir() else parent_path
    if not decision_path.is_file():
        raise FeatureError(f"parent decision is missing: {decision_path}")
    decision = _object(json.loads(decision_path.read_text(encoding="utf-8")))
    policy = decision.get("policy")
    if not isinstance(policy, dict):
        raise FeatureError(f"parent decision has no policy: {decision_path}")
    _require_parent_policy(_object(policy))
    requested = [str(item) for item in config["profiles"]["repair"]["recordings"]]
    covered = {str(item) for item in decision.get("recordings", [])}
    missing = sorted(set(requested) - covered)
    if missing:
        raise FeatureError(f"parent stage does not cover {missing}. It covers {sorted(covered)}.")
    _require_parent_frames(decision, config, decision_path)
    cache_run = _parent_pose_cache(decision_path)
    provenance = {
        "decision_sha256": hashlib.sha256(decision_path.read_bytes()).hexdigest(),
        "policy_id": str(policy["policy_id"]),
        "policy_sha256": hashlib.sha256(json.dumps(policy, sort_keys=True).encode()).hexdigest(),
        "pose_cache": str(cache_run),
    }
    return {
        "decision_path": str(decision_path),
        "policy": policy,
        "policy_id": str(policy["policy_id"]),
        "pose_cache_run": str(cache_run),
        "history_stage": str(decision_path.parent),
        "provenance": provenance,
    }


def _require_parent_policy(policy: dict[str, Any]) -> None:
    for key in ("spatial", "deformation", "temporal", "persistence", "residual"):
        value = float(policy[key])
        if not math.isfinite(value):
            raise FeatureError(f"parent policy {key} is not finite")
    threshold = float(policy["threshold"])
    retain = float(policy["retain"])
    if not 0.0 <= threshold <= 1.0 or not 0.0 < retain <= 1.0:
        raise FeatureError("parent policy threshold or retain is out of range")
    if not str(policy.get("policy_id", "")):
        raise FeatureError("parent policy has no policy_id")


def _require_parent_frames(
    decision: dict[str, Any], config: dict[str, Any], decision_path: Path
) -> None:
    override = config.get("source_override")
    requested: list[dict[str, Any]] = []
    if isinstance(override, dict) and override.get("mode") == "source-frames":
        requested = [item for item in override["sources"] if isinstance(item, dict)]
    parent_sources = decision.get("sources")
    if not requested:
        if isinstance(parent_sources, list):
            raise FeatureError(
                "parent records explicit source frames, so this repair must pass "
                "matching --source values"
            )
        return
    if not isinstance(parent_sources, list):
        frames = ", ".join(str(item["source_frame"]) for item in requested)
        raise FeatureError(
            f"parent decision does not record source frame {frames}; "
            "a matching recording name is not enough"
        )
    available = {
        (str(item["recording"]), int(item["source_frame"])): str(item.get("sha256", ""))
        for item in parent_sources
        if isinstance(item, dict)
    }
    for item in requested:
        key = (str(item["recording"]), int(item["source_frame"]))
        if key not in available:
            raise FeatureError(f"parent {decision_path} does not cover {key[0]} frame {key[1]}")
        if available[key] and available[key] != str(item["sha256"]):
            raise FeatureError(f"parent source hash does not match {key[0]} frame {key[1]}")


def _parent_pose_cache(decision_path: Path) -> Path:
    candidates = [decision_path.parent.parent / "pose_cache", decision_path.parent / "pose_cache"]
    for cache in candidates:
        if cache.is_dir() and any(cache.glob("*.npz")):
            return cache.parent
    raise FeatureError(
        f"parent has no pose cache beside {decision_path}; refusing before pose estimation"
    )


def _repair_plan(config: dict[str, Any]) -> dict[str, Any]:
    bound = config.get("bound_parent")
    if isinstance(bound, dict):
        return bound
    source = _resolve(Path(str(config["repair_source"])))
    return {
        "decision_path": "",
        "pose_cache_run": str(source),
        "history_stage": str(source / "full"),
        "provenance": None,
    }


def _repair_inputs(plan: dict[str, Any], policy: Policy) -> dict[str, Any]:
    return {
        "decision_path": plan.get("decision_path", ""),
        "pose_cache_run": plan.get("pose_cache_run", ""),
        "history_stage": plan.get("history_stage", ""),
        "provenance": plan.get("provenance"),
        "policy": policy.as_dict(),
        "sources": plan.get("sources", []),
        "smoke_recording": plan.get("smoke_recording", ""),
        "smoke_frame_limit": plan.get("smoke_frame_limit"),
        "smoke_conditions": plan.get("smoke_conditions", []),
    }


def _compose_repair_plan(
    args: argparse.Namespace, config: dict[str, Any], loop: dict[str, Any], policy: Policy
) -> dict[str, Any]:
    profile = _object(config["profiles"]["repair"])
    sources = _sources(args, loop, profile, True)
    smoke = _resolve_smoke_recording(profile, sources, getattr(args, "smoke_recording", None))
    plan = dict(_repair_plan(config))
    plan["sources"] = [
        {
            "recording": str(row["recording"]),
            "frame": _source_frame(row["frame"]),
            "sha256": str(row["sha256"]),
        }
        for row in sources
    ]
    plan["smoke_recording"] = smoke
    plan["smoke_frame_limit"] = int(profile["smoke_frame_limit"])
    plan["smoke_conditions"] = [str(item) for item in profile["smoke_conditions"]]
    plan["policy_id"] = policy.policy_id
    return plan


def _source_frame(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise FeatureError(f"source frame {value!r} must be an integer")
    return value


def _resolve_smoke_recording(
    profile: dict[str, Any], sources: list[dict[str, object]], explicit: str | None
) -> str:
    available: list[str] = []
    for row in sources:
        name = str(row["recording"])
        if name not in available:
            available.append(name)
    if explicit:
        if explicit not in available:
            raise FeatureError(
                f"smoke recording {explicit} is not one of the selected sources {available}"
            )
        return explicit
    historical = str(profile["smoke_recording"])
    if historical in available:
        return historical
    if len(available) == 1:
        return available[0]
    raise FeatureError(
        f"smoke recording {historical} is not in {available}; pass --smoke-recording"
    )


def _dispatch_smoke(
    args: argparse.Namespace,
    config: dict[str, Any],
    loop: dict[str, Any],
    schedule: str,
    stage: Path,
    run: Path,
    sequences: dict[str, str],
    conditions: list[dict[str, Any]],
    methods: list[dict[str, Any]],
    plan: dict[str, Any],
) -> None:
    recording = str(plan["smoke_recording"])
    if recording not in sequences:
        raise FeatureError(
            f"smoke recording {recording} has no sequence. "
            f"Selected sources are {sorted(sequences)}."
        )
    _pose_matrix(
        args,
        config,
        loop,
        schedule,
        stage,
        run,
        {recording: sequences[recording]},
        conditions,
        methods,
        int(plan["smoke_frame_limit"]),
        "sobol-0074-guard",
    )


def _historical_smoke(config: dict[str, Any], recording: str) -> bool:
    override = config.get("source_override")
    if isinstance(override, dict) and override.get("mode") == "source-frames":
        return False
    return recording == "20260926_102608b"


def _fallback_acceptance(
    stage: Path, recording: str, view_count: int, *, historical: bool
) -> dict[str, Any]:
    invariants = _fallback_invariants(stage, recording, view_count)
    if not historical:
        return {
            "status": "not_applicable",
            "reason": (
                "the historical 102608b primary 0.5 fallback rate does not apply to this source"
            ),
            "invariants": invariants,
        }
    _require_fallback_split(stage, recording, view_count)
    return {
        "status": "checked",
        "reason": "historical 102608b primary 0.5",
        "invariants": invariants,
    }


def _fallback_invariants(stage: Path, recording: str, view_count: int) -> str:
    payload = _case_metrics(stage, recording, "primary", 0.5, view_count, "sobol-0074-guard")
    for frame in payload["frames"]:
        if int(frame["frame"]) == 0 or frame["branch"] != "fallback":
            continue
        if abs(float(frame["used_kept_fraction"]) - 1.0) > 1e-12:
            raise FeatureError("fallback used set is not the full candidate list")
        if int(frame["used_injected_rejected"]) != 0:
            raise FeatureError("fallback used set still rejects an injected point")
    return "checked"


def _bind_execution_sources(
    args: argparse.Namespace, config: dict[str, Any], sources: list[dict[str, object]]
) -> None:
    override = getattr(args, "source_override", None)
    remember_execution_sources(
        config,
        sources,
        bind=isinstance(override, dict) and override.get("mode") == "source-frames",
    )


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


def _print_repair_cost(config: dict[str, Any], loop: dict[str, Any]) -> None:
    profile = _object(config["profiles"]["repair"])
    views = len(route_views(loop, str(config["route"]), profile["frame_limit"]))
    print(
        f"profile=repair recordings={len(profile['recordings'])} pairs={views - 1} "
        f"conditions={profile['conditions']} priors={config['matrix_priors']} "
        f"check_pairs={profile['check_pairs']} methods=12 sobol=0 "
        f"pose_cache={config['repair_source']}",
        flush=True,
    )


def _run_repair(
    args: argparse.Namespace,
    config: dict[str, Any],
    loop: dict[str, Any],
    frozen: Policy,
    run: Path,
    schedule: str,
) -> None:
    policy = _repair_policy(config)
    plan = _compose_repair_plan(args, config, loop, policy)
    if args.dry_run:
        print(
            f"repair_parent={plan['decision_path']} policy_id={policy.policy_id} "
            f"spatial={policy.spatial:.6f} cache={plan['pose_cache_run']} "
            f"smoke_recording={plan['smoke_recording']}",
            flush=True,
        )
        if args.out is not None:
            stage = run / "repair"
            stage.mkdir(parents=True, exist_ok=True)
            _write_json(stage / "repair_inputs.json", _repair_inputs(plan, policy))
        return
    profile = _object(config["profiles"]["repair"])
    stage = run / "repair"
    if args.force and stage.exists():
        _clear(stage)
    stage.mkdir(parents=True, exist_ok=True)
    _write_json(stage / "repair_inputs.json", _repair_inputs(plan, policy))
    copied = _reuse_pose_cache(run, Path(str(plan["pose_cache_run"])))
    print(f"reused_pose_files={copied}", flush=True)
    sources = _sources(args, loop, profile, False)
    _bind_execution_sources(args, config, sources)
    sequences = {
        str(source["recording"]): _sequence_directory(loop, config, source, args)
        for source in sources
    }
    recordings = [str(source["recording"]) for source in sources]
    view_count = len(route_views(loop, str(config["route"]), profile["frame_limit"]))
    names = [str(name) for name in profile["conditions"]]
    conditions = [
        _matrix_condition(row, config) for row in config["matrix"] if str(row["name"]) in names
    ]
    policy = _repair_policy(config)
    _build_cues(args, config, loop, schedule, stage, sequences, conditions, view_count)
    _diagnose(config, loop, policy, stage, sequences, conditions, schedule)
    scale = _loss_scale(stage, recordings, _check_pairs(profile, view_count), config)
    _fit_fold(args, config, schedule, stage, recordings, conditions, scale, profile, view_count)
    summaries = _fit_summaries(
        stage, recordings, conditions, scale, _check_pairs(profile, view_count)
    )
    gates = _repair_gates(summaries, recordings)
    _write_json(stage / "gates.json", {"loss_c_px": scale, "folds": gates, "rows": summaries})
    if any(bool(row["gate"]["expand"]) for row in gates):
        print("correction gate expanded; corrected cues are not wired, fail closed", flush=True)
    else:
        print("correction gate did not expand; full paths stay on the nominal prior", flush=True)
    methods = _repair_methods(policy, frozen)
    smoke_conditions = _repair_subset(
        conditions, [str(name) for name in profile["smoke_conditions"]], profile["smoke_priors"]
    )
    _dispatch_smoke(
        args, config, loop, schedule, stage, run, sequences, smoke_conditions, methods, plan
    )
    historical_smoke = _historical_smoke(config, str(plan["smoke_recording"]))
    fallback = _fallback_acceptance(
        stage,
        str(plan["smoke_recording"]),
        int(plan["smoke_frame_limit"]),
        historical=historical_smoke,
    )
    _write_json(stage / "fallback_acceptance.json", fallback)
    _pose_matrix(
        args,
        config,
        loop,
        schedule,
        stage,
        run,
        sequences,
        conditions,
        methods,
        view_count,
        "sobol-0074-guard",
    )
    _oracle_matrix(args, config, loop, schedule, stage, sequences, conditions, policy, profile)
    _merge_tables(stage, view_count)
    _require_same_budget(stage, view_count)
    history = _history_delta(stage, Path(str(plan["history_stage"])))
    _write_json(stage / "history_delta.json", history)
    robust, completion, _worst, _mean = _method_eligibility(
        stage, "sobol-0074-guard", recordings, conditions, view_count
    )
    if robust:
        status, reason = "robust", "biased-prior engineering passed"
    elif completion:
        status, reason = "completion_only", "fallback finishes paths; biased accuracy is separate"
    else:
        status, reason = "unsolved", "completion and exact-prior accuracy were not both met"
    _write_json(
        stage / "decision.json",
        {
            "schedule": schedule,
            "profile": "repair",
            "schema_version": 2,
            "status": status,
            "operating_method": "sobol-0074-guard",
            "operating_reason": reason,
            "view_count": view_count,
            "gate_expanded": any(bool(row["gate"]["expand"]) for row in gates),
            "correction_applied_to_path": False,
            "correction_wiring": "absent",
            "gate_expand": [bool(row["gate"]["expand"]) for row in gates],
            "weights_searched": False,
            "policy": policy.as_dict(),
            "frozen_policy": frozen.as_dict(),
            "idealized_prior": (
                "A 0 degree prior is the true relative pose. "
                "The controlled bias keeps the camera-center step and is not a full IMU error."
            ),
            "acceptance": (
                "A finite-iteration solution may be accepted when the bound, disagreement, "
                "and check-residual rules pass. converged is recorded and is not an acceptance "
                "gate. An unestimable weighted step is not treated as convergence."
            ),
            "history_max_abs_rmse_m": history["max_abs_rmse_m"],
            "repair_parent": plan.get("provenance"),
            "smoke_recording": plan.get("smoke_recording"),
            "sources": plan.get("sources"),
            "fallback_acceptance": fallback,
            "history_status": history.get("status", "compared"),
        },
    )
    _write_repair_report(stage, schedule, gates, history)
    from scripts.analysis.simulation_tables import publish_in_place
    from scripts.plot.reliability_prior_robustness import plot_stage

    publish_in_place(
        stage / "frames.csv",
        "prior_robustness",
        stage,
        sources={recording: Path(path) for recording, path in sequences.items()},
    )

    destination = repo_root() / "out/plots/reliability_prior_robustness" / run.name
    if "prior-91adebc541e5" in str(destination):
        raise FeatureError("refusing to overwrite the historical prior-robustness figures")
    video = plot_stage(stage, destination, recording=str(config["demo_recording"]))
    print(f"plots={video} directory={destination}", flush=True)
    print(f"repair status={status} method=sobol-0074-guard", flush=True)


def _repair_gates(
    summaries: list[dict[str, float | str | bool]], recordings: list[str]
) -> list[dict[str, Any]]:
    folds = [{"name": "development", "train": recordings}]
    for held in recordings:
        folds.append(
            {
                "name": f"holdout-{held}",
                "train": [recording for recording in recordings if recording != held],
            }
        )
    rows = []
    for fold in folds:
        train = [str(recording) for recording in fold["train"]]
        chosen = [row for row in summaries if str(row["recording"]) in train]
        rows.append({"name": fold["name"], "train": train, "gate": correction_gate(chosen, train)})
    return rows


def _repair_subset(
    conditions: list[dict[str, Any]], names: list[str], priors: list[float]
) -> list[dict[str, Any]]:
    wanted = {float(prior) for prior in priors}
    rows = []
    for condition in conditions:
        if str(condition["name"]) not in names:
            continue
        copy = dict(condition)
        copy["priors"] = [float(prior) for prior in condition["priors"] if float(prior) in wanted]
        rows.append(copy)
    return rows


def _repair_policy(config: dict[str, Any]) -> Policy:
    bound = config.get("bound_parent")
    if isinstance(bound, dict):
        document = dict(_object(bound["policy"]))
        document.setdefault("origin", "parent")
        return _policy_from(document)
    path = _resolve(Path(str(config["repair_fold"])))
    document = _object(json.loads(path.read_text(encoding="utf-8")))
    found: Policy | None = None
    for row in document["finalists"]:
        if str(row["policy_id"]) == "sobol-0074":
            found = _policy_from(_object(row))
    if found is None:
        raise FeatureError("sobol-0074 is missing from the frozen development fold")
    expected = _object(config["repair_policy"])
    fields = (
        "spatial",
        "deformation",
        "temporal",
        "persistence",
        "residual",
        "threshold",
        "retain",
    )
    for key in fields:
        if abs(float(getattr(found, key)) - float(expected[key])) > 1e-9:
            raise FeatureError(f"frozen sobol-0074 {key} does not match the repair config")
    return found


def _repair_methods(policy: Policy, frozen: Policy) -> list[dict[str, Any]]:
    operating = _method("sobol-0074-guard", "policy-guard", "operating", policy)
    operating["guard"] = True
    frozen_guard = _method(f"{FROZEN_ID}-guard", "policy-guard", "guard", frozen)
    frozen_guard["guard"] = True
    plain = _method(FROZEN_ID, "policy", "frozen", frozen)
    plain["guard"] = False
    methods = [
        _method("unfiltered", "unfiltered", "reference", None),
        plain,
        frozen_guard,
        operating,
    ]
    residual = _method("sobol-0074-same-guard-residual", "residual-matched", "same-guard", policy)
    residual["guard"] = True
    methods.append(residual)
    for seed in (11, 22, 33):
        row = _method(
            f"sobol-0074-same-guard-random-{seed}", "random", "same-guard", policy, seed=seed
        )
        row["guard"] = True
        methods.append(row)
    budget = _method("sobol-0074-same-budget-residual", "budget-residual", "same-budget", policy)
    budget["guard"] = False
    methods.append(budget)
    for seed in (11, 22, 33):
        row = _method(
            f"sobol-0074-same-budget-random-{seed}",
            "budget-random",
            "same-budget",
            policy,
            seed=seed,
        )
        row["guard"] = False
        methods.append(row)
    return methods


def _reuse_pose_cache(run: Path, source_run: Path) -> int:
    source = source_run / "pose_cache"
    destination = run / "pose_cache"
    destination.mkdir(parents=True, exist_ok=True)
    if not source.is_dir():
        return 0
    copied = 0
    for path in source.glob("*.npz"):
        target = destination / path.name
        if target.exists():
            continue
        shutil.copy2(path, target)
        copied += 1
    return copied


def _require_fallback_split(stage: Path, recording: str, view_count: int) -> None:
    payload = _case_metrics(stage, recording, "primary", 0.5, view_count, "sobol-0074-guard")
    checked = 0
    for frame in payload["frames"]:
        if int(frame["frame"]) == 0:
            continue
        checked += 1
        if frame["branch"] != "fallback":
            raise FeatureError("102608b primary 0.5 did not fall back on every pair")
        if abs(float(frame["used_kept_fraction"]) - 1.0) > 1e-12:
            raise FeatureError("fallback used set is not the full candidate list")
        if int(frame["used_injected_rejected"]) != 0:
            raise FeatureError("fallback used set still rejects an injected point")
    if checked == 0:
        raise FeatureError("the fallback split check had no pairs")


def _require_same_budget(stage: Path, view_count: int) -> None:
    frames = list(csv.DictReader((stage / "frames.csv").open(newline="", encoding="utf-8")))
    grouped: dict[tuple[str, str, str, str], dict[str, str]] = {}
    budgets = {
        "sobol-0074-same-budget-residual",
        "sobol-0074-same-budget-random-11",
        "sobol-0074-same-budget-random-22",
        "sobol-0074-same-budget-random-33",
    }
    for row in frames:
        if row["view_count"] != str(view_count) or row["frame"] == "0":
            continue
        if row["method"] != "sobol-0074-guard" and row["method"] not in budgets:
            continue
        key = (row["recording"], row["condition"], row["prior_deg"], row["frame"])
        grouped.setdefault(key, {})[row["method"]] = row["used_scorable"]
    for key, methods in grouped.items():
        operating = methods.get("sobol-0074-guard")
        if operating is None:
            continue
        for name, value in methods.items():
            if value != operating:
                raise FeatureError(f"same-budget used count differs at {key} for {name}")


def _history_delta(stage: Path, source_stage: Path) -> dict[str, Any]:
    source_cases = source_stage / "cases.csv"
    if not source_cases.is_file():
        return {
            "status": "not_applicable",
            "reason": "the parent stage has no cases.csv to compare",
            "max_abs_rmse_m": None,
            "differences": [],
            "difference_count": 0,
        }
    old_rows = list(csv.DictReader(source_cases.open(newline="", encoding="utf-8")))
    new_rows = list(csv.DictReader((stage / "cases.csv").open(newline="", encoding="utf-8")))
    methods = {"unfiltered", FROZEN_ID, f"{FROZEN_ID}-guard", "sobol-0074-guard"}
    conditions = {"clean", "primary", "scattered"}

    def index(rows: list[dict[str, str]]) -> dict[tuple[str, str, str, str], dict[str, str]]:
        return {
            (row["recording"], row["condition"], row["prior_deg"], row["method"]): row
            for row in rows
            if row["method"] in methods and row["condition"] in conditions
        }

    old = index(old_rows)
    new = index(new_rows)
    if not any(key in new for key in old):
        return {
            "status": "not_applicable",
            "reason": (
                "no shared recording rows; historical RMSE is not a requirement for this source"
            ),
            "max_abs_rmse_m": None,
            "differences": [],
            "difference_count": 0,
        }
    deltas: list[dict[str, Any]] = []
    maximum = 0.0
    for key, previous in old.items():
        current = new.get(key)
        if current is None:
            continue
        if previous["complete"] != current["complete"]:
            deltas.append({"key": list(key), "complete_changed": True})
            continue
        old_rmse = previous["position_rmse_m"]
        new_rmse = current["position_rmse_m"]
        if old_rmse in ("", "None") or new_rmse in ("", "None"):
            continue
        delta = abs(float(new_rmse) - float(old_rmse))
        maximum = max(maximum, delta)
        if delta > 1e-9:
            deltas.append({"key": list(key), "abs_rmse_m": delta})
    return {
        "status": "compared",
        "max_abs_rmse_m": maximum,
        "differences": deltas[:20],
        "difference_count": len(deltas),
    }


def _oracle_matrix(
    args: argparse.Namespace,
    config: dict[str, Any],
    loop: dict[str, Any],
    schedule: str,
    stage: Path,
    sequences: dict[str, str],
    conditions: list[dict[str, Any]],
    policy: Policy,
    profile: dict[str, Any],
) -> None:
    view_count = len(route_views(loop, str(config["route"]), profile["frame_limit"]))
    tasks = []
    for recording, sequence in sequences.items():
        tasks.append(
            _common_task(config, loop, schedule, stage, recording, sequence, view_count, args)
            | {
                "kind": "oracle",
                "conditions": conditions,
                "pairs": _check_pairs(profile, view_count),
                "policy": policy.as_dict(),
            }
        )
    _map(int(args.jobs), tasks)


def _oracle_worker(task: dict[str, Any]) -> dict[str, str]:
    sequence = Path(str(task["sequence_dir"]))
    views = _slice_views(load_views(sequence / "truth" / "poses.csv"), task["frame_limit"])
    views = views[: int(task["view_count"])]
    homographies = load_homographies(sequence / "truth" / "homographies.npz", len(views))
    field = load_field(sequence / "truth" / "field.json")
    camera = COLOR.matrix()
    policy = _policy_from(_object(task["policy"]))
    for condition in task["conditions"]:
        for pair_index in task["pairs"]:
            path = (
                Path(str(task["stage"]))
                / "oracle_correction"
                / str(task["recording"])
                / str(condition["name"])
                / f"pair_{int(pair_index):04d}.json"
            )
            if path.is_file() and _saved_schedule(path) == str(task["schedule"]):
                continue
            previous = views[int(pair_index)]
            current = views[int(pair_index) + 1]
            matches, _labels, depth_mm, _key = load_labeled_matches(
                sequence,
                homographies,
                field,
                previous.index,
                current.index,
                int(pair_index),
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
                original, points, eligible, condition, f"{task['recording']} {pair_index}"
            )
            truth = truth_relative(previous, current)
            if not truth.ok or truth.rotation is None or truth.translation is None:
                _write_json(path, {"schedule": str(task["schedule"]), "ok": False})
                continue
            cues = match_cues(
                altered,
                depth_mm,
                PredictedMotion(truth.rotation, truth.translation),
                camera,
            )
            residual = np.array(
                [math.nan if cue.residual_px is None else float(cue.residual_px) for cue in cues]
            )
            finite = residual[np.isfinite(residual)]
            spatial = np.array(
                [1.0 if cue.spatial_cue is None else float(cue.spatial_cue) for cue in cues]
            )
            deformation = np.array(
                [1.0 if cue.deformation_cue is None else float(cue.deformation_cue) for cue in cues]
            )
            residual_only = np.array(
                [1.0 if cue.residual_only is None else float(cue.residual_only) for cue in cues]
            )
            scorable = np.array([bool(cue.scorable) for cue in cues])
            scores = fuse_scores(
                spatial, deformation, np.ones(len(cues)), np.ones(len(cues)), residual_only, policy
            )
            kept = select_kept(scores, scorable, policy.threshold, policy.retain)
            _write_json(
                path,
                {
                    "schedule": str(task["schedule"]),
                    "ok": True,
                    "diagnostic_only": True,
                    "pair": int(pair_index),
                    "truth_residual_p50_px": float(np.median(finite)) if len(finite) else None,
                    "truth_kept_fraction": float(len(kept) / max(1, len(cues))),
                    "note": "True relative pose rescored. Not a deployable candidate.",
                },
            )
    return {"recording": str(task["recording"]), "status": "measured"}


def _write_repair_report(
    stage: Path,
    schedule: str,
    gates: list[dict[str, Any]],
    history: dict[str, Any],
) -> None:
    decision = json.loads((stage / "decision.json").read_text(encoding="utf-8"))
    lines = [
        "# Prior repair",
        "",
        f"Schedule `{schedule[:12]}`. Weights were not searched.",
        "",
        f"Status: `{decision['status']}`. Operating method: `{decision['operating_method']}`.",
        str(decision["operating_reason"]),
        "",
        "Completion and accuracy stay separate. `kept_fraction` is the requested set.",
        "`used_kept_fraction` is the set passed to PnP. Those counts are solver inputs,",
        "not RANSAC inliers.",
        "",
        str(decision["acceptance"]),
        "",
        "Corrected-cue wiring is absent. A true gate does not launch a corrected path.",
        "",
        "## Gates",
        "",
        "```",
        json.dumps(gates, indent=2),
        "```",
        "",
        "## Requested and used",
        "",
        _repair_case_table(stage / "cases.csv"),
        "",
        "## Historical pose delta",
        "",
        f"Maximum absolute RMSE change versus prior-91adebc541e5: `{history['max_abs_rmse_m']}`.",
        f"Recorded differences: `{history['difference_count']}`.",
        "",
        "## Rerun",
        "",
        "```",
        "python -m scripts.analysis.rgbd.reliability.prior_robustness --profile repair",
        "python -m scripts.plot.reliability_prior_robustness --stage "
        f"out/analysis/rgbd/reliability/prior_robustness/prior-{schedule[:12]}/repair",
        "```",
        "",
    ]
    (stage / "report.md").write_text("\n".join(lines), encoding="utf-8")
    (stage / "commands.txt").write_text(
        "python -m scripts.analysis.rgbd.reliability.prior_robustness --profile repair\n"
        "python -m scripts.plot.reliability_prior_robustness --stage "
        f"out/analysis/rgbd/reliability/prior_robustness/prior-{schedule[:12]}/repair\n",
        encoding="utf-8",
    )


def _repair_case_table(path: Path) -> str:
    if not path.is_file():
        return "No case table was written."
    lines = [
        "| recording | condition | prior | method | role | complete | RMSE mm | "
        "requested | used | fallback |",
        "| --- | --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["condition"] not in ("clean", "primary", "scattered"):
                continue
            lines.append(
                f"| {row['recording']} | {row['condition']} | {row['prior_deg']} | "
                f"{row['method']} | {row['role']} | {row['complete']} | "
                f"{_milli_text(row['position_rmse_m'])} | {row['requested_kept_fraction']} | "
                f"{row['used_kept_fraction']} | {row['fallback_rate']} |"
            )
    return "\n".join(lines)


def _print_cost(
    name: str, profile: dict[str, Any], loop: dict[str, Any], config: dict[str, Any]
) -> None:
    views = len(route_views(loop, str(config["route"]), profile["frame_limit"]))
    conditions = len(config["matrix"])
    priors = len(config["matrix_priors"])
    recordings = len(profile["recordings"])
    fits = (
        recordings * conditions * priors * len(profile["check_pairs"]) * int(config["max_starts"])
    )
    print(
        f"profile={name} recordings={recordings} pairs={views - 1} conditions={conditions} "
        f"priors={priors} sobol={profile['sobol_count']} shortlist={profile['shortlist']} "
        f"finalists={profile['finalists']} fits={fits}",
        flush=True,
    )


def _map(jobs: int, tasks: list[dict[str, Any]]) -> list[dict[str, str]]:
    if not tasks:
        return []
    workers = max(1, min(4, jobs))
    if workers == 1 or len(tasks) == 1:
        return [_worker(task) for task in tasks]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(_worker, tasks))


def _saved_schedule(path: Path) -> str:
    if not path.is_file():
        return ""
    payload = json.loads(path.read_text(encoding="utf-8"))
    schedule = payload.get("schedule")
    return str(schedule) if isinstance(schedule, str) else ""


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(path)


def _write_csv(path: Path, fields: tuple[str, ...], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fields})


def _slice_views(views: tuple[Any, ...], frame_limit: int | None) -> tuple[Any, ...]:
    if frame_limit is None:
        return views
    return views[: int(frame_limit)]


def _require_match_cache(sequence: Path, pair_index: int) -> None:
    path = sequence / "cache" / "matches" / f"pair_{pair_index:04d}.npz"
    if not path.is_file():
        raise FeatureError(f"missing match cache {path}")


def _clear(path: Path) -> None:
    if path.is_symlink() or not path.is_dir():
        raise FeatureError(f"refusing to clear {path}")
    for child in sorted(path.rglob("*"), reverse=True):
        if child.is_file() or child.is_symlink():
            child.unlink()
        else:
            child.rmdir()
    path.rmdir()


def _object(value: object) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise FeatureError("expected an object")
    return cast(dict[str, Any], value)


def _resolve(path: Path) -> Path:
    return path if path.is_absolute() else repo_root() / path


if __name__ == "__main__":
    raise SystemExit(main())
