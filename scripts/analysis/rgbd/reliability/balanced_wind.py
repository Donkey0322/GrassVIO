"""Retune fixed-count reliability weights on two wind-condition schedules."""

from __future__ import annotations

import argparse
import math
import platform
import re
import shlex
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import scipy

from channels.calibration import COLOR
from channels.rgbd.pose.backprojection import DEPTH_UNIT_M, backproject, bilinear_depth
from channels.rgbd.pose.pnp import (
    MIN_POINTS,
    RANSAC_ITERATIONS,
    RANSAC_PX,
    estimate_pose,
    solve_correspondences,
)
from channels.rgbd.reliability.fingerprint import file_digest, schedule_hash
from channels.rgbd.reliability.joint_weights import (
    Policy,
    causal_tracks,
    control_policies,
    fuse_scores,
    matched_random_kept,
    matched_rank_kept,
    passes_guardrail,
    sobol_policies,
)
from channels.rgbd.reliability.matches import kept_scorable_count
from channels.rgbd.reliability.mixed_wind import CLASSES, MixedWind, inject, target_points
from channels.rgbd.simulation.files import filename
from channels.rgbd.simulation.loop_route import CameraView
from channels.rgbd.simulation.sequence import (
    load_views,
    read_color,
    render_known_sequence,
    texture_hash,
)
from channels.rgbd.trajectory.evaluation import (
    RelativeStep,
    accumulate,
    continuous_errors,
    orientation_rms,
    position_rmse,
    terminal_errors,
    truth_trajectory,
)
from scripts.analysis.rgbd.reliability.joint_search import (
    _cue_column,
    _pair_cues,
    _policy_from,
    _predecessors,
)
from scripts.analysis.rgbd.reliability.loop import (
    _realized_field,
    load_labeled_matches,
    route_views,
)
from scripts.analysis.rgbd.reliability.mixed_wind import (
    ROOT,
    check_injection,
    fingerprint_source,
    rate,
    read_json,
    read_pairs,
    write_csv,
    write_json,
)

MODULE = "scripts.analysis.rgbd.reliability.balanced_wind"
CONFIG = ROOT / "data/experiments/reliability_balanced_wind.json"
OUTPUT = ROOT / "out/analysis/rgbd/reliability/balanced_wind"
ASSIGNMENTS = ROOT / "data/experiments/sources.csv"
CONDITIONS = ("clean", "coherent", "local", "scattered", "mixed")
SEARCH = {"A": ("coherent",), "B": CONDITIONS[1:]}
WEIGHTS = ("spatial", "deformation", "temporal", "persistence", "residual")
CAMERA = COLOR.matrix()
POINT_GROUPS = (*CLASSES[1:], "static_correct")


@dataclass(frozen=True)
class Method:
    name: str
    policy: Policy | None = None
    random_seed: int | None = None


@dataclass(frozen=True)
class PairData:
    objects: np.ndarray
    targets: np.ndarray
    valid: np.ndarray
    groups: tuple[np.ndarray, ...]
    cues: tuple[tuple[np.ndarray, ...], ...]
    scorable: tuple[np.ndarray, ...]


@dataclass
class Case:
    source: dict[str, Any]
    condition: str
    priors: tuple[float, ...]
    views: tuple[CameraView, ...]
    pairs: list[PairData]
    injection_rows: list[dict[str, Any]]
    # Each map belongs to exactly one physical pair, with fixed inputs and solver seed.
    short_cache: dict[int, dict[bytes, tuple[RelativeStep, int, int]]]
    direct_pnp_checks: int


def build_source(
    source: dict[str, Any], config: dict[str, Any], joint: dict[str, Any], stage: Path
) -> dict[str, Any]:
    """Create a previously unused recording's clean simulation in this run."""
    if not source.get("build"):
        return source
    loop = read_json(ROOT / joint["loop_config"])
    path = stage / "simulations" / source["sequence"]
    texture = read_color(
        ROOT / "out/extract" / source["recording"] / "rgb" / filename(source["frame"], 6)
    )
    views = route_views(loop, joint["route"], None)
    rendered = render_known_sequence(
        texture_bgr=texture,
        recording=source["recording"],
        source_frame=source["frame"],
        route_name=joint["route"],
        views=views,
        field=_realized_field(loop, "none", joint["field_seed"]),
        destination=path,
        texture_hash=texture_hash(texture),
        border_px=loop["border_px"],
        minimum_valid_fraction=loop["minimum_valid_fraction"],
        interval_ns=loop["interval_ns"],
    )
    for i in range(len(views) - 1):
        load_labeled_matches(
            path,
            rendered.homographies,
            rendered.field,
            i,
            i + 1,
            i,
            loop["dynamic_motion_px"],
            loop["correspondence_px"],
            loop["correspondence_sensitivity_px"],
            loop["border_px"],
        )
    local_config = {**config, "simulation_root": str(path.parent)}
    return fingerprint_source(source, local_config, len(views), ASSIGNMENTS)


def injection_audit(
    source: dict[str, Any], condition: str, index: int, observed: Any, settings: MixedWind
) -> dict[str, Any]:
    eligible = int(observed.eligible.sum())
    groups = [observed.category == i for i in range(1, len(CLASSES))]
    active = observed.category > 0
    if not np.array_equal(np.sum(groups, axis=0), active):
        raise RuntimeError("overlapping injection classes")
    fractions = (settings.coherent_fraction, settings.local_fraction, settings.scattered_fraction)
    requested = [int(eligible * fraction) for fraction in fractions]
    magnitudes = np.linalg.norm(observed.delta_px, axis=1)
    realized = [int(group.sum()) for group in groups]
    if any(count > budget for count, budget in zip(realized, requested, strict=True)):
        raise RuntimeError("injection exceeded requested count")
    row = {
        "recording": source["recording"],
        "condition": condition,
        "pair_index": index,
        "source_frame": index,
        "target_frame": index + 1,
        "pool": len(active),
        "eligible": eligible,
        "active": int(active.sum()),
        "realized_fraction_eligible": rate(int(active.sum()), eligible),
        "realized_fraction_all": rate(int(active.sum()), len(active)),
        "requested_fraction_eligible": sum(fractions),
        "mixed_coexist": condition == "mixed" and all(realized),
    }
    points = target_points(observed.matches) - observed.delta_px
    points /= (COLOR.width, COLOR.height)
    for name, roi, budget, count in zip(
        CLASSES[1:3],
        (settings.coherent_roi, settings.local_roi),
        requested[:2],
        realized[:2],
        strict=True,
    ):
        bounds = np.asarray(roi).reshape(2, 2)
        inside = np.all((points >= bounds[0]) & (points < bounds[1]), axis=1)
        capacity = int(np.count_nonzero(inside & observed.eligible))
        row[f"{name}_roi_capacity"] = capacity
        row[f"{name}_roi_shortfall"] = max(0, budget - capacity)
        row[f"{name}_zero_displacement_or_boundary_rounding"] = min(budget, capacity) - count
    for name, group, budget in zip(
        ("all", *CLASSES[1:]), (active, *groups), (sum(requested), *requested), strict=True
    ):
        values = magnitudes[group]
        quantiles = np.quantile(values, [0, 0.1, 0.5, 0.9, 1]) if len(values) else [None] * 5
        row[f"{name}_requested"] = budget
        row[f"{name}_active"] = len(values)
        row[f"{name}_fraction_eligible"] = rate(len(values), eligible)
        for key, value in zip(("min", "p10", "median", "p90", "max"), quantiles, strict=True):
            row[f"{name}_{key}_px"] = value
    return row


def prepare_case(
    source: dict[str, Any],
    condition: str,
    frames: int,
    config: dict[str, Any],
    joint: dict[str, Any],
    smoke: bool,
) -> Case:
    cv2.setNumThreads(1)
    settings = MixedWind(**{**config["injection"], **config["condition_overrides"][condition]})
    views = load_views(ROOT / source["sequence_path"] / "truth/poses.csv")[:frames]
    source_points, targets, geometry, rows = [], [], [], []
    priors = tuple(config["priors_deg"])
    by_prior: list[list[tuple[np.ndarray, ...]]] = [[] for _ in priors]
    direct_checks = 0
    for i, pair in enumerate(read_pairs(source, frames)):
        args = (pair.original, pair.depth_mm, COLOR.width, COLOR.height, i, settings)
        observed = inject(*args, mixed=condition != "clean")
        check_injection(
            pair,
            observed,
            inject(*args, mixed=condition != "clean") if smoke else observed,
            settings,
        )
        row = injection_audit(source, condition, i, observed, settings)
        rows.append(row)
        if smoke and condition == "mixed" and not row["mixed_coexist"]:
            raise RuntimeError(f"smoke pair {i}: mixed injection did not realize all three classes")
        if smoke and condition != "clean" and not row["active"]:
            raise RuntimeError(f"smoke pair {i}: empty {condition} injection")
        source_xy = np.asarray([(p["x_a"], p["y_a"]) for p in pair.original]).reshape(-1, 2)
        target_xy = target_points(observed.matches)
        source_points.append(source_xy)
        targets.append(target_xy)
        depth_m = bilinear_depth(pair.depth_mm.astype(np.float64) * DEPTH_UNIT_M, source_xy)
        objects = np.zeros((len(source_xy), 3))
        objects[pair.valid] = backproject(source_xy[pair.valid], depth_m[pair.valid], CAMERA)
        if pair.static_correct is None:
            raise RuntimeError(
                f"{source['recording']} pair {i}: static-correct metadata unavailable"
            )
        groups = tuple(observed.category == code for code in range(1, len(CLASSES)))
        groups += ((observed.category == 0) & pair.static_correct,)
        geometry.append((objects, target_xy, pair.valid, groups))
        for prior, cues in zip(priors, by_prior, strict=True):
            measured = _pair_cues(
                observed.matches, pair.depth_mm, pair.truth, prior, joint["field_seed"], CAMERA
            )
            fields = ("spatial_cue", "deformation_cue", "residual_only", "innovation_px")
            cues.append(
                (
                    *(_cue_column(measured, name) for name in fields),
                    np.asarray([cue.scorable for cue in measured], dtype=bool),
                )
            )
        if smoke:
            for measured in (by_prior[0][-1], by_prior[-1][-1]):
                mask = measured[-1]
                budget = kept_scorable_count(int(mask.sum()), config["retain"])
                chosen = matched_rank_kept(measured[2], mask, budget)
                cv2.setRNGSeed(joint["solver_seed"])
                direct = estimate_pose(
                    tuple(observed.matches[j] for j in chosen), pair.depth_mm, CAMERA
                )
                cv2.setRNGSeed(joint["solver_seed"])
                prepared = solve_pair(*geometry[-1][:3], chosen)
                if (
                    not direct.ok
                    or not prepared.ok
                    or direct.inlier_indices != prepared.inlier_indices
                    or not np.allclose(direct.rotation, prepared.rotation, rtol=0, atol=1e-12)
                    or not np.allclose(direct.translation, prepared.translation, rtol=0, atol=1e-12)
                ):
                    raise RuntimeError(f"{condition} pair {i}: PnP parity check failed")
                direct_checks += 1
    predecessors = _predecessors(source_points, targets, joint["link_px"])
    ranked = []
    for scores in by_prior:
        temporal, persistence, _ = causal_tracks([row[3] for row in scores], predecessors)
        ranked.append(
            [
                ((spatial, deformation, ts, ps, residual), mask)
                for (spatial, deformation, residual, _, mask), ts, ps in zip(
                    scores, temporal, persistence, strict=True
                )
            ]
        )
    pairs = [
        PairData(
            *item, tuple(prior[i][0] for prior in ranked), tuple(prior[i][1] for prior in ranked)
        )
        for i, item in enumerate(geometry)
    ]
    print(
        f"prepared {source['recording']} {condition} ({len(pairs)} pairs, both priors)", flush=True
    )
    return Case(source, condition, priors, views, pairs, rows, {}, direct_checks)


def solve_pair(
    objects: np.ndarray, targets: np.ndarray, valid: np.ndarray, chosen: np.ndarray
) -> Any:
    usable = np.flatnonzero(valid[chosen])
    selected = chosen[usable]
    return solve_correspondences(len(chosen), usable, objects[selected], targets[selected], CAMERA)


def choose_indexes(
    method: Method,
    cue: tuple[np.ndarray, ...],
    scorable: np.ndarray,
    i: int,
    retain: float,
    baseline: float,
) -> np.ndarray:
    if method.name == "unfiltered":
        return np.arange(len(scorable))
    budget = kept_scorable_count(int(scorable.sum()), retain)
    if method.random_seed is not None:
        return matched_random_kept(scorable, budget, method.random_seed, i, i + 1)
    rank_values = (
        cue[-1] if method.policy is None else fuse_scores(*cue, method.policy, baseline=baseline)
    )
    return matched_rank_kept(rank_values, scorable, budget)


def metrics(
    steps: dict[int, RelativeStep], windows: list[list[int]], views: tuple[CameraView, ...]
) -> dict[str, Any]:
    positions, angles = [], []
    reached = first_failure = None
    endpoint_m = endpoint_deg = None
    reached_frames = scheduled_frames = 0
    for start, length in windows:
        estimate = accumulate([steps[i] for i in range(start, start + length)])
        truth = truth_trajectory(views[start : start + length + 1])
        pos, angle = continuous_errors(estimate, truth)
        positions.extend(pos)
        angles.extend(angle)
        reached = sum(frame.reached for frame in estimate)
        reached_frames += reached
        scheduled_frames += length + 1
        if reached <= length and first_failure is None:
            first_failure = start + reached
        endpoint_m, endpoint_deg = terminal_errors(estimate, truth)
    complete = first_failure is None
    return {
        "status": "complete" if complete else "failed",
        "scheduled_frames": scheduled_frames,
        "reached_frames": reached_frames,
        "frame_completion_rate": reached_frames / scheduled_frames,
        "successful_pnp_pairs": sum(step.ok for step in steps.values()),
        "scheduled_pnp_pairs": len(steps),
        "first_failed_source_frame": None if complete else first_failure - 1,
        "first_failed_target_frame": first_failure,
        "position_rmse_mm": 1000 * position_rmse(positions) if complete else None,
        "orientation_rms_deg": orientation_rms(angles) if complete else None,
        "terminal_position_mm": 1000 * endpoint_m
        if len(windows) == 1 and endpoint_m is not None
        else None,
        "terminal_orientation_deg": endpoint_deg if len(windows) == 1 else None,
    }


def measure(
    case: Case,
    methods: tuple[Method, ...],
    windows: list[list[int]],
    config: dict[str, Any],
    joint: dict[str, Any],
    phase: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], Counter]:
    indices = [i for start, length in windows for i in range(start, start + length)]
    steps: dict[tuple[float, str], dict[int, RelativeStep]] = {}
    point_rows = []
    stats: Counter = Counter()
    for i in indices:
        pair = case.pairs[i]
        cached = (
            case.short_cache.setdefault(i, {}) if phase == "short" else case.short_cache.get(i, {})
        )
        for prior, cue, scorable in zip(case.priors, pair.cues, pair.scorable, strict=True):
            budget = kept_scorable_count(int(scorable.sum()), config["retain"])
            for method in methods:
                chosen = choose_indexes(
                    method, cue, scorable, i, config["retain"], joint["baseline"]
                )
                keep = np.zeros(len(scorable), dtype=bool)
                keep[chosen] = True
                if method.name != "unfiltered":
                    if (
                        int(np.count_nonzero(scorable & keep)) != budget
                        or not np.all(keep[~scorable])
                        or np.any(chosen[1:] <= chosen[:-1])
                    ):
                        raise RuntimeError(
                            "selection violated the fixed paired budget or candidate order"
                        )
                    stats["rank_budget_checks"] += 1
                key = np.packbits(keep).tobytes()
                if key in cached:
                    stats["pnp_cache_hits"] += 1
                else:
                    cv2.setRNGSeed(joint["solver_seed"])
                    pose = solve_pair(pair.objects, pair.targets, pair.valid, chosen)
                    ok = bool(
                        pose.ok
                        and np.isfinite(pose.rotation).all()
                        and np.isfinite(pose.translation).all()
                    )
                    step = RelativeStep(
                        ok, pose.rotation if ok else None, pose.translation if ok else None
                    )
                    cached[key] = (step, pose.with_depth, pose.inliers)
                    stats["pnp_calls"] += 1
                step, valid_count, inliers = cached[key]
                steps.setdefault((prior, method.name), {})[i] = step
                if phase == "evaluation":
                    point_rows.append(
                        {
                            "recording": case.source["recording"],
                            "cohort": case.source["cohort"],
                            "condition": case.condition,
                            "prior_deg": prior,
                            "method": method.name,
                            "pair_index": i,
                            "source_frame": i,
                            "target_frame": i + 1,
                            "candidate_points": len(keep),
                            "scorable_points": int(scorable.sum()),
                            "rank_scorable_budget": budget,
                            "selected_points": len(chosen),
                            "selected_scorable_points": int(np.count_nonzero(scorable & keep)),
                            "pnp_valid_points": valid_count,
                            "pnp_inliers": inliers,
                            "pnp_ok": step.ok,
                            **{
                                f"{name}_points": int(group.sum())
                                for name, group in zip(POINT_GROUPS, pair.groups, strict=True)
                            },
                            **{
                                f"{name}_kept": int(np.count_nonzero(group & keep))
                                for name, group in zip(POINT_GROUPS, pair.groups, strict=True)
                            },
                        }
                    )
    rows = [
        {
            "recording": case.source["recording"],
            "cohort": case.source.get("cohort", "development"),
            "condition": case.condition,
            "prior_deg": prior,
            "method": method,
            **metrics(sequence, windows, case.views),
        }
        for (prior, method), sequence in steps.items()
    ]
    print(
        f"{phase} {case.source['recording']} {case.condition}: "
        f"{len(methods)} methods, {stats['pnp_calls']} solves, {stats['pnp_cache_hits']} hits",
        flush=True,
    )
    return rows, point_rows, stats


def rank_candidates(
    rows: list[dict[str, Any]],
    candidates: tuple[Policy, ...],
    search: str,
    guard: dict[str, float],
    finalists: set[str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    relevant = [row for row in rows if row["condition"] in ("clean", *SEARCH[search])]
    ref = {
        (r["recording"], r["condition"], r["prior_deg"]): r
        for r in relevant
        if r["method"] == "unfiltered"
    }
    by_method: dict[str, list[dict[str, Any]]] = {}
    for row in relevant:
        by_method.setdefault(row["method"], []).append(row)
    ranking, details = [], []
    for order, candidate in enumerate(candidates):
        name = candidate.policy_id
        if finalists is not None and name not in finalists:
            continue
        objective, failures, violations, missing = [], 0, 0, 0
        for row in by_method[name]:
            other = ref[row["recording"], row["condition"], row["prior_deg"]]
            error, unfiltered = row["position_rmse_mm"], other["position_rmse_mm"]
            complete = row["status"] == "complete"
            ref_complete = other["status"] == "complete"
            failures += not complete
            passed = score = None
            if row["condition"] == "clean":
                passed = passes_guardrail(
                    None if error is None else error / 1000,
                    row["orientation_rms_deg"],
                    None if unfiltered is None else unfiltered / 1000,
                    other["orientation_rms_deg"],
                    complete,
                    ref_complete,
                    **guard,
                )
                violations += not passed
            elif error is None or unfiltered is None:
                missing += 1
            else:
                score = math.log1p(error / max(unfiltered, 1.0))
                objective.append(score)
            details.append(
                {
                    "search": search,
                    **row,
                    "unfiltered_status": other["status"],
                    "unfiltered_position_rmse_mm": unfiltered,
                    "unfiltered_orientation_rms_deg": other["orientation_rms_deg"],
                    "clean_guard_pass": passed,
                    "normalized_objective": score,
                }
            )
        ranking.append(
            {
                "search": search,
                "candidate_order": order,
                **policy_record(candidate),
                "paths": len(by_method[name]),
                "failed_paths": failures,
                "clean_guard_violations": violations,
                "missing_objective_cells": missing,
                "objective_cells_scored": len(objective),
                "objective": None if not objective else math.fsum(objective) / len(objective),
                "eligible": not (failures or violations or missing),
            }
        )
    ranking.sort(
        key=lambda r: (
            not r["eligible"],
            r["failed_paths"],
            r["clean_guard_violations"],
            math.inf if r["objective"] is None else r["objective"],
            r["candidate_order"],
        )
    )
    for i, row in enumerate(ranking, 1):
        row["rank"] = i
    return ranking, details


def policy_record(policy: Policy) -> dict[str, Any]:
    return {
        "policy_id": policy.policy_id,
        **{name: getattr(policy, name) for name in WEIGHTS},
        "origin": policy.origin,
        "retain": policy.retain,
        "threshold": None,
    }


def policy_from_record(row: dict[str, Any]) -> Policy:
    return _policy_from({**row, "threshold": 0.0})


def case_methods(
    candidates: tuple[Policy, ...],
    condition: str,
    shortlisted: dict[str, set[str]] | None,
) -> tuple[Method, ...]:
    names = (
        None
        if shortlisted is None
        else {
            name
            for search, ids in shortlisted.items()
            if condition in ("clean", *SEARCH[search])
            for name in ids
        }
    )
    return (
        Method("unfiltered"),
        *(Method(p.policy_id, p) for p in candidates if names is None or p.policy_id in names),
    )


def run_measurements(
    cases: list[Case],
    methods: list[tuple[Method, ...]],
    windows: list[list[int]],
    config: dict[str, Any],
    joint: dict[str, Any],
    phase: str,
    jobs: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], Counter]:
    cv2.setNumThreads(1)
    rows, pairs = [], []
    stats: Counter = Counter()
    with ThreadPoolExecutor(max_workers=jobs) as executor:
        futures = [
            executor.submit(measure, case, group, windows, config, joint, phase)
            for case, group in zip(cases, methods, strict=True)
        ]
        for future in futures:
            summary, points, counters = future.result()
            rows.extend(summary)
            pairs.extend(points)
            stats.update(counters)
    return rows, pairs, stats


def prepare_cases(
    sources: list[dict[str, Any]],
    frames: int,
    config: dict[str, Any],
    joint: dict[str, Any],
    smoke: bool,
    jobs: int,
) -> list[Case]:
    with ProcessPoolExecutor(max_workers=jobs) as executor:
        futures = [
            executor.submit(prepare_case, source, condition, frames, config, joint, smoke)
            for source in sources
            for condition in CONDITIONS
        ]
        return [future.result() for future in futures]


def source_provenance(source: dict[str, Any]) -> dict[str, Any]:
    texture = ROOT / "out/extract" / source["recording"] / "rgb" / filename(source["frame"], 6)
    return {
        **source,
        "texture_path": str(texture.relative_to(ROOT)),
        "texture_sha256": file_digest(texture),
    }


def write_manifest(
    stage: Path,
    args: argparse.Namespace,
    config: dict[str, Any],
    joint: dict[str, Any],
    profile: dict[str, Any],
    development: list[dict[str, Any]],
    evaluation: list[dict[str, Any]],
    candidates: tuple[Policy, ...],
) -> str:
    code_paths = [
        Path(__file__),
        Path(__file__).with_name("mixed_wind.py"),
        Path(__file__).with_name("joint_search.py"),
        Path(__file__).with_name("loop.py"),
        ROOT / "scripts/plot/reliability_balanced_wind.py",
        ROOT / "src/channels/calibration.py",
        ROOT / "src/channels/geometry.py",
        *(
            ROOT / "src/channels/rgbd" / name
            for name in (
                "pose/pnp.py",
                "pose/backprojection.py",
                "pose/depth_alignment.py",
                "reliability/mixed_wind.py",
                "reliability/corruption.py",
                "reliability/matches.py",
                "reliability/joint_weights.py",
                "reliability/scoring.py",
                "reliability/motion.py",
                "reliability/prior_guard.py",
                "trajectory/evaluation.py",
                "simulation/sequence.py",
                "simulation/wind_motion.py",
            )
        ),
    ]
    inputs = (
        Path(args.config).resolve(),
        ROOT / config["joint_config"],
        ROOT / joint["loop_config"],
        ROOT / config["historical_decision"],
        ASSIGNMENTS,
    )
    manifest = {
        "schema_version": 1,
        "profile": args.profile,
        "config": config,
        "budget": profile,
        "development": development,
        "planned_evaluation": evaluation,
        "search_conditions": SEARCH,
        "candidate_order": [p.policy_id for p in candidates],
        "candidate_sha256": schedule_hash([policy_record(p) for p in candidates]),
        "selection": {
            "retained_scorable_fraction": config["retain"],
            "threshold": None,
            "guard": False,
            "keep_all_unscorable": True,
            "ties": "ascending candidate index",
        },
        "solver": {
            "seed": joint["solver_seed"],
            "ransac_px": RANSAC_PX,
            "ransac_iterations": RANSAC_ITERATIONS,
            "minimum_points": MIN_POINTS,
            "fallback": False,
        },
        "scoring": {
            "baseline": joint["baseline"],
            "link_px": joint["link_px"],
            "prior_axis_seed": joint["field_seed"],
        },
        "versions": {
            "python": platform.python_version(),
            "opencv": cv2.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "config_sha256": {str(path): file_digest(path) for path in inputs},
        "code_sha256": {str(path.relative_to(ROOT)): file_digest(path) for path in code_paths},
    }
    digest = schedule_hash(manifest)
    write_json(
        stage / "manifest.json", {**manifest, "schedule_sha256": digest, "run_id": args.run_id}
    )
    command = shlex.join(
        (
            ".venv/bin/python",
            "-m",
            MODULE,
            "--profile",
            args.profile,
            "--jobs",
            str(args.jobs),
            "--config",
            args.config,
            "--run-id",
            args.run_id,
        )
    )
    (stage / "command.txt").write_text(f"PYTHONPATH=src {command}\n")
    return digest


def evaluation_methods(
    decision_path: Path,
    expected: str,
    historical: Policy,
    config: dict[str, Any],
) -> tuple[Method, ...]:
    frozen = read_json(decision_path)
    if frozen["state"] != "frozen" or frozen["schedule_sha256"] != expected:
        raise RuntimeError("evaluation requires the frozen decision for this schedule")
    a, b = (policy_from_record(frozen["selections"][name]["policy"]) for name in ("A", "B"))
    return (
        Method("A", a),
        Method("B", b),
        Method("historical", historical),
        Method("unfiltered"),
        Method("residual-only"),
        *(Method(f"random-{s}", random_seed=s) for s in config["random_seeds"]),
        Method("B-spatial-zero", replace(b, spatial=0.0)),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--config", default=str(CONFIG.relative_to(ROOT)))
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", args.run_id) or args.jobs < 1:
        parser.error("invalid run ID or job count")
    start = time.monotonic()
    stage = OUTPUT / args.run_id
    stage.mkdir(parents=True)
    print(f"Output: {stage}", flush=True)
    config = read_json(Path(args.config))
    joint = read_json(ROOT / config["joint_config"])
    guard = read_json(ROOT / joint["loop_config"])["guardrails"]
    historical = _policy_from(read_json(ROOT / config["historical_decision"])["policy"])
    if historical.policy_id != "sobol-0218":
        raise ValueError("unexpected historical reference")
    smoke = args.profile == "smoke"
    profile = config["profiles"][args.profile]
    frames = profile["frames"]
    short_windows = profile["short_windows"]
    short_indices = [i for begin, length in short_windows for i in range(begin, begin + length)]
    if not short_indices or min(short_indices) < 0 or max(short_indices) >= frames - 1:
        raise ValueError("short windows must lie on the scheduled path")
    if len(short_indices) != len(set(short_indices)):
        raise ValueError("short windows overlap")
    planned_development, planned_evaluation = config["development"], config["evaluation"]
    training_ids, evaluation_ids = (
        [source["recording"] for source in group]
        for group in (planned_development, planned_evaluation)
    )
    if (
        len(set(training_ids + evaluation_ids)) != len(training_ids) + len(evaluation_ids)
        or not training_ids
        or not evaluation_ids
    ):
        raise ValueError("recordings must be distinct within and across the two splits")
    dev = planned_development[:1] if smoke else planned_development
    ev = (
        [next(s for s in planned_evaluation if not s.get("build"))] if smoke else planned_evaluation
    )
    development = [fingerprint_source(source, config, frames, ASSIGNMENTS) for source in dev]
    planned = [source_provenance(source) for source in ev]
    candidates = tuple(
        replace(p, threshold=0.0, retain=config["retain"])
        for p in (
            *sobol_policies(
                profile["sobol_count"],
                joint["sobol_seed"],
                search_temporal=True,
                search_persistence=True,
            ),
            replace(historical, origin="historical_reference"),
            *control_policies(search_temporal=True, search_persistence=True),
        )
    )
    if len({p.policy_id for p in candidates}) != len(candidates):
        raise ValueError("candidate IDs must be distinct")
    schedule = write_manifest(stage, args, config, joint, profile, development, planned, candidates)
    write_csv(stage / "candidates.csv", [policy_record(p) for p in candidates])
    full_windows = [[0, frames - 1]]
    cases = prepare_cases(development, frames, config, joint, smoke, args.jobs)
    write_csv(
        stage / "development_injection_by_pair.csv", [r for c in cases for r in c.injection_rows]
    )
    short, _, short_stats = run_measurements(
        cases,
        [case_methods(candidates, c.condition, None) for c in cases],
        short_windows,
        config,
        joint,
        "short",
        args.jobs,
    )
    shortlist = {}
    short_ranks, short_details = [], []
    for search in SEARCH:
        ranking, details = rank_candidates(short, candidates, search, guard)
        short_ranks.extend(ranking)
        short_details.extend(details)
        shortlist[search] = {row["policy_id"] for row in ranking[: profile["finalists"]]}
    write_csv(stage / "short_ranking.csv", short_ranks)
    write_csv(stage / "short_paths.csv", short_details)
    full, _, full_stats = run_measurements(
        cases,
        [case_methods(candidates, c.condition, shortlist) for c in cases],
        full_windows,
        config,
        joint,
        "full",
        args.jobs,
    )
    selections = {}
    full_ranks, full_details = [], []
    for search in SEARCH:
        ranking, details = rank_candidates(full, candidates, search, guard, shortlist[search])
        full_ranks.extend(ranking)
        full_details.extend(details)
        winner = ranking[0]
        selections[search] = {
            "policy": policy_record(policy_from_record(winner)),
            "qualification": "qualified" if winner["eligible"] else "exploratory",
            "ranking": winner,
            "training_conditions": SEARCH[search],
            "clean_guardrails": [
                r
                for r in details
                if r["condition"] == "clean" and r["method"] == winner["policy_id"]
            ],
            "selection_reason": "qualified minimum normalized objective"
            if winner["eligible"]
            else (
                "no qualified finalist. Fewest failed paths, then violated clean cells, "
                "then normalized objective"
            ),
        }
    write_csv(stage / "full_ranking.csv", full_ranks)
    write_csv(stage / "full_paths.csv", full_details)
    direct_checks = sum(c.direct_pnp_checks for c in cases)
    development_mixed = [r for c in cases if c.condition == "mixed" for r in c.injection_rows]
    del cases

    decision_path = stage / "decision.json"
    decision = {
        "state": "frozen",
        "frozen_at_utc": datetime.now(UTC).isoformat(),
        "run_id": args.run_id,
        "profile": args.profile,
        "schedule_sha256": schedule,
        "selections": selections,
        "clean_guardrail_allowances": guard,
        "development_input_sha256": {s["recording"]: s["input_sha256"] for s in development},
        "candidate_sha256": schedule_hash([policy_record(p) for p in candidates]),
        "candidate_order_tie_break": True,
    }
    write_json(decision_path, decision)
    decision_hash = file_digest(decision_path)
    print(
        "frozen "
        + ", ".join(
            f"{k}={v['policy']['policy_id']} ({v['qualification']})" for k, v in selections.items()
        ),
        flush=True,
    )

    methods = evaluation_methods(decision_path, schedule, historical, config)
    evaluation_started = datetime.now(UTC).isoformat()
    with ProcessPoolExecutor(max_workers=args.jobs) as executor:
        builds = {
            source["recording"]: executor.submit(build_source, source, config, joint, stage)
            for source in ev
            if source.get("build")
        }
        evaluated = [
            builds[s["recording"]].result()
            if s["recording"] in builds
            else fingerprint_source(s, config, frames, ASSIGNMENTS)
            for s in ev
        ]
    if any(
        source["texture_file_sha256"] != entry["texture_sha256"]
        for source, entry in zip(evaluated, planned, strict=True)
    ):
        raise RuntimeError("evaluation source changed after planning")
    write_json(
        stage / "evaluation_manifest.json",
        {
            "started_at_utc": evaluation_started,
            "decision_sha256": decision_hash,
            "sources": evaluated,
            "methods": [method.name for method in methods],
            "ablation_qualification": selections["B"]["qualification"],
        },
    )
    cases = prepare_cases(evaluated, frames, config, joint, smoke, args.jobs)
    evaluation_injection = [r for c in cases for r in c.injection_rows]
    write_csv(stage / "evaluation_injection_by_pair.csv", evaluation_injection)
    summary, pairs, evaluation_stats = run_measurements(
        cases,
        [methods for _ in cases],
        full_windows,
        config,
        joint,
        "evaluation",
        args.jobs,
    )
    direct_checks += sum(c.direct_pnp_checks for c in cases)
    del cases
    if file_digest(decision_path) != decision_hash:
        raise RuntimeError("frozen decision changed during evaluation")
    write_csv(stage / "evaluation_points_by_pair.csv", pairs)

    from scripts.plot.reliability_balanced_wind import write_results

    write_results(stage, summary, pairs, decision)
    write_json(
        stage / "validation.json",
        {
            "status": "passed",
            "profile": args.profile,
            "recording_split_disjoint": True,
            "common_candidate_count": len(candidates),
            "common_coherent_inputs": True,
            "common_short_windows": short_windows,
            "finalists_per_search": profile["finalists"],
            "decision_frozen_before_evaluation": decision["frozen_at_utc"] < evaluation_started,
            "frozen_decision_sha256": decision_hash,
            "threshold_bypassed": True,
            "fallback": False,
            "direct_pnp_parity_checks": direct_checks,
            "mixed_coexistence": {
                label: {
                    "pairs": len(rows),
                    "all_three_present": sum(r["mixed_coexist"] for r in rows),
                }
                for label, rows in (
                    ("development", development_mixed),
                    ("evaluation", [r for r in evaluation_injection if r["condition"] == "mixed"]),
                )
            },
            "short": dict(short_stats),
            "full": dict(full_stats),
            "evaluation": dict(evaluation_stats),
            "elapsed_seconds": round(time.monotonic() - start, 3),
        },
    )
    print("Complete.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
