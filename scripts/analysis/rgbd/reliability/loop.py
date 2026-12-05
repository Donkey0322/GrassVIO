"""Closed-route comparison of RGB-D VO before and after reliability filtering.

Ground truth comes from the absolute camera views. Unfiltered and filtered
solves share SIFT matches, aligned depth, and the PnP seed. Truth labels are
diagnostic except for the explicitly named oracle. Nothing is fitted to the path.
"""

# OpenCV and NumPy stubs leave image and solver values partially unknown.
# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false
# pyright: reportUnknownVariableType=false, reportUnknownMemberType=false

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
import sys
from collections import defaultdict
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import cv2
import numpy as np

from channels.calibration import COLOR, DEPTH, DEPTH_SCALE, DEPTH_TO_COLOR
from channels.geometry import format_float64
from channels.rgbd.method.errors import FeatureError
from channels.rgbd.method.registry import match_method
from channels.rgbd.method.selection import select_matches
from channels.rgbd.method.types import MatchPair
from channels.rgbd.pose.backprojection import DEPTH_UNIT_M, MIN_DEPTH_M, bilinear_depth
from channels.rgbd.pose.depth_alignment import align_depth_to_color
from channels.rgbd.pose.pnp import MIN_POINTS, RANSAC_ITERATIONS, RANSAC_PX, estimate_pose
from channels.rgbd.reliability.config import load_weight_artifact
from channels.rgbd.reliability.fingerprint import (
    LEGACY_CALIBRATION,
    LEGACY_CUE_SCALES,
    LEGACY_MATCHER_CODE,
    LEGACY_RENDERER_CODE,
    LEGACY_SOLVER_CODE,
    canonical_json,
    code_digest,
    legacy_cache_allowed,
    schedule_hash,
)
from channels.rgbd.reliability.matches import MatchCues, fuse_match_cues, match_cues
from channels.rgbd.reliability.residual_fusion import adjust_pair_scores
from channels.rgbd.reliability.scoring import (
    DEFORMATION_SCALE_PX,
    MIN_NEIGHBORS,
    NEIGHBORHOOD_PX,
    RESIDUAL_SCALE_PX,
    SPATIAL_SCALE_PX,
    TEMPORAL_SCALE_PX,
    PredictedMotion,
)
from channels.rgbd.reliability.selection import (
    POLICY_VERSION,
    PolicyObservation,
    SelectionPolicy,
    choose_policy,
    oracle_indexes,
    random_indexes,
    ranked_indexes,
    residual_indexes,
    scorable_kept,
    score_indexes,
)
from channels.rgbd.reliability.settings import (
    DEFAULT_GUARDRAILS,
    DEFAULT_OBJECTIVE,
    guardrails_from_document,
    objective_from_document,
    tolerances_from_document,
)
from channels.rgbd.simulation.closed_routes import (
    endpoint_residual,
    legacy_control_views,
    smooth_closed_views,
    square_control_views,
)
from channels.rgbd.simulation.files import filename
from channels.rgbd.simulation.sequence import (
    LOOP_GENERATOR_VERSION,
    load_field,
    load_homographies,
    read_color,
    render_known_sequence,
    texture_hash,
)
from channels.rgbd.simulation.sequence import (
    _known_identity as known_sequence_identity,  # pyright: ignore[reportPrivateUsage]
)
from channels.rgbd.simulation.wind_motion import (
    PRIOR_VERSION,
    TIMED_FIELD_VERSION,
    WindProfile,
    bias_axis,
    center_preserving_prior,
    classify_correspondence,
    realize_timed_field,
)
from channels.rgbd.trajectory.evaluation import (
    RelativeStep,
    accumulate,
    completed,
    continuous_errors,
    displacement_mm,
    orientation_rms,
    pair_errors,
    position_rmse,
    quantile,
    return_errors,
    rotation_magnitude_deg,
    step_displacement,
    terminal_errors,
    traveled_distance_m,
    truth_relative,
    truth_trajectory,
    window_errors,
    within_engineering_tolerance,
)
from extract.recording import ensure_extract
from extract.repo import repo_root
from scripts.analysis.support.inputs import source_assignments

MODULE = "scripts.analysis.rgbd.reliability.loop"
METRIC_VERSION = "reliability-loop-metric-1"
SOLVER_VERSION = f"epnp-ransac-{RANSAC_PX:g}px-{RANSAC_ITERATIONS}-min{MIN_POINTS}"
STAGE_ORDER = ("calibration", "diagnostic", "development", "confirmation", "long_run")


@dataclass(frozen=True)
class SequenceTask:
    """One physical sequence. Policies and priors are solved inside the worker."""

    recording: str
    source_frame: int
    route: str
    wind: str
    field_seed: int
    role: str
    texture_path: str
    expected_sha256: str
    simulation_dir: str
    checkpoint_dir: str
    config_path: str
    weights_path: str
    frame_limit: int | None
    priors: tuple[float, ...]
    pnp_seeds: tuple[int, ...]
    policies: tuple[tuple[Any, ...], ...]
    schedule_hash: str
    force: bool


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    try:
        if args.profile == "full":
            return _run_full(args)
        return _run_profile(args, args.profile, Path(args.selection) if args.selection else None)
    except (OSError, FeatureError, ValueError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


def run_sequence_task(task: SequenceTask) -> dict[str, str]:
    """Render, match, and solve one sequence. Completed checkpoints are reused."""
    checkpoint = Path(task.checkpoint_dir)
    if checkpoint_reusable(checkpoint, task.schedule_hash) and not task.force:
        saved = json.loads((checkpoint / "done.json").read_text(encoding="utf-8"))
        return {"sequence_id": str(saved["sequence_id"]), "status": "reused"}
    config = _read_json(Path(task.config_path))
    views = _route_views(config, task.route, task.frame_limit)
    texture = read_color(Path(task.texture_path))
    digest = hashlib.sha256(Path(task.texture_path).read_bytes()).hexdigest()
    if digest != task.expected_sha256:
        raise FeatureError(f"{task.texture_path} hash {digest} does not match the tracked manifest")
    wind_document = _object(config["winds"], "winds")[task.wind]
    wind = _object(wind_document, task.wind)
    profile = WindProfile(
        task.wind,
        _number(wind, "amplitude_px"),
        _number(wind, "wavelength_px"),
        _number(wind, "area_fraction"),
        bool(wind["coherent"]),
    )
    period = _floats(config, "wind_period_s")
    field = realize_timed_field(
        profile,
        task.field_seed,
        (COLOR.height, COLOR.width),
        interval_ns=_integer(config, "interval_ns"),
        low_s=period[0],
        high_s=period[1],
    )
    artifact = load_weight_artifact(Path(task.weights_path))
    _require_scales(artifact.radius_px, artifact.min_neighbors, artifact)
    rendered = render_known_sequence(
        texture_bgr=texture,
        recording=task.recording,
        source_frame=task.source_frame,
        route_name=task.route,
        views=views,
        field=field,
        destination=Path(task.simulation_dir),
        texture_hash=texture_hash(texture),
        border_px=_integer(config, "border_px"),
        minimum_valid_fraction=_number(config, "minimum_valid_fraction"),
        interval_ns=_integer(config, "interval_ns"),
        force=False,
    )
    sequence_id = Path(task.simulation_dir).name
    policies = tuple(_policy_from_task(item) for item in task.policies)
    _solve_sequence(
        task, rendered.path, views, policies, artifact.weights, artifact.radius_px, config
    )
    checkpoint.mkdir(parents=True, exist_ok=True)
    _write_json(
        checkpoint / "done.json",
        {
            "sequence_id": sequence_id,
            "schedule_hash": task.schedule_hash,
            "frames": len(views),
            "minimum_valid_fraction": rendered.minimum_valid_fraction,
            "status": "complete",
            "tables": {
                name: _table_stat(checkpoint / name)
                for name in ("cases.csv", "pairs.csv", "trajectory.csv", "diagnostics.csv")
            },
        },
    )
    print(f"sequence {sequence_id}", flush=True)
    return {"sequence_id": sequence_id, "status": "complete"}


def _solve_sequence(
    task: Any, path: Any, views: Any, policies: Any, weights: Any, radius_px: Any, config: Any
) -> None:
    truth = truth_trajectory(views)
    homographies = load_homographies(path / "truth" / "homographies.npz", len(views))
    field = load_field(path / "truth" / "field.json")
    camera = COLOR.matrix()
    interval_ns = _integer(config, "interval_ns")
    dynamic_px = _number(config, "dynamic_motion_px")
    correct_px = _number(config, "correspondence_px")
    sensitivity_px = _number(config, "correspondence_sensitivity_px")
    border_px = _integer(config, "border_px")
    pair_store: dict[tuple[str, float, int], list[RelativeStep]] = {}
    diagnostics: list[dict[str, str]] = []
    unfiltered: dict[int, list[RelativeStep]] = {}
    sequence_id = path.name
    for index, (previous, current) in enumerate(zip(views, views[1:], strict=False)):
        matches, labels, depth_mm, match_key = _pair_inputs(
            path,
            homographies,
            field,
            previous.index,
            current.index,
            index,
            dynamic_px,
            correct_px,
            sensitivity_px,
            border_px,
            task.force,
        )
        truth_step = truth_relative(previous, current)
        depth_valid = _depth_valid(matches, depth_mm)
        for bias in task.priors:
            axis = bias_axis(task.field_seed, bias)
            assert truth_step.rotation is not None and truth_step.translation is not None
            predicted_rotation, predicted_translation = center_preserving_prior(
                truth_step.rotation, truth_step.translation, bias, axis
            )
            cues = _cues_cached(
                path,
                match_key,
                depth_mm,
                matches,
                predicted_rotation,
                predicted_translation,
                camera,
                radius_px,
                task.force,
            )
            base_scores = fuse_match_cues(cues, weights)
            scores_for_weight: dict[float, tuple[Any, ...]] = {0.0: base_scores}
            budgets: dict[str, int] = {}
            for policy in policies:
                weight = float(policy.residual_weight)
                if weight not in scores_for_weight:
                    scores_for_weight[weight] = adjust_pair_scores(base_scores, cues, weight)
                scores = scores_for_weight[weight]
                indexes = _indexes(
                    policy,
                    matches,
                    scores,
                    cues,
                    budgets,
                    labels,
                    depth_valid,
                    previous.index,
                    current.index,
                )
                if policy.kind in {"ranked", "score"} and indexes is not None:
                    budgets[policy.policy_id] = scorable_kept(indexes, scores)
                for pnp_seed in task.pnp_seeds:
                    step, inliers, with_depth, reprojection = _solve_cached(
                        path,
                        match_key,
                        depth_mm,
                        matches,
                        indexes,
                        pnp_seed,
                        camera,
                        task.force,
                    )
                    key = (policy.policy_id, bias, pnp_seed)
                    pair_store.setdefault(key, []).append(step)
                    if policy.kind == "unfiltered" and bias == task.priors[0]:
                        unfiltered.setdefault(pnp_seed, []).append(step)
                    diagnostics.append(
                        _diagnostic_row(
                            sequence_id,
                            index,
                            policy,
                            bias,
                            pnp_seed,
                            matches,
                            labels,
                            depth_valid,
                            indexes,
                            inliers,
                            with_depth,
                            reprojection,
                        )
                    )
    _write_checkpoint(
        task, path, views, truth, pair_store, unfiltered, diagnostics, interval_ns, sequence_id
    )


def _indexes(
    policy: Any,
    matches: Any,
    scores: Any,
    cues: Any,
    budgets: Any,
    labels: Any,
    depth_valid: Any,
    source_index: Any,
    target_index: Any,
) -> Any:
    if policy.kind == "unfiltered":
        return tuple(range(len(matches)))
    if policy.kind == "ranked":
        return ranked_indexes(scores, policy.parameter)
    if policy.kind == "score":
        return score_indexes(scores, policy.parameter)
    if policy.kind == "residual":
        return residual_indexes(cues, scores, budgets[policy.budget_of])
    if policy.kind == "random":
        return random_indexes(
            scores, budgets[policy.budget_of], policy.seed, source_index, target_index
        )
    if policy.kind == "oracle":
        return oracle_indexes(
            [label.static_correct for label in labels],
            depth_valid,
            minimum=MIN_POINTS,
        )
    raise FeatureError(f"unknown policy kind {policy.kind}")


def _run_profile(args: argparse.Namespace, profile: str, selection: Path | None) -> int:
    config_path = _resolve(args.config)
    config = _read_json(config_path)
    if profile not in _object(config["profiles"], "profiles"):
        raise FeatureError(f"unknown profile {profile}")
    needs_selection = profile in {"confirmation", "long_run"} and not (args.dry_run or args.list)
    if needs_selection and (selection is None or not selection.is_file()):
        raise FeatureError(f"{profile} requires --selection from the development run")
    settings = _object(_object(config["profiles"], "profiles")[profile], profile)
    source_root = (
        _resolve(args.source_root) if args.source_root else repo_root() / "out" / "extract"
    )
    data_root = _resolve(args.data) if args.data else repo_root() / "data"
    manifest = _resolve(args.sources)
    dry_run = bool(args.dry_run or args.list)
    sources = _assigned_sources(
        config,
        manifest,
        source_root,
        data_root,
        str(settings["role"]),
        args.recording,
        dry_run,
    )
    if bool(settings.get("first_source_only")):
        sources = sources[:1]
    policies = _policies(config, settings, selection)
    weight_path = _resolve(args.weights or Path(str(config["weights"])))
    artifact = load_weight_artifact(weight_path)
    _require_scales(artifact.radius_px, artifact.min_neighbors, artifact)
    weight_hash = hashlib.sha256(weight_path.read_bytes()).hexdigest()
    schedule = _schedule_hash(profile, settings, sources, policies, weight_hash, config)
    run_id = f"{profile}-{schedule[:12]}"
    out = (
        _resolve(args.out)
        if args.out
        else repo_root() / "out" / "analysis" / "rgbd" / "reliability" / "loop" / run_id
    )
    simulation_root = (
        _resolve(args.simulation_root)
        if args.simulation_root
        else repo_root() / "out" / "simulation" / "rgbd" / "reliability_loop"
    )
    counts = _plan_counts(config, settings, sources, policies)
    if dry_run:
        _print_plan(profile, run_id, counts, out, simulation_root)
        missing = [row["path"] for row in sources if row.get("missing") == "yes"]
        for path in missing:
            print(f"missing source image: {path}")
        return 0
    _reject_stale(out, schedule, bool(args.force))
    if args.jobs < 1:
        raise FeatureError("--jobs must be at least 1")
    out.mkdir(parents=True, exist_ok=True)
    tasks = [
        _task(
            config_path,
            weight_path,
            simulation_root,
            out,
            source,
            route,
            wind,
            seed,
            settings,
            policies,
            schedule,
            bool(args.force),
        )
        for source in sources
        for route in _strings(settings, "routes")
        for wind in _strings(settings, "winds")
        for seed in _integers(settings, "field_seeds")
    ]
    print(f"run {run_id}: {len(tasks)} sequences", flush=True)
    worker = _worker_entry()
    if args.jobs == 1:
        results = [worker(task) for task in tasks]
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            results = list(pool.map(worker, tasks))
    _merge_checkpoints(out, tasks)
    _write_documents(
        out, config_path, weight_path, config, profile, run_id, schedule, weight_hash, results
    )
    _write_source_table(out, sources)
    _write_outcome_tables(out)
    if profile == "development":
        _write_selection(out, config, sources)
    if profile == "calibration":
        blocked = _write_calibration(out, config)
        if blocked:
            print("calibration blocked later stages", flush=True)
            return 2
    _write_report(out, config, profile, run_id, weight_hash)
    _write_previews(out, simulation_root)
    from scripts.analysis.simulation_tables import publish_in_place

    publish_in_place(out / "trajectories.csv", "loop", simulation_root)
    print(f"analysis: {out}", flush=True)
    print(
        "plot: python -m scripts.plot.reliability_loop "
        f"--input {out} --out {repo_root() / 'out' / 'plots' / 'reliability_loop' / run_id}",
        flush=True,
    )
    return 0


def _run_full(args: argparse.Namespace) -> int:
    parent = (
        _resolve(args.out)
        if args.out
        else repo_root() / "out" / "analysis" / "rgbd" / "reliability" / "loop" / "full"
    )
    if args.dry_run or args.list:
        for profile in STAGE_ORDER:
            stage_args = argparse.Namespace(**vars(args))
            stage_args.profile = profile
            stage_args.out = parent / profile
            selection_path = parent / "development" / "policy_selection.json"
            code = _run_profile(
                stage_args,
                profile,
                selection_path if selection_path.is_file() else None,
            )
            if code != 0:
                return code
        return 0
    parent.mkdir(parents=True, exist_ok=True)
    selection: Path | None = None
    for profile in STAGE_ORDER:
        stage_args = argparse.Namespace(**vars(args))
        stage_args.profile = profile
        stage_args.out = parent / profile
        stage_args.list = False
        stage_args.dry_run = False
        code = _run_profile(stage_args, profile, selection)
        if profile == "calibration" and code == 2:
            print(f"full stopped after blocked calibration: {parent / 'calibration'}", flush=True)
            return 2
        if code != 0:
            return code
        if profile == "development":
            selection = parent / "development" / "policy_selection.json"
    print(f"full: {parent}", flush=True)
    return 0


def _write_checkpoint(
    task: Any,
    path: Any,
    views: Any,
    truth: Any,
    pair_store: Any,
    unfiltered: Any,
    diagnostics: Any,
    interval_ns: Any,
    sequence_id: Any,
) -> None:
    tolerances = _tolerances(_read_json(Path(task.config_path)))
    checkpoint = Path(task.checkpoint_dir)
    checkpoint.mkdir(parents=True, exist_ok=True)
    cases: list[dict[str, str]] = []
    pairs: list[dict[str, str]] = []
    trajectories: list[dict[str, str]] = []
    truth_steps = [
        truth_relative(previous, current)
        for previous, current in zip(views, views[1:], strict=False)
    ]
    kept_fraction = _mean_kept(diagnostics)
    for (policy_id, bias, pnp_seed), steps in sorted(pair_store.items()):
        kind, parameter = _policy_parts(task.policies, policy_id)
        case_id = _case_id(sequence_id, bias, pnp_seed, policy_id)
        identity = (
            f"{task.recording}|{task.route}|{task.wind}|{task.field_seed}|{bias:.2f}|{pnp_seed}"
        )
        filtered = accumulate(steps)
        baseline = accumulate(unfiltered[pnp_seed])
        cases.append(
            _summary_row(
                task,
                case_id,
                sequence_id,
                identity,
                kind,
                parameter,
                policy_id,
                bias,
                pnp_seed,
                filtered,
                baseline,
                truth,
                kept_fraction.get((policy_id, bias, pnp_seed), 0.0),
                tolerances,
            )
        )
        pairs.extend(
            _motion_rows(
                case_id,
                task,
                policy_id,
                bias,
                pnp_seed,
                truth_steps,
                unfiltered[pnp_seed],
                steps,
                interval_ns,
            )
        )
        trajectories.extend(_path_rows(case_id, truth, baseline, filtered, interval_ns))
    _write_csv(checkpoint / "cases.csv", cases)
    _write_csv(checkpoint / "pairs.csv", pairs)
    _write_csv(checkpoint / "trajectory.csv", trajectories)
    _write_csv(checkpoint / "diagnostics.csv", diagnostics)


def _summary_row(
    task: Any,
    case_id: Any,
    sequence_id: Any,
    identity: Any,
    kind: Any,
    parameter: Any,
    policy_id: Any,
    bias: Any,
    pnp_seed: Any,
    filtered: Any,
    baseline: Any,
    truth: Any,
    kept_fraction: float,
    tolerances: Any,
) -> dict[str, str]:
    positions, angles = continuous_errors(filtered, truth)
    base_positions, base_angles = continuous_errors(baseline, truth)
    complete = completed(filtered, len(truth))
    base_complete = completed(baseline, len(truth))
    position = position_rmse(positions) if complete else None
    orientation = orientation_rms(angles) if complete else None
    terminal_position, terminal_orientation = terminal_errors(filtered, truth)
    base_position = position_rmse(base_positions) if base_complete else None
    base_orientation = orientation_rms(base_angles) if base_complete else None
    base_terminal, _base_terminal_angle = terminal_errors(baseline, truth)
    returns = return_errors(filtered, truth, (120, 240, 360))
    windows = {window: window_errors(filtered, truth, window) for window in (1, 5, 15)}
    accurate = within_engineering_tolerance(
        position,
        orientation,
        terminal_position,
        terminal_orientation,
        complete,
        tolerances=tolerances,
    )
    return {
        "case_id": case_id,
        "sequence_id": sequence_id,
        "recording": task.recording,
        "source_frame": str(task.source_frame),
        "route": task.route,
        "wind": task.wind,
        "field_seed": str(task.field_seed),
        "role": task.role,
        "bias_deg": format_float64(bias),
        "pnp_seed": str(pnp_seed),
        "policy_id": policy_id,
        "policy_kind": kind,
        "policy_parameter": format_float64(parameter),
        "kept_fraction": format_float64(kept_fraction),
        "identity": identity,
        "frame_count": str(len(truth)),
        "complete": "yes" if complete else "no",
        "position_rmse_m": _cell(position),
        "position_median_m": _cell(quantile(positions, 0.5) if complete else None),
        "position_p95_m": _cell(quantile(positions, 0.95) if complete else None),
        "position_max_m": _cell(max(positions) if complete and positions else None),
        "orientation_rms_deg": _cell(orientation),
        "orientation_median_deg": _cell(quantile(angles, 0.5) if complete else None),
        "orientation_p95_deg": _cell(quantile(angles, 0.95) if complete else None),
        "terminal_position_m": _cell(terminal_position),
        "terminal_orientation_deg": _cell(terminal_orientation),
        "traveled_estimate_m": _cell(traveled_distance_m(filtered)),
        "traveled_truth_m": _cell(traveled_distance_m(truth)),
        "return_120_m": _cell(returns[120][0]),
        "return_240_m": _cell(returns[240][0]),
        "return_360_m": _cell(returns[360][0]),
        "return_120_deg": _cell(returns[120][1]),
        "return_240_deg": _cell(returns[240][1]),
        "return_360_deg": _cell(returns[360][1]),
        "rpe_1_deg": _cell(quantile(windows[1][0], 0.5)),
        "rpe_1_m": _cell(quantile(windows[1][1], 0.5)),
        "rpe_5_deg": _cell(quantile(windows[5][0], 0.5)),
        "rpe_5_m": _cell(quantile(windows[5][1], 0.5)),
        "rpe_15_deg": _cell(quantile(windows[15][0], 0.5)),
        "rpe_15_m": _cell(quantile(windows[15][1], 0.5)),
        "unfiltered_position_rmse_m": _cell(base_position),
        "unfiltered_orientation_rms_deg": _cell(base_orientation),
        "unfiltered_terminal_position_m": _cell(base_terminal),
        "position_improved": _improved(position, base_position, complete and base_complete),
        "orientation_improved": _improved(
            orientation, base_orientation, complete and base_complete
        ),
        "endpoint_improved": _improved(
            terminal_position, base_terminal, complete and base_complete
        ),
        "accurate_within_engineering_tolerance": "yes" if accurate else "no",
        "prefix_position_rmse_m": _cell(position_rmse(positions)),
    }


def _motion_rows(
    case_id: Any,
    task: Any,
    policy_id: Any,
    bias: Any,
    pnp_seed: Any,
    truth_steps: Any,
    unfiltered_steps: Any,
    filtered_steps: Any,
    interval_ns: Any,
) -> Any:
    rows: list[dict[str, str]] = []
    methods = (
        ("ground_truth", truth_steps),
        ("unfiltered", unfiltered_steps),
        ("filtered", filtered_steps),
    )
    for name, steps in methods:
        for index, step in enumerate(steps):
            truth = truth_steps[index]
            angle_error, center_error = (
                (None, None) if name == "ground_truth" else pair_errors(step, truth)
            )
            displacement = step_displacement(step)
            rows.append(
                {
                    "case_id": case_id,
                    "sequence_id": Path(task.simulation_dir).name,
                    "recording": task.recording,
                    "route": task.route,
                    "wind": task.wind,
                    "bias_deg": format_float64(bias),
                    "pnp_seed": str(pnp_seed),
                    "policy_id": policy_id,
                    "pair_index": str(index),
                    "time_s": format_float64(index * interval_ns * 1e-9),
                    "method": name,
                    "success": "yes" if step.ok else "no",
                    "rotation_magnitude_deg": _cell(rotation_magnitude_deg(step)),
                    "displacement_mm": _cell(displacement_mm(step)),
                    "rotation_error_deg": _cell(angle_error),
                    "center_error_m": _cell(center_error),
                    "dx_m": "" if displacement is None else format_float64(float(displacement[0])),
                    "dy_m": "" if displacement is None else format_float64(float(displacement[1])),
                    "dz_m": "" if displacement is None else format_float64(float(displacement[2])),
                }
            )
    return rows


def _path_rows(case_id: Any, truth: Any, unfiltered: Any, filtered: Any, interval_ns: Any) -> Any:
    rows: list[dict[str, str]] = []
    for name, frames in (
        ("ground_truth", truth),
        ("unfiltered", unfiltered),
        ("filtered", filtered),
    ):
        for frame in frames:
            error = None
            if frame.reached and frame.center is not None and truth[frame.index].center is not None:
                error = float(np.linalg.norm(frame.center - truth[frame.index].center))
            center = frame.center
            rows.append(
                {
                    "case_id": case_id,
                    "frame": str(frame.index),
                    "time_s": format_float64(frame.index * interval_ns * 1e-9),
                    "method": name,
                    "reached": "yes" if frame.reached else "no",
                    "x_m": "" if center is None else format_float64(float(center[0])),
                    "y_m": "" if center is None else format_float64(float(center[1])),
                    "z_m": "" if center is None else format_float64(float(center[2])),
                    "position_error_m": _cell(
                        error if frame.index else 0.0 if frame.reached else None
                    ),
                }
            )
    return rows


def _diagnostic_row(
    sequence_id: Any,
    index: Any,
    policy: Any,
    bias: Any,
    pnp_seed: Any,
    matches: Any,
    labels: Any,
    depth_valid: Any,
    indexes: Any,
    inliers: Any,
    with_depth: Any,
    reprojection: Any,
) -> Any:
    selected = {int(item) for item in cast("Sequence[int]", indexes or ())}
    inlier_set = {int(item) for item in cast("Sequence[int]", inliers)}

    dynamic_before = sum(1 for label in labels if bool(label.dynamic))
    visible = sum(1 for label in labels if not label.unavailable and not label.invisible)
    dynamic_after = sum(
        1 for item, label in enumerate(labels) if item in selected and label.dynamic
    )
    static_before = sum(1 for label in labels if bool(label.static_correct))
    static_kept = sum(
        1 for item, label in enumerate(labels) if item in selected and label.static_correct
    )
    mismatched_before = sum(1 for label in labels if bool(label.mismatched))
    mismatched_after = sum(
        1 for item, label in enumerate(labels) if item in selected and label.mismatched
    )
    dynamic_inliers = sum(
        1 for item, label in enumerate(labels) if item in inlier_set and label.dynamic
    )
    selected_depth = sum(1 for item in selected if item < len(depth_valid) and depth_valid[item])
    occupied = _occupied_bins(matches, labels, depth_valid)
    return {
        "sequence_id": sequence_id,
        "pair_index": str(index),
        "policy_id": policy.policy_id,
        "bias_deg": format_float64(bias),
        "pnp_seed": str(pnp_seed),
        "candidates": str(len(matches)),
        "dynamic_before": str(dynamic_before),
        "visible": str(visible),
        "dynamic_after": str(dynamic_after),
        "static_before": str(static_before),
        "static_kept": str(static_kept),
        "mismatched_before": str(mismatched_before),
        "mismatched_after": str(mismatched_after),
        "dynamic_inliers": str(dynamic_inliers),
        "inliers": str(len(inliers)),
        "with_depth": str(with_depth),
        "selected_depth": str(selected_depth),
        "inlier_rate": _cell(None if selected_depth == 0 else len(inliers) / selected_depth),
        "median_reprojection_px": _cell(reprojection),
        "oracle_available": "yes" if indexes is not None else "no",
        "static_bins": str(occupied),
        "kept": str(0 if indexes is None else len(indexes)),
    }


def load_labeled_matches(
    path: Path,
    homographies: Any,
    field: Any,
    frame_a: int,
    frame_b: int,
    index: int,
    dynamic_px: float,
    correct_px: float,
    sensitivity_px: float,
    border_px: int,
) -> Any:
    """Load one cached pair. This does not solve a pose."""
    return _pair_inputs(
        path,
        homographies,
        field,
        frame_a,
        frame_b,
        index,
        dynamic_px,
        correct_px,
        sensitivity_px,
        border_px,
        False,
    )


def _pair_inputs(
    path: Any,
    homographies: Any,
    field: Any,
    frame_a: Any,
    frame_b: Any,
    index: Any,
    dynamic_px: Any,
    correct_px: Any,
    sensitivity_px: Any,
    border_px: Any,
    force: Any,
) -> Any:
    cache = path / "cache" / "matches" / f"pair_{index:04d}.npz"
    image_a = read_color(path / "dataset" / "rgb" / filename(frame_a, 6))
    image_b = read_color(path / "dataset" / "rgb" / filename(frame_b, 6))
    mask_a = _read_mask(path / "dataset" / "valid" / filename(frame_a, 6))
    mask_b = _read_mask(path / "dataset" / "valid" / filename(frame_b, 6))
    depth = align_depth_to_color(_read_depth(path / "dataset" / "depth" / filename(frame_a, 6)))
    legacy_key = _digest(
        image_a.tobytes(),
        image_b.tobytes(),
        mask_a.tobytes(),
        mask_b.tobytes(),
        f"{dynamic_px}:{correct_px}:{sensitivity_px}:{border_px}:{TIMED_FIELD_VERSION}".encode(),
    )
    key = _digest(
        legacy_key.encode(),
        _matcher_code().encode(),
        cv2.__version__.encode(),
        canonical_json(_calibration_document()).encode(),
    )
    loaded = None if force else _load_keyed(cache, key)
    if loaded is None and not force and legacy_cache_allowed(_matcher_code(), LEGACY_MATCHER_CODE):
        loaded = _load_keyed(cache, legacy_key)
        if loaded is not None:
            key = legacy_key
    if loaded is not None:
        matches = _pairs_from(loaded["x_a"], loaded["y_a"], loaded["x_b"], loaded["y_b"])
        labels = _labels_from(loaded["category"], loaded["error_px"])
        return matches, labels, depth, key
    gray_a = np.asarray(cv2.cvtColor(image_a, cv2.COLOR_BGR2GRAY))
    gray_b = np.asarray(cv2.cvtColor(image_b, cv2.COLOR_BGR2GRAY))
    matched = match_method("sift", gray_a, gray_b)
    matches = [
        pair
        for pair in select_matches(list(matched["matches"])).ratio_kept
        if _inside(mask_a, float(pair["x_a"]), float(pair["y_a"]))
        and _inside(mask_b, float(pair["x_b"]), float(pair["y_b"]))
    ]
    labels = [
        classify_correspondence(
            homographies[frame_a],
            homographies[frame_b],
            field,
            frame_a,
            frame_b,
            float(pair["x_a"]),
            float(pair["y_a"]),
            float(pair["x_b"]),
            float(pair["y_b"]),
            width=COLOR.width,
            height=COLOR.height,
            border_px=border_px,
            dynamic_px=dynamic_px,
            correct_px=correct_px,
            sensitivity_px=sensitivity_px,
        )
        for pair in matches
    ]
    _save_arrays(
        cache,
        {
            "key": np.array(key),
            "x_a": np.array([float(pair["x_a"]) for pair in matches]),
            "y_a": np.array([float(pair["y_a"]) for pair in matches]),
            "x_b": np.array([float(pair["x_b"]) for pair in matches]),
            "y_b": np.array([float(pair["y_b"]) for pair in matches]),
            "category": np.array([label.category for label in labels]),
            "error_px": np.array(
                [math.nan if label.error_px is None else label.error_px for label in labels]
            ),
        },
    )
    return matches, labels, depth, key


def _cues_cached(
    path: Any,
    match_key: Any,
    depth_mm: Any,
    matches: Any,
    rotation: Any,
    translation: Any,
    camera: Any,
    radius_px: Any,
    force: Any,
) -> Any:
    scales = (
        RESIDUAL_SCALE_PX,
        SPATIAL_SCALE_PX,
        DEFORMATION_SCALE_PX,
        TEMPORAL_SCALE_PX,
        float(radius_px),
        float(MIN_NEIGHBORS),
    )
    legacy_key = _digest(
        match_key.encode(),
        depth_mm.tobytes(),
        rotation.tobytes(),
        translation.tobytes(),
        f"{radius_px}:{PRIOR_VERSION}".encode(),
    )
    key = _digest(legacy_key.encode(), canonical_json(scales).encode(), _matcher_code().encode())
    cache = path / "cache" / "cues" / f"{key[:24]}.npz"
    loaded = None if force else _load_keyed(cache, key)
    if (
        loaded is None
        and not force
        and scales == LEGACY_CUE_SCALES
        and legacy_cache_allowed(_matcher_code(), LEGACY_MATCHER_CODE)
    ):
        legacy_cache = path / "cache" / "cues" / f"{legacy_key[:24]}.npz"
        loaded = _load_keyed(legacy_cache, legacy_key)
        if loaded is not None:
            key = legacy_key
            cache = legacy_cache
    if loaded is not None:
        return _cues_from(loaded)
    cues = match_cues(
        matches,
        depth_mm,
        PredictedMotion(rotation=rotation, translation=translation),
        camera,
        radius_px,
    )
    _save_arrays(
        cache,
        {
            "key": np.array(key),
            "residual_px": np.array(
                [math.nan if cue.residual_px is None else cue.residual_px for cue in cues]
            ),
            "residual_only": np.array(
                [math.nan if cue.residual_only is None else cue.residual_only for cue in cues]
            ),
            "spatial_cue": np.array(
                [math.nan if cue.spatial_cue is None else cue.spatial_cue for cue in cues]
            ),
            "deformation_cue": np.array(
                [math.nan if cue.deformation_cue is None else cue.deformation_cue for cue in cues]
            ),
            "scorable": np.array([1 if cue.scorable else 0 for cue in cues], dtype=np.uint8),
        },
    )
    return cues


def cached_original_inliers(
    path: Path,
    match_key: str,
    depth_mm: np.ndarray,
    indexes: tuple[int, ...],
    seed: int,
    camera: np.ndarray,
) -> tuple[int, ...] | None:
    """Read a saved inlier list. A miss returns None and does not solve a pose."""
    legacy_key = _digest(
        match_key.encode(),
        depth_mm.tobytes(),
        np.array(indexes, dtype=np.int64).tobytes(),
        f"{seed}:{SOLVER_VERSION}".encode(),
        np.asarray(camera, dtype=np.float64).tobytes(),
    )
    key = _digest(
        legacy_key.encode(),
        _solver_code().encode(),
        canonical_json(_calibration_document()).encode(),
    )
    loaded = _load_keyed(path / "cache" / "poses" / f"{key[:24]}.npz", key)
    if loaded is None and legacy_cache_allowed(_solver_code(), LEGACY_SOLVER_CODE):
        loaded = _load_keyed(path / "cache" / "poses" / f"{legacy_key[:24]}.npz", legacy_key)
    if loaded is None:
        return None
    return tuple(int(value) for value in np.asarray(loaded["original_inliers"]).reshape(-1))


def _solve_cached(
    path: Any,
    match_key: Any,
    depth_mm: Any,
    matches: Any,
    indexes: Any,
    seed: Any,
    camera: Any,
    force: Any,
) -> Any:
    if indexes is None:
        return RelativeStep(False, None, None), (), 0, None
    legacy_key = _digest(
        match_key.encode(),
        depth_mm.tobytes(),
        np.array(indexes, dtype=np.int64).tobytes(),
        f"{seed}:{SOLVER_VERSION}".encode(),
        np.asarray(camera, dtype=np.float64).tobytes(),
    )
    key = _digest(
        legacy_key.encode(),
        _solver_code().encode(),
        canonical_json(_calibration_document()).encode(),
    )
    cache = path / "cache" / "poses" / f"{key[:24]}.npz"
    loaded = None if force else _load_keyed(cache, key)
    if loaded is None and not force and legacy_cache_allowed(_solver_code(), LEGACY_SOLVER_CODE):
        legacy_cache = path / "cache" / "poses" / f"{legacy_key[:24]}.npz"
        loaded = _load_keyed(legacy_cache, legacy_key)
    if loaded is not None:
        ok = bool(int(np.asarray(loaded["ok"]).reshape(-1)[0]))
        rotation = np.asarray(loaded["rotation"], dtype=np.float64).reshape(3, 3)
        translation = np.asarray(loaded["translation"], dtype=np.float64).reshape(3)
        reprojection = float(np.asarray(loaded["reprojection"]).reshape(-1)[0])
        original = tuple(int(value) for value in np.asarray(loaded["original_inliers"]).reshape(-1))
        return (
            RelativeStep(ok, rotation if ok else None, translation if ok else None),
            original,
            int(np.asarray(loaded["with_depth"]).reshape(-1)[0]),
            None if not math.isfinite(reprojection) else reprojection,
        )
    subset = tuple(matches[index] for index in indexes)
    cv2.setRNGSeed(int(seed))
    pose = estimate_pose(subset, depth_mm, camera)
    ok = bool(
        pose.ok
        and pose.rotation is not None
        and pose.translation is not None
        and np.isfinite(pose.rotation).all()
        and np.isfinite(pose.translation).all()
    )
    rotation = (
        np.zeros((3, 3)) if pose.rotation is None else np.asarray(pose.rotation, dtype=np.float64)
    )
    translation = (
        np.zeros(3) if pose.translation is None else np.asarray(pose.translation, dtype=np.float64)
    )
    original = tuple(indexes[int(item)] for item in pose.inlier_indices)
    reprojection = pose.median_reprojection_px
    _save_arrays(
        cache,
        {
            "key": np.array(key),
            "ok": np.array([1 if ok else 0], dtype=np.uint8),
            "rotation": rotation.reshape(9),
            "translation": translation.reshape(3),
            "with_depth": np.array([pose.with_depth], dtype=np.int64),
            "reprojection": np.array([math.nan if reprojection is None else reprojection]),
            "original_inliers": np.array(original, dtype=np.int64),
        },
    )
    return (
        RelativeStep(
            ok, rotation.reshape(3, 3) if ok else None, translation.reshape(3) if ok else None
        ),
        original,
        int(pose.with_depth),
        None if reprojection is None else float(reprojection),
    )


def _write_selection(
    out: Path, config: dict[str, object], sources: list[dict[str, object]]
) -> None:
    rows = _read_csv(out / "cases.csv")
    development = {str(item["recording"]) for item in sources}
    observations = [
        PolicyObservation(
            row["recording"],
            row["wind"],
            float(row["bias_deg"]),
            row["identity"],
            row["policy_id"],
            row["policy_kind"],
            float(row["policy_parameter"]),
            row["complete"] == "yes",
            _optional(row["position_rmse_m"]),
            _optional(row["orientation_rms_deg"]),
            _optional(row["terminal_position_m"]),
            float(row["kept_fraction"]) if row.get("kept_fraction") else 0.0,
        )
        for row in rows
        if row["policy_kind"] in {"unfiltered", "ranked", "score"}
    ]
    objective = _objective(config)
    guardrails = _guardrails(config)
    choice = choose_policy(observations, sorted(development), objective, guardrails)
    choice["development_recordings"] = sorted(development)
    choice["weight_note"] = config.get("provenance_note", "")
    choice["objective"] = {
        "position_weight": objective.position_weight,
        "orientation_weight": objective.orientation_weight,
        "terminal_weight": objective.terminal_weight,
        "position_scale_m": objective.position_scale_m,
        "orientation_scale_deg": objective.orientation_scale_deg,
        "terminal_scale_m": objective.terminal_scale_m,
        "failure_penalty": objective.failure_penalty,
    }
    choice["guardrails"] = {
        "position_extra_m": guardrails.position_extra_m,
        "orientation_extra_deg": guardrails.orientation_extra_deg,
    }
    _write_json(out / "policy_selection.json", choice)
    print(
        f"selection: {choice['selection_status']} {choice['selected_policy_id']}",
        flush=True,
    )


def _truth_endpoint_m(out: Path, case_id: str) -> float | None:
    """Distance from the origin to the last ground-truth camera center."""
    points = [
        row
        for row in _read_csv(out / "trajectories.csv")
        if row["case_id"] == case_id and row["method"] == "ground_truth" and row["reached"] == "yes"
    ]
    if not points:
        return None
    first = min(points, key=lambda row: int(row["frame"]))
    last = max(points, key=lambda row: int(row["frame"]))
    keys = ("world_x_m", "world_y_m", "world_z_m") if "world_x_m" in last else ("x_m", "y_m", "z_m")
    return math.hypot(*(float(last[key]) - float(first[key]) for key in keys))


def _write_calibration(out: Path, config: dict[str, object]) -> bool:
    tolerances = _tolerances(config)
    rows = [row for row in _read_csv(out / "cases.csv") if row["policy_id"] == "unfiltered"]
    checks: list[dict[str, object]] = []
    blocked = False
    for row in rows:
        position = _optional(row["position_rmse_m"])
        orientation = _optional(row["orientation_rms_deg"])
        terminal = _optional(row["terminal_position_m"])
        terminal_angle = _optional(row["terminal_orientation_deg"])
        complete = row["complete"] == "yes"
        accurate = within_engineering_tolerance(
            position,
            orientation,
            terminal,
            terminal_angle,
            complete,
            tolerances=tolerances,
        )
        required = row["route"] in {"primary", "square", "exact"}
        truth_endpoint = _truth_endpoint_m(out, row["case_id"])
        if required and not accurate:
            blocked = True
        if row["route"] in {"near", "open"} and (
            not accurate or truth_endpoint is None or truth_endpoint < 0.01
        ):
            blocked = True
        checks.append(
            {
                "route": row["route"],
                "complete": complete,
                "accurate_within_engineering_tolerance": accurate,
                "truth_endpoint_m": truth_endpoint,
                "position_rmse_m": position,
                "orientation_rms_deg": orientation,
                "terminal_position_m": terminal,
                "terminal_orientation_deg": terminal_angle,
            }
        )
    _write_json(out / "calibration_checks.json", {"blocked": blocked, "checks": checks})
    return blocked


def _write_report(
    out: Path, config: dict[str, object], profile: str, run_id: str, weight_hash: str
) -> None:
    rows = _read_csv(out / "cases.csv") if (out / "cases.csv").is_file() else []
    lines = [
        f"# Reliability loop {run_id}",
        "",
        f"Profile `{profile}` uses frozen weights `{weight_hash[:12]}`.",
        str(config.get("provenance_note", "")),
        "",
        "The prediction keeps the true camera-center step and adds a prescribed rotation error.",
        f"Prior version `{PRIOR_VERSION}`. It is not the older `t_pred = t_gt` definition.",
        "Temporal, persistence, depth, and appearance cues stay neutral at 1.",
        "Improved flags are separate. Position RMSE is the root mean square of per-frame",
        "camera-center error after frame 0 on a completed path. It is not the endpoint error.",
        "A failed step leaves the remaining accumulated path missing.",
        "",
        f"Cases: {len(rows)}",
    ]
    if rows:
        lines.extend(_outcome_lines(rows))
    selection_path = out / "policy_selection.json"
    if selection_path.is_file():
        selection = _read_json(selection_path)
        lines.extend(
            [
                "",
                f"Development selection status: `{selection.get('selection_status')}`.",
                f"Selected policy: `{selection.get('selected_policy_id')}`.",
                "Confirmation does not choose another threshold.",
            ]
        )
    lines.extend(
        [
            "",
            "These are planar texture deformations, not a physical 3D grass model.",
            "",
        ]
    )
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    plot_out = repo_root() / "out" / "plots" / "reliability_loop" / run_id
    (out / "commands.txt").write_text(
        "\n".join(
            [
                f"python -m scripts.analysis.rgbd.reliability.loop --profile {profile} --jobs 4",
                f"python -m scripts.plot.reliability_loop --input {out} --out {plot_out}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )


def _outcome_lines(rows: list[dict[str, str]]) -> list[str]:
    grouped: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[(row["policy_id"], row["wind"], row["bias_deg"])].append(row)
    lines = [
        "",
        (
            "| policy | wind | bias | complete | position RMSE m | orientation RMS deg "
            "| terminal m | accurate |"
        ),
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for key in sorted(grouped):
        items = grouped[key]
        lines.append(
            (
                "| {policy} | {wind} | {bias} | {complete} | {position} | {orientation} "
                "| {terminal} | {accurate} |"
            ).format(
                policy=key[0],
                wind=key[1],
                bias=key[2],
                complete=sum(item["complete"] == "yes" for item in items),
                position=_mean_cell(items, "position_rmse_m"),
                orientation=_mean_cell(items, "orientation_rms_deg"),
                terminal=_mean_cell(items, "terminal_position_m"),
                accurate=sum(
                    item["accurate_within_engineering_tolerance"] == "yes" for item in items
                ),
            )
        )
    return lines


def _write_previews(out: Path, simulation_root: Path) -> None:
    cases = _read_csv(out / "cases.csv") if (out / "cases.csv").is_file() else []
    if not cases:
        return
    chosen = _preview_cases(cases)
    preview_root = out / "previews"
    preview_root.mkdir(parents=True, exist_ok=True)
    for row in chosen:
        sequence = simulation_root / row["sequence_id"]
        if not sequence.is_dir():
            sequence = _find_sequence(simulation_root, row["sequence_id"])
        if sequence is None:
            continue
        _write_video(sequence / "dataset" / "rgb", preview_root / f"{row['sequence_id']}.mp4")


def _preview_cases(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    filtered = [
        row
        for row in rows
        if row["policy_kind"] != "unfiltered" or row["policy_id"] == "unfiltered"
    ]
    none = [row for row in filtered if row["wind"] == "none"]
    return none[:1]


def _write_video(rgb: Path, destination: Path) -> None:
    frames = sorted(rgb.glob("*.png"))
    if not frames:
        return
    first = cv2.imread(str(frames[0]), cv2.IMREAD_COLOR)
    if first is None:
        return
    height, width = first.shape[:2]
    codec = cast("Any", cv2).VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(destination), codec, 30.0, (int(width), int(height)))
    if not writer.isOpened():
        return
    for frame in frames:
        image = cv2.imread(str(frame), cv2.IMREAD_COLOR)
        if image is not None:
            writer.write(image)
    writer.release()


def _policies(config: Any, settings: Any, selection: Path | None) -> tuple[SelectionPolicy, ...]:
    methods = set(_strings(settings, "methods"))
    policy_document = _object(config["policies"], "policies")
    ranked = [_as_float(value) for value in _list(policy_document, "ranked")]
    scores = [_as_float(value) for value in _list(policy_document, "score")]
    reference = _number(policy_document, "reference_ranked")
    random_seeds = [_as_int(value) for value in _list(policy_document, "random_seeds")]
    chosen: list[SelectionPolicy] = []
    if "unfiltered" in methods:
        chosen.append(SelectionPolicy("unfiltered", 1.0))
    fused: list[SelectionPolicy] = []
    if "candidates" in methods:
        fused.extend(SelectionPolicy("ranked", value) for value in ranked)
        fused.extend(SelectionPolicy("score", value) for value in scores)
    if "reference" in methods or "frozen" in methods:
        fused.append(SelectionPolicy("ranked", reference))
    if "ranked_70" in methods:
        fused.append(SelectionPolicy("ranked", 0.70))
    if "frozen" in methods and selection is not None and selection.is_file():
        document = _read_json(selection)
        _require_compatible_selection(document, config)
        policy_id = str(document["selected_policy_id"])
        if policy_id != "unfiltered":
            fused.append(_policy_from_id(policy_id))
    deduped: dict[str, SelectionPolicy] = {}
    for policy in fused:
        deduped[policy.policy_id] = policy
    fused = list(deduped.values())
    chosen.extend(fused)
    if "controls" in methods:
        for policy in fused:
            chosen.append(SelectionPolicy("residual", 0.0, budget_of=policy.policy_id))
            for seed in random_seeds:
                chosen.append(SelectionPolicy("random", 0.0, seed=seed, budget_of=policy.policy_id))
    if "oracle" in methods:
        chosen.append(SelectionPolicy("oracle", 0.0))
    unique: dict[str, SelectionPolicy] = {}
    for policy in chosen:
        unique[policy.policy_id] = policy
    return tuple(unique.values())


def _policy_from_id(policy_id: str) -> SelectionPolicy:
    if policy_id.startswith("ranked-"):
        return SelectionPolicy("ranked", float(policy_id.split("-", 1)[1]))
    if policy_id.startswith("score-"):
        return SelectionPolicy("score", float(policy_id.split("-", 1)[1]))
    raise FeatureError(f"unsupported frozen policy {policy_id}")


def _task(
    config_path: Any,
    weight_path: Any,
    simulation_root: Any,
    out: Any,
    source: Any,
    route: Any,
    wind: Any,
    seed: Any,
    settings: Any,
    policies: Any,
    schedule: Any,
    force: Any,
) -> Any:
    recording = str(source["recording"])
    frame = int(source["frame"])
    frame_limit = settings.get("frame_limit")
    limit = None if frame_limit is None else int(frame_limit)
    config = _read_json(config_path)
    views = _route_views(config, route, limit)
    readable = f"{recording}_f{frame:06d}_{route}_{wind}_s{seed}_n{len(views)}"
    destination = _simulation_destination(
        config, Path(simulation_root), source, route, wind, int(seed), views, readable
    )
    sequence_id = destination.name
    return SequenceTask(
        recording,
        frame,
        route,
        wind,
        int(seed),
        str(source["role"]),
        str(source["path"]),
        str(source["sha256"]),
        str(destination),
        str(out / "checkpoints" / sequence_id),
        str(config_path),
        str(weight_path),
        limit,
        _floats(settings, "priors_deg"),
        _integers(settings, "pnp_seeds"),
        tuple(
            (
                policy.kind,
                policy.parameter,
                policy.seed,
                policy.budget_of,
                policy.residual_weight,
            )
            for policy in policies
        ),
        schedule,
        force,
    )


def _write_source_table(out: Path, sources: list[dict[str, object]]) -> None:
    _write_csv(
        out / "sources.frozen.csv",
        [{key: str(value) for key, value in row.items()} for row in sources],
    )


def _write_outcome_tables(out: Path) -> None:
    """Summaries derived from the current cases table. They do not change solves."""
    cases = _read_csv(out / "cases.csv") if (out / "cases.csv").is_file() else []
    grouped: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    for row in cases:
        grouped[(row["policy_id"], row["wind"], row["bias_deg"])].append(row)
    subgroup = []
    for key in sorted(grouped):
        items = grouped[key]
        subgroup.append(
            {
                "policy_id": key[0],
                "wind": key[1],
                "bias_deg": key[2],
                "cases": str(len(items)),
                "complete": str(sum(item["complete"] == "yes" for item in items)),
                "position_rmse_m": _mean_cell(items, "position_rmse_m"),
                "orientation_rms_deg": _mean_cell(items, "orientation_rms_deg"),
                "terminal_position_m": _mean_cell(items, "terminal_position_m"),
                "accurate": str(
                    sum(item["accurate_within_engineering_tolerance"] == "yes" for item in items)
                ),
                "position_improved": str(sum(item["position_improved"] == "yes" for item in items)),
                "orientation_improved": str(
                    sum(item["orientation_improved"] == "yes" for item in items)
                ),
                "endpoint_improved": str(sum(item["endpoint_improved"] == "yes" for item in items)),
            }
        )
    _write_csv(out / "subgroup_summary.csv", subgroup)
    comparison = [row for row in cases if row["policy_id"] != "unfiltered"]
    _write_csv(
        out / "policy_comparison.csv",
        [
            {
                "case_id": row["case_id"],
                "recording": row["recording"],
                "wind": row["wind"],
                "bias_deg": row["bias_deg"],
                "policy_id": row["policy_id"],
                "position_rmse_m": row["position_rmse_m"],
                "unfiltered_position_rmse_m": row["unfiltered_position_rmse_m"],
                "orientation_rms_deg": row["orientation_rms_deg"],
                "unfiltered_orientation_rms_deg": row["unfiltered_orientation_rms_deg"],
                "terminal_position_m": row["terminal_position_m"],
                "unfiltered_terminal_position_m": row["unfiltered_terminal_position_m"],
                "position_improved": row["position_improved"],
                "orientation_improved": row["orientation_improved"],
                "endpoint_improved": row["endpoint_improved"],
                "complete": row["complete"],
                "accurate_within_engineering_tolerance": row[
                    "accurate_within_engineering_tolerance"
                ],
            }
            for row in comparison
        ],
    )
    _write_csv(out / "failures.csv", [row for row in cases if row["complete"] != "yes"])


def _merge_checkpoints(out: Path, tasks: list[SequenceTask]) -> None:
    cases: list[dict[str, str]] = []
    pairs: list[dict[str, str]] = []
    trajectories: list[dict[str, str]] = []
    diagnostics: list[dict[str, str]] = []
    for task in tasks:
        checkpoint = Path(task.checkpoint_dir)
        cases.extend(_read_csv(checkpoint / "cases.csv"))
        pairs.extend(_read_csv(checkpoint / "pairs.csv"))
        trajectories.extend(_read_csv(checkpoint / "trajectory.csv"))
        diagnostics.extend(_read_csv(checkpoint / "diagnostics.csv"))
    _write_csv(out / "cases.csv", cases)
    _write_csv(out / "pairs.csv", pairs)
    _write_csv(out / "trajectories.csv", trajectories)
    _write_csv(out / "match_diagnostics.csv", diagnostics)


def _write_documents(
    out: Any,
    config_path: Any,
    weight_path: Any,
    config: Any,
    profile: Any,
    run_id: Any,
    schedule: Any,
    weight_hash: Any,
    results: Any,
) -> None:
    shutil.copyfile(config_path, out / "config.resolved.json")
    shutil.copyfile(weight_path, out / "weights.frozen.json")
    _write_json(
        out / "inputs.json",
        {
            "run_id": run_id,
            "profile": profile,
            "schedule_hash": schedule,
            "weight_hash": weight_hash,
            "prior_version": PRIOR_VERSION,
            "timed_field_version": TIMED_FIELD_VERSION,
            "policy_version": POLICY_VERSION,
            "metric_version": METRIC_VERSION,
            "solver_version": SOLVER_VERSION,
            "generator_version": LOOP_GENERATOR_VERSION,
            "results": results,
            "provenance_note": config.get("provenance_note", ""),
        },
    )


def checkpoint_reusable(checkpoint: Path, schedule: str) -> bool:
    """A done marker is not enough. The declared tables must still be intact."""
    marker = checkpoint / "done.json"
    if not marker.is_file():
        return False
    try:
        saved = json.loads(marker.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return False
    if saved.get("schedule_hash") != schedule or saved.get("status") != "complete":
        return False
    tables = saved.get("tables")
    if not isinstance(tables, dict) or not tables:
        return False
    for name, expected in tables.items():
        if not isinstance(expected, dict):
            return False
        file = checkpoint / str(name)
        if not file.is_file() or file.stat().st_size != int(expected["bytes"]):
            return False
        rows = _read_csv(file)
        if len(rows) != int(expected["rows"]):
            return False
        columns = list(rows[0]) if rows else []
        if columns != list(expected["columns"]):
            return False
    return True


def _table_stat(path: Path) -> dict[str, object]:
    rows = _read_csv(path)
    return {
        "rows": len(rows),
        "columns": list(rows[0]) if rows else [],
        "bytes": path.stat().st_size,
    }


def _stored_identity(path: Path) -> str | None:
    marker = path / "input.json"
    if not marker.is_file():
        return None
    try:
        saved = json.loads(marker.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    value = saved.get("input_hash")
    return str(value) if isinstance(value, str) else None


def resolve_simulation_directory(root: Path, readable: str, identity: str) -> Path:
    """Reuse a directory with this identity. Never overwrite a different sequence."""
    candidates = [root / readable, root / f"{readable}_{identity[:12]}"]
    if root.is_dir():
        candidates.extend(path for path in root.iterdir() if path.is_dir())
    for candidate in candidates:
        if _stored_identity(candidate) == identity:
            return candidate
    return root / f"{readable}_{identity[:12]}"


def _simulation_destination(
    config: dict[str, object],
    root: Path,
    source: dict[str, object],
    route: str,
    wind_name: str,
    seed: int,
    views: tuple[Any, ...],
    readable: str,
) -> Path:
    texture = read_color(Path(str(source["path"])))
    field = _realized_field(config, wind_name, seed)
    identity = known_sequence_identity(
        texture_hash=texture_hash(texture),
        recording=str(source["recording"]),
        source_frame=_as_int(source["frame"]),
        route_name=route,
        views=views,
        field=field,
        border_px=_integer(config, "border_px"),
        interval_ns=_integer(config, "interval_ns"),
    )
    legacy_ok = legacy_cache_allowed(
        _renderer_code(), LEGACY_RENDERER_CODE
    ) and legacy_cache_allowed(_calibration_hash(), LEGACY_CALIBRATION)
    if legacy_ok:
        found = resolve_simulation_directory(root, readable, identity)
        if _stored_identity(found) == identity:
            return found
    extended = _digest(identity.encode(), _renderer_code().encode(), _calibration_hash().encode())
    return root / f"{readable}_{extended[:12]}"


def _realized_field(config: dict[str, object], wind_name: str, seed: int) -> Any:
    wind_document = _object(config["winds"], "winds")[wind_name]
    wind = _object(wind_document, wind_name)
    profile = WindProfile(
        wind_name,
        _number(wind, "amplitude_px"),
        _number(wind, "wavelength_px"),
        _number(wind, "area_fraction"),
        bool(wind["coherent"]),
    )
    period = _floats(config, "wind_period_s")
    return realize_timed_field(
        profile,
        seed,
        (COLOR.height, COLOR.width),
        interval_ns=_integer(config, "interval_ns"),
        low_s=period[0],
        high_s=period[1],
    )


def _calibration_document() -> dict[str, object]:
    return {
        "color": [COLOR.fx, COLOR.fy, COLOR.cx, COLOR.cy, COLOR.width, COLOR.height],
        "depth": [DEPTH.fx, DEPTH.fy, DEPTH.cx, DEPTH.cy, DEPTH.width, DEPTH.height],
        "depth_scale": DEPTH_SCALE,
        "depth_to_color": [float(value) for value in DEPTH_TO_COLOR.reshape(-1)],
    }


def _calibration_hash() -> str:
    return _digest(canonical_json(_calibration_document()).encode())


def _code(paths: tuple[str, ...]) -> str:
    root = repo_root()
    return code_digest(tuple(root / path for path in paths))


def _renderer_code() -> str:
    return _code(
        (
            "src/channels/rgbd/simulation/sequence.py",
            "src/channels/rgbd/simulation/wind_motion.py",
            "src/channels/rgbd/simulation/closed_routes.py",
            "src/channels/rgbd/simulation/loop_route.py",
        )
    )


def _matcher_code() -> str:
    return _code(
        (
            "src/channels/rgbd/reliability/matches.py",
            "src/channels/rgbd/reliability/scoring.py",
            "src/channels/rgbd/method/selection.py",
        )
    )


def _solver_code() -> str:
    return _code(("src/channels/rgbd/pose/pnp.py",))


def _objective(config: dict[str, object]) -> Any:
    return objective_from_document(
        _object(config["objective"], "objective"),
        _number(config, "failure_penalty"),
    )


def _guardrails(config: dict[str, object]) -> Any:
    return guardrails_from_document(_object(config["guardrails"], "guardrails"))


def _tolerances(config: dict[str, object]) -> Any:
    return tolerances_from_document(
        _object(config["engineering_tolerances"], "engineering_tolerances")
    )


def _require_compatible_selection(document: dict[str, object], config: dict[str, object]) -> None:
    """Historical selections stay untouched. A changed objective cannot reuse one silently."""
    objective = _objective(config)
    guardrails = _guardrails(config)
    stored_objective = document.get("objective")
    stored_guardrails = document.get("guardrails")
    if stored_objective is None or stored_guardrails is None:
        if objective != DEFAULT_OBJECTIVE or guardrails != DEFAULT_GUARDRAILS:
            raise FeatureError(
                "the selection file has no objective metadata and the current "
                "settings are not the defaults"
            )
        return
    if not isinstance(stored_objective, dict) or not isinstance(stored_guardrails, dict):
        raise FeatureError("selection objective metadata is not an object")
    current = _objective_document(objective, guardrails)
    if stored_objective != current["objective"] or stored_guardrails != current["guardrails"]:
        raise FeatureError(
            "selection artifact was fit under different objective or guardrail settings"
        )


def _objective_document(objective: Any, guardrails: Any) -> dict[str, object]:
    return {
        "objective": {
            "position_weight": objective.position_weight,
            "orientation_weight": objective.orientation_weight,
            "terminal_weight": objective.terminal_weight,
            "position_scale_m": objective.position_scale_m,
            "orientation_scale_deg": objective.orientation_scale_deg,
            "terminal_scale_m": objective.terminal_scale_m,
            "failure_penalty": objective.failure_penalty,
        },
        "guardrails": {
            "position_extra_m": guardrails.position_extra_m,
            "orientation_extra_deg": guardrails.orientation_extra_deg,
        },
    }


def _assigned_sources(
    config: dict[str, object],
    manifest: Path,
    source_root: Path,
    data_root: Path,
    role: str,
    recording: str | None,
    dry_run: bool,
) -> list[dict[str, object]]:
    experiment = str(config["sources_experiment"])
    assignments = [row for row in source_assignments(experiment, manifest) if row.role == role]
    document = _object(config["sources"], "sources")
    configured: dict[tuple[str, int], str] = {}
    for item in _list(document, role):
        source = _object(item, role)
        configured[(str(source["recording"]), _as_int(source["frame"]))] = str(source["sha256"])
    manifest_keys = {(row.recording, row.frame) for row in assignments}
    if manifest_keys != set(configured):
        raise FeatureError(
            f"{manifest} {role} rows do not match the hashes in the experiment configuration"
        )
    rows = []
    for assignment in assignments:
        if recording and assignment.recording != recording:
            continue
        path = source_root / assignment.recording / "rgb" / f"{assignment.frame:06d}.png"
        if not path.is_file() and not dry_run:
            ensure_extract(assignment.recording, source_root, data_root)
        if not path.is_file():
            if dry_run:
                rows.append(
                    {
                        "recording": assignment.recording,
                        "frame": assignment.frame,
                        "role": role,
                        "path": str(path),
                        "sha256": "pending",
                        "missing": "yes",
                    }
                )
                continue
            raise FeatureError(f"missing source image {path}")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        expected = configured[(assignment.recording, assignment.frame)]
        if digest != expected:
            raise FeatureError(f"{path} hash does not match the tracked assignment")
        rows.append(
            {
                "recording": assignment.recording,
                "frame": assignment.frame,
                "role": role,
                "path": str(path),
                "sha256": digest,
                "missing": "no",
            }
        )
    if not rows:
        raise FeatureError(f"no {role} sources selected")
    return rows


def _route_views(config: dict[str, object], name: str, frame_limit: int | None) -> Any:
    spec = _object(_object(config["routes"], "routes")[name], name)
    kind = str(spec["kind"])
    if kind == "smooth_closed":
        views = smooth_closed_views(
            laps=_integer(spec, "laps"),
            steps_per_lap=_integer(spec, "steps_per_lap"),
            radius_m=_number(spec, "radius_m"),
            roll_deg=_number(spec, "roll_deg"),
            pitch_deg=_number(spec, "pitch_deg"),
            yaw_deg=_number(spec, "yaw_deg"),
        )
    elif kind == "square":
        views = square_control_views(_number(spec, "side_m"), _integer(spec, "steps_per_side"))
    elif kind == "legacy":
        views = legacy_control_views(str(spec["name"]))
    else:
        raise FeatureError(f"unknown route kind {kind}")
    if frame_limit is not None:
        if frame_limit < 2 or frame_limit > len(views):
            raise FeatureError(f"frame limit {frame_limit} is outside {name}")
        views = views[:frame_limit]
    position, rotation = endpoint_residual(views)
    if name == "primary" and frame_limit is None and (position > 1e-6 or rotation > 1e-4):
        raise FeatureError("primary route does not return to the start")
    return views


def _plan_counts(config: Any, settings: Any, sources: Any, policies: Any) -> dict[str, int]:
    routes = _strings(settings, "routes")
    winds = _strings(settings, "winds")
    seeds = _integers(settings, "field_seeds")
    priors = _list(settings, "priors_deg")
    pnp = _list(settings, "pnp_seeds")
    sequences = len(sources) * len(routes) * len(winds) * len(seeds)
    frame_limit = settings.get("frame_limit")
    frames = int(frame_limit) if frame_limit is not None else _frames_for(config, routes[0])
    pairs = sequences * (frames - 1)
    solves = pairs * len(policies) * len(priors) * len(pnp)
    return {
        "sources": len(sources),
        "sequences": sequences,
        "frames": frames,
        "pairs": pairs,
        "policies": len(policies),
        "priors": len(priors),
        "pnp_seeds": len(pnp),
        "solves": solves,
    }


def _print_plan(profile: Any, run_id: Any, counts: Any, out: Any, simulation_root: Any) -> None:
    print(f"profile: {profile}")
    print(f"run: {run_id}")
    print(f"sources: {counts['sources']}")
    print(f"sequences: {counts['sequences']}")
    print(f"frames: {counts['frames']}")
    print(f"pairs: {counts['pairs']}")
    print(f"policies: {counts['policies']}")
    print(f"priors: {counts['priors']}")
    print(f"pnp seeds: {counts['pnp_seeds']}")
    print(f"upper bound pose solves: {counts['solves']}")
    print("identical selected subsets reuse the pose cache")
    print(f"rough image disk, MB: {counts['sequences'] * counts['frames'] * 0.2:.0f}")
    print(f"simulation root: {simulation_root}")
    print(f"out: {out}")


def _schedule_hash(
    profile: Any, settings: Any, sources: Any, policies: Any, weight_hash: Any, config: Any
) -> str:
    return schedule_hash(
        {
            "profile": profile,
            "settings": settings,
            "sources": sources,
            "policies": [policy.policy_id for policy in policies],
            "weights": weight_hash,
            "winds": config.get("winds"),
            "routes": config.get("routes"),
            "wind_period_s": config.get("wind_period_s"),
            "dynamic_motion_px": config.get("dynamic_motion_px"),
            "correspondence_px": config.get("correspondence_px"),
            "correspondence_sensitivity_px": config.get("correspondence_sensitivity_px"),
            "border_px": config.get("border_px"),
            "minimum_valid_fraction": config.get("minimum_valid_fraction"),
            "interval_ns": config.get("interval_ns"),
            "failure_penalty": config.get("failure_penalty"),
            "objective": config.get("objective"),
            "guardrails": config.get("guardrails"),
            "engineering_tolerances": config.get("engineering_tolerances"),
            "calibration": _calibration_document(),
            "renderer_code": _renderer_code(),
            "matcher_code": _matcher_code(),
            "solver_code": _solver_code(),
            "metric": METRIC_VERSION,
            "prior": PRIOR_VERSION,
            "field": TIMED_FIELD_VERSION,
            "policy": POLICY_VERSION,
            "solver": SOLVER_VERSION,
            "generator": LOOP_GENERATOR_VERSION,
            "opencv": cv2.__version__,
            "numpy": np.__version__,
        }
    )


def _reject_stale(path: Path, schedule: str, force: bool) -> None:
    marker = path / "inputs.json"
    if not marker.is_file():
        return
    saved = json.loads(marker.read_text(encoding="utf-8"))
    if saved.get("schedule_hash") == schedule:
        return
    if not force:
        raise FeatureError(
            f"{path} has a different schedule. Pass --force to replace the analysis tables."
        )
    for name in (
        "cases.csv",
        "pairs.csv",
        "trajectories.csv",
        "match_diagnostics.csv",
        "report.md",
    ):
        file = path / name
        if file.is_file():
            file.unlink()
    checkpoint = path / "checkpoints"
    if checkpoint.is_dir():
        shutil.rmtree(checkpoint)


def _require_scales(radius_px: float, min_neighbors: int, artifact: Any) -> None:
    checks = (
        ("radius", radius_px, NEIGHBORHOOD_PX),
        ("min_neighbors", float(min_neighbors), float(MIN_NEIGHBORS)),
        ("residual scale", artifact.residual_scale_px, RESIDUAL_SCALE_PX),
        ("spatial scale", artifact.spatial_scale_px, SPATIAL_SCALE_PX),
        ("deformation scale", artifact.deformation_scale_px, DEFORMATION_SCALE_PX),
        ("temporal scale", artifact.temporal_scale_px, TEMPORAL_SCALE_PX),
    )
    for name, frozen, used in checks:
        if abs(float(frozen) - float(used)) > 1e-9:
            raise FeatureError(f"frozen {name} is {frozen}, but the scorer uses {used}")


def _worker_entry() -> Any:
    if __name__ == MODULE:
        return run_sequence_task
    from scripts.analysis.rgbd.reliability.loop import run_sequence_task as worker

    return worker


def _frames_for(config: Any, route: str) -> int:
    return len(_route_views(config, route, None))


def _case_id(sequence_id: str, bias: float, pnp_seed: int, policy_id: str) -> str:
    return f"{sequence_id}_b{bias:.2f}_p{pnp_seed}_{policy_id}"


def _policy_from_task(item: Any) -> SelectionPolicy:
    weight = float(item[4]) if len(item) > 4 else 0.0
    return SelectionPolicy(
        str(item[0]),
        float(item[1]),
        int(item[2]),
        str(item[3]),
        weight,
    )


def _policy_parts(policies: Any, policy_id: str) -> tuple[str, float]:
    for item in policies:
        policy = _policy_from_task(item)
        if policy.policy_id == policy_id:
            return policy.kind, policy.parameter
    raise FeatureError(f"missing policy {policy_id}")


def _mean_kept(diagnostics: list[dict[str, str]]) -> dict[tuple[str, float, int], float]:
    grouped: dict[tuple[str, float, int], list[float]] = defaultdict(list)
    for row in diagnostics:
        candidates = int(row["candidates"])
        fraction = 0.0 if candidates == 0 else int(row["kept"]) / candidates
        grouped[(row["policy_id"], float(row["bias_deg"]), int(row["pnp_seed"]))].append(fraction)
    return {key: sum(values) / len(values) for key, values in grouped.items()}


def _improved(value: float | None, baseline: float | None, comparable: bool) -> str:
    if not comparable or value is None or baseline is None:
        return "unavailable"
    if abs(value - baseline) <= 1e-9:
        return "no"
    return "yes" if value < baseline else "no"


def _occupied_bins(matches: Any, labels: Any, depth_valid: Any) -> int:
    bins: set[tuple[int, int]] = set()
    for index, (pair, label) in enumerate(zip(matches, labels, strict=True)):
        if not label.static_correct or not depth_valid[index]:
            continue
        column = min(3, int(float(pair["x_a"]) / COLOR.width * 4))
        row = min(3, int(float(pair["y_a"]) / COLOR.height * 4))
        bins.add((column, row))
    return len(bins)


def _depth_valid(matches: Any, depth_mm: Any) -> list[bool]:
    if not matches:
        return []
    pixels = np.array(
        [(float(pair["x_a"]), float(pair["y_a"])) for pair in matches], dtype=np.float64
    )
    depth_m = bilinear_depth(np.asarray(depth_mm, dtype=np.float64) * DEPTH_UNIT_M, pixels)
    return [
        bool(np.isfinite(depth_m[index]) and depth_m[index] > MIN_DEPTH_M)
        for index in range(len(matches))
    ]


def _labels_from(categories: Any, errors: Any) -> Any:
    from channels.rgbd.simulation.wind_motion import CorrespondenceTruth

    rows = []
    for category, error in zip(
        np.asarray(categories), np.asarray(errors, dtype=np.float64), strict=True
    ):
        name = str(category)
        value = None if not math.isfinite(float(error)) else float(error)
        rows.append(
            CorrespondenceTruth(
                name,
                name in {"dynamic", "dynamic-correct"},
                name in {"static-correct", "dynamic-correct"},
                name == "static-correct",
                name == "mismatched" or name == "dynamic",
                name == "invisible",
                name == "unavailable",
                value,
                value is not None and value <= 3.0,
            )
        )
    return rows


def _cues_from(loaded: Any) -> tuple[MatchCues, ...]:
    residual_px = np.asarray(loaded["residual_px"], dtype=np.float64).reshape(-1)
    residual_only = np.asarray(loaded["residual_only"], dtype=np.float64).reshape(-1)
    spatial = np.asarray(loaded["spatial_cue"], dtype=np.float64).reshape(-1)
    deformation = np.asarray(loaded["deformation_cue"], dtype=np.float64).reshape(-1)
    scorable = np.asarray(loaded["scorable"], dtype=np.uint8).reshape(-1)
    rows: list[MatchCues] = []
    for index, flag in enumerate(scorable):
        rows.append(
            MatchCues(
                index,
                _finite(float(residual_px[index])),
                _finite(float(residual_px[index])),
                None,
                _finite(float(residual_only[index])),
                _finite(float(spatial[index])),
                _finite(float(deformation[index])),
                bool(flag),
            )
        )
    return tuple(rows)


def _pairs_from(x_a: Any, y_a: Any, x_b: Any, y_b: Any) -> list[MatchPair]:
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


def _find_sequence(root: Path, sequence_id: str) -> Path | None:
    direct = root / sequence_id
    if direct.is_dir():
        return direct
    matches = list(root.glob(f"**/{sequence_id}"))
    return matches[0] if matches else None


def _mean_cell(rows: list[dict[str, str]], column: str) -> str:
    values = [_optional(row[column]) for row in rows]
    usable = [value for value in values if value is not None]
    if not usable:
        return "unavailable"
    return format_float64(sum(usable) / len(usable))


def _cell(value: float | None) -> str:
    if value is None or not math.isfinite(value):
        return ""
    return format_float64(value)


def _optional(value: str | None) -> float | None:
    if value is None or value == "":
        return None
    parsed = float(value)
    if not math.isfinite(parsed):
        return None
    return parsed


def _finite(value: float) -> float | None:
    if not math.isfinite(value):
        return None
    return value


def _inside(mask: np.ndarray, x: float, y: float) -> bool:
    height, width = mask.shape[:2]
    column, row = int(round(x)), int(round(y))
    return 0 <= row < height and 0 <= column < width and bool(mask[row, column])


def _read_mask(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FeatureError(f"unreadable mask {path}")
    return np.asarray(image) > 0


def _read_depth(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FeatureError(f"unreadable depth {path}")
    return np.asarray(image)


def _load_keyed(path: Path, key: str) -> Any:
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as archive:
        saved = str(np.asarray(archive["key"]).reshape(()))
        if saved != key:
            return None
        return {name: np.asarray(archive[name]) for name in archive.files}


def _save_arrays(path: Path, payload: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **payload)  # pyright: ignore[reportArgumentType]
    temporary.replace(path)


def _write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    columns = list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file() or path.stat().st_size == 0:
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _write_json(path: Path, document: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(document, indent=2, default=str) + "\n", encoding="utf-8")
    temporary.replace(path)


def _read_json(path: Path) -> dict[str, object]:
    loaded: object = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise FeatureError(f"{path} must contain an object")
    return cast("dict[str, object]", loaded)


def _object(value: object, name: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise FeatureError(f"{name} must be an object")
    return cast("dict[str, object]", value)


def _number(document: dict[str, object], name: str) -> float:
    value = document[name]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise FeatureError(f"{name} must be a number")
    return float(value)


def _as_float(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise FeatureError(f"{value!r} is not a number")
    return float(value)


def _as_int(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise FeatureError(f"{value!r} is not an integer")
    return value


def _integer(document: dict[str, object], name: str) -> int:
    value = document[name]
    if isinstance(value, bool) or not isinstance(value, int):
        raise FeatureError(f"{name} must be an integer")
    return value


def _strings(document: dict[str, object], name: str) -> tuple[str, ...]:
    return tuple(str(item) for item in _list(document, name))


def _integers(document: dict[str, object], name: str) -> tuple[int, ...]:
    return tuple(_as_int(item) for item in _list(document, name))


def _floats(document: dict[str, object], name: str) -> tuple[float, ...]:
    return tuple(_as_float(item) for item in _list(document, name))


def _list(document: dict[str, object], name: str) -> list[object]:
    value = document[name]
    if not isinstance(value, list):
        raise FeatureError(f"{name} must be a list")
    return cast("list[object]", value)


def _digest(*parts: bytes) -> str:
    digest = hashlib.sha256()
    for part in parts:
        digest.update(part)
    return digest.hexdigest()


prepared_sequence_directory = _simulation_destination
assigned_loop_sources = _assigned_sources
route_views = _route_views


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate reliability filtering on known closed routes."
    )
    parser.add_argument(
        "--profile",
        default="smoke",
        help="smoke, calibration, diagnostic, development, confirmation, long_run, or full.",
    )
    parser.add_argument(
        "--config", type=Path, default=Path("data/experiments/reliability_loop.json")
    )
    parser.add_argument("--sources", type=Path, default=Path("data/experiments/sources.csv"))
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--recording", help="Limit the profile to one recording id.")
    parser.add_argument(
        "--selection", type=Path, help="Development policy_selection.json for confirmation."
    )
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--simulation-root", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--resume", action="store_true", help="Keep completed checkpoints. This is the default."
    )
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def _resolve(path: Path) -> Path:
    return path if path.is_absolute() else repo_root() / path


if __name__ == "__main__":
    raise SystemExit(main())
