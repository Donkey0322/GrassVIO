"""Ablate a raw-residual penalty on the existing neighborhood fusion.

Scores are computed from cached cues. Truth labels are used only when a
rejection rate is counted. The development choice is frozen before evaluation
recordings are solved.
"""

# NumPy and private loop helpers are intentionally untyped at the boundary.
# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false
# pyright: reportUnknownVariableType=false, reportPrivateUsage=false

from __future__ import annotations

import argparse
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, cast

from channels.calibration import COLOR
from channels.rgbd.method.errors import FeatureError
from channels.rgbd.reliability.config import load_weight_artifact
from channels.rgbd.reliability.diagnostics import (
    DYNAMIC,
    SEPARABLE,
    STATIC,
    diagnostic_category,
    intersection_mask,
    rejection_rate,
    static_operating_point,
)
from channels.rgbd.reliability.fingerprint import (
    code_digest,
    completed_table,
    file_digest,
    schedule_hash,
)
from channels.rgbd.reliability.matches import fuse_match_cues
from channels.rgbd.reliability.residual_fusion import (
    adjust_pair_scores,
    recording_rate,
    select_residual_weight,
)
from channels.rgbd.reliability.selection import (
    PolicyObservation,
    SelectionPolicy,
    choose_policy,
)
from channels.rgbd.simulation.sequence import load_field, load_homographies, load_views
from channels.rgbd.simulation.wind_motion import bias_axis, center_preserving_prior
from channels.rgbd.trajectory.evaluation import truth_relative
from extract.repo import repo_root
from scripts.analysis.rgbd.reliability.loop import (
    SequenceTask,
    assigned_loop_sources,
    load_labeled_matches,
    prepared_sequence_directory,
    route_views,
    run_sequence_task,
)
from scripts.analysis.rgbd.reliability.loop import (
    _cues_cached as cues_cached,
)
from scripts.analysis.rgbd.reliability.loop import (
    _guardrails as guardrail_settings,
)
from scripts.analysis.rgbd.reliability.loop import (
    _merge_checkpoints as merge_checkpoints,
)
from scripts.analysis.rgbd.reliability.loop import (
    _objective as objective_settings,
)
from scripts.analysis.rgbd.reliability.loop import (
    _optional as optional_float,
)
from scripts.analysis.rgbd.reliability.loop import (
    _write_outcome_tables as write_outcome_tables,
)
from scripts.analysis.support.inputs import source_assignments

MODULE = "scripts.analysis.rgbd.reliability.ablate"
OBSERVED_EXPERIMENTS = ("reliability_tuning", "reliability_trajectory", "reliability_loop")
SCORE_FIELDS = (
    "recording",
    "wind",
    "field_seed",
    "prior",
    "pair_index",
    "model",
    "dynamic_rejected",
    "dynamic_total",
    "static_kept",
    "static_total",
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
    config_path = _resolve(args.config)
    ablation = _read_json(config_path)
    loop_path = _resolve(Path(str(ablation["loop_config"])))
    loop = _read_json(loop_path)
    _require_unseen(ablation, _resolve(args.sources) if args.sources else _default_sources())
    weight_path = _resolve(Path(str(ablation["weights"])))
    schedule = _schedule(config_path, loop_path, ablation, loop, weight_path)
    run_id = f"ablation-{schedule[:12]}"
    out = (
        _resolve(args.out)
        if args.out
        else repo_root() / "out" / "analysis" / "rgbd" / "reliability" / "ablation" / run_id
    )
    if args.dry_run or args.list:
        _print_plan(ablation, loop, run_id, out)
        return 0
    out.mkdir(parents=True, exist_ok=True)
    _atomic_json(out / "config.ablation.json", ablation)
    _atomic_json(out / "config.loop.json", loop)
    (out / "commands.txt").write_text(" ".join(sys.argv) + "\n", encoding="utf-8")
    stages = _stages(str(args.stage))
    if "scores" in stages:
        _score_stage(args, ablation, loop, loop_path, out, schedule)
    if "trajectory" in stages:
        _trajectory_stage(args, ablation, loop, loop_path, out, schedule)
    if "controls" in stages:
        _controls_stage(args, ablation, loop, loop_path, out, schedule)
    if "evaluation" in stages:
        _evaluation_stage(args, ablation, loop, loop_path, out, schedule)
    _write_report(out)
    print(f"analysis: {out}")
    return 0


def _score_stage(
    args: argparse.Namespace,
    ablation: dict[str, Any],
    loop: dict[str, Any],
    loop_path: Path,
    out: Path,
    schedule: str,
) -> None:
    destination = out / "scores"
    destination.mkdir(parents=True, exist_ok=True)
    tasks = _score_tasks(args, ablation, loop, loop_path, destination, "development", schedule)
    print(f"scores: {len(tasks)} sequences", flush=True)
    worker = _score_worker()
    if args.jobs == 1:
        results = [worker(task) for task in tasks]
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            results = list(pool.map(worker, tasks))
    rows: list[dict[str, str]] = []
    for task in tasks:
        rows.extend(_read_score_rows(Path(str(task["output"])) / "separation.csv"))
    _write_score_rows(destination / "separation.csv", rows)
    choice = select_residual_weight(
        [_score_record(row) for row in rows],
        [float(value) for value in ablation["residual_weights"]],
        float(ablation["local_drop_allowance"]),
    )
    choice["folds"] = _folds(rows, ablation)
    choice["schedule"] = schedule
    choice["sequences"] = results
    _atomic_json(out / "model_selection.json", choice)
    _write_score_report(destination, rows, choice)
    print(f"model selection: {choice['status']} weight={choice['weight']}", flush=True)


def score_sequence(task: dict[str, Any]) -> dict[str, str]:
    """Score one cached sequence. This does not solve a pose."""
    destination = Path(str(task["output"]))
    marker = destination / "done.json"
    table = destination / "separation.csv"
    if marker.is_file() and table.is_file() and not bool(task["force"]):
        saved = json.loads(marker.read_text(encoding="utf-8"))
        if isinstance(saved, dict) and completed_table(
            saved, table, str(task["schedule"]), SCORE_FIELDS
        ):
            return {"sequence_id": str(task["sequence_id"]), "status": "reused"}
    sequence = Path(str(task["sequence_dir"]))
    if not (sequence / "input.json").is_file():
        raise FeatureError(f"missing rendered sequence {sequence}")
    artifact = load_weight_artifact(Path(str(task["weight_path"])))
    views = load_views(sequence / "truth" / "poses.csv")
    homographies = load_homographies(sequence / "truth" / "homographies.npz", len(views))
    field = load_field(sequence / "truth" / "field.json")
    camera = COLOR.matrix()
    weights = [float(value) for value in task["weights"]]
    rows: list[dict[str, str]] = []
    for pair_index, (previous, current) in enumerate(zip(views, views[1:], strict=False)):
        matches, labels, depth_mm, match_key = load_labeled_matches(
            sequence,
            homographies,
            field,
            previous.index,
            current.index,
            pair_index,
            float(task["dynamic_motion_px"]),
            float(task["correspondence_px"]),
            float(task["correspondence_sensitivity_px"]),
            int(task["border_px"]),
        )
        truth_step = truth_relative(previous, current)
        categories = [
            diagnostic_category(
                unavailable=label.unavailable,
                invisible=label.invisible,
                correspondence_correct=label.correspondence_correct,
                dynamic=label.dynamic,
            )
            for label in labels
        ]
        assert truth_step.rotation is not None and truth_step.translation is not None
        for bias in task["priors"]:
            axis = bias_axis(int(task["field_seed"]), float(bias))
            predicted_rotation, predicted_translation = center_preserving_prior(
                truth_step.rotation, truth_step.translation, float(bias), axis
            )
            cues = cues_cached(
                sequence,
                match_key,
                depth_mm,
                matches,
                predicted_rotation,
                predicted_translation,
                camera,
                artifact.radius_px,
                False,
            )
            base_scores = fuse_match_cues(cues, artifact.weights)
            residual_values = [cue.residual_only for cue in cues]
            rows.append(
                _separation_row(
                    task,
                    pair_index,
                    float(bias),
                    "residual-only",
                    residual_values,
                    categories,
                )
            )
            for weight in weights:
                scores = (
                    base_scores if weight == 0.0 else adjust_pair_scores(base_scores, cues, weight)
                )
                fused_values = [score.spatial for score in scores]
                rows.append(
                    _separation_row(
                        task,
                        pair_index,
                        float(bias),
                        f"{weight:.2f}",
                        fused_values,
                        categories,
                    )
                )
    destination.mkdir(parents=True, exist_ok=True)
    _write_score_rows(table, rows)
    _atomic_json(
        marker,
        {
            "schedule": task["schedule"],
            "status": "complete",
            "digest": file_digest(table),
            "rows": len(rows),
            "columns": list(SCORE_FIELDS),
        },
    )
    print(f"scored {task['sequence_id']}", flush=True)
    return {"sequence_id": str(task["sequence_id"]), "status": "complete"}


def _separation_row(
    task: dict[str, Any],
    pair_index: int,
    bias: float,
    model: str,
    values: list[float | None],
    categories: list[str],
) -> dict[str, str]:
    mask = intersection_mask(values, values, categories)
    static_scores = [
        float(score)
        for score, category, keep in zip(values, categories, mask, strict=True)
        if keep and category == STATIC and score is not None and category in SEPARABLE
    ]
    dynamic_scores = [
        float(score)
        for score, category, keep in zip(values, categories, mask, strict=True)
        if keep and category == DYNAMIC and score is not None
    ]
    rejected = 0
    total = 0
    static_kept = 0
    static_total = len(static_scores)
    if static_scores and dynamic_scores:
        point = static_operating_point(static_scores, float(task["minimum_static_retention"]))
        rejected, total, _fraction = rejection_rate(dynamic_scores, point.threshold)
        static_kept = point.static_kept
        static_total = point.static_total
    return {
        "recording": str(task["recording"]),
        "wind": str(task["wind"]),
        "field_seed": str(task["field_seed"]),
        "prior": f"{bias:.1f}",
        "pair_index": str(pair_index),
        "model": model,
        "dynamic_rejected": str(rejected),
        "dynamic_total": str(total),
        "static_kept": str(static_kept),
        "static_total": str(static_total),
    }


def _trajectory_stage(
    args: argparse.Namespace,
    ablation: dict[str, Any],
    loop: dict[str, Any],
    loop_path: Path,
    out: Path,
    schedule: str,
) -> None:
    choice = _frozen_choice(out)
    weight = choice.get("weight")
    if choice.get("status") != "selected" or not isinstance(weight, (int, float)):
        print("trajectory skipped: no residual weight passed the development score rule")
        return
    policies = _trajectory_policies(ablation, float(weight))
    _solve_stage(
        args,
        ablation,
        loop,
        loop_path,
        out / "trajectory",
        "development",
        policies,
        f"{schedule}:trajectory:{_policy_key(policies)}",
    )
    _select_policy(out / "trajectory", loop, ablation, float(weight))


def _controls_stage(
    args: argparse.Namespace,
    ablation: dict[str, Any],
    loop: dict[str, Any],
    loop_path: Path,
    out: Path,
    schedule: str,
) -> None:
    selection = _policy_choice(out)
    policy_id = str(selection["reported_policy_id"])
    weight = float(selection["residual_weight"])
    policies = _control_policies(ablation, weight, policy_id)
    _solve_stage(
        args,
        ablation,
        loop,
        loop_path,
        out / "controls",
        "development",
        policies,
        f"{schedule}:controls:{policy_id}",
    )


def _evaluation_stage(
    args: argparse.Namespace,
    ablation: dict[str, Any],
    loop: dict[str, Any],
    loop_path: Path,
    out: Path,
    schedule: str,
) -> None:
    selection_path = out / "trajectory" / "policy_selection.json"
    if not selection_path.is_file():
        raise FeatureError("evaluation requires the frozen development policy selection")
    selection = _policy_choice(out)
    if selection.get("schedule") != schedule:
        raise FeatureError("evaluation schedule does not match the frozen development choice")
    policy_id = str(selection["reported_policy_id"])
    weight = float(selection["residual_weight"])
    policies = _control_policies(ablation, weight, policy_id)
    _solve_stage(
        args,
        ablation,
        loop,
        loop_path,
        out / "evaluation",
        "evaluation",
        policies,
        f"{schedule}:evaluation:{policy_id}",
    )


def _solve_stage(
    args: argparse.Namespace,
    ablation: dict[str, Any],
    loop: dict[str, Any],
    loop_path: Path,
    destination: Path,
    role: str,
    policies: tuple[SelectionPolicy, ...],
    schedule: str,
) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    tasks = _pose_tasks(args, ablation, loop, loop_path, destination, role, policies, schedule)
    print(f"{destination.name}: {len(tasks)} sequences, {len(policies)} policies", flush=True)
    if args.jobs == 1:
        results = [run_sequence_task(task) for task in tasks]
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            results = list(pool.map(run_sequence_task, tasks))
    merge_checkpoints(destination, tasks)
    write_outcome_tables(destination)
    from scripts.analysis.simulation_tables import publish_in_place

    publish_in_place(destination / "trajectories.csv", "ablation", _simulation_root(args))
    _atomic_json(
        destination / "stage.json",
        {"schedule": schedule, "status": "complete", "sequences": results},
    )
    print(f"stage {destination.name} complete", flush=True)


def _select_policy(
    destination: Path,
    loop: dict[str, Any],
    ablation: dict[str, Any],
    weight: float,
) -> None:
    rows = _read_csv(destination / "cases.csv")
    recordings = sorted({row["recording"] for row in rows})
    prefix = f"rw{weight:.2f}-"
    existing_id = str(ablation["existing_policy_id"])
    deployable = [
        _observation(row)
        for row in rows
        if row["policy_id"] in {"unfiltered", existing_id}
        or str(row["policy_id"]).startswith(prefix)
    ]
    choice = choose_policy(
        deployable,
        recordings,
        objective_settings(loop),
        guardrail_settings(loop),
    )
    reported = _reported_policy(choice, prefix)
    diagnostic = [
        SelectionPolicy("residual", 0.0, budget_of=reported).policy_id,
        SelectionPolicy(
            "random",
            0.0,
            seed=int(ablation["random_seed"]),
            budget_of=reported,
        ).policy_id,
    ]
    payload = {
        "schedule": json.loads((destination.parent / "model_selection.json").read_text())[
            "schedule"
        ],
        "residual_weight": weight,
        "objective_status": choice["selection_status"],
        "selected_policy_id": choice["selected_policy_id"],
        "objective_policy_id": choice["selected_policy_id"],
        "plotted_comparison_policy_id": reported,
        "reported_policy_id": reported,
        "deployable_policy_ids": sorted({row.policy_id for row in deployable}),
        "diagnostic_control_ids": diagnostic,
        "candidates": choice["candidates"],
        "existing_policy_id": existing_id,
    }
    _atomic_json(destination / "policy_selection.json", payload)
    print(
        f"policy selection: objective={payload['objective_policy_id']} reported={reported}",
        flush=True,
    )


def _reported_policy(choice: dict[str, object], prefix: str) -> str:
    selected = str(choice["selected_policy_id"])
    if selected.startswith(prefix):
        return selected
    candidates = choice["candidates"]
    if not isinstance(candidates, list):
        raise FeatureError("policy selection has no candidates")
    typed = [cast("dict[str, object]", row) for row in candidates]
    eligible = [
        row for row in typed if str(row["policy_id"]).startswith(prefix) and row["eligible"] is True
    ]
    pool = eligible or [row for row in typed if str(row["policy_id"]).startswith(prefix)]
    if not pool:
        raise FeatureError("no new-fusion policy was solved")
    pool.sort(key=lambda row: (_number(row["objective"]), str(row["policy_id"])))
    return str(pool[0]["policy_id"])


def _observation(row: dict[str, str]) -> PolicyObservation:
    return PolicyObservation(
        row["recording"],
        row["wind"],
        float(row["bias_deg"]),
        row["identity"],
        row["policy_id"],
        row["policy_kind"],
        float(row["policy_parameter"]),
        row["complete"] == "yes",
        optional_float(row["position_rmse_m"]),
        optional_float(row["orientation_rms_deg"]),
        optional_float(row["terminal_position_m"]),
        float(row["kept_fraction"]) if row.get("kept_fraction") else 0.0,
    )


def _trajectory_policies(ablation: dict[str, Any], weight: float) -> tuple[SelectionPolicy, ...]:
    policies = [SelectionPolicy("unfiltered", 1.0), SelectionPolicy("score", 0.70)]
    policies.extend(
        SelectionPolicy("ranked", float(fraction), residual_weight=weight)
        for fraction in ablation["ranked_fractions"]
    )
    policies.extend(
        SelectionPolicy("score", float(threshold), residual_weight=weight)
        for threshold in ablation["score_thresholds"]
    )
    return tuple(policies)


def _control_policies(
    ablation: dict[str, Any], weight: float, policy_id: str
) -> tuple[SelectionPolicy, ...]:
    prefix = f"rw{weight:.2f}-"
    if not policy_id.startswith(prefix):
        raise FeatureError(f"{policy_id} is not a residual-fusion policy at weight {weight}")
    rest = policy_id[len(prefix) :]
    if rest.startswith("ranked-"):
        chosen = SelectionPolicy("ranked", float(rest.split("-", 1)[1]), residual_weight=weight)
    elif rest.startswith("score-"):
        chosen = SelectionPolicy("score", float(rest.split("-", 1)[1]), residual_weight=weight)
    else:
        raise FeatureError(f"cannot rebuild policy {policy_id}")
    seed = int(ablation["random_seed"])
    return (
        SelectionPolicy("unfiltered", 1.0),
        SelectionPolicy("score", 0.70),
        chosen,
        SelectionPolicy("residual", 0.0, budget_of=policy_id),
        SelectionPolicy("random", 0.0, seed=seed, budget_of=policy_id),
    )


def _score_tasks(
    args: argparse.Namespace,
    ablation: dict[str, Any],
    loop: dict[str, Any],
    loop_path: Path,
    destination: Path,
    role: str,
    schedule: str,
) -> list[dict[str, Any]]:
    profile = _object(ablation["profiles"], "profiles")[role]
    sources = _sources(args, ablation, role)
    simulation_root = _simulation_root(args)
    tasks: list[dict[str, Any]] = []
    for source in sources:
        for route in profile["routes"]:
            for wind in profile["winds"]:
                for seed in profile["field_seeds"]:
                    views = route_views(loop, str(route), None)
                    readable = (
                        f"{source['recording']}_f{int(source['frame']):06d}_"
                        f"{route}_{wind}_s{seed}_n{len(views)}"
                    )
                    sequence = prepared_sequence_directory(
                        loop,
                        simulation_root,
                        source,
                        str(route),
                        str(wind),
                        int(seed),
                        views,
                        readable,
                    )
                    tasks.append(
                        {
                            "sequence_id": sequence.name,
                            "sequence_dir": str(sequence),
                            "output": str(destination / "checkpoints" / sequence.name),
                            "schedule": schedule,
                            "recording": source["recording"],
                            "wind": wind,
                            "field_seed": int(seed),
                            "priors": [float(value) for value in profile["priors_deg"]],
                            "loop_config": str(loop_path),
                            "weight_path": str(_resolve(Path(str(ablation["weights"])))),
                            "weights": [float(value) for value in ablation["residual_weights"]],
                            "dynamic_motion_px": loop["dynamic_motion_px"],
                            "correspondence_px": loop["correspondence_px"],
                            "correspondence_sensitivity_px": loop["correspondence_sensitivity_px"],
                            "border_px": loop["border_px"],
                            "minimum_static_retention": ablation["minimum_static_retention"],
                            "force": bool(args.force),
                        }
                    )
    return tasks


def _pose_tasks(
    args: argparse.Namespace,
    ablation: dict[str, Any],
    loop: dict[str, Any],
    loop_path: Path,
    destination: Path,
    role: str,
    policies: tuple[SelectionPolicy, ...],
    schedule: str,
) -> list[SequenceTask]:
    profile = _object(ablation["profiles"], "profiles")[role]
    sources = _sources(args, ablation, role)
    simulation_root = _simulation_root(args)
    weight_path = _resolve(Path(str(ablation["weights"])))
    tasks: list[SequenceTask] = []
    for source in sources:
        for route in profile["routes"]:
            for wind in profile["winds"]:
                for seed in profile["field_seeds"]:
                    views = route_views(loop, str(route), None)
                    readable = (
                        f"{source['recording']}_f{int(source['frame']):06d}_"
                        f"{route}_{wind}_s{seed}_n{len(views)}"
                    )
                    sequence = prepared_sequence_directory(
                        loop,
                        simulation_root,
                        source,
                        str(route),
                        str(wind),
                        int(seed),
                        views,
                        readable,
                    )
                    tasks.append(
                        SequenceTask(
                            str(source["recording"]),
                            int(source["frame"]),
                            str(route),
                            str(wind),
                            int(seed),
                            role,
                            str(source["path"]),
                            str(source["sha256"]),
                            str(sequence),
                            str(destination / "checkpoints" / sequence.name),
                            str(loop_path),
                            str(weight_path),
                            None,
                            tuple(float(value) for value in profile["priors_deg"]),
                            tuple(int(value) for value in profile["pnp_seeds"]),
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
                            bool(args.force),
                        )
                    )
    return tasks


def _sources(args: argparse.Namespace, ablation: dict[str, Any], role: str) -> list[dict[str, Any]]:
    manifest = _resolve(args.sources) if args.sources else _default_sources()
    source_root = (
        _resolve(args.source_root) if args.source_root else repo_root() / "out" / "extract"
    )
    data_root = _resolve(args.data) if args.data else repo_root() / "data"
    merged = dict(ablation)
    return assigned_loop_sources(
        merged, manifest, source_root, data_root, role, args.recording, False
    )


def _require_unseen(ablation: dict[str, Any], manifest: Path) -> None:
    seen: set[tuple[str, int]] = set()
    for experiment in OBSERVED_EXPERIMENTS:
        for row in source_assignments(experiment, manifest):
            seen.add((row.recording, row.frame))
    evaluation = _object(ablation["sources"], "sources")["evaluation"]
    overlap = [
        f"{item['recording']} frame {item['frame']}"
        for item in evaluation
        if (str(item["recording"]), int(item["frame"])) in seen
    ]
    if overlap:
        raise FeatureError(
            "evaluation sources were already used in tuning, trajectory, or loop: "
            + ", ".join(overlap)
        )
    development = {
        (str(item["recording"]), int(item["frame"]))
        for item in _object(ablation["sources"], "sources")["development"]
    }
    repeated = [
        f"{item['recording']} frame {item['frame']}"
        for item in evaluation
        if (str(item["recording"]), int(item["frame"])) in development
    ]
    if repeated:
        raise FeatureError("evaluation sources overlap development: " + ", ".join(repeated))


def _folds(rows: list[dict[str, str]], ablation: dict[str, Any]) -> list[dict[str, object]]:
    recordings = sorted({row["recording"] for row in rows})
    weights = [float(value) for value in ablation["residual_weights"]]
    allowance = float(ablation["local_drop_allowance"])
    folds: list[dict[str, object]] = []
    for held in recordings:
        kept = [_score_record(row) for row in rows if row["recording"] != held]
        choice = select_residual_weight(kept, weights, allowance)
        folds.append(
            {
                "held_out_recording": held,
                "status": choice["status"],
                "weight": choice["weight"],
            }
        )
    return folds


def _write_score_report(
    destination: Path, rows: list[dict[str, str]], choice: dict[str, object]
) -> None:
    records = [_score_record(row) for row in rows]
    lines = [
        "# Residual-fusion score comparison",
        "",
        "Each cell is the mean across recordings of dynamic-correct rejection",
        "at a threshold that keeps at least 90% of that recording's static-correct points.",
        "An empty dynamic class is unavailable. This is not a trajectory result.",
        "",
        f"Selection status: `{choice['status']}`.",
        f"Selected weight: `{choice['weight']}`.",
        "",
        "| model | wind | prior | dynamic rejection |",
        "| --- | --- | --- | --- |",
    ]
    models = sorted({str(row["model"]) for row in records})
    winds = sorted({str(row["wind"]) for row in records})
    priors = sorted({_number(row["prior"]) for row in records})
    for model in models:
        for wind in winds:
            for prior in priors:
                rate = recording_rate(records, model, wind, prior)
                shown = "unavailable" if rate is None else f"{rate:.6f}"
                lines.append(f"| {model} | {wind} | {prior:.1f} | {shown} |")
    lines.extend(["", "## Recording folds", ""])
    folds = choice.get("folds")
    if isinstance(folds, list):
        for fold in folds:
            item = cast("dict[str, object]", fold)
            lines.append(
                f"- hold out `{item['held_out_recording']}`: "
                f"{item['status']}, weight {item['weight']}"
            )
    (destination / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_report(out: Path) -> None:
    lines = ["# Residual fusion ablation", ""]
    selection = out / "model_selection.json"
    if selection.is_file():
        choice = json.loads(selection.read_text(encoding="utf-8"))
        lines.append(f"Score-rule status: `{choice.get('status')}`.")
        lines.append(f"Residual weight: `{choice.get('weight')}`.")
        lines.append("Development chose this weight. Evaluation did not change it.")
    policy = out / "trajectory" / "policy_selection.json"
    if policy.is_file():
        document = json.loads(policy.read_text(encoding="utf-8"))
        lines.extend(
            [
                f"Objective policy: `{document.get('objective_policy_id')}`.",
                f"Reported new policy: `{document.get('reported_policy_id')}`.",
                "The reported policy is the development new-fusion rule used for figures.",
            ]
        )
    if (out / "evaluation" / "cases.csv").is_file():
        lines.append(
            "Evaluation cases are in `evaluation/`. They were not used to choose the model."
        )
    else:
        lines.append("A new independent evaluation has not been completed.")
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _score_record(row: dict[str, str]) -> dict[str, object]:
    return {
        "recording": row["recording"],
        "wind": row["wind"],
        "prior": float(row["prior"]),
        "model": row["model"],
        "dynamic_rejected": int(row["dynamic_rejected"]),
        "dynamic_total": int(row["dynamic_total"]),
    }


def _frozen_choice(out: Path) -> dict[str, Any]:
    path = out / "model_selection.json"
    if not path.is_file():
        raise FeatureError("trajectory requires model_selection.json from the score stage")
    loaded = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise FeatureError("model selection is not an object")
    return cast("dict[str, Any]", loaded)


def _policy_choice(out: Path) -> dict[str, Any]:
    path = out / "trajectory" / "policy_selection.json"
    if not path.is_file():
        raise FeatureError("this stage requires trajectory/policy_selection.json")
    loaded = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise FeatureError("policy selection is not an object")
    return cast("dict[str, Any]", loaded)


def _schedule(
    config_path: Path,
    loop_path: Path,
    ablation: dict[str, Any],
    loop: dict[str, Any],
    weight_path: Path,
) -> str:
    root = repo_root()
    return schedule_hash(
        {
            "ablation": ablation,
            "loop_settings": {
                "dynamic_motion_px": loop["dynamic_motion_px"],
                "correspondence_px": loop["correspondence_px"],
                "correspondence_sensitivity_px": loop["correspondence_sensitivity_px"],
                "border_px": loop["border_px"],
                "interval_ns": loop["interval_ns"],
                "minimum_valid_fraction": loop["minimum_valid_fraction"],
                "wind_period_s": loop["wind_period_s"],
                "winds": loop["winds"],
                "routes": loop["routes"],
                "objective": loop["objective"],
                "guardrails": loop["guardrails"],
                "engineering_tolerances": loop["engineering_tolerances"],
            },
            "config_bytes": config_path.read_bytes().hex(),
            "loop_bytes": loop_path.read_bytes().hex(),
            "weight_bytes": weight_path.read_bytes().hex(),
            "code": code_digest(
                (
                    root / "scripts/analysis/rgbd/reliability/ablate.py",
                    root / "src/channels/rgbd/reliability/residual_fusion.py",
                    root / "src/channels/rgbd/reliability/diagnostics.py",
                    root / "src/channels/rgbd/reliability/scoring.py",
                    root / "src/channels/rgbd/reliability/matches.py",
                    root / "scripts/analysis/rgbd/reliability/loop.py",
                )
            ),
        }
    )


def _print_plan(ablation: dict[str, Any], loop: dict[str, Any], run_id: str, out: Path) -> None:
    profile = _object(ablation["profiles"], "profiles")["development"]
    sequences = (
        len(ablation["sources"]["development"])
        * len(profile["routes"])
        * len(profile["winds"])
        * len(profile["field_seeds"])
    )
    print(f"run {run_id}")
    print(f"output {out}")
    print(f"development sequences {sequences}")
    print(f"residual weights {ablation['residual_weights']}")
    print(f"ranked {ablation['ranked_fractions']}")
    print(f"score thresholds {ablation['score_thresholds']}")
    print(f"dynamic_motion_px {loop['dynamic_motion_px']}")
    print("dry-run: no scores or poses were written")


def _stages(stage: str) -> tuple[str, ...]:
    if stage == "all":
        return ("scores", "trajectory", "controls", "evaluation")
    if stage not in {"scores", "trajectory", "controls", "evaluation"}:
        raise FeatureError("stage must be scores, trajectory, controls, evaluation, or all")
    return (stage,)


def _policy_key(policies: tuple[SelectionPolicy, ...]) -> str:
    return ",".join(policy.policy_id for policy in policies)


def _simulation_root(args: argparse.Namespace) -> Path:
    if args.simulation_root:
        return _resolve(args.simulation_root)
    return repo_root() / "out" / "simulation" / "rgbd" / "reliability_loop"


def _default_sources() -> Path:
    return repo_root() / "data" / "experiments" / "sources.csv"


def _score_worker() -> Any:
    if __name__ == MODULE:
        return score_sequence
    from scripts.analysis.rgbd.reliability.ablate import score_sequence as worker

    return worker


def _write_score_rows(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SCORE_FIELDS)
        writer.writeheader()
        writer.writerows(rows)  # pyright: ignore[reportArgumentType]


def _read_score_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FeatureError(f"missing score table {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _read_json(path: Path) -> dict[str, Any]:
    loaded = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise FeatureError(f"{path} must contain an object")
    return cast("dict[str, Any]", loaded)


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _number(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise FeatureError("expected a number")
    return float(value)


def _object(value: object, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise FeatureError(f"{name} must be an object")
    return cast("dict[str, Any]", value)


def _resolve(path: Path) -> Path:
    return path if path.is_absolute() else repo_root() / path


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Ablate residual weight inside neighborhood fusion."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("data/experiments/reliability_ablation.json"),
    )
    parser.add_argument("--sources", type=Path)
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--simulation-root", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--stage", default="all")
    parser.add_argument("--recording")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--list", action="store_true")
    return parser


if __name__ == "__main__":
    raise SystemExit(main())
