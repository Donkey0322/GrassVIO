"""Point-level reliability diagnosis on existing development sequences.

This command scores saved correspondences. It does not solve poses, retune
weights, or treat confirmation recordings as unseen data.
"""

# OpenCV and NumPy stubs leave image and array values partially unknown.
# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false
# pyright: reportUnknownVariableType=false

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, cast

import numpy as np

from channels.calibration import COLOR, DEPTH, DEPTH_SCALE, DEPTH_TO_COLOR
from channels.rgbd.method.errors import FeatureError
from channels.rgbd.pose.pnp import DEPTH_UNIT_M, MIN_DEPTH_M, bilinear_depth
from channels.rgbd.reliability.config import load_weight_artifact
from channels.rgbd.reliability.diagnostics import (
    DYNAMIC,
    MISMATCHED,
    SEPARABLE,
    STATIC,
    diagnostic_category,
    pair_separation,
    static_operating_point,
)
from channels.rgbd.reliability.fingerprint import code_digest, schedule_hash
from channels.rgbd.reliability.matches import MatchCues, PairScore, fuse_match_cues, match_cues
from channels.rgbd.reliability.scoring import NEIGHBORHOOD_PX
from channels.rgbd.reliability.selection import (
    random_indexes,
    ranked_indexes,
    residual_indexes,
    score_indexes,
)
from channels.rgbd.simulation.files import filename
from channels.rgbd.simulation.sequence import load_field, load_homographies, load_views
from channels.rgbd.simulation.wind_motion import (
    bias_axis,
    camera_only_pixel,
    center_preserving_prior,
    classify_correspondence,
    expected_pixel,
)
from channels.rgbd.trajectory.evaluation import truth_relative
from extract.repo import repo_root
from scripts.analysis.rgbd.reliability.loop import (
    SOLVER_VERSION,
    assigned_loop_sources,
    cached_original_inliers,
    load_labeled_matches,
    prepared_sequence_directory,
)

SCORE_THRESHOLD = 0.70
RANKED_FRACTION = 0.90
RANDOM_SEED = 11
PNP_SEED = 11
BINS = 50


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
    loaded = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise FeatureError(f"{config_path} must contain an object")
    config = cast("dict[str, Any]", loaded)
    profile = str(args.profile)
    if profile not in {"smoke", "development"}:
        raise FeatureError("profile must be smoke or development")
    source_root = (
        _resolve(args.source_root) if args.source_root else repo_root() / "out" / "extract"
    )
    data_root = _resolve(args.data) if args.data else repo_root() / "data"
    manifest = _resolve(args.sources)
    dry_run = bool(args.dry_run or args.list)
    sources = assigned_loop_sources(
        config, manifest, source_root, data_root, "development", args.recording, dry_run
    )
    if profile == "smoke":
        sources = sources[:1]
    weight_path = _resolve(args.weights or Path(str(config["weights"])))
    weight_hash = _sha256(weight_path)
    schedule = _diagnostic_schedule(profile, sources, weight_hash, config)
    run_id = f"{profile}-{schedule[:12]}"
    out = (
        _resolve(args.out)
        if args.out
        else repo_root() / "out" / "analysis" / "rgbd" / "reliability" / "diagnostics" / run_id
    )
    simulation_root = (
        _resolve(args.simulation_root)
        if args.simulation_root
        else repo_root() / "out" / "simulation" / "rgbd" / "reliability_loop"
    )
    settings = _profile(profile)
    view_count = _route_view_count(config, "primary", settings["frame_limit"])
    pair_count = (
        len(settings["pair_indexes"]) if settings["pair_indexes"] is not None else view_count - 1
    )
    sequences = len(sources) * len(settings["winds"]) * len(settings["field_seeds"])
    pair_priors = sequences * pair_count * len(settings["priors"])
    print(f"run {run_id}")
    print(f"sequences {sequences}")
    print(f"pair_priors {pair_priors}")
    print(f"estimated_point_table_mb {pair_priors * 180 * 160 / 1_000_000:.1f}")
    print(f"output {out}")
    if dry_run:
        missing = [row["path"] for row in sources if row.get("missing") == "yes"]
        for path in missing:
            print(f"missing source image: {path}")
        return 0
    tasks = _tasks(
        config, sources, profile, simulation_root, out, config_path, weight_path, schedule
    )
    out.mkdir(parents=True, exist_ok=True)
    _freeze(out, config, sources, weight_path, schedule, tasks)
    jobs = max(1, int(args.jobs))
    if jobs == 1:
        results = [_diagnose_sequence(task) for task in tasks]
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            results = list(pool.map(_diagnose_sequence, tasks))
    _write_tables(out, results)
    _write_report(out, results, run_id)
    (out / "commands.txt").write_text(" ".join(sys.argv) + "\n", encoding="utf-8")
    print(f"wrote {out / 'report.md'}")
    return 0


def _diagnose_sequence(task: dict[str, Any]) -> dict[str, Any]:
    destination = Path(str(task["output"]))
    reusable = _reusable_summary(destination, str(task["schedule"]))
    if reusable is not None:
        return reusable
    sequence = Path(str(task["sequence_dir"]))
    if not (sequence / "input.json").is_file():
        raise FeatureError(f"missing rendered sequence {sequence}")
    config = json.loads(Path(str(task["config_path"])).read_text(encoding="utf-8"))
    artifact = load_weight_artifact(Path(str(task["weight_path"])))
    views = load_views(sequence / "truth" / "poses.csv")
    homographies = load_homographies(sequence / "truth" / "homographies.npz", len(views))
    field = load_field(sequence / "truth" / "field.json")
    camera = COLOR.matrix()
    pairs = _pair_indexes(task, len(views) - 1)
    point_chunks: list[dict[str, np.ndarray]] = []
    pair_rows: list[dict[str, object]] = []
    histograms: dict[str, list[int]] = defaultdict(lambda: [0] * BINS)
    examples: list[dict[str, object]] = []
    coverage = {"candidates": 0, "paired": 0, "residual_valid": 0, "unavailable": 0}
    for pair_index in pairs:
        previous, current = views[pair_index], views[pair_index + 1]
        matches, _labels, depth_mm, match_key = load_labeled_matches(
            sequence,
            homographies,
            field,
            previous.index,
            current.index,
            pair_index,
            float(config["dynamic_motion_px"]),
            float(config["correspondence_px"]),
            float(config["correspondence_sensitivity_px"]),
            int(config["border_px"]),
        )
        truth = truth_relative(previous, current)
        assert truth.rotation is not None and truth.translation is not None
        depth_valid = _depth_valid(matches, depth_mm)
        for bias in task["priors"]:
            axis = bias_axis(int(task["field_seed"]), float(bias))
            rotation, translation = center_preserving_prior(
                truth.rotation, truth.translation, float(bias), axis
            )
            cues = match_cues(
                matches,
                depth_mm,
                _motion(rotation, translation),
                camera,
                artifact.radius_px,
            )
            scores = fuse_match_cues(cues, artifact.weights)
            labels = [
                classify_correspondence(
                    homographies[previous.index],
                    homographies[current.index],
                    field,
                    previous.index,
                    current.index,
                    float(pair["x_a"]),
                    float(pair["y_a"]),
                    float(pair["x_b"]),
                    float(pair["y_b"]),
                    width=COLOR.width,
                    height=COLOR.height,
                    border_px=int(config["border_px"]),
                    dynamic_px=float(config["dynamic_motion_px"]),
                    correct_px=float(config["correspondence_px"]),
                    sensitivity_px=float(config["correspondence_sensitivity_px"]),
                )
                for pair in matches
            ]
            categories = [
                diagnostic_category(
                    unavailable=label.unavailable,
                    invisible=label.invisible,
                    correspondence_correct=label.correspondence_correct,
                    dynamic=label.dynamic,
                )
                for label in labels
            ]
            geometry = [
                _geometry(
                    homographies[previous.index],
                    homographies[current.index],
                    field,
                    previous.index,
                    current.index,
                    float(pair["x_a"]),
                    float(pair["y_a"]),
                    int(config["border_px"]),
                )
                for pair in matches
            ]
            kept = _kept_sets(cues, scores, previous.index, current.index)
            inliers = _inliers(sequence, match_key, depth_mm, kept, camera)
            chunk = _point_chunk(
                task,
                pair_index,
                bias,
                matches,
                labels,
                categories,
                geometry,
                cues,
                scores,
                depth_valid,
                kept,
                inliers,
            )
            point_chunks.append(chunk)
            pair_rows.append(
                _pair_row(
                    task, pair_index, bias, categories, cues, scores, depth_valid, kept, inliers
                )
            )
            _accumulate(histograms, coverage, task, bias, categories, cues, scores)
            examples.extend(
                _examples(
                    task,
                    sequence,
                    previous.index,
                    current.index,
                    pair_index,
                    bias,
                    matches,
                    categories,
                    cues,
                    scores,
                    geometry,
                    labels,
                )
            )
    destination.mkdir(parents=True, exist_ok=True)
    array_path = destination / "points.npz"
    summary_path = destination / "summary.json"
    marker = destination / "done.json"
    _save_points(array_path, point_chunks)
    summary = {
        "sequence_id": task["sequence_id"],
        "status": "complete",
        "pairs": pair_rows,
        "histograms": dict(histograms),
        "examples": _cap_examples(examples),
        "coverage": coverage,
        "points": str(array_path),
    }
    _atomic_json(summary_path, summary)
    with np.load(array_path) as saved_points:
        point_rows = int(saved_points["pair_index"].shape[0])
        point_dtype = str(saved_points["fused"].dtype)
    _atomic_json(
        marker,
        {
            "schedule_hash": task["schedule"],
            "status": "complete",
            "points": array_path.name,
            "points_bytes": array_path.stat().st_size,
            "points_rows": point_rows,
            "score_dtype": point_dtype,
        },
    )
    return summary


def _reusable_summary(destination: Path, schedule: str) -> dict[str, Any] | None:
    """Reuse a diagnosis only when the point table matches the summary."""
    marker = destination / "done.json"
    summary_path = destination / "summary.json"
    points = destination / "points.npz"
    if not marker.is_file() or not summary_path.is_file() or not points.is_file():
        return None
    try:
        saved = json.loads(marker.read_text(encoding="utf-8"))
        loaded = json.loads(summary_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    if not isinstance(saved, dict) or not isinstance(loaded, dict):
        return None
    summary = cast("dict[str, Any]", loaded)
    if saved.get("schedule_hash") != schedule or saved.get("status") != "complete":
        return None
    if points.stat().st_size != int(saved.get("points_bytes", -1)):
        return None
    coverage = summary.get("coverage")
    if not isinstance(coverage, dict) or not isinstance(summary.get("pairs"), list):
        return None
    try:
        with np.load(points) as data:
            if "residual_only" not in data.files or "fused" not in data.files:
                return None
            if data["residual_only"].dtype != np.float64 or data["fused"].dtype != np.float64:
                return None
            rows = int(data["pair_index"].shape[0])
    except (OSError, ValueError, KeyError):
        return None
    if rows != int(coverage.get("candidates", -1)) or rows != int(saved.get("points_rows", -2)):
        return None
    summary["status"] = "reused"
    return summary


def _motion(rotation: np.ndarray, translation: np.ndarray) -> Any:
    from channels.rgbd.reliability.matches import PredictedMotion

    return PredictedMotion(rotation=rotation, translation=translation)


def _pair_indexes(task: dict[str, Any], available: int) -> tuple[int, ...]:
    requested = task["pair_indexes"]
    if requested is None:
        return tuple(range(available))
    return tuple(index for index in requested if 0 <= int(index) < available)


def _depth_valid(matches: list[dict[str, float]], depth_mm: np.ndarray) -> list[bool]:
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


def _geometry(
    homography_a: np.ndarray,
    homography_b: np.ndarray,
    field: Any,
    frame_a: int,
    frame_b: int,
    x: float,
    y: float,
    border_px: int,
) -> dict[str, float | None]:
    expected = expected_pixel(
        homography_a,
        homography_b,
        field,
        frame_a,
        frame_b,
        x,
        y,
        width=COLOR.width,
        height=COLOR.height,
        border_px=border_px,
    )
    camera = camera_only_pixel(
        homography_a,
        homography_b,
        x,
        y,
        width=COLOR.width,
        height=COLOR.height,
        border_px=border_px,
    )
    if expected is None or camera is None:
        return {
            "expected_x": None,
            "expected_y": None,
            "camera_x": None,
            "camera_y": None,
            "shift_x": None,
            "shift_y": None,
            "shift_norm": None,
        }
    return {
        "expected_x": expected[0],
        "expected_y": expected[1],
        "camera_x": camera[0],
        "camera_y": camera[1],
        "shift_x": expected[0] - camera[0],
        "shift_y": expected[1] - camera[1],
        "shift_norm": math.hypot(expected[0] - camera[0], expected[1] - camera[1]),
    }


def _kept_sets(
    cues: tuple[MatchCues, ...],
    scores: tuple[PairScore, ...],
    frame_a: int,
    frame_b: int,
) -> dict[str, set[int]]:
    score_kept = set(score_indexes(scores, SCORE_THRESHOLD))
    ranked_kept = set(ranked_indexes(scores, RANKED_FRACTION))
    scorable_kept = sum(1 for index in score_kept if scores[index].scorable)
    return {
        "unfiltered": {score.index for score in scores},
        "score-0.70": score_kept,
        "ranked-0.90": ranked_kept,
        "residual-score-0.70": set(residual_indexes(cues, scores, scorable_kept)),
        "random-11-score-0.70": set(
            random_indexes(scores, scorable_kept, RANDOM_SEED, frame_a, frame_b)
        ),
    }


def _inliers(
    sequence: Path,
    match_key: str,
    depth_mm: np.ndarray,
    kept: dict[str, set[int]],
    camera: np.ndarray,
) -> dict[str, set[int] | None]:
    found: dict[str, set[int] | None] = {}
    for name in ("unfiltered", "score-0.70", "ranked-0.90"):
        indexes = tuple(sorted(kept[name]))
        loaded = cached_original_inliers(sequence, match_key, depth_mm, indexes, PNP_SEED, camera)
        found[name] = None if loaded is None else set(loaded)
    return found


def _point_chunk(
    task: dict[str, Any],
    pair_index: int,
    bias: float,
    matches: list[dict[str, float]],
    labels: list[Any],
    categories: list[str],
    geometry: list[dict[str, float | None]],
    cues: tuple[MatchCues, ...],
    scores: tuple[PairScore, ...],
    depth_valid: list[bool],
    kept: dict[str, set[int]],
    inliers: dict[str, set[int] | None],
) -> dict[str, np.ndarray]:
    count = len(matches)

    def column(values: list[float | None], dtype: Any = np.float32) -> np.ndarray:
        return np.array([math.nan if value is None else value for value in values], dtype=dtype)

    def score_column(values: list[float | None]) -> np.ndarray:
        return column(values, np.float64)

    return {
        "pair_index": np.full(count, pair_index, dtype=np.int32),
        "candidate_index": np.array([int(pair["index_a"]) for pair in matches], dtype=np.int32),
        "prior_deg": np.full(count, bias, dtype=np.float32),
        "x_a": column([float(pair["x_a"]) for pair in matches]),
        "y_a": column([float(pair["y_a"]) for pair in matches]),
        "x_b": column([float(pair["x_b"]) for pair in matches]),
        "y_b": column([float(pair["y_b"]) for pair in matches]),
        "expected_x": column([item["expected_x"] for item in geometry]),
        "expected_y": column([item["expected_y"] for item in geometry]),
        "camera_x": column([item["camera_x"] for item in geometry]),
        "camera_y": column([item["camera_y"] for item in geometry]),
        "shift_x": column([item["shift_x"] for item in geometry]),
        "shift_y": column([item["shift_y"] for item in geometry]),
        "shift_norm": column([item["shift_norm"] for item in geometry]),
        "error_px": column([label.error_px for label in labels]),
        "category": np.array(categories),
        "residual_px": score_column([cue.residual_px for cue in cues]),
        "residual_only": score_column([cue.residual_only for cue in cues]),
        "innovation_px": column([cue.innovation_px for cue in cues]),
        "neighborhood_px": column([cue.neighborhood_px for cue in cues]),
        "spatial_cue": score_column([cue.spatial_cue for cue in cues]),
        "deformation_cue": score_column([cue.deformation_cue for cue in cues]),
        "fused": score_column([score.spatial for score in scores]),
        "scorable": np.array([score.scorable for score in scores], dtype=np.uint8),
        "valid_depth": np.array(depth_valid, dtype=np.uint8),
        "kept_unfiltered": _flag(count, kept["unfiltered"]),
        "kept_score": _flag(count, kept["score-0.70"]),
        "kept_ranked": _flag(count, kept["ranked-0.90"]),
        "inlier_unfiltered": _optional_flag(count, inliers["unfiltered"]),
        "inlier_score": _optional_flag(count, inliers["score-0.70"]),
        "inlier_ranked": _optional_flag(count, inliers["ranked-0.90"]),
    }


def _flag(count: int, chosen: set[int]) -> np.ndarray:
    return np.array([1 if index in chosen else 0 for index in range(count)], dtype=np.uint8)


def _optional_flag(count: int, chosen: set[int] | None) -> np.ndarray:
    if chosen is None:
        return np.full(count, -1, dtype=np.int8)
    return np.array([1 if index in chosen else 0 for index in range(count)], dtype=np.int8)


def _pair_row(
    task: dict[str, Any],
    pair_index: int,
    bias: float,
    categories: list[str],
    cues: tuple[MatchCues, ...],
    scores: tuple[PairScore, ...],
    depth_valid: list[bool],
    kept: dict[str, set[int]],
    inliers: dict[str, set[int] | None],
) -> dict[str, object]:
    residual = [cue.residual_only for cue in cues]
    fused = [score.spatial for score in scores]
    separated = pair_separation(residual, fused, categories)
    row: dict[str, object] = {
        "sequence_id": task["sequence_id"],
        "recording": task["recording"],
        "wind": task["wind"],
        "field_seed": task["field_seed"],
        "pair_index": pair_index,
        "prior_deg": bias,
        "candidates": len(categories),
        "paired": separated["paired"],
        "excluded": separated["excluded"],
        "scorable": sum(score.scorable for score in scores),
        "valid_depth": sum(depth_valid),
        "static": categories.count(STATIC),
        "dynamic": categories.count(DYNAMIC),
        "mismatched": categories.count(MISMATCHED),
    }
    for name in ("residual_only", "fused"):
        value = separated[name]
        prefix = "residual" if name == "residual_only" else "fused"
        if not isinstance(value, dict):
            row[f"{prefix}_available"] = 0
            continue
        row[f"{prefix}_available"] = 1
        row[f"{prefix}_threshold"] = value["threshold"]
        row[f"{prefix}_static_retention"] = value["static_retention"]
        row[f"{prefix}_static_kept"] = value["static_kept"]
        row[f"{prefix}_static_total"] = value["static_total"]
        row[f"{prefix}_exact"] = int(bool(value["exact_target"]))
        row[f"{prefix}_dynamic_rejected"] = value["dynamic_rejected"]
        row[f"{prefix}_dynamic_total"] = value["dynamic_total"]
        row[f"{prefix}_dynamic_rejection"] = value["dynamic_rejection"]
        row[f"{prefix}_auc"] = value["auc"]
    for policy, chosen in kept.items():
        row.update(
            _policy_counts(policy, chosen, categories, scores, depth_valid, inliers.get(policy))
        )
    return row


def _policy_counts(
    policy: str,
    chosen: set[int],
    categories: list[str],
    scores: tuple[PairScore, ...],
    depth_valid: list[bool],
    inliers: set[int] | None,
) -> dict[str, object]:
    def count(category: str, inside: bool) -> int:
        return sum(
            category_value == category and ((index in chosen) == inside)
            for index, category_value in enumerate(categories)
        )

    scorable_total = sum(score.scorable for score in scores)
    kept_scorable = sum(index in chosen and scores[index].scorable for index in range(len(scores)))
    valid_total = sum(depth_valid)
    kept_valid = sum(index in chosen and depth_valid[index] for index in range(len(depth_valid)))
    prefix = policy.replace(".", "p")
    result: dict[str, object] = {
        f"{prefix}_kept_total": len(chosen),
        f"{prefix}_candidates_total": len(categories),
        f"{prefix}_kept_scorable": kept_scorable,
        f"{prefix}_scorable_total": scorable_total,
        f"{prefix}_kept_valid_depth": kept_valid,
        f"{prefix}_valid_depth_total": valid_total,
        f"{prefix}_static_kept": count(STATIC, True),
        f"{prefix}_static_total": count(STATIC, True) + count(STATIC, False),
        f"{prefix}_dynamic_rejected": count(DYNAMIC, False),
        f"{prefix}_dynamic_total": count(DYNAMIC, True) + count(DYNAMIC, False),
        f"{prefix}_mismatched_rejected": count(MISMATCHED, False),
        f"{prefix}_mismatched_total": count(MISMATCHED, True) + count(MISMATCHED, False),
    }
    if inliers is None:
        result[f"{prefix}_inliers_available"] = 0
        return result
    result[f"{prefix}_inliers_available"] = 1
    result[f"{prefix}_inliers"] = len(inliers)
    result[f"{prefix}_inlier_dynamic"] = sum(
        categories[index] == DYNAMIC for index in inliers if index < len(categories)
    )
    result[f"{prefix}_inlier_mismatched"] = sum(
        categories[index] == MISMATCHED for index in inliers if index < len(categories)
    )
    return result


def _accumulate(
    histograms: dict[str, list[int]],
    coverage: dict[str, int],
    task: dict[str, Any],
    bias: float,
    categories: list[str],
    cues: tuple[MatchCues, ...],
    scores: tuple[PairScore, ...],
) -> None:
    residual = [cue.residual_only for cue in cues]
    fused = [score.spatial for score in scores]
    mask = [
        residual_score is not None and fused_score is not None and category in SEPARABLE
        for residual_score, fused_score, category in zip(residual, fused, categories, strict=True)
    ]
    coverage["candidates"] += len(categories)
    coverage["paired"] += sum(mask)
    coverage["residual_valid"] += sum(
        score is not None and category in SEPARABLE
        for score, category in zip(residual, categories, strict=True)
    )
    coverage["unavailable"] += sum(category not in SEPARABLE for category in categories)
    for score_name, values in (("residual_only", residual), ("fused", fused)):
        for value, category, keep in zip(values, categories, mask, strict=True):
            if not keep or value is None:
                continue
            key = f"{task['wind']}|{float(bias):.1f}|{category}|{score_name}"
            histograms[key][_bin(float(value))] += 1


def _bin(score: float) -> int:
    return min(BINS - 1, max(0, int(score * BINS)))


def _examples(
    task: dict[str, Any],
    sequence: Path,
    frame_a: int,
    frame_b: int,
    pair_index: int,
    bias: float,
    matches: list[dict[str, float]],
    categories: list[str],
    cues: tuple[MatchCues, ...],
    scores: tuple[PairScore, ...],
    geometry: list[dict[str, float | None]],
    labels: list[Any],
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for index, (pair, category, cue, score, item, label) in enumerate(
        zip(matches, categories, cues, scores, geometry, labels, strict=True)
    ):
        if score.spatial is None or cue.residual_only is None:
            continue
        role = ""
        if category == DYNAMIC:
            role = "dynamic"
        elif category == STATIC:
            role = "static"
        else:
            continue
        rows.append(
            {
                "role": role,
                "sequence_id": task["sequence_id"],
                "recording": task["recording"],
                "wind": task["wind"],
                "field_seed": task["field_seed"],
                "prior_deg": bias,
                "pair_index": pair_index,
                "candidate_index": index,
                "frame_a": frame_a,
                "frame_b": frame_b,
                "x_a": float(pair["x_a"]),
                "y_a": float(pair["y_a"]),
                "x_b": float(pair["x_b"]),
                "y_b": float(pair["y_b"]),
                "expected_x": item["expected_x"],
                "expected_y": item["expected_y"],
                "residual_only": cue.residual_only,
                "fused": score.spatial,
                "error_px": label.error_px,
                "shift_norm": item["shift_norm"],
                "category": category,
                "image_a": str(sequence / "dataset" / "rgb" / filename(frame_a, 6)),
                "image_b": str(sequence / "dataset" / "rgb" / filename(frame_b, 6)),
            }
        )
    return rows


def _cap_examples(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    selected: list[dict[str, object]] = []
    dynamic = [row for row in rows if row["category"] == DYNAMIC]
    static = [row for row in rows if row["category"] == STATIC]
    selected.extend(_best(dynamic, "high_fused_dynamic", True))
    selected.extend(_best(static, "low_fused_static", False))
    selected.extend(_best(dynamic, "low_fused_dynamic", False))
    selected.extend(_contrast_examples(rows))
    return selected


def _contrast_examples(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    """Residual rejects and fusion keeps, each at its own 90% static threshold."""
    grouped: dict[tuple[str, int, float], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[
            (str(row["sequence_id"]), _whole(row["pair_index"]), _number(row["prior_deg"]))
        ].append(row)
    contrasted: list[dict[str, object]] = []
    definition = "per-pair static retention >= 0.90"
    for group in grouped.values():
        static = [row for row in group if row["category"] == STATIC]
        dynamic = [row for row in group if row["category"] == DYNAMIC]
        if not static or not dynamic:
            continue
        residual_point = static_operating_point([_number(row["residual_only"]) for row in static])
        fused_point = static_operating_point([_number(row["fused"]) for row in static])
        for row in dynamic:
            residual_rejects = _number(row["residual_only"]) < residual_point.threshold
            fusion_keeps = _number(row["fused"]) >= fused_point.threshold
            if not residual_rejects or not fusion_keeps:
                continue
            chosen = dict(row)
            chosen["contrast_definition"] = definition
            chosen["residual_threshold"] = residual_point.threshold
            chosen["fused_threshold"] = fused_point.threshold
            contrasted.append(chosen)
    return _best(contrasted, "residual_rejects_fusion_keeps", True)


def _best(rows: list[dict[str, object]], role: str, largest: bool) -> list[dict[str, object]]:
    if not rows:
        return []

    def key(row: dict[str, object]) -> tuple[float, str, int, int]:
        score = _number(row["fused"])
        return (
            -score if largest else score,
            str(row["sequence_id"]),
            _whole(row["pair_index"]),
            _whole(row["candidate_index"]),
        )

    chosen = dict(min(rows, key=key))
    chosen["gallery_role"] = role
    return [chosen]


def _save_points(path: Path, chunks: list[dict[str, np.ndarray]]) -> None:
    if not chunks:
        np.savez_compressed(
            path,
            pair_index=np.array([], dtype=np.int32),
            residual_only=np.array([], dtype=np.float64),
            fused=np.array([], dtype=np.float64),
        )
        return
    payload = {name: np.concatenate([chunk[name] for chunk in chunks]) for name in chunks[0]}
    temporary = path.with_name(f"{path.stem}.partial.npz")
    np.savez_compressed(temporary, **payload)  # pyright: ignore[reportArgumentType]
    os.replace(temporary, path)


def _tasks(
    config: dict[str, Any],
    sources: list[dict[str, Any]],
    profile: str,
    simulation_root: Path,
    out: Path,
    config_path: Path,
    weight_path: Path,
    schedule: str,
) -> list[dict[str, Any]]:
    settings = _profile(profile)
    route = "primary"
    views = _route_view_count(config, route, settings["frame_limit"])
    tasks = []
    for source in sources:
        for wind in settings["winds"]:
            for seed in settings["field_seeds"]:
                frame = int(source["frame"])
                readable = f"{source['recording']}_f{frame:06d}_{route}_{wind}_s{seed}_n{views}"
                destination = prepared_sequence_directory(
                    config,
                    simulation_root,
                    source,
                    route,
                    wind,
                    int(seed),
                    _route_views(config, route, settings["frame_limit"]),
                    readable,
                )
                pair_indexes = settings["pair_indexes"]
                pair_count = len(pair_indexes) if pair_indexes is not None else views - 1
                tasks.append(
                    {
                        "sequence_id": destination.name,
                        "sequence_dir": str(destination),
                        "recording": source["recording"],
                        "source_frame": int(source["frame"]),
                        "wind": wind,
                        "field_seed": int(seed),
                        "priors": settings["priors"],
                        "pair_indexes": pair_indexes,
                        "pair_priors": pair_count * len(settings["priors"]),
                        "output": str(out / "points" / destination.name),
                        "config_path": str(config_path),
                        "weight_path": str(weight_path),
                        "schedule": schedule,
                    }
                )
    return tasks


def _profile(name: str) -> dict[str, Any]:
    winds = ["none", "local_low_area", "local_high_area", "coherent_low_area", "coherent_high_area"]
    if name == "development":
        return {
            "winds": winds,
            "field_seeds": [11, 22, 33],
            "priors": [0.0, 0.5, 1.0],
            "pair_indexes": None,
            "frame_limit": None,
        }
    return {
        "winds": ["none", "local_low_area", "coherent_low_area"],
        "field_seeds": [11],
        "priors": [0.0, 1.0],
        "pair_indexes": [0, 40, 80],
        "frame_limit": None,
    }


def _route_views(config: dict[str, Any], route: str, frame_limit: int | None) -> tuple[Any, ...]:
    from scripts.analysis.rgbd.reliability.loop import route_views

    return route_views(config, route, frame_limit)


def _route_view_count(config: dict[str, Any], route: str, frame_limit: int | None) -> int:
    return len(_route_views(config, route, frame_limit))


def _diagnostic_schedule(
    profile: str,
    sources: list[dict[str, Any]],
    weight_hash: str,
    config: dict[str, Any],
) -> str:
    root = repo_root()
    return schedule_hash(
        {
            "profile": profile,
            "sources": [(row["recording"], row["frame"], row["sha256"]) for row in sources],
            "weights": weight_hash,
            "score_threshold": SCORE_THRESHOLD,
            "ranked_fraction": RANKED_FRACTION,
            "solver": SOLVER_VERSION,
            "neighborhood_px": NEIGHBORHOOD_PX,
            "dynamic_motion_px": config["dynamic_motion_px"],
            "correspondence_px": config["correspondence_px"],
            "correspondence_sensitivity_px": config["correspondence_sensitivity_px"],
            "border_px": config["border_px"],
            "interval_ns": config["interval_ns"],
            "minimum_valid_fraction": config["minimum_valid_fraction"],
            "wind_period_s": config["wind_period_s"],
            "winds": config["winds"],
            "routes": config["routes"],
            "calibration": {
                "color": [COLOR.fx, COLOR.fy, COLOR.cx, COLOR.cy, COLOR.width, COLOR.height],
                "depth": [DEPTH.fx, DEPTH.fy, DEPTH.cx, DEPTH.cy, DEPTH.width, DEPTH.height],
                "depth_scale": DEPTH_SCALE,
                "depth_to_color": [float(value) for value in DEPTH_TO_COLOR.reshape(-1)],
            },
            "diagnose_code": code_digest(
                (
                    root / "scripts/analysis/rgbd/reliability/diagnose.py",
                    root / "src/channels/rgbd/reliability/diagnostics.py",
                    root / "src/channels/rgbd/reliability/matches.py",
                    root / "src/channels/rgbd/reliability/scoring.py",
                    root / "src/channels/rgbd/simulation/sequence.py",
                    root / "src/channels/rgbd/simulation/wind_motion.py",
                    root / "src/channels/calibration.py",
                )
            ),
        }
    )


def _freeze(
    out: Path,
    config: dict[str, Any],
    sources: list[dict[str, Any]],
    weight_path: Path,
    schedule: str,
    tasks: list[dict[str, Any]],
) -> None:
    _atomic_json(
        out / "inputs.json",
        {"schedule_hash": schedule, "sequences": [task["sequence_id"] for task in tasks]},
    )
    _atomic_json(out / "config.resolved.json", config)
    (out / "weights.frozen.json").write_text(
        weight_path.read_text(encoding="utf-8"), encoding="utf-8"
    )
    with (out / "sources.frozen.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["recording", "frame", "role", "sha256", "path"])
        writer.writeheader()
        for row in sources:
            writer.writerow(
                {
                    "recording": row["recording"],
                    "frame": row["frame"],
                    "role": row["role"],
                    "sha256": row["sha256"],
                    "path": row["path"],
                }
            )


def _write_tables(out: Path, results: list[dict[str, Any]]) -> None:
    pairs = [row for result in results for row in result["pairs"]]
    _write_csv(out / "separation.csv", pairs)
    _write_csv(out / "policy_metrics.csv", pairs)
    _write_csv(out / "coverage.csv", [_coverage_row(result) for result in results])
    _write_csv(out / "subgroup_summary.csv", _subgroups(pairs))
    examples = _global_examples(results)
    _write_csv(out / "examples.csv", examples)
    with (out / "point_files.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["sequence_id", "status", "points"])
        writer.writeheader()
        for result in results:
            writer.writerow(
                {
                    "sequence_id": result["sequence_id"],
                    "status": result["status"],
                    "points": result.get("points", ""),
                }
            )
    _atomic_json(out / "histograms.json", _merge_histograms(results))


def _coverage_row(result: dict[str, Any]) -> dict[str, object]:
    row = {"sequence_id": result["sequence_id"], "status": result["status"]}
    row.update(result["coverage"])
    return row


def _subgroups(pairs: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[tuple[str, str, float], list[dict[str, object]]] = defaultdict(list)
    for row in pairs:
        grouped[(str(row["recording"]), str(row["wind"]), _number(row["prior_deg"]))].append(row)
    summary = []
    for (recording, wind, prior), rows in sorted(grouped.items()):
        summary.append(
            {
                "recording": recording,
                "wind": wind,
                "prior_deg": prior,
                "pairs": len(rows),
                "residual_dynamic_rejection": _macro(rows, "residual_dynamic_rejection"),
                "fused_dynamic_rejection": _macro(rows, "fused_dynamic_rejection"),
                "residual_auc": _macro(rows, "residual_auc"),
                "fused_auc": _macro(rows, "fused_auc"),
                "score_kept_total": _sum(rows, "score-0p70_kept_total"),
                "score_candidates_total": _sum(rows, "score-0p70_candidates_total"),
                "score_kept_scorable": _sum(rows, "score-0p70_kept_scorable"),
                "score_scorable_total": _sum(rows, "score-0p70_scorable_total"),
            }
        )
    return summary


def _macro(rows: list[dict[str, object]], column: str) -> float | None:
    values = [_number(row[column]) for row in rows if row.get(column) not in (None, "")]
    if not values:
        return None
    return sum(values) / len(values)


def _sum(rows: list[dict[str, object]], column: str) -> int:
    return sum(_whole_or_zero(row.get(column, 0)) for row in rows)


def _global_examples(results: list[dict[str, Any]]) -> list[dict[str, object]]:
    collected: dict[str, list[dict[str, object]]] = defaultdict(list)
    for result in results:
        for row in result["examples"]:
            collected[str(row["gallery_role"])].append(row)
    chosen: list[dict[str, object]] = []
    for role, largest in (
        ("high_fused_dynamic", True),
        ("low_fused_static", False),
        ("low_fused_dynamic", False),
        ("residual_rejects_fusion_keeps", True),
    ):
        rows = collected.get(role, [])
        if not rows:
            chosen.append({"gallery_role": role, "status": "absent"})
            continue
        best = _best(rows, role, largest)[0]
        best["status"] = "selected"
        chosen.append(best)
    return chosen


def _merge_histograms(results: list[dict[str, Any]]) -> dict[str, list[int]]:
    merged: dict[str, list[int]] = defaultdict(lambda: [0] * BINS)
    for result in results:
        for key, counts in result["histograms"].items():
            for index, count in enumerate(counts):
                merged[key][index] += int(count)
    return dict(merged)


def _write_report(out: Path, results: list[dict[str, Any]], run_id: str) -> None:
    pairs = [row for result in results for row in result["pairs"]]
    lines = [
        "# Development point-level reliability diagnosis",
        "",
        f"Run `{run_id}`. Weights, the fusion formula, and the pose solver are unchanged.",
        "Confirmation recordings are not part of this diagnosis.",
        "Temporal, persistence, depth, and appearance cues stay neutral in this two-frame score.",
        "",
    ]
    lines.extend(_answer_lines(pairs, results))
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _answer_lines(pairs: list[dict[str, object]], results: list[dict[str, Any]]) -> list[str]:
    residual = _pooled_rejection(pairs, "residual")
    fused = _pooled_rejection(pairs, "fused")
    by_wind = _by_wind(pairs)
    kept_total = _sum(pairs, "score-0p70_kept_total")
    candidates = _sum(pairs, "score-0p70_candidates_total")
    kept_scorable = _sum(pairs, "score-0p70_kept_scorable")
    scorable = _sum(pairs, "score-0p70_scorable_total")
    mismatched = _sum(pairs, "mismatched")
    dynamic = _sum(pairs, "dynamic")
    static = _sum(pairs, "static")
    paired = _sum(pairs, "paired")
    excluded = _sum(pairs, "excluded")
    inlier_dynamic = _sum(pairs, "score-0p70_inlier_dynamic")
    inlier_total = _sum(pairs, "score-0p70_inliers")
    inlier_pairs = sum(
        1 for row in pairs if _whole_or_zero(row.get("score-0p70_inliers_available", 0)) == 1
    )
    lines = [
        "## Findings",
        "",
        (
            f"Paired population: {paired} candidates have both scores and a "
            f"static-correct or dynamic-correct label. {excluded} candidates "
            "are outside that intersection."
        ),
        (
            "Pooled dynamic-correct rejection at the static 90% operating point: "
            f"residual-only {residual}, fused {fused}."
        ),
        (
            "A higher rejection means more correctly tracked moving points fall "
            "below the static-retention threshold. This is not a trajectory result."
        ),
        "",
        "### By wind and prior",
        "",
    ]
    lines.extend(by_wind)
    total_fraction = None if candidates == 0 else kept_total / candidates
    scorable_fraction = None if scorable == 0 else kept_scorable / scorable
    lines.extend(
        [
            "",
            "### Current score >= 0.70",
            "",
            f"kept_total/candidates_total = {kept_total}/{candidates} = {_fmt(total_fraction)}.",
            (
                f"kept_scorable/scorable_total = {kept_scorable}/{scorable} "
                f"= {_fmt(scorable_fraction)}."
            ),
            "The first denominator is every candidate. The second is only scorable candidates.",
            (
                f"Labeled counts in the point tables: static-correct {static}, "
                f"dynamic-correct {dynamic}, mismatched {mismatched}."
            ),
            (
                f"Saved score-0.70 RANSAC inlier rows were available for {inlier_pairs} "
                f"pair-priors. Dynamic-correct inliers {inlier_dynamic} of {inlier_total}."
            ),
            "",
            "### What this supports",
            "",
            _recommendation(pairs),
            "",
            "This diagnosis does not show that filtering improves trajectory accuracy.",
            f"Sequences: {len(results)}.",
            "",
        ]
    )
    return lines


def _pooled_rejection(pairs: list[dict[str, object]], prefix: str) -> str:
    rejected = _sum(pairs, f"{prefix}_dynamic_rejected")
    total = _sum(pairs, f"{prefix}_dynamic_total")
    if total == 0:
        return "unavailable"
    return f"{rejected}/{total} = {rejected / total:.6f}"


def _by_wind(pairs: list[dict[str, object]]) -> list[str]:
    grouped: dict[tuple[str, float], list[dict[str, object]]] = defaultdict(list)
    for row in pairs:
        grouped[(str(row["wind"]), _number(row["prior_deg"]))].append(row)
    lines = []
    for (wind, prior), rows in sorted(grouped.items()):
        lines.append(
            f"- {wind}, prior {prior:.1f} deg: residual {_pooled_rejection(rows, 'residual')}; "
            f"fused {_pooled_rejection(rows, 'fused')}"
        )
    return lines


def _recommendation(pairs: list[dict[str, object]]) -> str:
    coherent = [row for row in pairs if str(row["wind"]).startswith("coherent")]
    residual = _rate(pairs, "residual")
    fused = _rate(pairs, "fused")
    coherent_residual = _rate(coherent, "residual")
    coherent_fused = _rate(coherent, "fused")
    if residual is None or fused is None:
        return "Class separation is unavailable, so this run does not justify a formula change."
    if (
        coherent_residual is not None
        and coherent_fused is not None
        and max(coherent_residual, coherent_fused) < 0.2
    ):
        return (
            "Neither score separates coherent motion under the tested prior errors. "
            "A weight change is not supported. The ambiguity is that a rigid "
            "moving neighborhood looks smooth from inside."
        )
    if residual > fused + 0.05:
        return (
            "Residual-only separates correctly tracked moving points from static "
            "points more than the fused score. "
            "The next development-only experiment should ablate residual plus "
            "neighborhood instead of retuning the current fusion."
        )
    mismatched = _sum(pairs, "mismatched")
    dynamic = _sum(pairs, "dynamic")
    if mismatched > dynamic:
        return (
            "Mismatched correspondences outnumber correctly tracked moving points. "
            "A correspondence-quality check comes before another score change."
        )
    return (
        f"Residual-only pooled dynamic rejection is {residual:.6f} and fused is {fused:.6f}. "
        "Keep the frozen formula until a preregistered ablation is fit on development data only."
    )


def _rate(rows: list[dict[str, object]], prefix: str) -> float | None:
    total = _sum(rows, f"{prefix}_dynamic_total")
    if total == 0:
        return None
    return _sum(rows, f"{prefix}_dynamic_rejected") / total


def _number(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{value!r} is not a number")
    return float(value)


def _whole(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{value!r} is not an integer")
    return value


def _whole_or_zero(value: object) -> int:
    if value in (None, "", 0):
        return 0
    if isinstance(value, bool):
        raise ValueError(f"{value!r} is not an integer")
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    raise ValueError(f"{value!r} is not an integer")


def _fmt(value: float | None) -> str:
    if value is None:
        return "unavailable"
    return f"{value:.6f}"


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields or ["empty"])
        writer.writeheader()
        for row in rows:
            writer.writerow({key: "" if value is None else value for key, value in row.items()})


def _atomic_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _resolve(path: Path) -> Path:
    return path if path.is_absolute() else repo_root() / path


def _sha256(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Diagnose residual-only and fused reliability scores."
    )
    parser.add_argument("--profile", default="development", choices=("smoke", "development"))
    parser.add_argument(
        "--config", type=Path, default=Path("data/experiments/reliability_loop.json")
    )
    parser.add_argument("--sources", type=Path, default=Path("data/experiments/sources.csv"))
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--simulation-root", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--recording")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


if __name__ == "__main__":
    raise SystemExit(main())
