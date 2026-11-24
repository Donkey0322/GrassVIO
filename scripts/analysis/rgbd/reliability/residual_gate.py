"""Diagnose one residual-magnitude gate on already observed development pairs.

The gate is not installed. Neighborhood scores, SIFT, rendering, and PnP are
not rerun. A corrupted residual is the original residual plus the offset.
"""

# OpenCV-backed projection and private loop loaders are typed at the boundary.
# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false
# pyright: reportUnknownVariableType=false, reportPrivateUsage=false

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, cast

import numpy as np

from channels.calibration import COLOR
from channels.rgbd.method.errors import FeatureError
from channels.rgbd.method.types import MatchPair
from channels.rgbd.pose.pnp import DEPTH_UNIT_M, MIN_DEPTH_M, bilinear_depth
from channels.rgbd.reliability.corruption import eligible_indexes, nested_indexes, offsets_for
from channels.rgbd.reliability.fingerprint import code_digest, file_digest, schedule_hash
from channels.rgbd.reliability.matches import match_cues
from channels.rgbd.reliability.residual_gate import (
    GateCalibration,
    add_offsets,
    gate_decision,
    magnitudes,
    projection_residual,
    retention_threshold,
    shared_threshold,
)
from channels.rgbd.reliability.scoring import MIN_NEIGHBORS, NEIGHBORHOOD_PX, PredictedMotion
from channels.rgbd.simulation.sequence import load_field, load_homographies, load_views
from channels.rgbd.simulation.wind_motion import (
    bias_axis,
    center_preserving_prior,
    expected_pixel,
)
from channels.rgbd.trajectory.evaluation import truth_relative
from extract.repo import repo_root
from scripts.analysis.rgbd.reliability.loop import (
    assigned_loop_sources,
    load_labeled_matches,
    prepared_sequence_directory,
    route_views,
)

PAIRS = (15, 45, 75, 105)
PATTERNS = ("scattered_random", "clustered_random", "clustered_coherent")
FRACTIONS = (0.10, 0.30, 0.65)
MAGNITUDES = (1.0, 3.0, 6.0)
SEEDS = (11, 22)
PRIORS = (0.0, 1.0)
MARGIN_PX = 6.0
CORRECT_PX = 1.0
PUBLISHED_SCORABLE = 38327
HISTOGRAM_EDGE = 20.0
HISTOGRAM_STEP = 0.5


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--simulation-root", type=Path)
    parser.add_argument("--sources", type=Path)
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    try:
        return _run(args)
    except (OSError, FeatureError, ValueError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


def _run(args: argparse.Namespace) -> int:
    root = repo_root()
    config_path = _resolve(args.config or root / "data/experiments/reliability_corruption.json")
    loop_path = _resolve(Path("data/experiments/reliability_loop.json"))
    loop = _object(json.loads(loop_path.read_text(encoding="utf-8")))
    schedule = _schedule(config_path, loop_path)
    run_id = f"residual-gate-{schedule[:12]}"
    destination = (
        _resolve(args.out)
        if args.out
        else root / "out/analysis/rgbd/reliability/residual_gate" / run_id
    )
    conditions = len(PATTERNS) * len(FRACTIONS) * len(MAGNITUDES) * len(SEEDS)
    print(
        f"run={run_id} sources=3 pairs={','.join(str(item) for item in PAIRS)} "
        f"priors=2 conditions_per_pair={conditions} projection_only=yes",
        flush=True,
    )
    print(
        "no neighborhood gate, no new SIFT, no rendering, no PnP, no trajectory rerun",
        flush=True,
    )
    if args.dry_run:
        return 0
    if (root / "out/analysis/rgbd/reliability/corruption/corruption-356a8e0bf746").resolve() in (
        destination.resolve(),
        *destination.resolve().parents,
    ):
        raise FeatureError("refusing to write inside the completed corruption run")
    pairs = _load_pairs(args, loop)
    audit = _population_audit(pairs)
    calibrations = _calibrate(pairs)
    shared = shared_threshold([item[2] for item in calibrations])
    performance, identity = _evaluate(pairs, shared)
    identity.update(_direction_examples())
    histograms = _histograms(pairs)
    tradeoff = _tradeoff(pairs, shared)
    overlap = _overlap(pairs, calibrations, shared)
    retained = _shared_retention(pairs, shared)
    destination.mkdir(parents=True, exist_ok=True)
    _write_inputs(destination, schedule, config_path, loop_path, shared, calibrations)
    _write_population(destination, audit)
    _write_calibration(destination, calibrations, shared)
    _write_rows(destination / "performance.csv", PERFORMANCE_FIELDS, performance)
    _write_rows(destination / "performance_macro.csv", MACRO_FIELDS, _macro(performance))
    _write_rows(destination / "histograms.csv", HISTOGRAM_FIELDS, histograms)
    _write_rows(destination / "tradeoff.csv", TRADEOFF_FIELDS, tradeoff)
    _write_rows(destination / "overlap.csv", OVERLAP_FIELDS, overlap)
    _write_rows(destination / "shared_retention.csv", RETENTION_FIELDS, retained)
    _write_identity(destination, identity)
    _write_report(
        destination, audit, calibrations, shared, performance, identity, overlap, retained
    )
    (destination / "commands.txt").write_text(
        "\n".join(
            (
                ".venv/bin/python -m scripts.analysis.rgbd.reliability.residual_gate --dry-run",
                ".venv/bin/python -m scripts.analysis.rgbd.reliability.residual_gate",
                ".venv/bin/python -m scripts.plot.reliability_residual_gate "
                f"--input out/analysis/rgbd/reliability/residual_gate/{run_id}",
                "",
            )
        ),
        encoding="utf-8",
    )
    print(f"wrote {destination}", flush=True)
    return 0


def _load_pairs(args: argparse.Namespace, loop: dict[str, Any]) -> list[dict[str, Any]]:
    root = repo_root()
    manifest = _resolve(args.sources) if args.sources else root / "data/experiments/sources.csv"
    source_root = _resolve(args.source_root) if args.source_root else root / "out/extract"
    data_root = _resolve(args.data) if args.data else root / "data"
    simulation = (
        _resolve(args.simulation_root)
        if args.simulation_root
        else root / "out/simulation/rgbd/reliability_loop"
    )
    wanted = {"20260926_102608b", "20260926_155419", "20261007_075947"}
    sources = [
        row
        for row in assigned_loop_sources(
            loop, manifest, source_root, data_root, "development", None, False
        )
        if str(row["recording"]) in wanted
    ]
    if {str(row["recording"]) for row in sources} != wanted:
        raise FeatureError("a development recording is missing")
    loaded: list[dict[str, Any]] = []
    camera = COLOR.matrix()
    for source in sources:
        views = route_views(loop, "primary", None)
        frame = source["frame"]
        if isinstance(frame, bool) or not isinstance(frame, int):
            raise FeatureError("source frame must be an integer")
        readable = f"{source['recording']}_f{frame:06d}_primary_none_s11_n{len(views)}"
        sequence = prepared_sequence_directory(
            loop, simulation, source, "primary", "none", 11, views, readable
        )
        stored = load_views(sequence / "truth" / "poses.csv")
        homographies = load_homographies(sequence / "truth" / "homographies.npz", len(stored))
        field = load_field(sequence / "truth" / "field.json")
        for pair_index in PAIRS:
            previous = stored[pair_index]
            current = stored[pair_index + 1]
            cache = sequence / "cache" / "matches" / f"pair_{pair_index:04d}.npz"
            if not cache.is_file():
                raise FeatureError(f"refusing to match; cache missing: {cache}")
            matches, _labels, depth_mm, _key = load_labeled_matches(
                sequence,
                homographies,
                field,
                previous.index,
                current.index,
                pair_index,
                float(loop["dynamic_motion_px"]),
                float(loop["correspondence_px"]),
                float(loop["correspondence_sensitivity_px"]),
                int(loop["border_px"]),
            )
            original = tuple(cast(MatchPair, dict(pair)) for pair in matches)
            loaded.append(
                _pair_record(
                    str(source["recording"]),
                    pair_index,
                    original,
                    depth_mm,
                    previous,
                    current,
                    homographies,
                    field,
                    camera,
                    int(loop["border_px"]),
                )
            )
    return loaded


def _pair_record(
    recording: str,
    pair_index: int,
    matches: tuple[MatchPair, ...],
    depth_mm: np.ndarray,
    previous: Any,
    current: Any,
    homographies: Any,
    field: Any,
    camera: np.ndarray,
    border: int,
) -> dict[str, Any]:
    source = np.array([(float(pair["x_a"]), float(pair["y_a"])) for pair in matches])
    target = np.array([(float(pair["x_b"]), float(pair["y_b"])) for pair in matches])
    depth_m = bilinear_depth(np.asarray(depth_mm, dtype=np.float64) * DEPTH_UNIT_M, source)
    depth_valid = np.isfinite(depth_m) & (depth_m > MIN_DEPTH_M)
    truth = truth_relative(previous, current)
    assert truth.rotation is not None and truth.translation is not None
    points = tuple((float(pair["x_b"]), float(pair["y_b"])) for pair in matches)
    eligible = np.array(
        eligible_indexes(matches, depth_mm, COLOR.width, COLOR.height, MARGIN_PX),
        dtype=np.intp,
    )
    expected = _expected_points(matches, homographies, field, previous.index, current.index, border)
    errors = _pixel_errors(target, expected)
    by_prior: dict[float, dict[str, np.ndarray]] = {}
    scorable_counts: dict[float, int] = {}
    for prior in PRIORS:
        rotation, translation = center_preserving_prior(
            truth.rotation, truth.translation, prior, bias_axis(11, prior)
        )
        residual = projection_residual(source, target, depth_m, rotation, translation, camera)
        by_prior[prior] = {"residual": residual, "magnitude": magnitudes(residual)}
        cues = match_cues(
            matches,
            depth_mm,
            PredictedMotion(rotation, translation),
            camera,
        )
        scorable_counts[prior] = sum(
            1 for cue in cues if cue.scorable and cue.residual_px is not None
        )
    return {
        "recording": recording,
        "pair_index": pair_index,
        "matches": matches,
        "source": source,
        "target": target,
        "depth_m": depth_m,
        "depth_mm": depth_mm,
        "depth_valid": depth_valid,
        "points": points,
        "eligible": eligible,
        "expected": expected,
        "error_px": errors,
        "priors": by_prior,
        "scorable": scorable_counts,
        "truth": truth,
        "homographies": homographies,
        "field": field,
        "camera": camera,
        "frame_a": previous.index,
        "frame_b": current.index,
        "border": border,
    }


def _population_audit(pairs: list[dict[str, Any]]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for pair in pairs:
        depth_invalid = int((~pair["depth_valid"]).sum())
        for prior in PRIORS:
            finite = np.isfinite(pair["priors"][prior]["magnitude"])
            prediction_invalid = int((pair["depth_valid"] & ~finite).sum())
            rows.append(
                {
                    "recording": pair["recording"],
                    "pair_index": str(pair["pair_index"]),
                    "prior_deg": f"{prior:.1f}",
                    "candidates": str(len(pair["matches"])),
                    "depth_invalid": str(depth_invalid),
                    "prediction_invalid": str(prediction_invalid),
                    "finite_residual": str(int(finite.sum())),
                    "published_scorable_definition": str(pair["scorable"][prior]),
                }
            )
    return rows


def _calibrate(
    pairs: list[dict[str, Any]],
) -> list[tuple[str, float, GateCalibration]]:
    grouped: dict[tuple[str, float], list[np.ndarray]] = {}
    for pair in pairs:
        for prior in PRIORS:
            grouped.setdefault((pair["recording"], prior), []).append(
                pair["priors"][prior]["magnitude"]
            )
    rows: list[tuple[str, float, GateCalibration]] = []
    for recording, prior in sorted(grouped, key=lambda item: (item[0], item[1])):
        magnitude = np.concatenate(grouped[(recording, prior)])
        rows.append((recording, prior, retention_threshold(magnitude)))
    return rows


def _evaluate(
    pairs: list[dict[str, Any]], shared: float
) -> tuple[list[dict[str, str]], dict[str, float]]:
    rows: list[dict[str, str]] = []
    max_gap = 0.0
    checks = 0
    for pair in pairs:
        for prior in PRIORS:
            residual = pair["priors"][prior]["residual"]
            for pattern in PATTERNS:
                for fraction in FRACTIONS:
                    for magnitude in MAGNITUDES:
                        for seed in SEEDS:
                            indexes = nested_indexes(
                                tuple(int(item) for item in pair["eligible"]),
                                pair["points"],
                                pattern,
                                fraction,
                                seed,
                                COLOR.width,
                                COLOR.height,
                            )
                            offsets = offsets_for(indexes, pattern, magnitude, seed)
                            delta = (
                                np.array([(item.dx_px, item.dy_px) for item in offsets])
                                if offsets
                                else np.zeros((0, 2))
                            )
                            corrupted = add_offsets(residual, indexes, delta)
                            gap = _reprojection_gap(pair, prior, indexes, delta, corrupted)
                            max_gap = max(max_gap, gap)
                            checks += 1
                            rows.append(
                                _performance_row(
                                    pair,
                                    prior,
                                    pattern,
                                    fraction,
                                    magnitude,
                                    seed,
                                    indexes,
                                    delta,
                                    corrupted,
                                    shared,
                                )
                            )
    return rows, {"max_abs_component_px": max_gap, "checks": float(checks)}


def _reprojection_gap(
    pair: dict[str, Any],
    prior: float,
    indexes: tuple[int, ...],
    delta: np.ndarray,
    corrupted: np.ndarray,
) -> float:
    if len(indexes) == 0:
        return 0.0
    truth = pair["truth"]
    rotation, translation = center_preserving_prior(
        truth.rotation, truth.translation, prior, bias_axis(11, prior)
    )
    target = np.array(pair["target"], copy=True)
    target[np.asarray(indexes, dtype=np.intp)] += delta
    recomputed = projection_residual(
        pair["source"], target, pair["depth_m"], rotation, translation, pair["camera"]
    )
    difference = np.abs(recomputed - corrupted)
    finite = np.isfinite(difference)
    if not finite.any():
        return 0.0
    return float(difference[finite].max())


def _performance_row(
    pair: dict[str, Any],
    prior: float,
    pattern: str,
    fraction: float,
    magnitude: float,
    seed: int,
    indexes: tuple[int, ...],
    delta: np.ndarray,
    residual: np.ndarray,
    shared: float,
) -> dict[str, str]:
    size = len(pair["matches"])
    injected = np.zeros(size, dtype=bool)
    injected[np.asarray(indexes, dtype=np.intp)] = True
    values = magnitudes(residual)
    kept, finite = gate_decision(values, shared)
    moved = np.array(pair["target"], copy=True)
    if len(indexes):
        moved[np.asarray(indexes, dtype=np.intp)] += delta
    altered_error = _pixel_errors(moved, pair["expected"])
    correct = np.isfinite(altered_error) & (altered_error <= CORRECT_PX)
    incorrect = np.isfinite(altered_error) & (altered_error > CORRECT_PX)
    original_correct = np.isfinite(pair["error_px"]) & (pair["error_px"] <= CORRECT_PX)
    return {
        "recording": pair["recording"],
        "pair_index": str(pair["pair_index"]),
        "prior_deg": f"{prior:.1f}",
        "pattern": pattern,
        "fraction": f"{fraction:.2f}",
        "magnitude_px": f"{magnitude:.1f}",
        "injection_seed": str(seed),
        "candidates": str(size),
        "finite": str(int(finite.sum())),
        "unscorable": str(int((~finite).sum())),
        "injected": str(int(injected.sum())),
        "injected_finite": str(int((injected & finite).sum())),
        "injected_rejected": str(int((injected & finite & ~kept).sum())),
        "noninjected_finite": str(int((~injected & finite).sum())),
        "noninjected_kept": str(int((~injected & kept).sum())),
        "correct_noninjected_finite": str(int((~injected & original_correct & finite).sum())),
        "correct_noninjected_kept": str(int((~injected & original_correct & kept).sum())),
        "incorrect_finite": str(int((incorrect & finite).sum())),
        "incorrect_rejected": str(int((incorrect & finite & ~kept).sum())),
        "injected_still_correct": str(int((injected & correct).sum())),
    }


PERFORMANCE_FIELDS = (
    "recording",
    "pair_index",
    "prior_deg",
    "pattern",
    "fraction",
    "magnitude_px",
    "injection_seed",
    "candidates",
    "finite",
    "unscorable",
    "injected",
    "injected_finite",
    "injected_rejected",
    "noninjected_finite",
    "noninjected_kept",
    "correct_noninjected_finite",
    "correct_noninjected_kept",
    "incorrect_finite",
    "incorrect_rejected",
    "injected_still_correct",
)

MACRO_FIELDS = (
    "recording",
    "prior_deg",
    "pattern",
    "fraction",
    "magnitude_px",
    "injection_seed",
    "injected_rejection",
    "noninjected_retention",
    "correct_noninjected_retention",
    "incorrect_rejection",
    "unscorable",
    "finite",
)


def _macro(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    grouped: dict[tuple[str, ...], list[dict[str, str]]] = {}
    keys = (
        "recording",
        "prior_deg",
        "pattern",
        "fraction",
        "magnitude_px",
        "injection_seed",
    )
    for row in rows:
        grouped.setdefault(tuple(row[key] for key in keys), []).append(row)
    written: list[dict[str, str]] = []
    for key, items in sorted(grouped.items()):
        written.append(
            {
                "recording": key[0],
                "prior_deg": key[1],
                "pattern": key[2],
                "fraction": key[3],
                "magnitude_px": key[4],
                "injection_seed": key[5],
                "injected_rejection": _ratio(items, "injected_rejected", "injected_finite"),
                "noninjected_retention": _ratio(items, "noninjected_kept", "noninjected_finite"),
                "correct_noninjected_retention": _ratio(
                    items, "correct_noninjected_kept", "correct_noninjected_finite"
                ),
                "incorrect_rejection": _ratio(items, "incorrect_rejected", "incorrect_finite"),
                "unscorable": str(sum(int(item["unscorable"]) for item in items)),
                "finite": str(sum(int(item["finite"]) for item in items)),
            }
        )
    return written


def _histograms(pairs: list[dict[str, Any]]) -> list[dict[str, str]]:
    edges = np.arange(0.0, HISTOGRAM_EDGE + HISTOGRAM_STEP, HISTOGRAM_STEP)
    rows: list[dict[str, str]] = []
    clean: dict[tuple[str, float], list[np.ndarray]] = {}
    for pair in pairs:
        for prior in PRIORS:
            clean.setdefault((pair["recording"], prior), []).append(
                pair["priors"][prior]["magnitude"]
            )
    for (recording, prior), chunks in sorted(clean.items()):
        rows.extend(
            _histogram_rows(
                recording, prior, "clean", "0.00", 0.0, 0, edges, np.concatenate(chunks), None
            )
        )
    for pair in pairs:
        for prior in PRIORS:
            residual = pair["priors"][prior]["residual"]
            for pattern in PATTERNS:
                for magnitude in MAGNITUDES:
                    for seed in SEEDS:
                        indexes = nested_indexes(
                            tuple(int(item) for item in pair["eligible"]),
                            pair["points"],
                            pattern,
                            0.65,
                            seed,
                            COLOR.width,
                            COLOR.height,
                        )
                        offsets = offsets_for(indexes, pattern, magnitude, seed)
                        delta = (
                            np.array([(item.dx_px, item.dy_px) for item in offsets])
                            if offsets
                            else np.zeros((0, 2))
                        )
                        values = magnitudes(add_offsets(residual, indexes, delta))
                        injected = np.zeros(len(values), dtype=bool)
                        slots = np.asarray(indexes, dtype=np.intp)
                        injected[slots] = True
                        moved = np.array(pair["target"], copy=True)
                        moved[slots] += delta
                        altered = _pixel_errors(moved, pair["expected"])
                        correct = np.isfinite(altered) & (altered <= CORRECT_PX)
                        incorrect = np.isfinite(altered) & (altered > CORRECT_PX)
                        groups = {
                            "injected": values[injected],
                            "noninjected": values[~injected],
                            "injected_correct": values[injected & correct],
                            "injected_incorrect": values[injected & incorrect],
                            "noninjected_correct": values[~injected & correct],
                            "noninjected_incorrect": values[~injected & incorrect],
                        }
                        for label, sample in groups.items():
                            rows.extend(
                                _histogram_rows(
                                    pair["recording"],
                                    prior,
                                    pattern,
                                    "0.65",
                                    magnitude,
                                    seed,
                                    edges,
                                    sample,
                                    label,
                                )
                            )
    return _collapse_histograms(rows)


def _histogram_rows(
    recording: str,
    prior: float,
    pattern: str,
    fraction: str,
    magnitude: float,
    seed: int,
    edges: np.ndarray,
    values: np.ndarray,
    group: str | None,
) -> list[dict[str, str]]:
    finite = values[np.isfinite(values)]
    label = group or "clean"
    counts, _ = np.histogram(finite, bins=edges)
    overflow = int(np.sum(finite > HISTOGRAM_EDGE))
    rows = []
    for count, left, right in zip(counts, edges[:-1], edges[1:], strict=True):
        rows.append(
            {
                "recording": recording,
                "prior_deg": f"{prior:.1f}",
                "pattern": pattern,
                "fraction": fraction,
                "magnitude_px": f"{magnitude:.1f}",
                "injection_seed": str(seed),
                "group": label,
                "bin_lo": f"{float(left):.1f}",
                "bin_hi": f"{float(right):.1f}",
                "count": str(int(count)),
            }
        )
    rows.append(
        {
            "recording": recording,
            "prior_deg": f"{prior:.1f}",
            "pattern": pattern,
            "fraction": fraction,
            "magnitude_px": f"{magnitude:.1f}",
            "injection_seed": str(seed),
            "group": label,
            "bin_lo": f"{HISTOGRAM_EDGE:.1f}",
            "bin_hi": "inf",
            "count": str(overflow),
        }
    )
    return rows


def _collapse_histograms(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    grouped: dict[tuple[str, ...], int] = {}
    keys = (
        "recording",
        "prior_deg",
        "pattern",
        "fraction",
        "magnitude_px",
        "injection_seed",
        "group",
        "bin_lo",
        "bin_hi",
    )
    for row in rows:
        key = tuple(row[item] for item in keys)
        grouped[key] = grouped.get(key, 0) + int(row["count"])
    return [
        {**dict(zip(keys, key, strict=True)), "count": str(count)}
        for key, count in sorted(grouped.items())
    ]


def _tradeoff(pairs: list[dict[str, Any]], shared: float) -> list[dict[str, str]]:
    grid = np.arange(0.0, 16.0 + 1e-9, 0.25)
    thresholds = [round(float(value), 2) for value in grid]
    if round(shared, 2) not in thresholds:
        thresholds.append(round(shared, 2))
    rows: list[dict[str, str]] = []
    for prior in PRIORS:
        clean_by_recording: dict[str, list[np.ndarray]] = {}
        for pair in pairs:
            clean_by_recording.setdefault(pair["recording"], []).append(
                pair["priors"][prior]["magnitude"]
            )
        clean_values = {
            recording: np.concatenate(chunks) for recording, chunks in clean_by_recording.items()
        }
        for pattern in PATTERNS:
            for magnitude in MAGNITUDES:
                injected_by_recording = _injected_magnitudes(pairs, prior, pattern, magnitude)
                for threshold in thresholds:
                    for recording, values in clean_values.items():
                        kept, finite = gate_decision(values, threshold)
                        injected = injected_by_recording[recording]
                        injected_kept, injected_finite = gate_decision(injected, threshold)
                        rows.append(
                            {
                                "recording": recording,
                                "prior_deg": f"{prior:.1f}",
                                "pattern": pattern,
                                "fraction": "0.65",
                                "magnitude_px": f"{magnitude:.1f}",
                                "injection_seed": "11",
                                "threshold_px": f"{threshold:.2f}",
                                "clean_kept": str(int(kept.sum())),
                                "clean_finite": str(int(finite.sum())),
                                "injected_rejected": str(
                                    int((injected_finite & ~injected_kept).sum())
                                ),
                                "injected_finite": str(int(injected_finite.sum())),
                                "shared_threshold": "yes"
                                if abs(threshold - shared) < 1e-9
                                else "no",
                            }
                        )
    return rows


def _injected_magnitudes(
    pairs: list[dict[str, Any]],
    prior: float,
    pattern: str,
    magnitude: float,
    seed: int = 11,
) -> dict[str, np.ndarray]:
    grouped: dict[str, list[np.ndarray]] = {}
    for pair in pairs:
        indexes = nested_indexes(
            tuple(int(item) for item in pair["eligible"]),
            pair["points"],
            pattern,
            0.65,
            seed,
            COLOR.width,
            COLOR.height,
        )
        offsets = offsets_for(indexes, pattern, magnitude, seed)
        delta = np.array([(item.dx_px, item.dy_px) for item in offsets])
        values = magnitudes(add_offsets(pair["priors"][prior]["residual"], indexes, delta))
        injected = values[np.asarray(indexes, dtype=np.intp)]
        grouped.setdefault(pair["recording"], []).append(injected)
    return {recording: np.concatenate(chunks) for recording, chunks in grouped.items()}


TRADEOFF_FIELDS = (
    "recording",
    "prior_deg",
    "pattern",
    "fraction",
    "magnitude_px",
    "injection_seed",
    "threshold_px",
    "clean_kept",
    "clean_finite",
    "injected_rejected",
    "injected_finite",
    "shared_threshold",
)
HISTOGRAM_FIELDS = (
    "recording",
    "prior_deg",
    "pattern",
    "fraction",
    "magnitude_px",
    "injection_seed",
    "group",
    "bin_lo",
    "bin_hi",
    "count",
)


def _direction_examples() -> dict[str, float]:
    """Same-direction and opposite-direction additions of an 8 px residual and a 6 px offset."""
    original = np.array([[8.0, 0.0]])
    same = magnitudes(add_offsets(original, (0,), np.array([[6.0, 0.0]])))
    opposite = magnitudes(add_offsets(original, (0,), np.array([[-6.0, 0.0]])))
    return {"same_direction_px": float(same[0]), "opposite_direction_px": float(opposite[0])}


def _shared_retention(pairs: list[dict[str, Any]], shared: float) -> list[dict[str, str]]:
    grouped: dict[tuple[str, float], list[np.ndarray]] = {}
    for pair in pairs:
        for prior in PRIORS:
            grouped.setdefault((pair["recording"], prior), []).append(
                pair["priors"][prior]["magnitude"]
            )
    rows: list[dict[str, str]] = []
    for recording, prior in sorted(grouped):
        values = np.concatenate(grouped[(recording, prior)])
        kept, finite = gate_decision(values, shared)
        total = int(finite.sum())
        kept_count = int(kept.sum())
        rows.append(
            {
                "recording": recording,
                "prior_deg": f"{prior:.1f}",
                "threshold_px": f"{shared:.8g}",
                "kept": str(kept_count),
                "finite": str(total),
                "retention": f"{(kept_count / total) if total else float('nan'):.8g}",
            }
        )
    return rows


def _overlap(
    pairs: list[dict[str, Any]],
    calibrations: list[tuple[str, float, GateCalibration]],
    shared: float,
) -> list[dict[str, str]]:
    """Injected residuals compared with the clean distribution. Fraction 0.65, both seeds."""
    clean_gate = {(recording, prior): item.threshold_px for recording, prior, item in calibrations}
    clean_chunks: dict[tuple[str, float], list[np.ndarray]] = {}
    for pair in pairs:
        for prior in PRIORS:
            clean_chunks.setdefault((pair["recording"], prior), []).append(
                pair["priors"][prior]["magnitude"]
            )
    pooled = {key: np.concatenate(chunks) for key, chunks in clean_chunks.items()}
    rows: list[dict[str, str]] = []
    for recording, prior in sorted(pooled):
        clean = pooled[(recording, prior)]
        clean_finite = clean[np.isfinite(clean)]
        clean_p50 = float(np.percentile(clean_finite, 50))
        clean_p90 = float(np.percentile(clean_finite, 90))
        own_gate = clean_gate[(recording, prior)]
        for pattern in PATTERNS:
            for magnitude in MAGNITUDES:
                for seed in SEEDS:
                    injected = _injected_magnitudes(pairs, prior, pattern, magnitude, seed)[
                        recording
                    ]
                    finite = injected[np.isfinite(injected)]
                    count = int(finite.size)
                    rows.append(
                        {
                            "recording": recording,
                            "prior_deg": f"{prior:.1f}",
                            "pattern": pattern,
                            "fraction": "0.65",
                            "magnitude_px": f"{magnitude:.1f}",
                            "injection_seed": str(seed),
                            "clean_p50_px": f"{clean_p50:.8g}",
                            "clean_p90_px": f"{clean_p90:.8g}",
                            "own_gate_px": f"{own_gate:.8g}",
                            "injected_p50_px": f"{float(np.percentile(finite, 50)):.8g}"
                            if count
                            else "",
                            "injected_p90_px": f"{float(np.percentile(finite, 90)):.8g}"
                            if count
                            else "",
                            "injected_finite": str(count),
                            "injected_at_or_below_shared": str(int(np.sum(finite <= shared)))
                            if count
                            else "0",
                            "injected_at_or_below_own_gate": str(int(np.sum(finite <= own_gate)))
                            if count
                            else "0",
                            "injected_at_or_below_clean_p90": str(int(np.sum(finite <= clean_p90)))
                            if count
                            else "0",
                        }
                    )
    return rows


OVERLAP_FIELDS = (
    "recording",
    "prior_deg",
    "pattern",
    "fraction",
    "magnitude_px",
    "injection_seed",
    "clean_p50_px",
    "clean_p90_px",
    "own_gate_px",
    "injected_p50_px",
    "injected_p90_px",
    "injected_finite",
    "injected_at_or_below_shared",
    "injected_at_or_below_own_gate",
    "injected_at_or_below_clean_p90",
)
RETENTION_FIELDS = ("recording", "prior_deg", "threshold_px", "kept", "finite", "retention")


def _expected_points(
    matches: tuple[MatchPair, ...],
    homographies: Any,
    field: Any,
    frame_a: int,
    frame_b: int,
    border: int,
) -> np.ndarray:
    expected = np.full((len(matches), 2), np.nan, dtype=np.float64)
    for index, pair in enumerate(matches):
        pixel = expected_pixel(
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
        if pixel is not None:
            expected[index] = pixel
    return expected


def _pixel_errors(target: np.ndarray, expected: np.ndarray) -> np.ndarray:
    """Distance from a target pixel to its material destination. Missing truth stays NaN."""
    error = np.linalg.norm(np.asarray(target, dtype=np.float64) - expected, axis=1)
    error[~np.isfinite(expected).all(axis=1)] = np.nan
    return error


def _write_inputs(
    destination: Path,
    schedule: str,
    config_path: Path,
    loop_path: Path,
    shared: float,
    calibrations: list[tuple[str, float, GateCalibration]],
) -> None:
    payload = {
        "schedule": schedule,
        "config_sha256": file_digest(config_path),
        "loop_sha256": file_digest(loop_path),
        "declared_population": (
            "finite projection residuals of every candidate on development pairs "
            "15, 45, 75, and 105. This is already observed development data."
        ),
        "published_scorable_count": PUBLISHED_SCORABLE,
        "shared_threshold_px": shared,
        "prior_specific_thresholds_px": [
            {
                "recording": recording,
                "prior_deg": prior,
                "threshold_px": item.threshold_px,
                "retention": item.retention,
            }
            for recording, prior, item in calibrations
        ],
        "gate": (
            "keep a finite residual when its magnitude is <= threshold; "
            "non-finite residuals stay unscorable"
        ),
        "weights_used": False,
        "poses_solved": False,
    }
    (destination / "inputs.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _write_population(destination: Path, rows: list[dict[str, str]]) -> None:
    fields = (
        "recording",
        "pair_index",
        "prior_deg",
        "candidates",
        "depth_invalid",
        "prediction_invalid",
        "finite_residual",
        "published_scorable_definition",
    )
    _write_rows(destination / "population.csv", fields, rows)


def _write_calibration(
    destination: Path,
    calibrations: list[tuple[str, float, GateCalibration]],
    shared: float,
) -> None:
    fields = (
        "recording",
        "prior_deg",
        "threshold_px",
        "kept",
        "total",
        "retention",
        "minimum_keep",
        "role",
    )
    rows = [
        {
            "recording": recording,
            "prior_deg": f"{prior:.1f}",
            "threshold_px": f"{item.threshold_px:.8g}",
            "kept": str(item.kept),
            "total": str(item.total),
            "retention": f"{item.retention:.8g}",
            "minimum_keep": str(item.minimum_keep),
            "role": "prior_specific_diagnostic",
        }
        for recording, prior, item in calibrations
    ]
    _write_rows(destination / "calibration.csv", fields, rows)
    (destination / "shared_gate.json").write_text(
        json.dumps(
            {
                "threshold_px": shared,
                "rule": "maximum of the per-recording, per-prior clean 90% thresholds",
                "installed": False,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def _write_identity(destination: Path, identity: dict[str, float]) -> None:
    (destination / "identity.json").write_text(
        json.dumps(
            {
                "statement": "corrupted residual = original residual + injected offset",
                "max_abs_component_px": identity["max_abs_component_px"],
                "reprojection_checks": int(identity["checks"]),
                "same_direction_8_plus_6_px": identity["same_direction_px"],
                "opposite_direction_8_minus_6_px": identity["opposite_direction_px"],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def _write_report(
    destination: Path,
    audit: list[dict[str, str]],
    calibrations: list[tuple[str, float, GateCalibration]],
    shared: float,
    performance: list[dict[str, str]],
    identity: dict[str, float],
    overlap: list[dict[str, str]],
    retained: list[dict[str, str]],
) -> None:
    finite = sum(int(row["finite_residual"]) for row in audit if row["prior_deg"] == "0.0")
    scorable = sum(
        int(row["published_scorable_definition"]) for row in audit if row["prior_deg"] == "0.0"
    )
    scorable_biased = sum(
        int(row["published_scorable_definition"]) for row in audit if row["prior_deg"] == "1.0"
    )
    per_recording = _macro(performance)
    macro = _equal_recording(per_recording)
    lines = [
        "# Residual-threshold diagnostic",
        "",
        "This is a diagnostic on already observed development pairs. It does not install a gate",
        "and it does not change the reliability formula.",
        "",
        "The corrupted residual vector is the original residual vector plus the injected offset.",
        "An 8 px residual and a 6 px offset can therefore add to about 14 px or 2 px.",
        "",
        f"Reprojection identity checks: {int(identity['checks'])}.",
        f"Maximum absolute component difference: {identity['max_abs_component_px']:.3g} px.",
        f"An 8 px residual plus a 6 px offset in the same direction is "
        f"{identity['same_direction_px']:.3g} px.",
        f"The opposite direction is {identity['opposite_direction_px']:.3g} px.",
        "",
        "## Population",
        "",
        "The earlier count of 38,327 is the number of `match_cues` rows with a finite residual",
        "and a neighborhood, pooled across the four pairs and three recordings, separately at",
        "each prior. It is not the count of every candidate.",
        "",
        f"Recomputed scorable count at 0 deg: {scorable}.",
        f"Recomputed scorable count at 1 deg: {scorable_biased}.",
        f"Finite projection residuals at 0 deg: {finite}.",
        f"Finite projection residuals at 1 deg: "
        f"{sum(int(row['finite_residual']) for row in audit if row['prior_deg'] == '1.0')}.",
        "",
        _population_sentence(scorable, scorable_biased, finite),
        f"A scorable row also needs at least {MIN_NEIGHBORS} other matches inside "
        f"{NEIGHBORHOOD_PX:.0f} px. The gate does not use that neighborhood.",
        "",
        "The declared calibration population is every finite projection residual. Points without",
        "a finite residual stay unscorable and are preserved, matching the existing policy.",
        "Prior-specific thresholds are diagnostics. The runtime candidate is the maximum of",
        "those thresholds, so the true prior error is not an input.",
        "",
        "## Clean calibration",
        "",
    ]
    for recording, prior, item in calibrations:
        lines.append(
            f"- {recording}, prior {prior:.1f} deg: threshold {item.threshold_px:.4f} px, "
            f"kept {item.kept}/{item.total} ({item.retention:.4f})."
        )
    lines.extend(
        [
            "",
            f"Shared threshold: {shared:.4f} px. It is not an operating policy.",
            "Retention of each clean cell at that shared threshold:",
            "",
            *[
                f"- {row['recording']}, prior {row['prior_deg']} deg: "
                f"{row['kept']}/{row['finite']} ({row['retention']})."
                for row in retained
            ],
            "",
            "## Gate on actual corrupted residuals",
            "",
            "Rates are summed inside each recording across the four pairs, then averaged with",
            "equal weight per recording. Injection seed 11 is shown here; both seeds are in",
            "`performance_macro.csv`.",
            "",
        ]
    )
    lines.extend(_recording_lines(per_recording))
    lines.extend(["", "Equal-recording averages:", ""])
    lines.extend(_summary_lines(macro))
    lines.extend(["", _unscorable_sentence(per_recording), ""])
    lines.extend(
        [
            "",
            "## Answers",
            "",
            _answer_overlap(overlap, shared),
            _answer_shared(retained, shared),
            _answer_rejection(per_recording, shared),
            _answer_decision(per_recording, retained),
            _answer_corrections(scorable),
            "",
        ]
    )
    (destination / "report.md").write_text("\n".join(lines), encoding="utf-8")


def _population_sentence(scorable: int, scorable_biased: int, finite: int) -> str:
    if scorable == PUBLISHED_SCORABLE and scorable_biased == PUBLISHED_SCORABLE:
        if finite == scorable:
            return (
                "The published 38,327 count is reproduced at both priors, and it matches "
                "the finite projection residuals at 0 deg. The gate uses that population."
            )
        if finite > scorable:
            return (
                "The published 38,327 count is reproduced at both priors. "
                f"Finite projection residuals include {finite - scorable} additional matches "
                "that have a projection but lack the neighborhood required to be scorable. "
                "The gate is calibrated on the finite projection residuals. The difference "
                "is recorded in `population.csv`."
            )
        return (
            "The published 38,327 scorable count is reproduced, but the finite projection "
            f"count at 0 deg is {finite}, which is smaller. The gate stays on the finite "
            "projection residuals, and both counts are in `population.csv`."
        )
    return (
        f"The published 38,327 count is not reproduced (measured scorable {scorable} at "
        f"0 deg and {scorable_biased} at 1 deg). The difference is recorded in "
        "`population.csv` and the gate is not silently moved onto another unlabeled set."
    )


def _equal_recording(
    rows: list[dict[str, str]], seeds: tuple[int, ...] = (11,)
) -> list[dict[str, str]]:
    allowed = {str(seed) for seed in seeds}
    grouped: dict[tuple[str, ...], list[dict[str, str]]] = {}
    for row in rows:
        if row["injection_seed"] not in allowed:
            continue
        key = (
            row["injection_seed"],
            row["prior_deg"],
            row["pattern"],
            row["fraction"],
            row["magnitude_px"],
        )
        grouped.setdefault(key, []).append(row)
    averaged = []
    for key, items in sorted(grouped.items()):
        averaged.append(
            {
                "injection_seed": key[0],
                "prior_deg": key[1],
                "pattern": key[2],
                "fraction": key[3],
                "magnitude_px": key[4],
                "injected_rejection": _mean_rate(items, "injected_rejection"),
                "noninjected_retention": _mean_rate(items, "noninjected_retention"),
                "correct_noninjected_retention": _mean_rate(items, "correct_noninjected_retention"),
                "incorrect_rejection": _mean_rate(items, "incorrect_rejection"),
                "recordings": str(len(items)),
            }
        )
    return averaged


def _recording_lines(rows: list[dict[str, str]]) -> list[str]:
    lines = [
        "Each recording, fraction 0.65, offsets 3 px and 6 px.",
        "Seed 11 is listed for scattered and coherent injection.",
        "Seed 22 is listed for coherent injection, the opposite shared direction.",
        "",
    ]
    for row in rows:
        if row["fraction"] != "0.65" or row["magnitude_px"] not in {"3.0", "6.0"}:
            continue
        coherent = row["pattern"] == "clustered_coherent" and row["injection_seed"] in {"11", "22"}
        scattered = row["pattern"] == "scattered_random" and row["injection_seed"] == "11"
        if not coherent and not scattered:
            continue
        lines.append(
            f"- {row['recording']}, seed {row['injection_seed']}, {row['pattern']}, "
            f"offset {row['magnitude_px']} px, prior {row['prior_deg']}: "
            f"injected rejection {row['injected_rejection']}, "
            f"non-injected retention {row['noninjected_retention']}, "
            f"correct non-injected retention {row['correct_noninjected_retention']}, "
            f"incorrect rejection {row['incorrect_rejection']}, "
            f"unscorable {row['unscorable']} of finite {row['finite']}."
        )
    return lines


def _unscorable_sentence(rows: list[dict[str, str]]) -> str:
    seen: dict[tuple[str, str], str] = {}
    for row in rows:
        seen.setdefault((row["recording"], row["prior_deg"]), row["unscorable"])
    details = ", ".join(
        f"{recording} at {prior} deg has {count} unscorable matches"
        for (recording, prior), count in sorted(seen.items())
    )
    return (
        "Missing residuals stay unscorable and are not rejected. An injected offset does not "
        f"change that count. {details}."
    )


def _summary_lines(rows: list[dict[str, str]]) -> list[str]:
    lines = []
    for row in rows:
        if row["fraction"] not in {"0.10", "0.65"} or row["magnitude_px"] not in {
            "1.0",
            "3.0",
            "6.0",
        }:
            continue
        if row["pattern"] not in {"scattered_random", "clustered_coherent"}:
            continue
        lines.append(
            f"- seed {row['injection_seed']}, {row['pattern']} fraction {row['fraction']}, "
            f"offset {row['magnitude_px']} px, prior {row['prior_deg']}: "
            f"injected rejection {row['injected_rejection']}, "
            f"non-injected retention {row['noninjected_retention']}, "
            f"correct non-injected retention {row['correct_noninjected_retention']}, "
            f"incorrect rejection {row['incorrect_rejection']}."
        )
    return lines


def _answer_overlap(rows: list[dict[str, str]], shared: float) -> str:
    focus = [
        row
        for row in rows
        if row["pattern"] == "clustered_coherent" and row["magnitude_px"] in {"3.0", "6.0"}
    ]
    details = "; ".join(_overlap_phrase(row) for row in _equal_overlap(focus))
    return (
        "1. Overlap is the share of finite injected residuals that land at or below the shared "
        f"threshold of {shared:.4f} px. Coherent injection at fraction 0.65, equal-recording: "
        f"{details}. At an exact prior the injected median sits near the offset magnitude, and "
        "both 3 px and 6 px sit below the shared threshold, so those points are kept. At a 1 deg "
        "prior the same offset magnitude can fall below the threshold or rise above it, depending "
        "on direction. Seed 11 and seed 22 are opposite examples. Medians are in `overlap.csv`."
    )


def _overlap_phrase(row: dict[str, str]) -> str:
    return (
        f"seed {row['injection_seed']} prior {row['prior_deg']} offset {row['magnitude_px']} px "
        f"keeps {row['rate']} (median injected {row['injected_p50_px']} px, "
        f"clean median {row['clean_p50_px']} px)"
    )


def _equal_overlap(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    grouped: dict[tuple[str, str, str], list[dict[str, str]]] = {}
    for row in rows:
        grouped.setdefault(
            (row["injection_seed"], row["prior_deg"], row["magnitude_px"]), []
        ).append(row)
    averaged: list[dict[str, str]] = []
    for key, items in sorted(grouped.items()):
        finite = sum(int(item["injected_finite"]) for item in items)
        below = sum(int(item["injected_at_or_below_shared"]) for item in items)
        # Equal-recording rate, not a pooled count. The phrase uses one rate.
        rates = [
            int(item["injected_at_or_below_shared"]) / int(item["injected_finite"])
            for item in items
            if int(item["injected_finite"])
        ]
        medians = [float(item["injected_p50_px"]) for item in items if item["injected_p50_px"]]
        clean = [float(item["clean_p50_px"]) for item in items]
        averaged.append(
            {
                "injection_seed": key[0],
                "prior_deg": key[1],
                "magnitude_px": key[2],
                "injected_finite": str(finite),
                "injected_at_or_below_shared": str(below),
                "injected_p50_px": f"{sum(medians) / len(medians):.3f}" if medians else "",
                "clean_p50_px": f"{sum(clean) / len(clean):.3f}" if clean else "",
                "rate": f"{sum(rates) / len(rates):.3f}" if rates else "",
            }
        )
    return averaged


def _answer_shared(retained: list[dict[str, str]], shared: float) -> str:
    rates = [float(row["retention"]) for row in retained]
    worst = min(rates) if rates else float("nan")
    if rates and worst + 1e-12 >= 0.90:
        verdict = "Yes."
    else:
        verdict = "No."
    return (
        f"2. {verdict} The shared threshold {shared:.4f} px is the maximum of the six clean "
        f"calibration thresholds. Applied back to those same clean residuals, the lowest "
        f"retention is {worst:.4f}. Each cell is listed under clean calibration."
    )


def _answer_rejection(rows: list[dict[str, str]], shared: float) -> str:
    focus = _equal_recording(
        [
            row
            for row in rows
            if row["pattern"] == "clustered_coherent" and row["fraction"] == "0.65"
        ],
        seeds=SEEDS,
    )
    details = "; ".join(
        f"seed {row['injection_seed']}, prior {row['prior_deg']}, "
        f"offset {row['magnitude_px']} px: {row['injected_rejection']}"
        for row in focus
    )
    return (
        f"3. At the shared threshold of {shared:.4f} px, equal-recording injected rejection "
        f"for coherent 65% injection is {details}. Both seeds are in `performance_macro.csv`."
    )


def _answer_decision(rows: list[dict[str, str]], retained: list[dict[str, str]]) -> str:
    """A pose experiment is warranted only if this one gate rejects a majority everywhere.

    The majority line is 0.5 on the equal-recording injected-rejection rate. It is read
    on fraction 0.65, both injection seeds, every pattern, both priors, and the 3 px and 6 px
    offsets.
    """
    clean_ok = all(float(row["retention"]) + 1e-12 >= 0.90 for row in retained)
    focus = _equal_recording(
        [
            row
            for row in rows
            if row["fraction"] == "0.65" and row["magnitude_px"] in {"3.0", "6.0"}
        ],
        seeds=SEEDS,
    )
    rates = [float(row["injected_rejection"]) for row in focus if row["injected_rejection"]]
    if not rates or not clean_ok:
        return (
            "4. The shared gate does not meet the clean-retention requirement in every cell, "
            "or the contaminated rates are missing. A pose experiment of this gate "
            "is not warranted."
        )
    worst = min(rates)
    if worst >= 0.5:
        return (
            "4. The shared gate keeps at least 90% of every clean cell and rejects at least half "
            "of the finite injected points in every 3 px and 6 px condition "
            f"(lowest rate {worst:.4f}). A small pose experiment of this one frozen "
            "threshold would be warranted. It was not run."
        )
    return (
        "4. The shared gate keeps the clean cells, but it does not reject a majority of the "
        f"injected points in every 3 px and 6 px condition. The lowest equal-recording rejection "
        f"is {worst:.4f}. This particular fixed scalar gate is not supported, and a pose "
        "experiment of this gate is not warranted. The result does not say that every residual "
        "rule is impossible, that an external sensor is required, or that a temporal model failed."
    )


def _answer_corrections(scorable: int) -> str:
    reproduced = "reproduced" if scorable == PUBLISHED_SCORABLE else "not reproduced"
    return (
        "5. The earlier report compared an 8.152 px clean residual percentile with 3 px and 6 px "
        "offsets. Those are different quantities, and that comparison does not show that a "
        "threshold cannot work. `residual_prior_sensitive` in the completed decision file is the "
        "top-90% residual ranking on the 65% coherent loop, not an unrestricted residual "
        f"threshold. The published scorable count is {reproduced}. `threshold_deletes_few` refers "
        "to the fused score cutoff of 0.70, not to this residual gate."
    )


def _mean_rate(rows: list[dict[str, str]], key: str) -> str:
    values = [float(row[key]) for row in rows if row[key] not in {"", "None"}]
    if not values:
        return ""
    return f"{sum(values) / len(values):.6f}"


def _ratio(rows: list[dict[str, str]], numerator: str, denominator: str) -> str:
    den = sum(int(row[denominator]) for row in rows)
    if den == 0:
        return ""
    return f"{sum(int(row[numerator]) for row in rows) / den:.6f}"


def _schedule(config_path: Path, loop_path: Path) -> str:
    root = repo_root()
    return schedule_hash(
        {
            "diagnostic": "projection-residual-gate-1",
            "pairs": PAIRS,
            "patterns": PATTERNS,
            "fractions": FRACTIONS,
            "magnitudes": MAGNITUDES,
            "seeds": SEEDS,
            "priors": PRIORS,
            "margin_px": MARGIN_PX,
            "correct_px": CORRECT_PX,
            "config_bytes": config_path.read_bytes().hex(),
            "loop_bytes": loop_path.read_bytes().hex(),
            "code": code_digest(
                (
                    root / "scripts/analysis/rgbd/reliability/residual_gate.py",
                    root / "src/channels/rgbd/reliability/residual_gate.py",
                    root / "src/channels/rgbd/reliability/corruption.py",
                    root / "src/channels/rgbd/reliability/scoring.py",
                )
            ),
        }
    )


def _write_rows(path: Path, fields: tuple[str, ...], rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _object(value: object) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise FeatureError("configuration must be an object")
    return cast(dict[str, Any], value)


def _resolve(path: Path) -> Path:
    return path if path.is_absolute() else repo_root() / path


if __name__ == "__main__":
    raise SystemExit(main())
