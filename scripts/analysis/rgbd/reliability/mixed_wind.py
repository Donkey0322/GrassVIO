"""Evaluate a frozen reliability policy on cached clean and mixed-wind matches."""

# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false, reportPrivateUsage=false

from __future__ import annotations

import argparse
import csv
import json
import platform
import re
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import scipy

from channels.calibration import COLOR
from channels.rgbd.method.types import MatchPair
from channels.rgbd.pose.depth_alignment import align_depth_to_color
from channels.rgbd.pose.pnp import (
    MIN_POINTS,
    RANSAC_ITERATIONS,
    RANSAC_PX,
    PoseEstimate,
    estimate_pose,
)
from channels.rgbd.reliability.corruption import restore_targets
from channels.rgbd.reliability.fingerprint import file_digest, schedule_hash
from channels.rgbd.reliability.joint_weights import (
    Policy,
    causal_tracks,
    fuse_scores,
    matched_rank_kept,
    scorable_budget,
    select_kept,
)
from channels.rgbd.reliability.matches import kept_scorable_count
from channels.rgbd.reliability.mixed_wind import (
    CLASSES,
    Injection,
    MixedWind,
    inject,
    target_points,
)
from channels.rgbd.simulation.files import filename
from channels.rgbd.simulation.sequence import load_views, read_color, texture_hash
from channels.rgbd.trajectory.evaluation import (
    RelativeStep,
    accumulate,
    completed,
    continuous_errors,
    frame_errors,
    orientation_rms,
    position_rmse,
    terminal_errors,
    truth_relative,
    truth_trajectory,
)
from extract.repo import repo_root
from scripts.analysis.rgbd.reliability.joint_search import (
    _cue_column,
    _pair_cues,
    _policy_from,
    _predecessors,
)
from scripts.analysis.rgbd.reliability.loop import _depth_valid, _pairs_from, _read_depth
from scripts.plot.reliability_mixed_wind import write_figures
from scripts.plot.reliability_mixed_wind_rank import write_rank_diagnostics
from scripts.plot.trajectory_frames import RigidTransform

ROOT = repo_root()
MODULE = "scripts.analysis.rgbd.reliability.mixed_wind"
CONFIG = ROOT / "data/experiments/reliability_mixed_wind.json"
OUTPUT = ROOT / "out/analysis/rgbd/reliability/mixed_corruption"
METHODS = ("unfiltered", "full", "residual-only")
RANK_RETENTIONS = (0.60, 0.75, 0.90)
GROUPS = (*CLASSES, "static_correct")


def rank_methods(retain: float) -> tuple[str, str]:
    return f"full-rank-{retain:.0%}", f"residual-only-rank-{retain:.0%}"


@dataclass(frozen=True)
class Pair:
    source: int
    target: int
    original: tuple[MatchPair, ...]
    depth_mm: np.ndarray
    valid: np.ndarray
    static_correct: np.ndarray | None
    truth: RelativeStep


@dataclass(frozen=True)
class Cues:
    spatial: np.ndarray
    deformation: np.ndarray
    residual: np.ndarray
    innovation: np.ndarray
    scorable: np.ndarray


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def write_json(path: Path, document: dict[str, Any]) -> None:
    path.write_text(json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fingerprint_source(
    source: dict[str, Any], config: dict[str, Any], frames: int, assignments: Path
) -> dict[str, Any]:
    recording, source_frame = str(source["recording"]), int(source["frame"])
    sequence = ROOT / config["simulation_root"] / source["sequence"]
    texture = ROOT / "out/extract" / recording / "rgb" / filename(source_frame, 6)
    entry = read_json(sequence / "input.json")
    views = load_views(sequence / "truth/poses.csv")[:frames]
    if len(views) != frames or any(view.index != i for i, view in enumerate(views)):
        raise ValueError(f"{sequence}: missing contiguous truth frames")
    decoded_hash = texture_hash(read_color(texture))
    if (entry["recording"], entry["source_frame"], entry["texture_hash"], entry["route"]) != (
        recording,
        source_frame,
        decoded_hash,
        "primary",
    ) or "_primary_none_" not in sequence.name:
        raise ValueError(f"{sequence}: cached simulation source identity does not match")
    with assignments.open(newline="") as stream:
        previous = [
            {k: row[k] for k in ("experiment", "role", "frame")}
            for row in csv.DictReader(stream)
            if row["recording"] == recording
        ]
    paths = [
        Path("input.json"),
        Path("truth/poses.csv"),
        Path("truth/field.json"),
        Path("truth/homographies.npz"),
    ]
    for i in range(frames):
        image = filename(i, 6)
        paths.extend(Path("dataset") / channel / image for channel in ("rgb", "depth", "valid"))
    paths.extend(Path("cache/matches") / f"pair_{i:04d}.npz" for i in range(frames - 1))
    hashes = {str(path): file_digest(sequence / path) for path in paths}
    return {
        **source,
        "sequence_path": str(sequence.relative_to(ROOT)),
        "texture_path": str(texture.relative_to(ROOT)),
        "texture_file_sha256": file_digest(texture),
        "decoded_texture_sha256": decoded_hash,
        "previous_assignments": previous,
        "input_sha256": schedule_hash(hashes),
        "file_sha256": hashes,
    }


def read_pairs(source: dict[str, Any], frame_count: int) -> Iterable[Pair]:
    sequence = ROOT / source["sequence_path"]
    views = load_views(sequence / "truth/poses.csv")[:frame_count]
    for i, (previous, current) in enumerate(zip(views[:-1], views[1:], strict=True)):
        cache = sequence / "cache/matches" / f"pair_{i:04d}.npz"
        with np.load(cache, allow_pickle=False) as archive:
            original = tuple(_pairs_from(*(archive[key] for key in ("x_a", "y_a", "x_b", "y_b"))))
            static = (
                np.asarray(archive["category"] == "static-correct")
                if ("category" in archive.files)
                else None
            )
        depth_mm = align_depth_to_color(
            _read_depth(sequence / "dataset/depth" / filename(previous.index, 6))
        )
        yield Pair(
            previous.index,
            current.index,
            original,
            depth_mm,
            np.asarray(_depth_valid(original, depth_mm), dtype=bool),
            static,
            truth_relative(previous, current),
        )


def matched_indexes(
    cues: Cues,
    temporal: np.ndarray,
    persistence: np.ndarray,
    policy: Policy,
    baseline: float,
    *,
    retain: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rank the same scorable population, preserving all unscorable matches."""
    scores = fuse_scores(
        cues.spatial,
        cues.deformation,
        temporal,
        persistence,
        cues.residual,
        policy,
        baseline=baseline,
    )
    if retain is None:
        full = select_kept(scores, cues.scorable, policy.threshold, policy.retain)
        budget = scorable_budget(full, cues.scorable)
    else:
        budget = kept_scorable_count(int(np.count_nonzero(cues.scorable)), retain)
        full = matched_rank_kept(scores, cues.scorable, budget)
    residual = matched_rank_kept(cues.residual, cues.scorable, budget)
    if any(
        len(chosen) != budget + int(np.count_nonzero(~cues.scorable))
        or scorable_budget(chosen, cues.scorable) != budget
        for chosen in (full, residual)
    ):
        raise ValueError("residual-only did not match the full policy's per-pair budget")
    return np.arange(len(cues.scorable), dtype=np.int64), full, residual


def check_injection(
    pair: Pair, observed: Injection, regenerated: Injection, settings: MixedWind
) -> None:
    if (
        observed.matches != regenerated.matches
        or not np.array_equal(observed.category, regenerated.category)
        or not np.array_equal(observed.eligible, regenerated.eligible)
        or not np.array_equal(observed.delta_px, regenerated.delta_px)
    ):
        raise ValueError("mixed injection is not repeatable")
    active = observed.category != 0
    if np.any(active & ~observed.eligible) or not np.array_equal(
        active, np.any(observed.delta_px != 0, axis=1)
    ):
        raise ValueError("active candidate bookkeeping differs from the applied offsets")
    restored = restore_targets(
        observed.matches, pair.original, tuple(int(i) for i in np.flatnonzero(active))
    )
    if restored != pair.original:
        raise ValueError("mixed injection changed non-target data or untouched candidates")
    lengths = np.linalg.norm(observed.delta_px, axis=1)
    coherent = observed.category == 1
    local = observed.category == 2
    scatter = observed.category == 3
    local_max = settings.patch_max_px if settings.local_max_px is None else settings.local_max_px
    if (
        np.any(lengths[coherent] > settings.patch_max_px + 1e-9)
        or np.any(lengths[local] > local_max + 1e-9)
        or np.any(lengths[scatter] < settings.scattered_min_px - 1e-9)
        or np.any(lengths[scatter] > settings.scattered_max_px + 1e-9)
    ):
        raise ValueError("mixed offsets exceed the configured bounds")


def group_counts(
    group: np.ndarray,
    keep: np.ndarray,
    scorable: np.ndarray,
    incoming: np.ndarray | None,
    outgoing: np.ndarray | None,
) -> dict[str, int]:
    kept_group = group & keep
    count = int(np.count_nonzero(group))
    kept = int(np.count_nonzero(kept_group))
    return {
        "candidates": count,
        "scorable": int(np.count_nonzero(group & scorable)),
        "kept": kept,
        "kept_scorable": int(np.count_nonzero(kept_group & scorable)),
        "incoming_opportunities": count if incoming is not None else 0,
        "incoming_linked": int(np.count_nonzero(group & incoming)) if incoming is not None else 0,
        "kept_incoming_opportunities": kept if incoming is not None else 0,
        "kept_incoming_linked": (
            int(np.count_nonzero(kept_group & incoming)) if incoming is not None else 0
        ),
        "outgoing_opportunities": count if outgoing is not None else 0,
        "outgoing_linked": int(np.count_nonzero(group & outgoing)) if outgoing is not None else 0,
        "kept_outgoing_opportunities": kept if outgoing is not None else 0,
        "kept_outgoing_linked": (
            int(np.count_nonzero(kept_group & outgoing)) if outgoing is not None else 0
        ),
    }


def rate(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def rates(counts: dict[str, int]) -> dict[str, float | None]:
    return {
        "rejection_rate": rate(counts["candidates"] - counts["kept"], counts["candidates"]),
        "scorable_rejection_rate": rate(
            counts["scorable"] - counts["kept_scorable"], counts["scorable"]
        ),
        "retention_rate": rate(counts["kept"], counts["candidates"]),
        **{
            f"{name}_link_rate": rate(counts[f"{name}_linked"], counts[f"{name}_opportunities"])
            for name in ("incoming", "outgoing", "kept_incoming", "kept_outgoing")
        },
    }


def measure(
    stage: Path,
    source: dict[str, Any],
    policy: Policy,
    joint: dict[str, Any],
    config: dict[str, Any],
    prior: float,
    condition: str,
    *,
    smoke: bool,
    rank_retentions: tuple[float, ...] = (),
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    recording = str(source["recording"])
    frame_count = int(config["profiles"]["smoke" if smoke else "full"]["frames"])
    views = load_views(ROOT / source["sequence_path"] / "truth/poses.csv")[:frame_count]
    camera = COLOR.matrix()
    settings = MixedWind(**config["injection"])
    mixed = condition == "mixed"
    sources: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    cues: list[Cues] = []
    audit: list[dict[str, np.ndarray]] = []
    print(f"{recording} {condition} {prior:g}°: scoring {frame_count - 1} pairs", flush=True)
    for i, pair in enumerate(read_pairs(source, frame_count)):
        observed = inject(
            pair.original, pair.depth_mm, COLOR.width, COLOR.height, i, settings, mixed=mixed
        )
        if smoke:
            regenerated = inject(
                pair.original, pair.depth_mm, COLOR.width, COLOR.height, i, settings, mixed=mixed
            )
            check_injection(pair, observed, regenerated, settings)
        measured = _pair_cues(
            observed.matches, pair.depth_mm, pair.truth, prior, int(joint["field_seed"]), camera
        )
        cues.append(
            Cues(
                _cue_column(measured, "spatial_cue"),
                _cue_column(measured, "deformation_cue"),
                _cue_column(measured, "residual_only"),
                _cue_column(measured, "innovation_px"),
                np.asarray([cue.scorable for cue in measured], dtype=bool),
            )
        )
        count = len(pair.original)
        sources.append(np.asarray([(p["x_a"], p["y_a"]) for p in observed.matches]).reshape(-1, 2))
        targets.append(target_points(observed.matches))
        audit.append(
            {
                "pair_index": np.full(count, i, dtype=np.int16),
                "source_frame": np.full(count, pair.source, dtype=np.int16),
                "target_frame": np.full(count, pair.target, dtype=np.int16),
                "candidate_index": np.arange(count, dtype=np.int32),
                "eligible": observed.eligible,
                "depth_valid": pair.valid,
                "category": observed.category,
                "delta_px": observed.delta_px,
                "target_original_px": target_points(pair.original),
                "clean_static_correct": np.full(count, -1, dtype=np.int8)
                if pair.static_correct is None
                else pair.static_correct.astype(np.int8),
            }
        )
        if (i + 1) % 30 == 0:
            print(f"  scored {i + 1}/{frame_count - 1}", flush=True)
    predecessors = _predecessors(sources, targets, float(joint["link_px"]))
    temporal, persistence, _ = causal_tracks([cue.innovation for cue in cues], predecessors)
    if smoke and mixed and not any(len(np.unique(row["category"])) == 4 for row in audit):
        raise ValueError("smoke did not observe all three active perturbations in one pair")
    packed = {key: np.concatenate([row[key] for row in audit]) for key in audit[0]}
    packed["predecessor_index"] = np.concatenate(predecessors)
    audit_path = stage / recording / condition / "candidates.npz"
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    if prior == 0:
        np.savez_compressed(audit_path, allow_pickle=False, **packed)  # pyright: ignore[reportArgumentType]
    else:
        with np.load(audit_path) as earlier:
            for key, values in packed.items():
                if not np.array_equal(earlier[key], values):
                    raise ValueError(f"{recording} {condition}: prior changed {key}")
    del packed

    pair_rows: list[dict[str, Any]] = []
    group_rows: list[dict[str, Any]] = []
    prefix = {"recording": recording, "condition": condition, "prior_deg": prior}
    retentions = {method: retain for retain in rank_retentions for method in rank_methods(retain)}
    methods = (*METHODS, *retentions)
    steps: dict[str, list[RelativeStep]] = {method: [] for method in methods}
    for i, (pair, row) in enumerate(zip(read_pairs(source, frame_count), audit, strict=True)):
        # Coordinates and candidate scores are the only selection / pose inputs.
        altered_matches: list[MatchPair] = []
        for original, (x, y) in zip(pair.original, targets[i], strict=True):
            match = original.copy()
            match["x_b"], match["y_b"] = float(x), float(y)
            altered_matches.append(match)
        altered = tuple(altered_matches)
        cue_args = (cues[i], temporal[i], persistence[i], policy, float(joint["baseline"]))
        indexes = list(matched_indexes(*cue_args))
        for retain in rank_retentions:
            indexes.extend(matched_indexes(*cue_args, retain=retain)[1:])
        incoming = None if i == 0 else predecessors[i] >= 0
        outgoing = None
        if i + 1 < len(predecessors):
            outgoing = np.zeros(len(altered), dtype=bool)
            next_links = predecessors[i + 1]
            outgoing[next_links[next_links >= 0]] = True

        groups = {name: row["category"] == code for code, name in enumerate(CLASSES)}
        groups["static_correct"] = groups["untouched"] & (row["clean_static_correct"] == 1)
        eligible = int(np.count_nonzero(row["eligible"]))
        scorable = cues[i].scorable
        solved: dict[bytes, PoseEstimate] = {}
        bins = (
            np.minimum(3, (4 * sources[i] / (COLOR.width, COLOR.height)).astype(int))
            if rank_retentions
            else None
        )
        for method, chosen in zip(methods, indexes, strict=True):
            chosen_key = chosen.tobytes()
            if chosen_key not in solved:
                cv2.setRNGSeed(int(joint["solver_seed"]))
                solved[chosen_key] = estimate_pose(
                    tuple(altered[int(j)] for j in chosen), pair.depth_mm, camera
                )
            pose = solved[chosen_key]
            step = RelativeStep(pose.ok, pose.rotation, pose.translation)
            steps[method].append(step)
            meta = {
                **prefix,
                "method": method,
                "pair_index": i,
                "source_frame": pair.source,
                "target_frame": pair.target,
            }
            pair_rows.append(
                {
                    **meta,
                    "pool": len(altered),
                    "depth_valid": int(np.count_nonzero(pair.valid)),
                    "scorable": int(np.count_nonzero(scorable)),
                    "eligible": eligible,
                    "requested": len(chosen),
                    "selected_scorable": scorable_budget(chosen, scorable),
                    "pnp_used": pose.matches,
                    "pnp_valid": int(np.count_nonzero(pair.valid[chosen])),
                    "pnp_inliers": pose.inliers,
                    "pnp_ok": step.ok,
                    **{
                        f"{name}_active": int(np.count_nonzero(groups[name]))
                        for name in CLASSES[1:]
                    },
                    **{
                        f"{name}_fraction_eligible": (
                            rate(int(np.count_nonzero(groups[name])), eligible) if mixed else None
                        )
                        for name in CLASSES[1:]
                    },
                }
            )
            if bins is not None:
                passed_depth = chosen[pair.valid[chosen]]
                retain = retentions.get(method)
                pair_rows[-1].update(
                    retained_total_fraction=rate(len(chosen), len(altered)),
                    rank_retain=retain,
                    rank_scorable_budget=(
                        kept_scorable_count(int(np.count_nonzero(scorable)), retain)
                        if retain is not None
                        else None
                    ),
                    valid_source_bins_of_16=len(
                        np.unique(4 * bins[passed_depth, 1] + bins[passed_depth, 0])
                    ),
                )
            keep = np.zeros(len(altered), dtype=bool)
            keep[chosen] = True
            for name, group in groups.items():
                counts = group_counts(group, keep, scorable, incoming, outgoing)
                group_rows.append({**meta, "class": name, **counts, **rates(counts)})

    output = audit_path.parent / f"prior_{prior:g}"
    output.mkdir()
    write_csv(output / "pairs.csv", pair_rows)
    write_csv(output / "point_classes_by_pair.csv", group_rows)
    if any(np.any(row["clean_static_correct"] < 0) for row in audit):
        print(f"  {recording}: static-correct labels unavailable for at least one pair", flush=True)
    class_summary: list[dict[str, Any]] = []
    count_keys = group_counts(
        np.array([], dtype=bool), np.array([], dtype=bool), np.array([], dtype=bool), None, None
    )
    for method in methods:
        for name in GROUPS:
            rows = [r for r in group_rows if r["method"] == method and r["class"] == name]
            counts = {key: sum(r[key] for r in rows) for key in count_keys}
            class_summary.append(
                {**prefix, "method": method, "class": name, **counts, **rates(counts)}
            )
    sequence = ROOT / source["sequence_path"]
    return summarize_frames(output, prefix, steps, views, sequence), class_summary


def summarize_frames(
    output: Path, prefix: dict[str, Any], steps: dict[str, list[RelativeStep]], views: Any,
    sequence: Path,
) -> list[dict[str, Any]]:
    truth = truth_trajectory(views)
    interval = int(read_json(sequence / "input.json")["interval_ns"])
    first = views[0]
    transform = RigidTransform(first.r_wc, first.center)
    coordinate_format = "grassvio-simulation-world-frame-v1"
    frame_rows: list[dict[str, Any]] = []
    for frame in truth:
        if frame.center is None:
            raise ValueError("known path is missing a truth center")
        x, y, z = views[frame.index].center
        frame_rows.append(
            {
                **prefix,
                "method": "truth",
                "frame": frame.index,
                "timestamp_ns": frame.index * interval,
                "coordinate_frame": coordinate_format,
                "reached": True,
                "world_x_m": x,
                "world_y_m": y,
                "world_z_m": z,
                "position_error_m": 0.0,
                "orientation_error_deg": 0.0,
            }
        )
    summary: list[dict[str, Any]] = []
    for method, pair_steps in steps.items():
        estimate = accumulate(pair_steps)
        positions, angles = continuous_errors(estimate, truth)
        complete = completed(estimate, len(truth))
        terminal_m, terminal_deg = terminal_errors(estimate, truth)
        reached = sum(int(frame.reached) for frame in estimate)
        summary.append(
            {
                **prefix,
                "method": method,
                "status": "complete" if complete else "failed",
                "scheduled_frames": len(truth),
                "reached_frames": reached,
                "frame_completion_rate": rate(reached, len(truth)),
                "successful_pnp_pairs": sum(int(step.ok) for step in pair_steps),
                "first_failed_target_frame": None if complete else reached,
                "position_rmse_m": position_rmse(positions) if complete else None,
                "orientation_rms_deg": orientation_rms(angles) if complete else None,
                "terminal_position_m": terminal_m,
                "terminal_orientation_deg": terminal_deg,
                "prefix_position_rmse_m": None if complete else position_rmse(positions),
                "prefix_orientation_rms_deg": None if complete else orientation_rms(angles),
            }
        )
        for frame, reference in zip(estimate, truth, strict=True):
            x, y, z = (
                (None, None, None) if frame.center is None else transform.apply(frame.center)
            )
            position, angle = frame_errors(frame, reference)
            frame_rows.append(
                {
                    **prefix,
                    "method": method,
                    "frame": frame.index,
                    "timestamp_ns": frame.index * interval,
                    "coordinate_frame": coordinate_format,
                    "reached": frame.reached,
                    "world_x_m": x,
                    "world_y_m": y,
                    "world_z_m": z,
                    "position_error_m": position,
                    "orientation_error_deg": angle,
                }
            )
    write_csv(output / "frames.csv", frame_rows)
    truth_path = sequence / "truth/poses.csv"
    write_json(output / "world_frame.json", {
        "format": coordinate_format, "frame_kind": "simulation-world", "position_unit": "m",
        "recording": prefix["recording"], "sequence_id": sequence.name,
        "reference": {"frame": first.index, "timestamp_ns": 0},
        "source_pose_table": str(truth_path.resolve()),
        "source_pose_sha256": file_digest(truth_path),
        "camera0_to_simulation_world": transform.metadata(),
    })
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, choices=("smoke", "full"))
    parser.add_argument("--selection", choices=("threshold", "rank-only"), default="threshold")
    parser.add_argument("--run-id", help="Use a new explicit run directory name.")
    args = parser.parse_args(argv)
    if args.run_id and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.run_id):
        parser.error("--run-id must contain only letters, digits, underscores or hyphens")
    config = read_json(CONFIG)
    joint_config = ROOT / config["joint_config"]
    joint = read_json(joint_config)
    decision_path = ROOT / config["decision"]
    decision = read_json(decision_path)
    policy = _policy_from(decision["policy"])
    if (policy.policy_id, policy.threshold, policy.retain) != ("sobol-0218", 0.5, 0.9):
        raise ValueError("the designated decision does not contain the frozen operating policy")
    profile = config["profiles"][args.profile]
    assignments = ROOT / "data/experiments/sources.csv"
    sources = [
        fingerprint_source(source, config, profile["frames"], assignments)
        for source in profile["sources"]
    ]
    if args.profile == "full":
        recordings = {source["recording"] for source in sources}
        if len(recordings) < 2 or recordings.intersection(decision["recordings"]):
            raise ValueError("the formal profile needs two recordings outside the frozen search")
    code_paths = (
        Path(__file__),
        ROOT / "src/channels/rgbd/reliability/mixed_wind.py",
        ROOT / "src/channels/rgbd/reliability/joint_weights.py",
        ROOT / "src/channels/rgbd/reliability/matches.py",
        ROOT / "src/channels/rgbd/reliability/scoring.py",
        ROOT / "src/channels/rgbd/reliability/corruption.py",
        ROOT / "src/channels/rgbd/pose/pnp.py",
        ROOT / "src/channels/rgbd/pose/backprojection.py",
        ROOT / "src/channels/rgbd/pose/depth_alignment.py",
        ROOT / "src/channels/calibration.py",
        ROOT / "src/channels/rgbd/simulation/wind_motion.py",
        ROOT / "src/channels/rgbd/trajectory/evaluation.py",
        ROOT / "scripts/analysis/rgbd/reliability/joint_search.py",
        ROOT / "scripts/analysis/rgbd/reliability/loop.py",
    )
    manifest = {
        "profile": args.profile,
        "config": config,
        "config_sha256": file_digest(CONFIG),
        "joint_config_sha256": file_digest(joint_config),
        "decision_path": config["decision"],
        "decision_sha256": file_digest(decision_path),
        "decision_training_recordings": decision["recordings"],
        "policy": decision["policy"],
        "assignments_sha256": file_digest(assignments),
        "sources": sources,
        "versions": {
            "python": platform.python_version(),
            "opencv": cv2.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "pnp": {
            "seed": joint["solver_seed"],
            "iterations": RANSAC_ITERATIONS,
            "threshold_px": RANSAC_PX,
            "min_points": MIN_POINTS,
            "fallback": False,
        },
        "prior_axis_seed": joint["field_seed"],
        "link_radius_px": joint["link_px"],
        "score_baseline": joint["baseline"],
        "conditions": ["clean", "mixed"],
        "methods": METHODS,
        "code_sha256": {str(path.relative_to(ROOT)): file_digest(path) for path in code_paths},
        "candidate_classes": dict(enumerate(CLASSES)),
    }
    rank_retentions = RANK_RETENTIONS if args.selection == "rank-only" else ()
    if rank_retentions:
        plot_path = ROOT / "scripts/plot/reliability_mixed_wind_rank.py"
        manifest.update(
            selection="rank-only",
            rank_retentions=rank_retentions,
            rank_uses_threshold=False,
            guard=False,
            plot_sha256=file_digest(plot_path),
            methods=(*METHODS, *(m for retain in rank_retentions for m in rank_methods(retain))),
        )
    digest = schedule_hash(manifest)
    mode_prefix = "rank-only-" if rank_retentions else ""
    run_id = args.run_id or f"{mode_prefix}{args.profile}-{digest[:12]}"
    stage = OUTPUT / run_id
    stage.mkdir(parents=True)
    smoke = args.profile == "smoke"
    write_json(stage / "manifest.json", {**manifest, "schedule": digest, "run_id": run_id})
    (stage / "command.txt").write_text(
        f"PYTHONPATH=src .venv/bin/python -m {MODULE} --profile {args.profile}"
        + (" --selection rank-only" if rank_retentions else "")
        + (f" --run-id {args.run_id}" if args.run_id else "")
        + "\n"
    )
    cv2.setNumThreads(1)
    print(f"Output: {stage}", flush=True)
    summaries: list[dict[str, Any]] = []
    point_stats: list[dict[str, Any]] = []
    for prior in config["priors_deg"]:
        for source in sources:
            for condition in ("clean", "mixed"):
                summary, classes = measure(
                    stage,
                    source,
                    policy,
                    joint,
                    config,
                    float(prior),
                    condition,
                    smoke=smoke,
                    rank_retentions=rank_retentions,
                )
                summaries.extend(summary)
                point_stats.extend(classes)
        write_csv(stage / "summary.csv", summaries)
        write_csv(stage / "point_classes.csv", point_stats)
    if rank_retentions:
        write_rank_diagnostics(stage, summaries, point_stats, rank_retentions, rank_methods)
    else:
        write_figures(stage, sources, summaries, point_stats, config["injection"])
    write_json(stage / "completed.json", {"schedule": digest, "status": "complete"})
    return 0


if __name__ == "__main__":
    sys.exit(main())
