# OpenCV image reads and NumPy reductions are partially unknown.
# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false, reportUnknownVariableType=false
"""Real-recording three-trajectory comparison with a saved reliability policy.

Compares unfiltered SIFT RGB-D VO, the policy named in ``decision.json``, and one
IMU trajectory fitted offline to the unfiltered baseline. Scoring uses the
existing per-pair Basic IMU prior (``assess_motion``), not the fitted table.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from channels.calibration import COLOR, COLOR_TO_IMU, IMU_TO_COLOR
from channels.imu.alignment.fit import AlignParams, align, initial_guess, reintegrate
from channels.imu.io import load_imu_csv
from channels.imu.strapdown import rest_periods
from channels.rgbd.method.errors import FeatureError
from channels.rgbd.method.registry import match_method
from channels.rgbd.method.selection import select_matches
from channels.rgbd.method.types import MatchPair
from channels.rgbd.pose.depth_alignment import align_depth_to_color
from channels.rgbd.pose.pnp import PoseEstimate, estimate_pose
from channels.rgbd.reliability.joint_weights import (
    Policy,
    causal_tracks,
    fuse_scores,
    link_predecessors,
    select_kept,
)
from channels.rgbd.reliability.matches import match_cues
from channels.rgbd.reliability.motion import assess_motion
from channels.rgbd.reliability.prior_guard import (
    MIN_GRID_CELLS,
    MIN_VALID_POINTS,
    depth_valid_mask,
    guard_trigger,
    resolve_guard,
    selection_counts,
)
from channels.rgbd.trajectory.odometry import camera_center, compose_pose, read_frames
from channels.trajectory.gravity_frame import (
    adjacent_distances,
    apply_world_rotation,
    rotation_is_proper,
    unit_vector,
    world_rotation_from_down,
)
from extract.frames import Frame, read_gray
from extract.repo import repo_root
from extract.timestamps import depth_row_for_rgb, load_stamp_table
from scripts.analysis.rgbd.reliability.source_selection import parse_wind_segment
from scripts.analysis.visual_inertial.align import (
    RelativeStep,
    chain_poses,
    imu_pose_in_color,
)

_REPO = repo_root()
SOLVER_SEED = 0
LINK_PX = 2.0
METHOD = "sift"
PRIOR_SOURCE = "basic_imu_assess_motion"
COLOR_UNFILTERED = "#ea580c"
COLOR_FILTERED = "#16a34a"
COLOR_IMU = "#2563eb"

PAIR_FIELDS = (
    "recording",
    "pair_index",
    "frame_a",
    "frame_b",
    "t0_ns",
    "t1_ns",
    "candidate_count",
    "unfiltered_status",
    "unfiltered_reason",
    "unfiltered_valid_depth",
    "unfiltered_inliers",
    "unfiltered_median_reprojection_px",
    *(f"unfiltered_r{r}{c}" for r in range(3) for c in range(3)),
    "unfiltered_tx",
    "unfiltered_ty",
    "unfiltered_tz",
    "imu_status",
    "imu_reason",
    *(f"imu_r{r}{c}" for r in range(3) for c in range(3)),
    "imu_tx",
    "imu_ty",
    "imu_tz",
    "filtered_status",
    "filtered_reason",
    "filtered_branch",
    "filtered_trigger",
    "requested_count",
    "used_count",
    "requested_kept_fraction",
    "used_kept_fraction",
    "requested_valid_count",
    "used_valid_count",
    "requested_coverage",
    "used_coverage",
    "scorable_count",
    "unscorable_count",
    "prior_scoring",
    "prior_reason",
    "filtered_valid_depth",
    "filtered_inliers",
    "filtered_median_reprojection_px",
    *(f"filtered_r{r}{c}" for r in range(3) for c in range(3)),
    "filtered_tx",
    "filtered_ty",
    "filtered_tz",
)

TRAJECTORY_FIELDS = (
    "source",
    "frame",
    "timestamp_ns",
    "world_x_m",
    "world_y_m",
    "world_z_m",
    "camera_x_m",
    "camera_y_m",
    "camera_z_m",
    "in_common_support",
    "in_wind_segment",
)


@dataclass(frozen=True)
class PairBundle:
    pair_index: int
    frame_a: int
    frame_b: int
    t0_ns: int
    t1_ns: int
    matches: tuple[MatchPair, ...]
    depth_mm: np.ndarray
    depth_frame: str
    depth_gap_ns: int
    source_xy: np.ndarray
    target_xy: np.ndarray


@dataclass(frozen=True)
class SolvedPose:
    ok: bool
    reason: str
    rotation: np.ndarray | None
    translation: np.ndarray | None
    valid_depth: int
    inliers: int
    median_reprojection_px: float | None


@dataclass
class GuardedSolve:
    pose: SolvedPose
    branch: str
    trigger: str
    requested: np.ndarray
    used: np.ndarray
    requested_stats: dict[str, float]
    used_stats: dict[str, float]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Compare unfiltered RGB-D, full reliability-filtered RGB-D, and one "
            "RGB-D-fitted IMU trajectory on a real recording."
        )
    )
    parser.add_argument(
        "--dataset", type=Path, required=True, help="Extracted recording directory."
    )
    parser.add_argument(
        "--policy-decision",
        type=Path,
        required=True,
        help="decision.json whose policy field is the operating reliability policy.",
    )
    parser.add_argument(
        "--wind-segment",
        action="append",
        default=[],
        help="Inclusive START:END frame interval. Repeat for more than one segment.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help=(
            "Output root. Default: "
            "out/analysis/visual_inertial/real_wind_comparison/<recording>/<run_id>"
        ),
    )
    parser.add_argument("--seed", type=int, default=SOLVER_SEED, help="PnP RNG seed.")
    parser.add_argument(
        "--smoke-pairs",
        type=int,
        default=0,
        help="If >0, only build/cache the first N pairs then exit after smoke checks.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Ignore candidate/pose caches and recompute.",
    )
    args = parser.parse_args(argv)
    try:
        segments = [parse_wind_segment(item) for item in args.wind_segment]
        run_comparison(
            dataset=args.dataset.resolve(),
            decision_path=args.policy_decision.resolve(),
            out_root=None if args.out is None else args.out.resolve(),
            seed=args.seed,
            smoke_pairs=args.smoke_pairs,
            force=args.force,
            wind_segments=segments,
        )
    except (FeatureError, ValueError, FileNotFoundError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


def run_comparison(
    *,
    dataset: Path,
    decision_path: Path,
    out_root: Path | None,
    seed: int,
    smoke_pairs: int,
    force: bool,
    wind_segments: list[tuple[int, int]] | None = None,
) -> Path:
    if seed != SOLVER_SEED:
        raise FeatureError(
            f"solver seed must stay {SOLVER_SEED}; refusing --seed {seed} so the "
            "frozen comparison is not retuned for prettier plots."
        )
    policy, decision = load_operating_policy(decision_path)
    frames = tuple(read_frames(dataset / "rgb_timestamps.csv"))
    if len(frames) < 2:
        raise FeatureError(f"{dataset.name} needs at least two RGB frames")
    indexes = [frame.index for frame in frames]
    for start, end in wind_segments or []:
        if start < min(indexes) or end > max(indexes):
            raise FeatureError(
                f"wind segment {start}:{end} is outside frames {min(indexes)}..{max(indexes)}"
            )
    audit = audit_inputs(dataset, frames)
    fingerprint = data_fingerprint(dataset, frames, audit)
    run = make_run_id(policy, fingerprint)
    if wind_segments:
        run = run + "-wind-" + "-".join(f"{start}_{end}" for start, end in wind_segments)
    destination = (
        out_root
        if out_root is not None
        else _REPO
        / "out"
        / "analysis"
        / "visual_inertial"
        / "real_wind_comparison"
        / dataset.name
        / run
    )
    destination.mkdir(parents=True, exist_ok=True)
    cache_dir = destination / "candidates"
    cache_dir.mkdir(parents=True, exist_ok=True)

    pair_limit = len(frames) - 1 if smoke_pairs <= 0 else min(smoke_pairs, len(frames) - 1)
    print(f"building SIFT candidates for {pair_limit} pairs on {dataset.name}", flush=True)
    bundles = build_pair_bundles(
        dataset,
        frames,
        cache_dir,
        pair_limit=pair_limit,
        force=force,
        fingerprint=fingerprint,
    )
    gyro = load_imu_csv(dataset / "gyro.csv", "gyro")
    accel = load_imu_csv(dataset / "accel.csv", "accel")
    camera = COLOR.matrix()

    print("solving unfiltered RGB-D poses", flush=True)
    unfiltered = [
        solve_unfiltered(bundle, camera, seed, destination / "pose_cache", force)
        for bundle in bundles
    ]
    if smoke_pairs > 0:
        smoke_report = smoke_check(bundles, unfiltered, gyro, accel, camera, policy, seed)
        (destination / "smoke.json").write_text(
            json.dumps(smoke_report, indent=2) + "\n", encoding="utf-8"
        )
        print(json.dumps(smoke_report, indent=2))
        if smoke_pairs < len(frames) - 1:
            print(
                f"smoke finished on first {smoke_pairs} pairs; "
                "re-run without --smoke-pairs for the full recording.",
                flush=True,
            )
            return destination

    print("fitting IMU to the unfiltered SIFT RGB-D baseline", flush=True)
    fit = fit_imu_to_unfiltered(dataset, frames, bundles, unfiltered, gyro, accel)

    print("scoring with Basic IMU prior and solving guarded filtered poses", flush=True)
    filtered, cue_rows = solve_filtered_branch(
        bundles,
        unfiltered,
        gyro,
        accel,
        camera,
        policy,
        seed,
        destination / "pose_cache",
        force,
    )

    imu_steps = fit["steps"]
    unfiltered_steps = [
        RelativeStep(
            bundle.frame_a,
            bundle.frame_b,
            bundle.t0_ns,
            bundle.t1_ns,
            pose.rotation if pose.ok else None,
            pose.translation if pose.ok else None,
        )
        for bundle, pose in zip(bundles, unfiltered, strict=True)
    ]
    filtered_steps = [
        RelativeStep(
            bundle.frame_a,
            bundle.frame_b,
            bundle.t0_ns,
            bundle.t1_ns,
            pose.pose.rotation if pose.pose.ok else None,
            pose.pose.translation if pose.pose.ok else None,
        )
        for bundle, pose in zip(bundles, filtered, strict=True)
    ]

    trajectories, world_meta = build_world_trajectories(
        frames,
        unfiltered_steps,
        filtered_steps,
        imu_steps,
        dataset,
        fit["params"],
        absolute_unfiltered=unfiltered_steps,
        wind_segments=wind_segments or [],
    )
    write_pair_table(
        destination / "pairs.csv",
        dataset.name,
        bundles,
        unfiltered,
        filtered,
        imu_steps,
        cue_rows,
    )
    write_trajectory_table(destination / "trajectory.csv", trajectories)
    write_diagnostics(
        destination / "diagnostics.csv",
        bundles,
        filtered,
        cue_rows,
        wind_segments or [],
    )
    (destination / "fit_parameters.json").write_text(
        json.dumps(fit["document"], indent=2) + "\n", encoding="utf-8"
    )
    (destination / "world_frame.json").write_text(
        json.dumps(world_meta, indent=2) + "\n", encoding="utf-8"
    )
    manifest = {
        "recording": dataset.name,
        "run_id": run,
        "dataset": str(dataset),
        "policy_decision": str(decision_path),
        "operating_method": (
            str(decision["operating_method"])
            if decision.get("operating_method")
            else policy.policy_id
        ),
        "policy": policy.as_dict(),
        "decision_status": decision.get("status"),
        "correction_applied_to_path": decision.get("correction_applied_to_path"),
        "prior_source": PRIOR_SOURCE,
        "prior_note": (
            "Scoring uses assess_motion Basic IMU rebuilt per pair from rest. "
            "It is not the whole-sequence RGB-D-fitted IMU used for the blue trajectory."
        ),
        "method": METHOD,
        "solver_seed": seed,
        "guard": {"min_valid": MIN_VALID_POINTS, "min_cells": MIN_GRID_CELLS},
        "link_px": LINK_PX,
        "frame_count": len(frames),
        "pair_count": len(bundles),
        "data_fingerprint": fingerprint,
        "audit": audit,
        "colors": {
            "unfiltered": COLOR_UNFILTERED,
            "filtered": COLOR_FILTERED,
            "imu": COLOR_IMU,
        },
        "wind_segments": [[start, end] for start, end in (wind_segments or [])],
        "wind_segment_frames": (
            [wind_segments[0][0], wind_segments[0][1]]
            if wind_segments and len(wind_segments) == 1
            else []
        ),
        "note": (
            "IMU is fitted offline to unfiltered SIFT RGB-D; agreement is not "
            "independent accuracy validation."
        ),
    }
    (destination / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    summary = write_summary(
        destination,
        manifest,
        bundles,
        unfiltered,
        filtered,
        trajectories,
        world_meta,
        fit,
    )
    from scripts.plot.recorded_frames import publish_comparison

    publish_comparison(destination, destination, dual=False)
    print(summary)
    print(f"wrote {destination}")
    return destination


def load_operating_policy(path: Path) -> tuple[Policy, dict[str, Any]]:
    document = json.loads(path.read_text(encoding="utf-8"))
    if "policy" not in document:
        raise FeatureError(f"{path} has no policy field")
    operating = str(document.get("operating_method", ""))
    row = document["policy"]
    weights = [
        float(row["spatial"]),
        float(row["deformation"]),
        float(row["temporal"]),
        float(row["persistence"]),
        float(row["residual"]),
    ]
    threshold = float(row["threshold"])
    retain = float(row["retain"])
    if not all(math.isfinite(value) for value in [*weights, threshold, retain]):
        raise FeatureError(f"{path} policy weights are not finite")
    if not 0.0 <= threshold <= 1.0 or not 0.0 < retain <= 1.0:
        raise FeatureError(f"{path} threshold or retain is outside its range")
    policy = Policy(
        str(row["policy_id"]),
        weights[0],
        weights[1],
        weights[2],
        weights[3],
        weights[4],
        threshold,
        retain,
        str(row["origin"]),
    )
    if operating and operating not in {policy.policy_id, f"{policy.policy_id}-guard"}:
        raise FeatureError(
            f"{path} operating_method {operating!r} does not match policy {policy.policy_id!r}"
        )
    return policy, document


def audit_inputs(dataset: Path, frames: Sequence[Frame]) -> dict[str, Any]:
    metadata = json.loads((dataset / "metadata.json").read_text(encoding="utf-8"))
    depth_units = None
    for key, value in _walk_depth_units(metadata):
        if key == "depth_units":
            depth_units = value
            break
    if depth_units is None:
        raise FeatureError(f"{dataset.name} metadata has no depth_units")
    if abs(float(depth_units) - 0.001) > 1e-9:
        raise FeatureError(f"{dataset.name} depth_units={depth_units}; expected 0.001")
    gyro = load_imu_csv(dataset / "gyro.csv", "gyro")
    accel = load_imu_csv(dataset / "accel.csv", "accel")
    rgb_start = frames[0].global_timestamp_ns
    rgb_end = frames[-1].global_timestamp_ns
    gyro_stamps = [row["timestamp_ns"] for row in gyro]
    accel_stamps = [row["timestamp_ns"] for row in accel]
    return {
        "rgb_frames": len(frames),
        "rgb_index_first": frames[0].index,
        "rgb_index_last": frames[-1].index,
        "depth_units": float(depth_units),
        "gyro_samples": len(gyro),
        "accel_samples": len(accel),
        "gyro_covers_rgb": gyro_stamps[0] <= rgb_start and gyro_stamps[-1] >= rgb_end,
        "accel_covers_rgb": accel_stamps[0] <= rgb_start and accel_stamps[-1] >= rgb_end,
        "depth_pair_policy": "nearest depth by global_timestamp_ns, align_depth_to_color once",
    }


def _walk_depth_units(node: Any) -> list[tuple[str, Any]]:
    found: list[tuple[str, Any]] = []
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "depth_units":
                found.append((key, value))
            else:
                found.extend(_walk_depth_units(value))
    elif isinstance(node, list):
        for item in node:
            found.extend(_walk_depth_units(item))
    return found


def data_fingerprint(dataset: Path, frames: Sequence[Frame], audit: dict[str, Any]) -> str:
    digest = hashlib.sha256()
    digest.update(dataset.name.encode())
    digest.update(str(audit["rgb_frames"]).encode())
    digest.update(str(frames[0].global_timestamp_ns).encode())
    digest.update(str(frames[-1].global_timestamp_ns).encode())
    for name in ("rgb_timestamps.csv", "depth_timestamps.csv", "gyro.csv", "accel.csv"):
        payload = (dataset / name).read_bytes()
        digest.update(hashlib.sha256(payload).digest())
    return digest.hexdigest()


def make_run_id(policy: Policy, fingerprint: str) -> str:
    digest = hashlib.sha256()
    digest.update(json.dumps(policy.as_dict(), sort_keys=True).encode())
    digest.update(PRIOR_SOURCE.encode())
    digest.update(METHOD.encode())
    digest.update(str(SOLVER_SEED).encode())
    digest.update(fingerprint.encode())
    return f"{policy.policy_id}-guard-{digest.hexdigest()[:12]}"


def build_pair_bundles(
    dataset: Path,
    frames: Sequence[Frame],
    cache_dir: Path,
    *,
    pair_limit: int,
    force: bool,
    fingerprint: str,
) -> list[PairBundle]:
    manifest_path = cache_dir / "cache_manifest.json"
    if manifest_path.is_file() and not force:
        saved = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            saved.get("fingerprint") == fingerprint
            and int(saved.get("pair_limit", -1)) >= pair_limit
            and saved.get("method") == METHOD
        ):
            bundles = []
            for index in range(pair_limit):
                path = cache_dir / f"pair_{index:04d}.npz"
                if not path.is_file():
                    bundles = []
                    break
                bundles.append(_load_bundle(path))
            if len(bundles) == pair_limit:
                print(f"reusing candidate cache {cache_dir}", flush=True)
                return bundles
    depth_rows = load_stamp_table(dataset / "depth_timestamps.csv")
    depth_cache: dict[str, np.ndarray | None] = {}
    bundles: list[PairBundle] = []
    for index, (left, right) in enumerate(zip(frames[:-1], frames[1:], strict=True)):
        if index >= pair_limit:
            break
        if index % 25 == 0:
            print(f"SIFT candidates {index + 1}/{pair_limit}", flush=True)
        bundle = _compute_bundle(dataset, index, left, right, depth_rows, depth_cache)
        _save_bundle(cache_dir / f"pair_{index:04d}.npz", bundle)
        bundles.append(bundle)
    manifest_path.write_text(
        json.dumps(
            {
                "fingerprint": fingerprint,
                "pair_limit": pair_limit,
                "method": METHOD,
                "selection": "mutual nearest neighbour, Lowe ratio 0.8",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return bundles


def _compute_bundle(
    dataset: Path,
    pair_index: int,
    left: Frame,
    right: Frame,
    depth_rows: list[dict[str, str]],
    depth_cache: dict[str, np.ndarray | None],
) -> PairBundle:
    source_depth = depth_row_for_rgb(depth_rows, left.global_timestamp_ns)
    if source_depth is None:
        empty = np.zeros((COLOR.height, COLOR.width), dtype=np.uint16)
        return PairBundle(
            pair_index,
            left.index,
            right.index,
            left.global_timestamp_ns,
            right.global_timestamp_ns,
            (),
            empty,
            "",
            -1,
            np.zeros((0, 2), dtype=np.float64),
            np.zeros((0, 2), dtype=np.float64),
        )
    depth = _aligned_depth(depth_cache, dataset / "depth" / source_depth[0]["filename"])
    if depth is None:
        empty = np.zeros((COLOR.height, COLOR.width), dtype=np.uint16)
        return PairBundle(
            pair_index,
            left.index,
            right.index,
            left.global_timestamp_ns,
            right.global_timestamp_ns,
            (),
            empty,
            source_depth[0]["filename"],
            int(source_depth[1]),
            np.zeros((0, 2), dtype=np.float64),
            np.zeros((0, 2), dtype=np.float64),
        )
    matched = match_method(
        METHOD,
        read_gray(dataset / "rgb" / left.filename),
        read_gray(dataset / "rgb" / right.filename),
    )
    kept = tuple(select_matches(matched["matches"]).ratio_kept)
    source_xy = np.array([(float(row["x_a"]), float(row["y_a"])) for row in kept], dtype=np.float64)
    target_xy = np.array([(float(row["x_b"]), float(row["y_b"])) for row in kept], dtype=np.float64)
    if len(kept) == 0:
        source_xy = np.zeros((0, 2), dtype=np.float64)
        target_xy = np.zeros((0, 2), dtype=np.float64)
    return PairBundle(
        pair_index,
        left.index,
        right.index,
        left.global_timestamp_ns,
        right.global_timestamp_ns,
        kept,
        depth,
        source_depth[0]["filename"],
        int(source_depth[1]),
        source_xy,
        target_xy,
    )


def _aligned_depth(cache: dict[str, np.ndarray | None], path: Path) -> np.ndarray | None:
    key = str(path)
    if key not in cache:
        raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        cache[key] = None if raw is None else align_depth_to_color(np.asarray(raw))
    return cache[key]


def _save_bundle(path: Path, bundle: PairBundle) -> None:
    np.savez_compressed(
        path,
        pair_index=np.int64(bundle.pair_index),
        frame_a=np.int64(bundle.frame_a),
        frame_b=np.int64(bundle.frame_b),
        t0_ns=np.int64(bundle.t0_ns),
        t1_ns=np.int64(bundle.t1_ns),
        depth_gap_ns=np.int64(bundle.depth_gap_ns),
        depth_mm=bundle.depth_mm,
        source_xy=bundle.source_xy,
        target_xy=bundle.target_xy,
    )
    path.with_suffix(".json").write_text(
        json.dumps(
            {
                "depth_frame": bundle.depth_frame,
                "matches": list(bundle.matches),
            }
        ),
        encoding="utf-8",
    )


def _load_bundle(path: Path) -> PairBundle:
    loaded = np.load(path, allow_pickle=False)
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    return PairBundle(
        int(loaded["pair_index"]),
        int(loaded["frame_a"]),
        int(loaded["frame_b"]),
        int(loaded["t0_ns"]),
        int(loaded["t1_ns"]),
        tuple(meta["matches"]),
        np.asarray(loaded["depth_mm"]),
        str(meta["depth_frame"]),
        int(loaded["depth_gap_ns"]),
        np.asarray(loaded["source_xy"], dtype=np.float64),
        np.asarray(loaded["target_xy"], dtype=np.float64),
    )


def solve_unfiltered(
    bundle: PairBundle,
    camera: np.ndarray,
    seed: int,
    cache_dir: Path,
    force: bool,
) -> SolvedPose:
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"unfiltered_{bundle.pair_index:04d}.json"
    if path.is_file() and not force:
        return _pose_from_json(json.loads(path.read_text(encoding="utf-8")))
    if not bundle.depth_frame:
        pose = SolvedPose(False, "no depth frame near this RGB timestamp", None, None, 0, 0, None)
    elif not bundle.matches:
        pose = SolvedPose(False, "no ratio-tested SIFT matches", None, None, 0, 0, None)
    else:
        pose = _solve_indexes(
            bundle.matches,
            np.arange(len(bundle.matches), dtype=np.int64),
            bundle.depth_mm,
            camera,
            seed,
        )
    path.write_text(json.dumps(_pose_to_json(pose)) + "\n", encoding="utf-8")
    return pose


def _solve_indexes(
    matches: Sequence[MatchPair],
    indexes: np.ndarray,
    depth_mm: np.ndarray,
    camera: np.ndarray,
    seed: int,
) -> SolvedPose:
    chosen = tuple(matches[int(index)] for index in np.asarray(indexes, dtype=np.int64))
    cv2.setRNGSeed(seed)
    estimate = estimate_pose(chosen, depth_mm, camera)
    return _from_estimate(estimate)


def _from_estimate(estimate: PoseEstimate) -> SolvedPose:
    ok = estimate.rotation is not None and estimate.translation is not None
    return SolvedPose(
        ok,
        "" if ok else "PnP failed",
        None if estimate.rotation is None else np.asarray(estimate.rotation, dtype=np.float64),
        None
        if estimate.translation is None
        else np.asarray(estimate.translation, dtype=np.float64).reshape(3),
        int(estimate.with_depth),
        int(estimate.inliers),
        estimate.median_reprojection_px,
    )


def _pose_to_json(pose: SolvedPose) -> dict[str, Any]:
    return {
        "ok": pose.ok,
        "reason": pose.reason,
        "rotation": None if pose.rotation is None else pose.rotation.reshape(9).tolist(),
        "translation": None if pose.translation is None else pose.translation.reshape(3).tolist(),
        "valid_depth": pose.valid_depth,
        "inliers": pose.inliers,
        "median_reprojection_px": pose.median_reprojection_px,
    }


def _pose_from_json(row: dict[str, Any]) -> SolvedPose:
    rotation = row.get("rotation")
    translation = row.get("translation")
    return SolvedPose(
        bool(row["ok"]),
        str(row.get("reason", "")),
        None if rotation in (None, "") else np.asarray(rotation, dtype=np.float64).reshape(3, 3),
        None if translation in (None, "") else np.asarray(translation, dtype=np.float64).reshape(3),
        int(row.get("valid_depth", 0)),
        int(row.get("inliers", 0)),
        None
        if row.get("median_reprojection_px") in (None, "")
        else float(row["median_reprojection_px"]),
    )


def smoke_check(
    bundles: Sequence[PairBundle],
    unfiltered: Sequence[SolvedPose],
    gyro: Sequence[Any],
    accel: Sequence[Any],
    camera: np.ndarray,
    policy: Policy,
    seed: int,
) -> dict[str, Any]:
    innovations: list[np.ndarray] = []
    predecessors: list[np.ndarray] = []
    sources: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    spatial: list[np.ndarray] = []
    deformation: list[np.ndarray] = []
    residual: list[np.ndarray] = []
    scorable: list[np.ndarray] = []
    for bundle in bundles:
        contract = assess_motion(gyro, accel, bundle.t0_ns, bundle.t1_ns)
        cues = match_cues(bundle.matches, bundle.depth_mm, contract.prediction(), camera)
        sources.append(bundle.source_xy.copy())
        targets.append(bundle.target_xy.copy())
        spatial.append(_cue_column(cues, "spatial_cue"))
        deformation.append(_cue_column(cues, "deformation_cue"))
        residual.append(_cue_column(cues, "residual_only"))
        scorable.append(np.asarray([cue.scorable for cue in cues], dtype=bool))
        innovations.append(_cue_column(cues, "innovation_px"))
        if not predecessors:
            predecessors.append(np.full(len(bundle.matches), -1, dtype=np.int64))
        else:
            predecessors.append(link_predecessors(targets[-2], sources[-1], LINK_PX))
    temporal, persistence, _counts = causal_tracks(innovations, predecessors)
    guarded = 0
    fallback = 0
    for index, bundle in enumerate(bundles):
        scores = fuse_scores(
            spatial[index],
            deformation[index],
            temporal[index],
            persistence[index],
            residual[index],
            policy,
        )
        kept = select_kept(scores, scorable[index], policy.threshold, policy.retain)
        result = guarded_solve(
            bundle,
            kept,
            scorable[index],
            unfiltered[index],
            camera,
            seed,
            reuse_unfiltered=True,
        )
        if result.branch == "keep":
            guarded += 1
        elif result.branch == "fallback":
            fallback += 1
    return {
        "pairs": len(bundles),
        "unfiltered_ok": sum(1 for pose in unfiltered if pose.ok),
        "guard_keep": guarded,
        "guard_fallback": fallback,
        "shared_candidates": True,
        "policy_id": policy.policy_id,
    }


def _cue_column(cues: Sequence[Any], field: str) -> np.ndarray:
    values = np.full(len(cues), np.nan, dtype=np.float64)
    for index, cue in enumerate(cues):
        value = getattr(cue, field)
        if value is not None and math.isfinite(float(value)):
            values[index] = float(value)
    return values


def fit_imu_to_unfiltered(
    dataset: Path,
    frames: Sequence[Frame],
    bundles: Sequence[PairBundle],
    unfiltered: Sequence[SolvedPose],
    gyro: Sequence[Any],
    accel: Sequence[Any],
) -> dict[str, Any]:
    g_ts = np.asarray([row["timestamp_ns"] for row in gyro], dtype=float)
    g_w = np.asarray([row["angular_velocity"] for row in gyro], dtype=float)
    a_ts = np.asarray([row["timestamp_ns"] for row in accel], dtype=float)
    a_f = np.asarray([row["linear_acceleration"] for row in accel], dtype=float)
    frame_stamps = np.asarray([frame.global_timestamp_ns for frame in frames], dtype=float)
    visual_fit: list[tuple[int, np.ndarray, np.ndarray]] = []
    for bundle, pose in zip(bundles, unfiltered, strict=True):
        if not pose.ok or pose.rotation is None or pose.translation is None:
            continue
        if not _covers(g_ts, a_ts, bundle.t0_ns, bundle.t1_ns):
            continue
        visual_fit.append(
            (
                bundle.pair_index,
                np.asarray(pose.rotation, dtype=float),
                np.asarray(pose.translation, dtype=float),
            )
        )
    if not visual_fit:
        raise FeatureError(f"{dataset.name} has no unfiltered pose covered by IMU for fitting")
    first_index, first_r, first_t = visual_fit[0]
    duration = (frame_stamps[first_index + 1] - frame_stamps[first_index]) / 1e9
    if duration <= 0:
        raise FeatureError(f"{dataset.name} has a non-positive RGB interval for IMU fit")
    v0_color = camera_center(first_r, first_t) / duration
    guess = initial_guess(
        g_ts,
        g_w,
        a_ts,
        a_f,
        COLOR_TO_IMU[:3, :3] @ v0_color,
        start_ns=float(frame_stamps[0]),
    )
    params = align(g_ts, g_w, a_ts, a_f, frame_stamps, visual_fit, guess)
    integrated = reintegrate(
        g_ts,
        g_w,
        a_ts,
        a_f,
        frame_stamps,
        params.gravity,
        params.accel_bias,
        params.gyro_bias,
        params.initial_velocity,
    )
    steps: list[RelativeStep] = []
    for bundle in bundles:
        covered = _covers(g_ts, a_ts, bundle.t0_ns, bundle.t1_ns)
        if not covered:
            steps.append(
                RelativeStep(
                    bundle.frame_a,
                    bundle.frame_b,
                    bundle.t0_ns,
                    bundle.t1_ns,
                    None,
                    None,
                )
            )
            continue
        rotation, translation = imu_pose_in_color(*integrated[bundle.pair_index])
        steps.append(
            RelativeStep(
                bundle.frame_a,
                bundle.frame_b,
                bundle.t0_ns,
                bundle.t1_ns,
                rotation,
                translation,
            )
        )
    # Verify the fitted visual list matches our unfiltered table entry-wise.
    mismatches = []
    for pair_index, rotation, translation in visual_fit:
        pose = unfiltered[pair_index]
        assert pose.rotation is not None and pose.translation is not None
        if float(np.max(np.abs(pose.rotation - rotation))) > 1e-12:
            mismatches.append(pair_index)
        if float(np.max(np.abs(pose.translation - translation))) > 1e-12:
            mismatches.append(pair_index)
    if mismatches:
        raise FeatureError(f"IMU fit visual poses diverged at pairs {mismatches[:5]}")
    document = {
        "recording": dataset.name,
        "integration": "trapezoid_so3_rest_init",
        "coordinate_frame": "color",
        "extrinsic_applications": 1,
        "visual_source": "unfiltered_sift_rgbd_same_table",
        "filtered_feedback": False,
        "fit_pair_count": len(visual_fit),
        "gravity_imu_m_s2": params.gravity.tolist(),
        "accel_bias_m_s2": params.accel_bias.tolist(),
        "gyro_bias_rad_s": params.gyro_bias.tolist(),
        "initial_velocity_imu_m_s": params.initial_velocity.tolist(),
        "initial_guess": {
            "gravity": guess.gravity.tolist(),
            "accel_bias": guess.accel_bias.tolist(),
            "gyro_bias": guess.gyro_bias.tolist(),
            "initial_velocity": guess.initial_velocity.tolist(),
            "still_start_confirmed": False,
            "note": (
                "initial_guess may use a quietest window when no rest period contains "
                "the start; that is not a known-still label for this walking clip."
            ),
        },
        "note": (
            "IMU is fitted offline to unfiltered SIFT RGB-D; agreement is not "
            "independent accuracy validation."
        ),
    }
    return {"params": params, "steps": steps, "document": document, "guess": guess}


def _covers(gyro_stamps: np.ndarray, accel_stamps: np.ndarray, t0_ns: int, t1_ns: int) -> bool:
    return (
        gyro_stamps.size >= 2
        and accel_stamps.size >= 2
        and float(gyro_stamps[0]) <= t0_ns
        and float(gyro_stamps[-1]) >= t1_ns
        and float(accel_stamps[0]) <= t0_ns
        and float(accel_stamps[-1]) >= t1_ns
    )


def solve_filtered_branch(
    bundles: Sequence[PairBundle],
    unfiltered: Sequence[SolvedPose],
    gyro: Sequence[Any],
    accel: Sequence[Any],
    camera: np.ndarray,
    policy: Policy,
    seed: int,
    cache_dir: Path,
    force: bool,
) -> tuple[list[GuardedSolve], list[dict[str, Any]]]:
    innovations: list[np.ndarray] = []
    predecessors: list[np.ndarray] = []
    sources: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    spatial: list[np.ndarray] = []
    deformation: list[np.ndarray] = []
    residual: list[np.ndarray] = []
    scorable_rows: list[np.ndarray] = []
    cue_meta: list[dict[str, Any]] = []
    for bundle in bundles:
        contract = assess_motion(gyro, accel, bundle.t0_ns, bundle.t1_ns)
        cues = match_cues(bundle.matches, bundle.depth_mm, contract.prediction(), camera)
        sources.append(bundle.source_xy.copy())
        targets.append(bundle.target_xy.copy())
        spatial.append(_cue_column(cues, "spatial_cue"))
        deformation.append(_cue_column(cues, "deformation_cue"))
        residual.append(_cue_column(cues, "residual_only"))
        scorable = np.asarray([cue.scorable for cue in cues], dtype=bool)
        scorable_rows.append(scorable)
        innovations.append(_cue_column(cues, "innovation_px"))
        if not predecessors:
            predecessors.append(np.full(len(bundle.matches), -1, dtype=np.int64))
        else:
            predecessors.append(link_predecessors(targets[-2], sources[-1], LINK_PX))
        cue_meta.append(
            {
                "prior_scoring": contract.scoring,
                "prior_reason": contract.reason,
                "scorable_count": int(np.count_nonzero(scorable)),
                "unscorable_count": int(len(scorable) - np.count_nonzero(scorable)),
            }
        )
    temporal, persistence, _counts = causal_tracks(innovations, predecessors)
    results: list[GuardedSolve] = []
    for index, bundle in enumerate(bundles):
        cache_path = cache_dir / f"filtered_{bundle.pair_index:04d}.json"
        if cache_path.is_file() and not force:
            results.append(_guarded_from_json(json.loads(cache_path.read_text(encoding="utf-8"))))
            continue
        scores = fuse_scores(
            spatial[index],
            deformation[index],
            temporal[index],
            persistence[index],
            residual[index],
            policy,
        )
        kept = select_kept(
            scores,
            scorable_rows[index],
            policy.threshold,
            policy.retain,
        )
        result = guarded_solve(
            bundle,
            kept,
            scorable_rows[index],
            unfiltered[index],
            camera,
            seed,
            reuse_unfiltered=True,
        )
        cache_path.write_text(json.dumps(_guarded_to_json(result)) + "\n", encoding="utf-8")
        results.append(result)
        if index % 25 == 0:
            print(
                f"filtered pose {index + 1}/{len(bundles)} branch={result.branch}",
                flush=True,
            )
    return results, cue_meta


def guarded_solve(
    bundle: PairBundle,
    requested: np.ndarray,
    scorable: np.ndarray,
    unfiltered_pose: SolvedPose,
    camera: np.ndarray,
    seed: int,
    *,
    reuse_unfiltered: bool,
) -> GuardedSolve:
    if not bundle.depth_frame:
        empty = SolvedPose(False, "no depth frame near this RGB timestamp", None, None, 0, 0, None)
        stats = {
            "kept_fraction": 0.0,
            "valid_count": 0.0,
            "coverage": 0.0,
            "scorable_count": 0.0,
            "injected_rejected": 0.0,
            "injected_scorable": 0.0,
        }
        return GuardedSolve(
            empty,
            "failed",
            "valid_count+coverage",
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=np.int64),
            stats,
            stats,
        )
    source = bundle.source_xy
    valid, _depth = depth_valid_mask(source, bundle.depth_mm)
    requested = np.asarray(requested, dtype=np.int64)
    requested_stats = selection_counts(
        requested,
        valid,
        source,
        scorable,
        None,
        COLOR.width,
        COLOR.height,
    )
    fallback = np.arange(len(bundle.matches), dtype=np.int64)
    precheck = guard_trigger(
        int(requested_stats["valid_count"]),
        int(requested_stats["coverage"]),
        True,
        min_valid=MIN_VALID_POINTS,
        min_cells=MIN_GRID_CELLS,
    )
    if precheck != "none":
        pose = (
            unfiltered_pose
            if reuse_unfiltered
            else _solve_indexes(bundle.matches, fallback, bundle.depth_mm, camera, seed)
        )
        used_stats = selection_counts(
            fallback, valid, source, scorable, None, COLOR.width, COLOR.height
        )
        branch, trigger, _chosen = resolve_guard(
            uses_guard=True,
            reference=False,
            requested_valid=int(requested_stats["valid_count"]),
            requested_coverage=int(requested_stats["coverage"]),
            requested_solver_ok=None,
            fallback_solver_ok=pose.ok,
            min_valid=MIN_VALID_POINTS,
            min_cells=MIN_GRID_CELLS,
        )
        return GuardedSolve(pose, branch, trigger, requested, fallback, requested_stats, used_stats)
    pose = _solve_indexes(bundle.matches, requested, bundle.depth_mm, camera, seed)
    if pose.ok:
        return GuardedSolve(
            pose,
            "keep",
            "none",
            requested,
            requested,
            requested_stats,
            requested_stats,
        )
    fallback_pose = (
        unfiltered_pose
        if reuse_unfiltered
        else _solve_indexes(bundle.matches, fallback, bundle.depth_mm, camera, seed)
    )
    used_stats = selection_counts(
        fallback, valid, source, scorable, None, COLOR.width, COLOR.height
    )
    branch, trigger, _chosen = resolve_guard(
        uses_guard=True,
        reference=False,
        requested_valid=int(requested_stats["valid_count"]),
        requested_coverage=int(requested_stats["coverage"]),
        requested_solver_ok=False,
        fallback_solver_ok=fallback_pose.ok,
        min_valid=MIN_VALID_POINTS,
        min_cells=MIN_GRID_CELLS,
    )
    return GuardedSolve(
        fallback_pose,
        branch,
        trigger,
        requested,
        fallback,
        requested_stats,
        used_stats,
    )


def _guarded_to_json(result: GuardedSolve) -> dict[str, Any]:
    return {
        "pose": _pose_to_json(result.pose),
        "branch": result.branch,
        "trigger": result.trigger,
        "requested": result.requested.astype(int).tolist(),
        "used": result.used.astype(int).tolist(),
        "requested_stats": result.requested_stats,
        "used_stats": result.used_stats,
    }


def _guarded_from_json(row: dict[str, Any]) -> GuardedSolve:
    return GuardedSolve(
        _pose_from_json(row["pose"]),
        str(row["branch"]),
        str(row["trigger"]),
        np.asarray(row["requested"], dtype=np.int64),
        np.asarray(row["used"], dtype=np.int64),
        {key: float(value) for key, value in row["requested_stats"].items()},
        {key: float(value) for key, value in row["used_stats"].items()},
    )


def build_world_trajectories(
    frames: Sequence[Frame],
    unfiltered_steps: Sequence[RelativeStep],
    filtered_steps: Sequence[RelativeStep],
    imu_steps: Sequence[RelativeStep],
    dataset: Path,
    params: AlignParams,
    *,
    absolute_unfiltered: Sequence[RelativeStep],
    wind_segments: list[tuple[int, int]] | None = None,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    anchor_index = common_anchor_index(unfiltered_steps, filtered_steps, imu_steps)
    if anchor_index is None:
        raise FeatureError(
            "no common adjacent pair where unfiltered, filtered, and IMU all succeed"
        )
    anchor_frame = unfiltered_steps[anchor_index].frame_a
    by_index = {frame.index: frame for frame in frames}
    chains = {
        "unfiltered": chain_poses(unfiltered_steps[anchor_index:]),
        "filtered": chain_poses(filtered_steps[anchor_index:]),
        "imu": chain_poses(imu_steps[anchor_index:]),
    }
    for name, poses in chains.items():
        if len(poses) < 2:
            raise FeatureError(f"{name} chain from anchor frame {anchor_frame} is empty")
    common_frames = set(pose.frame for pose in chains["unfiltered"])
    for poses in chains.values():
        common_frames &= {pose.frame for pose in poses}
    common_support = sorted(common_frames)
    down_transport = rotation_to_frame(absolute_unfiltered, anchor_frame)
    world_meta = choose_world_frame(
        dataset,
        by_index[anchor_frame],
        params,
        down_transport=down_transport,
    )
    trajectories: dict[str, list[dict[str, Any]]] = {}
    for name, poses in chains.items():
        origin = poses[0].center_m.copy()
        recentered = [pose.center_m - origin for pose in poses]
        if world_meta["frame"] == "gravity":
            rotated = apply_world_rotation(recentered, np.asarray(world_meta["R_WC"]))
            before = adjacent_distances(recentered)
            after = adjacent_distances(rotated)
            if before.size and float(np.max(np.abs(before - after))) > 1e-9:
                raise FeatureError("world rotation changed path lengths")
            points = rotated
        else:
            points = recentered
        rows = []
        for pose, point in zip(poses, points, strict=True):
            rows.append(
                {
                    "source": name,
                    "frame": pose.frame,
                    "timestamp_ns": pose.timestamp_ns,
                    "world_x_m": float(point[0]),
                    "world_y_m": float(point[1]),
                    "world_z_m": float(point[2]),
                    "camera_x_m": float((pose.center_m - origin)[0]),
                    "camera_y_m": float((pose.center_m - origin)[1]),
                    "camera_z_m": float((pose.center_m - origin)[2]),
                    "in_common_support": pose.frame in common_frames,
                    "in_wind_segment": _frame_in_segments(int(pose.frame), wind_segments or []),
                }
            )
        trajectories[name] = rows
    world_meta["anchor_frame"] = anchor_frame
    world_meta["anchor_pair_index"] = anchor_index
    world_meta["common_support_frames"] = common_support
    world_meta["last_frames"] = {name: rows[-1]["frame"] for name, rows in trajectories.items()}
    # Proper rotation check on chained relative poses.
    # IMU trapezoid integration leaves ~1e-7 orthogonality residual; 1e-6 still
    # rejects broken matrices while accepting that strapdown noise.
    for name, steps in (
        ("unfiltered", unfiltered_steps),
        ("filtered", filtered_steps),
        ("imu", imu_steps),
    ):
        for step in steps[anchor_index:]:
            if step.rotation is None:
                break
            if not rotation_is_proper(step.rotation, atol=1e-6):
                matrix = np.asarray(step.rotation, dtype=np.float64)
                residual = float(np.max(np.abs(matrix @ matrix.T - np.eye(3))))
                det = float(np.linalg.det(matrix))
                raise FeatureError(
                    f"{name} has a non-proper rotation at frame {step.frame_a} "
                    f"(orthogonality residual {residual:.3e}, det {det:.8f})"
                )
    return trajectories, world_meta


def common_anchor_index(
    unfiltered_steps: Sequence[RelativeStep],
    filtered_steps: Sequence[RelativeStep],
    imu_steps: Sequence[RelativeStep],
) -> int | None:
    for index, (left, mid, right) in enumerate(
        zip(unfiltered_steps, filtered_steps, imu_steps, strict=True)
    ):
        if (
            left.rotation is not None
            and left.translation is not None
            and mid.rotation is not None
            and mid.translation is not None
            and right.rotation is not None
            and right.translation is not None
        ):
            return index
    return None


def rotation_to_frame(
    steps: Sequence[RelativeStep],
    target_frame: int,
) -> np.ndarray | None:
    """Camera rotation taking start-frame vectors into ``target_frame``, or None."""
    if not steps:
        return None
    if steps[0].frame_a == target_frame:
        return np.eye(3, dtype=np.float64)
    rotation = np.eye(3, dtype=np.float64)
    translation = np.zeros(3, dtype=np.float64)
    current = steps[0].frame_a
    for step in steps:
        if step.frame_a != current:
            return None
        if step.rotation is None or step.translation is None:
            return None
        rotation, translation = compose_pose(step.rotation, step.translation, rotation, translation)
        current = step.frame_b
        if current == target_frame:
            return rotation
    return None


def choose_world_frame(
    dataset: Path,
    anchor: Frame,
    params: AlignParams,
    *,
    down_transport: np.ndarray | None,
) -> dict[str, Any]:
    gyro = load_imu_csv(dataset / "gyro.csv", "gyro")
    accel = load_imu_csv(dataset / "accel.csv", "accel")
    g_ts = np.asarray([row["timestamp_ns"] for row in gyro], dtype=np.int64)
    g_w = np.asarray([row["angular_velocity"] for row in gyro], dtype=np.float64)
    a_ts = np.asarray([row["timestamp_ns"] for row in accel], dtype=np.int64)
    a_f = np.asarray([row["linear_acceleration"] for row in accel], dtype=np.float64)
    periods = rest_periods(g_ts, g_w, a_ts, a_f)
    selected = next(
        (
            period
            for period in periods
            if period.start_ns <= anchor.global_timestamp_ns <= period.end_ns
        ),
        None,
    )
    if selected is not None:
        mask = (a_ts >= selected.start_ns) & (a_ts <= selected.end_ns)
        mean_force = a_f[mask].mean(axis=0)
        down_imu = -unit_vector(mean_force)
        down_color = unit_vector(np.asarray(IMU_TO_COLOR, dtype=np.float64)[:3, :3] @ down_imu)
        rotation, yaw_source = world_rotation_from_down(down_color)
        return {
            "frame": "gravity",
            "gravity_source": "imu_rest_period",
            "depends_on_rgbd": False,
            "down_color": down_color.tolist(),
            "R_WC": rotation.tolist(),
            "yaw_source": yaw_source,
            "rest_period_ns": [int(selected.start_ns), int(selected.end_ns)],
            "note": "Physical down from a rest period that contains the anchor.",
        }
    try:
        down_imu = unit_vector(np.asarray(params.gravity, dtype=np.float64))
        down_at_start = unit_vector(np.asarray(IMU_TO_COLOR, dtype=np.float64)[:3, :3] @ down_imu)
        transported = down_transport is not None
        if down_transport is None:
            down_color = down_at_start
        else:
            down_color = unit_vector(down_transport @ down_at_start)
        rotation, yaw_source = world_rotation_from_down(down_color)
        if not rotation_is_proper(rotation):
            raise ValueError("fitted gravity produced a non-proper world rotation")
        return {
            "frame": "gravity",
            "gravity_source": "rgbd_fitted_imu",
            "depends_on_rgbd": True,
            "down_color": down_color.tolist(),
            "R_WC": rotation.tolist(),
            "yaw_source": yaw_source,
            "gravity_transported_to_anchor": transported,
            "note": (
                "No rest period contains the anchor. World Z uses offline-fit gravity "
                "in the anchor camera. depends_on_rgbd=true."
                + (
                    ""
                    if transported
                    else " Contiguous unfiltered transport to the anchor was unavailable, "
                    "so the start-camera down direction is used without further rotation."
                )
            ),
        }
    except ValueError as error:
        return {
            "frame": "camera",
            "gravity_source": "unavailable",
            "depends_on_rgbd": False,
            "world_frame_unavailable": True,
            "reason": str(error),
            "note": "Plotting in the anchor camera frame without gravity alignment.",
        }


def write_pair_table(
    path: Path,
    recording: str,
    bundles: Sequence[PairBundle],
    unfiltered: Sequence[SolvedPose],
    filtered: Sequence[GuardedSolve],
    imu_steps: Sequence[RelativeStep],
    cue_rows: Sequence[dict[str, Any]],
) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=PAIR_FIELDS)
        writer.writeheader()
        for bundle, left, right, imu, cues in zip(
            bundles, unfiltered, filtered, imu_steps, cue_rows, strict=True
        ):
            row = {name: "" for name in PAIR_FIELDS}
            row.update(
                {
                    "recording": recording,
                    "pair_index": str(bundle.pair_index),
                    "frame_a": str(bundle.frame_a),
                    "frame_b": str(bundle.frame_b),
                    "t0_ns": str(bundle.t0_ns),
                    "t1_ns": str(bundle.t1_ns),
                    "candidate_count": str(len(bundle.matches)),
                    "unfiltered_status": "ok" if left.ok else "failed",
                    "unfiltered_reason": left.reason,
                    "unfiltered_valid_depth": str(left.valid_depth),
                    "unfiltered_inliers": str(left.inliers),
                    "unfiltered_median_reprojection_px": _num(left.median_reprojection_px),
                    "imu_status": "ok" if imu.rotation is not None else "unavailable",
                    "imu_reason": ""
                    if imu.rotation is not None
                    else "gyro.csv and accel.csv do not both cover this RGB interval",
                    "filtered_status": "ok" if right.pose.ok else "failed",
                    "filtered_reason": right.pose.reason,
                    "filtered_branch": right.branch,
                    "filtered_trigger": right.trigger,
                    "requested_count": str(len(right.requested)),
                    "used_count": str(len(right.used)),
                    "requested_kept_fraction": f"{right.requested_stats['kept_fraction']:.6f}",
                    "used_kept_fraction": f"{right.used_stats['kept_fraction']:.6f}",
                    "requested_valid_count": str(int(right.requested_stats["valid_count"])),
                    "used_valid_count": str(int(right.used_stats["valid_count"])),
                    "requested_coverage": str(int(right.requested_stats["coverage"])),
                    "used_coverage": str(int(right.used_stats["coverage"])),
                    "scorable_count": str(cues["scorable_count"]),
                    "unscorable_count": str(cues["unscorable_count"]),
                    "prior_scoring": str(cues["prior_scoring"]),
                    "prior_reason": str(cues["prior_reason"]),
                    "filtered_valid_depth": str(right.pose.valid_depth),
                    "filtered_inliers": str(right.pose.inliers),
                    "filtered_median_reprojection_px": _num(right.pose.median_reprojection_px),
                }
            )
            _store_pose(row, "unfiltered", left.rotation, left.translation)
            _store_pose(row, "imu", imu.rotation, imu.translation)
            _store_pose(row, "filtered", right.pose.rotation, right.pose.translation)
            writer.writerow(row)


def write_trajectory_table(path: Path, trajectories: dict[str, list[dict[str, Any]]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=TRAJECTORY_FIELDS)
        writer.writeheader()
        for name in ("unfiltered", "filtered", "imu"):
            for row in trajectories[name]:
                writer.writerow(
                    {
                        key: (
                            str(row[key]).lower()
                            if isinstance(row[key], bool)
                            else row[key]
                            if not isinstance(row[key], float)
                            else f"{row[key]:.9f}"
                        )
                        for key in TRAJECTORY_FIELDS
                    }
                )


def write_diagnostics(
    path: Path,
    bundles: Sequence[PairBundle],
    filtered: Sequence[GuardedSolve],
    cue_rows: Sequence[dict[str, Any]],
    wind_segments: list[tuple[int, int]] | None = None,
) -> None:
    fields = (
        "pair_index",
        "frame_a",
        "frame_b",
        "requested_kept_fraction",
        "used_kept_fraction",
        "branch",
        "trigger",
        "requested_valid_count",
        "used_valid_count",
        "requested_coverage",
        "used_coverage",
        "scorable_count",
        "unscorable_count",
        "in_wind_segment",
    )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for bundle, result, cues in zip(bundles, filtered, cue_rows, strict=True):
            writer.writerow(
                {
                    "pair_index": bundle.pair_index,
                    "frame_a": bundle.frame_a,
                    "frame_b": bundle.frame_b,
                    "requested_kept_fraction": f"{result.requested_stats['kept_fraction']:.6f}",
                    "used_kept_fraction": f"{result.used_stats['kept_fraction']:.6f}",
                    "branch": result.branch,
                    "trigger": result.trigger,
                    "requested_valid_count": int(result.requested_stats["valid_count"]),
                    "used_valid_count": int(result.used_stats["valid_count"]),
                    "requested_coverage": int(result.requested_stats["coverage"]),
                    "used_coverage": int(result.used_stats["coverage"]),
                    "scorable_count": cues["scorable_count"],
                    "unscorable_count": cues["unscorable_count"],
                    "in_wind_segment": str(
                        _frame_in_segments(int(bundle.frame_a), wind_segments or [])
                    ).lower(),
                }
            )


def write_summary(
    destination: Path,
    manifest: dict[str, Any],
    bundles: Sequence[PairBundle],
    unfiltered: Sequence[SolvedPose],
    filtered: Sequence[GuardedSolve],
    trajectories: dict[str, list[dict[str, Any]]],
    world_meta: dict[str, Any],
    fit: dict[str, Any],
) -> str:
    keep = sum(1 for row in filtered if row.branch == "keep")
    fallback = sum(1 for row in filtered if row.branch == "fallback")
    failed = sum(1 for row in filtered if row.branch == "failed")
    unfiltered_ok = sum(1 for pose in unfiltered if pose.ok)
    requested_keep = [
        float(row.requested_stats["kept_fraction"])
        for row in filtered
        if row.requested_stats["kept_fraction"] > 0
    ]
    lines = [
        f"# Real wind comparison: {manifest['recording']}",
        "",
        f"- run_id: `{manifest['run_id']}`",
        f"- frames: {manifest['frame_count']} (pairs {manifest['pair_count']})",
        f"- policy: `{manifest['policy']['policy_id']}` with guard "
        f"(threshold={manifest['policy']['threshold']}, retain={manifest['policy']['retain']})",
        f"- prior: `{manifest['prior_source']}` (not the fitted IMU)",
        f"- unfiltered ok pairs: {unfiltered_ok}/{len(bundles)}",
        f"- filtered branches: keep={keep}, fallback={fallback}, failed={failed}",
        (
            f"- mean requested keep fraction: "
            f"{(sum(requested_keep) / len(requested_keep) if requested_keep else float('nan')):.4f}"
        ),
        "- published world frame: grassvio-world-frame-v1 "
        f"(gravity_source={world_meta.get('gravity_source')}, "
        f"depends_on_rgbd={world_meta.get('depends_on_rgbd')})",
        f"- common support frames: {world_meta.get('common_support_frames', [None])[0]}"
        f"..{world_meta.get('common_support_frames', [None])[-1]} "
        f"({len(world_meta.get('common_support_frames', []))} frames)",
        f"- last frames: {world_meta.get('last_frames')}",
        f"- fit pairs: {fit['document']['fit_pair_count']}",
        "",
        manifest["note"],
        "",
        "No ground-truth trajectory. Endpoint distance is descriptive only.",
    ]
    text = "\n".join(lines) + "\n"
    (destination / "summary.md").write_text(text, encoding="utf-8")
    return text


def _frame_in_segments(frame: int, segments: list[tuple[int, int]]) -> bool:
    return any(start <= frame <= end for start, end in segments)


def _store_pose(
    row: dict[str, str],
    prefix: str,
    rotation: np.ndarray | None,
    translation: np.ndarray | None,
) -> None:
    if rotation is None or translation is None:
        return
    for r in range(3):
        for c in range(3):
            row[f"{prefix}_r{r}{c}"] = f"{float(rotation[r, c]):.12f}"
    row[f"{prefix}_tx"] = f"{float(translation[0]):.12f}"
    row[f"{prefix}_ty"] = f"{float(translation[1]):.12f}"
    row[f"{prefix}_tz"] = f"{float(translation[2]):.12f}"


def _num(value: float | None) -> str:
    if value is None:
        return ""
    return f"{float(value):.6f}"


if __name__ == "__main__":
    raise SystemExit(main())
