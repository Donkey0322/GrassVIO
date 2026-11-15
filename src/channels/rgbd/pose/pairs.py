"""Per-pair RGB-D pose from timestamped depth, one color alignment, and PnP.

The depth partner is the nearest depth frame in ``global_timestamp_ns``.
That depth image is aligned onto the color camera once. Matches are mutual
nearest neighbours that pass Lowe's ratio test. Pose is EPnP-RANSAC at the
shared 2 px threshold, then iterative refinement. Nothing here resamples IMU.
"""

# OpenCV image reads are partially unknown.
# pyright: reportUnknownMemberType=false

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from channels.calibration import COLOR
from channels.rgbd.method.errors import FeatureError
from channels.rgbd.method.registry import METHOD_NAMES, match_method
from channels.rgbd.method.selection import select_matches
from channels.rgbd.method.types import MatchPair
from channels.rgbd.pose.depth_alignment import align_depth_to_color
from channels.rgbd.pose.pnp import (
    RANSAC_PX,
    PoseEstimate,
    estimate_pose,
    format_float64,
    rotation_angle_deg,
)
from channels.rgbd.trajectory.odometry import camera_center, read_frames
from extract.frames import Frame, read_gray
from extract.timestamps import depth_row_for_rgb, load_stamp_table

PAIR_FIELDS = (
    "method",
    "pair_index",
    "source_frame",
    "target_frame",
    "t0_ns",
    "t1_ns",
    "status",
    "matches",
    "with_depth",
    "inliers",
    "inlier_ratio",
    "median_reprojection_px",
    "median_depth_check_m",
    "depth_check_count",
    "depth_frame",
    "depth_gap_ns",
    *(f"r{row}{column}" for row in range(3) for column in range(3)),
    "t_x",
    "t_y",
    "t_z",
    "center_x_m",
    "center_y_m",
    "center_z_m",
    "center_distance_m",
    "rotation_deg",
    "ransac_px",
)

MATCH_FIELDS = (
    "method",
    "pair_index",
    "source_frame",
    "target_frame",
    "x_a",
    "y_a",
    "x_b",
    "y_b",
    "inlier",
    "image_a",
    "image_b",
)


@dataclass(frozen=True)
class PairPose:
    method: str
    source: Frame
    target: Frame
    status: str
    estimate: PoseEstimate
    depth_frame: str
    depth_gap_ns: str
    matches: tuple[MatchPair, ...]


def pose_match_list(
    matches: tuple[MatchPair, ...],
    depth_mm: np.ndarray,
    ransac_px: float = RANSAC_PX,
    depth1_mm: np.ndarray | None = None,
) -> PoseEstimate:
    """Pose matches whose depth is already aligned onto the color image."""
    return estimate_pose(
        matches,
        depth_mm,
        COLOR.matrix(),
        depth1_mm,
        ransac_px=ransac_px,
    )


def pose_frames(
    method: str,
    gray_a: np.ndarray,
    gray_b: np.ndarray,
    depth_mm: np.ndarray,
    *,
    depth1_mm: np.ndarray | None = None,
    ransac_px: float = RANSAC_PX,
) -> tuple[tuple[MatchPair, ...], PoseEstimate]:
    """Ratio-tested matches and their RGB-D pose. ``method`` is a registered name."""
    if method not in METHOD_NAMES:
        known = ", ".join(METHOD_NAMES)
        raise FeatureError(f"unknown method {method!r}. Available: {known}")
    matched = match_method(method, gray_a, gray_b)
    kept = tuple(select_matches(matched["matches"]).ratio_kept)
    return kept, pose_match_list(kept, depth_mm, ransac_px, depth1_mm)


def pose_recording(
    dataset: Path,
    output: Path,
    *,
    method: str = "sift",
    start_frame: int | None = None,
    end_frame: int | None = None,
    ransac_px: float = RANSAC_PX,
) -> Path:
    """Write ``pairs.csv`` and ``matches.csv`` for adjacent frames in the inclusive range.

    The default method is SIFT, the same baseline the loop and wind trajectories use.
    ``ransac_px`` stays 2 unless the caller overrides it.
    """
    methods = METHOD_NAMES if method == "all" else (method,)
    unknown = [name for name in methods if name not in METHOD_NAMES]
    if unknown:
        raise FeatureError(f"unknown method {unknown[0]!r}. Available: {', '.join(METHOD_NAMES)}")
    frames = _selected_frames(dataset, start_frame, end_frame)
    if len(frames) < 2:
        raise FeatureError(f"{dataset} needs at least two RGB frames in the requested range")
    depth_rows = load_stamp_table(dataset / "depth_timestamps.csv")
    cache: dict[str, np.ndarray | None] = {}
    posed: list[PairPose] = []
    for name in methods:
        for left, right in zip(frames, frames[1:], strict=False):
            posed.append(_one_pair(dataset, name, left, right, depth_rows, cache, ransac_px))
    output.mkdir(parents=True, exist_ok=True)
    pairs_path = output / "pairs.csv"
    with pairs_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=PAIR_FIELDS)
        writer.writeheader()
        for pose in posed:
            writer.writerow(_pair_row(pose, ransac_px))
    matches_path = output / "matches.csv"
    with matches_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(MATCH_FIELDS)
        for pose in posed:
            for row in _match_rows(dataset, pose):
                writer.writerow([row[name] for name in MATCH_FIELDS])
    settings = {
        "dataset": str(dataset.resolve()),
        "method": method,
        "ransac_px": ransac_px,
        "start_frame": frames[0].index,
        "end_frame": frames[-1].index,
        "depth": "nearest global_timestamp_ns, aligned onto the color camera once",
        "selection": "mutual nearest neighbour, Lowe ratio 0.8",
        "solver": "EPnP-RANSAC then iterative refinement",
        "pose": "P_target = R @ P_source + t, meters. center is the source-frame camera origin.",
    }
    (output / "pose_settings.json").write_text(
        json.dumps(settings, indent=2) + "\n", encoding="utf-8"
    )
    print(f"frames: {frames[0].index}-{frames[-1].index}")
    print(f"pairs: {pairs_path}")
    print(f"matches: {matches_path}")
    return pairs_path


def _selected_frames(dataset: Path, start: int | None, end: int | None) -> tuple[Frame, ...]:
    frames = read_frames(dataset / "rgb_timestamps.csv")
    if not frames:
        raise FeatureError(f"{dataset} has no RGB frames")
    first = frames[0].index if start is None else start
    last = frames[-1].index if end is None else end
    if first > last:
        raise FeatureError(f"frame range {first}-{last} is empty")
    selected = tuple(frame for frame in frames if first <= frame.index <= last)
    expected = list(range(first, last + 1))
    found = [frame.index for frame in selected]
    if found != expected:
        missing = [index for index in expected if index not in found]
        raise FeatureError(
            f"{dataset.name} is missing RGB frame {missing[0]} in {first}-{last}. "
            "Frame numbers are the original recording indices."
        )
    return selected


def _aligned(cache: dict[str, np.ndarray | None], path: Path) -> np.ndarray | None:
    key = str(path)
    if key not in cache:
        raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        cache[key] = None if raw is None else align_depth_to_color(np.asarray(raw))
    return cache[key]


def _one_pair(
    dataset: Path,
    method: str,
    left: Frame,
    right: Frame,
    depth_rows: list[dict[str, str]],
    cache: dict[str, np.ndarray | None],
    ransac_px: float,
) -> PairPose:
    empty = PoseEstimate(0, 0, 0, None, None, None, None)
    source_depth = depth_row_for_rgb(depth_rows, left.global_timestamp_ns)
    if source_depth is None:
        return PairPose(method, left, right, "depth_gap", empty, "", "", ())
    depth = _aligned(cache, dataset / "depth" / source_depth[0]["filename"])
    if depth is None:
        return PairPose(
            method, left, right, "missing_depth", empty, source_depth[0]["filename"], "", ()
        )
    target_depth = depth_row_for_rgb(depth_rows, right.global_timestamp_ns)
    depth1 = None
    if target_depth is not None:
        depth1 = _aligned(cache, dataset / "depth" / target_depth[0]["filename"])
    kept, estimate = pose_frames(
        method,
        read_gray(dataset / "rgb" / left.filename),
        read_gray(dataset / "rgb" / right.filename),
        depth,
        depth1_mm=depth1,
        ransac_px=ransac_px,
    )
    status = "success" if estimate.rotation is not None else "pose_failed"
    return PairPose(
        method,
        left,
        right,
        status,
        estimate,
        source_depth[0]["filename"],
        str(source_depth[1]),
        kept,
    )


def adjacent_pose(
    dataset: Path,
    method: str,
    left: Frame,
    right: Frame,
    depth_rows: list[dict[str, str]],
    cache: dict[str, np.ndarray | None],
    ransac_px: float = RANSAC_PX,
) -> PairPose:
    """One RGB-D pose. Depth is the nearest timestamp, aligned onto color once."""
    return _one_pair(dataset, method, left, right, depth_rows, cache, ransac_px)


def _num(value: float | None, digits: int) -> str:
    if value is None:
        return ""
    return f"{value:.{digits}f}"


def _pair_row(pose: PairPose, ransac_px: float) -> dict[str, str]:
    estimate = pose.estimate
    rotation = estimate.rotation
    translation = estimate.translation
    row = {name: "" for name in PAIR_FIELDS}
    row["method"] = pose.method
    row.update(
        {
            "pair_index": str(pose.source.index),
            "source_frame": str(pose.source.index),
            "target_frame": str(pose.target.index),
            "t0_ns": str(pose.source.global_timestamp_ns),
            "t1_ns": str(pose.target.global_timestamp_ns),
            "status": pose.status,
            "matches": str(estimate.matches),
            "with_depth": str(estimate.with_depth),
            "inliers": str(estimate.inliers),
            "depth_frame": pose.depth_frame,
            "depth_gap_ns": pose.depth_gap_ns,
            "ransac_px": f"{ransac_px:g}",
            "median_reprojection_px": _num(estimate.median_reprojection_px, 6),
            "median_depth_check_m": _num(estimate.median_depth_check_m, 6),
            "depth_check_count": (
                "" if estimate.depth_check_count is None else str(estimate.depth_check_count)
            ),
        }
    )
    if estimate.with_depth:
        row["inlier_ratio"] = f"{estimate.inliers / estimate.with_depth:.6f}"
    if rotation is not None and translation is not None:
        for r in range(3):
            for c in range(3):
                row[f"r{r}{c}"] = format_float64(float(rotation[r, c]))
        row["t_x"] = format_float64(float(translation[0]))
        row["t_y"] = format_float64(float(translation[1]))
        row["t_z"] = format_float64(float(translation[2]))
        center = camera_center(rotation, translation)
        row["center_x_m"] = format_float64(float(center[0]))
        row["center_y_m"] = format_float64(float(center[1]))
        row["center_z_m"] = format_float64(float(center[2]))
        row["center_distance_m"] = format_float64(float(np.linalg.norm(center)))
        row["rotation_deg"] = f"{rotation_angle_deg(rotation):.6f}"
    return row


def _match_rows(dataset: Path, pose: PairPose) -> list[dict[str, str]]:
    inliers = set(pose.estimate.inlier_indices)
    image_a = str((dataset / "rgb" / pose.source.filename).resolve())
    image_b = str((dataset / "rgb" / pose.target.filename).resolve())
    rows: list[dict[str, str]] = []
    for index, match in enumerate(pose.matches):
        rows.append(
            {
                "method": pose.method,
                "pair_index": str(pose.source.index),
                "source_frame": str(pose.source.index),
                "target_frame": str(pose.target.index),
                "x_a": f"{match['x_a']:.3f}",
                "y_a": f"{match['y_a']:.3f}",
                "x_b": f"{match['x_b']:.3f}",
                "y_b": f"{match['y_b']:.3f}",
                "inlier": "1" if index in inliers else "0",
                "image_a": image_a,
                "image_b": image_b,
            }
        )
    return rows


def main(argv: list[str] | None = None) -> int:
    from extract.recording import REPO, extract_ids, selected_extracts

    parser = argparse.ArgumentParser(
        description=(
            "Estimate one RGB-D pose per adjacent frame. Depth is the nearest timestamp, "
            "aligned onto RGB once. Matches pass Lowe's ratio test. "
            f"PnP-RANSAC uses {RANSAC_PX:g} px unless --ransac-px is set."
        )
    )
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--bag", action="append", default=None)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--input", type=Path, default=None, help="One extracted recording.")
    parser.add_argument("--source", type=Path, default=REPO / "out" / "extract")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--method", default="sift", help="Descriptor name, or all. Default: sift.")
    parser.add_argument("--start-frame", type=int, default=None)
    parser.add_argument("--end-frame", type=int, default=None)
    parser.add_argument("--ransac-px", type=float, default=RANSAC_PX)
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    if args.list:
        found = extract_ids(args.source)
        if not found:
            print(f"No extracts in {args.source}")
        for name in found:
            print(name)
        return 0
    if args.method != "all" and args.method not in METHOD_NAMES:
        print(
            f"error: unknown method {args.method!r}. Available: {', '.join(METHOD_NAMES)}, all",
            file=sys.stderr,
        )
        return 2
    if (args.start_frame is None) != (args.end_frame is None):
        print("error: Pass both --start-frame and --end-frame, or neither.", file=sys.stderr)
        return 2
    try:
        datasets = selected_extracts(args.input, args.bag, args.all, args.source)
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if not datasets:
        print(
            "No recording selected. Use --list, --bag ID, --all, or --input DIR.",
            file=sys.stderr,
        )
        return 2
    for dataset in datasets:
        output = args.out or (REPO / "out" / "analysis" / "rgbd" / "pose" / dataset.name)
        if len(datasets) > 1 and args.out is not None:
            output = args.out / dataset.name
        try:
            pose_recording(
                dataset,
                output,
                method=str(args.method),
                start_frame=args.start_frame,
                end_frame=args.end_frame,
                ransac_px=float(args.ransac_px),
            )
        except FeatureError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
    return 0
