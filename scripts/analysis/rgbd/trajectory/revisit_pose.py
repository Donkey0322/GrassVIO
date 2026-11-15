"""Check one non-adjacent RGB-D frame pair from a recording.

The result is a geometric verification, not a loop-closure decision. Human
scene labels stay outside this module.
"""

# OpenCV image reads and drawing are not fully typed.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false, reportCallIssue=false
# pyright: reportArgumentType=false

from __future__ import annotations

import argparse
import csv
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from channels.calibration import COLOR
from channels.rgbd.method.errors import FeatureError
from channels.rgbd.method.registry import match_method
from channels.rgbd.method.selection import select_matches
from channels.rgbd.method.types import MatchPair
from channels.rgbd.pose.depth_alignment import depth_meters_on_color
from channels.rgbd.pose.pnp import (
    DEPTH_UNIT_M,
    MIN_DEPTH_M,
    MIN_POINTS,
    RANSAC_PX,
    bilinear_depth,
    estimate_pose,
    format_float64,
    rotation_angle_deg,
)
from channels.rgbd.reliability.recording import MAX_DEPTH_GAP_NS, nearest_stamp
from channels.rgbd.trajectory.odometry import (
    REASON_DEPTH_POINTS,
    REASON_IMAGE,
    REASON_MATCHES,
    REASON_POSE,
    DepthMatch,
    camera_center,
    failure_reason,
    pair_depth,
    read_frames,
    recorded_depth_units,
)
from extract.frames import Frame

REASON_SAME = "same_frame"
REASON_MISSING = "missing_frame"
REASON_SOURCE_DEPTH_GAP = "source_depth_time_gap"
REASON_TARGET_DEPTH_GAP = "target_depth_time_gap"
REASON_SOURCE_DEPTH_IMAGE = "source_depth_image_missing"
REASON_TARGET_DEPTH_IMAGE = "target_depth_image_missing"
DEPTH_OK = "ok"
SPREAD_FRACTION = 0.25
METHOD = "sift"
RATIO = 0.8

_REASONS: dict[str, str] = {
    REASON_SAME: "The source frame and the target frame are the same RGB index",
    REASON_MISSING: "The RGB index is not in this recording's RGB timestamp table",
    REASON_IMAGE: "The timestamp table lists this frame, but the image cannot be read",
    REASON_SOURCE_DEPTH_GAP: (
        "The source depth timestamp and color timestamp differ by more than 40 ms"
    ),
    REASON_TARGET_DEPTH_GAP: (
        "The target depth timestamp and color timestamp differ by more than 40 ms"
    ),
    REASON_SOURCE_DEPTH_IMAGE: (
        "The source depth timestamp matches, but the depth image cannot be read"
    ),
    REASON_TARGET_DEPTH_IMAGE: (
        "The target depth timestamp matches, but the depth image cannot be read"
    ),
    REASON_MATCHES: "Fewer than 6 matches remain after Lowe ratio 0.8, so PnP did not run",
    REASON_DEPTH_POINTS: "Fewer than 6 matches have valid source depth, so PnP did not run",
    REASON_POSE: "PnP-RANSAC did not return a pose",
}


@dataclass(frozen=True)
class MatchSpread:
    """Axis-aligned box of the ratio-filtered matches on one image."""

    count: int
    x_min: float
    y_min: float
    x_max: float
    y_max: float
    width_fraction: float
    height_fraction: float


@dataclass(frozen=True)
class PairGeometry:
    """SIFT and RGB-D pose for one pair. Angles are degrees and lengths are meters."""

    sift_points_a: int | None
    sift_points_b: int | None
    ratio_matches: int
    with_depth: int
    inliers: int
    inlier_ratio: float | None
    reprojection_px: float | None
    depth_check_count: int | None
    depth_check_m: float | None
    rotation: np.ndarray | None
    translation: np.ndarray | None
    camera_center_m: np.ndarray | None
    rotation_deg: float | None
    source_spread: MatchSpread | None
    target_spread: MatchSpread | None
    concentrated: bool
    success: bool
    reason: str
    points: tuple[MatchPair, ...] = ()
    inlier_indices: tuple[int, ...] = ()


@dataclass(frozen=True)
class LoopPairResult:
    """One recording pair, including the cases that stop before pose."""

    dataset: Path
    frame_a: int
    frame_b: int
    filename_a: str
    filename_b: str
    stamp_a: int | None
    stamp_b: int | None
    time_a_s: float | None
    time_b_s: float | None
    gap_s: float | None
    depth_units: float
    depth_units_recorded: bool
    source_depth_status: str
    source_depth_gap_ms: float | None
    target_depth_status: str
    target_depth_gap_ms: float | None
    geometry: PairGeometry | None
    preview: np.ndarray | None
    success: bool
    reason: str

    def summary(self) -> str:
        return _summary(self)


def color_depth_mm(raw_depth: np.ndarray, depth_units: float) -> np.ndarray:
    """Align raw depth onto the color camera and return millimeters.

    ``depth_meters_on_color`` aligns once and returns meters. ``estimate_pose``
    multiplies its depth image by 0.001, so this converts those meters back to
    the millimeters that function expects. The raw image is not modified.
    """
    return depth_meters_on_color(raw_depth, depth_units) / DEPTH_UNIT_M


def verify_geometry(
    matches: tuple[MatchPair, ...] | list[MatchPair],
    depth0_mm: np.ndarray,
    depth1_mm: np.ndarray | None,
    camera_matrix: np.ndarray,
    image_shape: tuple[int, int],
    sift_points_a: int | None = None,
    sift_points_b: int | None = None,
) -> PairGeometry:
    """Run the existing PnP path on matches that already passed the ratio test.

    ``depth0_mm`` is color-camera depth for the source frame. ``depth1_mm`` is
    the target frame and is used only for the independent 3D check. Both are
    millimeters. ``image_shape`` is ``(height, width)``.
    """
    chosen = tuple(matches)
    source_spread = _spread(chosen, "a", image_shape)
    target_spread = _spread(chosen, "b", image_shape)
    concentrated = _concentrated(source_spread)
    if len(chosen) < MIN_POINTS:
        return _geometry(
            sift_points_a,
            sift_points_b,
            chosen,
            _valid_source_depth(chosen, depth0_mm),
            0,
            None,
            None,
            None,
            None,
            None,
            None,
            source_spread,
            target_spread,
            concentrated,
            False,
            REASON_MATCHES,
            points=chosen,
        )
    estimate = estimate_pose(chosen, depth0_mm, camera_matrix, depth1_mm)
    if estimate.rotation is None or estimate.translation is None:
        return _geometry(
            sift_points_a,
            sift_points_b,
            chosen,
            estimate.with_depth,
            estimate.inliers,
            None,
            None,
            None,
            None,
            None,
            None,
            source_spread,
            target_spread,
            concentrated,
            False,
            failure_reason(estimate),
            points=chosen,
            inlier_indices=estimate.inlier_indices,
        )
    center = camera_center(estimate.rotation, estimate.translation)
    ratio = estimate.inliers / estimate.with_depth if estimate.with_depth else None
    return _geometry(
        sift_points_a,
        sift_points_b,
        chosen,
        estimate.with_depth,
        estimate.inliers,
        estimate.median_reprojection_px,
        estimate.depth_check_count,
        estimate.median_depth_check_m,
        estimate.rotation,
        estimate.translation,
        center,
        source_spread,
        target_spread,
        concentrated,
        True,
        "",
        ratio,
        points=chosen,
        inlier_indices=estimate.inlier_indices,
    )


def check_recording_pair(dataset: Path, frame_a: int, frame_b: int) -> LoopPairResult:
    """Verify frames ``frame_a`` and ``frame_b`` by their original RGB indices."""
    color = read_frames(dataset / "rgb_timestamps.csv")
    by_index = {frame.index: frame for frame in color}
    origin = color[0].global_timestamp_ns
    units = recorded_depth_units(dataset)
    depth_units = DEPTH_UNIT_M if units is None else units
    if frame_a == frame_b:
        return _stopped(
            dataset,
            frame_a,
            frame_b,
            by_index,
            origin,
            depth_units,
            units is not None,
            REASON_SAME,
        )
    missing = [index for index in (frame_a, frame_b) if index not in by_index]
    if missing:
        return _stopped(
            dataset,
            frame_a,
            frame_b,
            by_index,
            origin,
            depth_units,
            units is not None,
            REASON_MISSING,
            detail=", ".join(str(index) for index in missing),
        )
    source = by_index[frame_a]
    target = by_index[frame_b]
    gray_a = _read_gray(dataset / "rgb" / source.filename)
    gray_b = _read_gray(dataset / "rgb" / target.filename)
    if gray_a is None or gray_b is None:
        absent = source.filename if gray_a is None else target.filename
        return _stopped(
            dataset,
            frame_a,
            frame_b,
            by_index,
            origin,
            depth_units,
            units is not None,
            REASON_IMAGE,
            detail=absent,
        )
    depth_frames = read_frames(dataset / "depth_timestamps.csv")
    paired = pair_depth((source, target), depth_frames, MAX_DEPTH_GAP_NS)
    source_status, source_gap = _depth_timing(source, paired, depth_frames)
    target_status, target_gap = _depth_timing(target, paired, depth_frames)
    matched = match_method(METHOD, gray_a, gray_b)
    kept = select_matches(matched["matches"], ratio_threshold=RATIO).ratio_kept
    preview = _preview(
        _read_color(dataset / "rgb" / source.filename, gray_a),
        _read_color(dataset / "rgb" / target.filename, gray_b),
        kept,
        frame_a,
        frame_b,
    )
    base = _pair_fields(
        dataset,
        source,
        target,
        origin,
        depth_units,
        units is not None,
        source_status,
        source_gap,
        target_status,
        target_gap,
        preview,
    )
    if source_status != DEPTH_OK:
        reason = _depth_reason(source_status, source=True)
        return _with_geometry(
            base,
            _empty_geometry(
                len(matched["points_a"]),
                len(matched["points_b"]),
                kept,
                gray_a.shape,
                reason,
            ),
            False,
            reason,
        )
    source_depth = _load_depth_mm(dataset, paired[source.index], depth_units)
    if source_depth is None:
        base["source_depth_status"] = REASON_SOURCE_DEPTH_IMAGE
        return _with_geometry(
            base,
            _empty_geometry(
                len(matched["points_a"]),
                len(matched["points_b"]),
                kept,
                gray_a.shape,
                REASON_SOURCE_DEPTH_IMAGE,
            ),
            False,
            REASON_SOURCE_DEPTH_IMAGE,
        )
    target_depth: np.ndarray | None = None
    if target_status == DEPTH_OK:
        target_depth = _load_depth_mm(dataset, paired[target.index], depth_units)
        if target_depth is None:
            target_status = REASON_TARGET_DEPTH_IMAGE
    base["target_depth_status"] = target_status
    geometry = verify_geometry(
        kept,
        source_depth,
        target_depth,
        COLOR.matrix(),
        gray_a.shape,
        len(matched["points_a"]),
        len(matched["points_b"]),
    )
    return _with_geometry(base, geometry, geometry.success, geometry.reason)


def write_pair(result: LoopPairResult, output: Path) -> None:
    """Write the pair summary and the per-point match table.

    ``matches.csv`` stores both frame numbers, image coordinates, and whether
    RANSAC kept the point. A later plot reads that table and the RGB frames.
    """
    output.mkdir(parents=True, exist_ok=True)
    if result.preview is not None:
        cv2.imwrite(str(output / "matches.png"), result.preview)
    _write_row(output / "result.csv", _result_row(result))
    _write_match_table(result, output / "matches.csv")
    (output / "summary.txt").write_text(result.summary() + "\n", encoding="utf-8")


def _write_match_table(result: LoopPairResult, path: Path) -> None:
    geometry = result.geometry
    points = () if geometry is None else geometry.points
    kept = set(() if geometry is None else geometry.inlier_indices)
    image_a = ""
    image_b = ""
    if result.filename_a:
        image_a = str((result.dataset / "rgb" / result.filename_a).resolve())
    if result.filename_b:
        image_b = str((result.dataset / "rgb" / result.filename_b).resolve())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "method",
                "source_frame",
                "target_frame",
                "x_a",
                "y_a",
                "x_b",
                "y_b",
                "inlier",
                "image_a",
                "image_b",
            ]
        )
        for index, point in enumerate(points):
            writer.writerow(
                [
                    METHOD,
                    result.frame_a,
                    result.frame_b,
                    point["x_a"],
                    point["y_a"],
                    point["x_b"],
                    point["y_b"],
                    "1" if index in kept else "0",
                    image_a,
                    image_b,
                ]
            )


def write_label_table(
    selection: Path, result_dirs: tuple[Path, ...] | list[Path], destination: Path
) -> None:
    """Join the human selection with geometric results. Labels are copied unchanged."""
    with selection.open(newline="", encoding="utf-8") as handle:
        chosen = list(csv.DictReader(handle))
    found: dict[tuple[str, str], dict[str, str]] = {}
    for directory in result_dirs:
        with (directory / "result.csv").open(newline="", encoding="utf-8") as handle:
            row = next(csv.DictReader(handle))
        found[(row["frame_a"], row["frame_b"])] = row
    fields = (
        "pair_id",
        "frame_a",
        "frame_b",
        "gap_s",
        "human_label",
        "same_place",
        "same_pose",
        "geometric_status",
        "reason",
        "sift_points_a",
        "sift_points_b",
        "ratio_matches",
        "with_depth",
        "inliers",
        "inlier_ratio",
        "reprojection_px",
        "depth_check_count",
        "depth_check_m",
        "concentrated",
        "rotation_deg",
        "translation_m",
        "camera_center_m",
        "min_points",
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for item in chosen:
            geometric = found.get((item["frame_a"], item["frame_b"]), {})
            writer.writerow(
                {
                    "pair_id": item["pair_id"],
                    "frame_a": item["frame_a"],
                    "frame_b": item["frame_b"],
                    "gap_s": item["gap_s"],
                    "human_label": item["human_label"],
                    "same_place": item["same_place"],
                    "same_pose": item["same_pose"],
                    "geometric_status": geometric.get("status", ""),
                    "reason": geometric.get("reason", ""),
                    "sift_points_a": geometric.get("sift_points_a", ""),
                    "sift_points_b": geometric.get("sift_points_b", ""),
                    "ratio_matches": geometric.get("ratio_matches", ""),
                    "with_depth": geometric.get("with_depth", ""),
                    "inliers": geometric.get("inliers", ""),
                    "inlier_ratio": geometric.get("inlier_ratio", ""),
                    "reprojection_px": geometric.get("reprojection_px", ""),
                    "depth_check_count": geometric.get("depth_check_count", ""),
                    "depth_check_m": geometric.get("depth_check_m", ""),
                    "concentrated": geometric.get("concentrated", ""),
                    "rotation_deg": geometric.get("rotation_deg", ""),
                    "translation_m": geometric.get("translation_m", ""),
                    "camera_center_m": geometric.get("camera_center_m", ""),
                    "min_points": geometric.get("min_points", ""),
                }
            )


def main(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    if "--dataset" in raw:
        return _direct_pair(raw)
    return _labeled_pairs(raw)


def _direct_pair(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        description="Verify two RGB frames from one recording with SIFT and RGB-D geometry"
    )
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--a", type=int, required=True, help="Source frame's original RGB index")
    parser.add_argument("--b", type=int, required=True, help="Target frame's original RGB index")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if not args.dataset.is_dir():
        print(f"recording directory not found: {args.dataset}", file=sys.stderr)
        return 1
    try:
        result = check_recording_pair(args.dataset, args.a, args.b)
    except FeatureError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    write_pair(result, args.out)
    print(result.summary())
    return 0


def _labeled_pairs(argv: list[str]) -> int:
    from extract.recording import REPO, ensure_extract
    from scripts.analysis.rgbd.trajectory.loop import discover_loops, format_loop_list
    from scripts.analysis.support.choose import choose_recordings, selection_help

    parser = argparse.ArgumentParser(
        description=(
            "Register a labeled revisit directly from revisits.csv. "
            "This is one pair, not the drift of an accumulated trajectory."
        )
    )
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--bag", action="append", default=None)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--input", type=Path, default=REPO / "out" / "extract")
    parser.add_argument("--data", type=Path, default=REPO / "data")
    parser.add_argument(
        "--labels", type=Path, default=REPO / "data" / "recording_labels" / "revisits.csv"
    )
    parser.add_argument(
        "--out", type=Path, default=REPO / "out" / "analysis" / "rgbd" / "trajectory" / "revisit"
    )
    args = parser.parse_args(argv)
    try:
        catalog = discover_loops(args.labels)
    except FeatureError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.list:
        print(format_loop_list(catalog))
        print(f"Labels: {args.labels}")
        return 0
    try:
        chosen = choose_recordings(tuple(spec.recording for spec in catalog), args.bag, args.all)
    except FeatureError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if chosen is None:
        print(selection_help("poe revisit-pose"))
        return 2
    args.out.mkdir(parents=True, exist_ok=True)
    for spec in catalog:
        if spec.recording not in chosen:
            continue
        try:
            dataset = ensure_extract(spec.recording, args.input, args.data)
        except FeatureError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        located = [
            target
            for target in spec.targets
            if target.first_frame is not None and target.frame is not None
        ]
        if not located:
            print(
                f"{spec.recording}: no located revisit frame, so there is no direct pair. "
                f"{spec.note}"
            )
            continue
        for target in located:
            assert target.first_frame is not None
            assert target.frame is not None
            try:
                result = check_recording_pair(dataset, target.first_frame, target.frame)
            except FeatureError as exc:
                print(f"error: {exc}", file=sys.stderr)
                return 2
            destination = args.out / spec.recording / f"{target.first_frame}_{target.frame}"
            write_pair(result, destination)
            print(result.summary())
            print(f"wrote {destination}")
    return 0


def _geometry(
    sift_points_a: int | None,
    sift_points_b: int | None,
    matches: tuple[MatchPair, ...],
    with_depth: int,
    inliers: int,
    reprojection_px: float | None,
    depth_check_count: int | None,
    depth_check_m: float | None,
    rotation: np.ndarray | None,
    translation: np.ndarray | None,
    center: np.ndarray | None,
    source_spread: MatchSpread | None,
    target_spread: MatchSpread | None,
    concentrated: bool,
    success: bool,
    reason: str,
    inlier_ratio: float | None = None,
    points: tuple[MatchPair, ...] = (),
    inlier_indices: tuple[int, ...] = (),
) -> PairGeometry:
    return PairGeometry(
        sift_points_a,
        sift_points_b,
        len(matches),
        with_depth,
        inliers,
        inlier_ratio,
        reprojection_px,
        depth_check_count,
        depth_check_m,
        None if rotation is None else np.asarray(rotation, dtype=np.float64),
        None if translation is None else np.asarray(translation, dtype=np.float64).reshape(3),
        None if center is None else np.asarray(center, dtype=np.float64).reshape(3),
        None if rotation is None else _rotation_deg(rotation),
        source_spread,
        target_spread,
        concentrated,
        success,
        reason,
        points,
        inlier_indices,
    )


def _empty_geometry(
    points_a: int,
    points_b: int,
    matches: tuple[MatchPair, ...],
    image_shape: tuple[int, int],
    reason: str,
) -> PairGeometry:
    source = _spread(matches, "a", image_shape)
    target = _spread(matches, "b", image_shape)
    return _geometry(
        points_a,
        points_b,
        matches,
        0,
        0,
        None,
        None,
        None,
        None,
        None,
        None,
        source,
        target,
        _concentrated(source),
        False,
        reason,
    )


def _valid_source_depth(matches: tuple[MatchPair, ...], depth_mm: np.ndarray) -> int:
    if not matches:
        return 0
    points = np.array([(item["x_a"], item["y_a"]) for item in matches], dtype=np.float64)
    depth_m = bilinear_depth(depth_mm.astype(np.float64) * DEPTH_UNIT_M, points)
    return int(np.count_nonzero(np.isfinite(depth_m) & (depth_m > MIN_DEPTH_M)))


def _spread(
    matches: tuple[MatchPair, ...],
    side: str,
    image_shape: tuple[int, int],
) -> MatchSpread | None:
    if not matches:
        return None
    if side == "a":
        xs = np.array([item["x_a"] for item in matches], dtype=np.float64)
        ys = np.array([item["y_a"] for item in matches], dtype=np.float64)
    else:
        xs = np.array([item["x_b"] for item in matches], dtype=np.float64)
        ys = np.array([item["y_b"] for item in matches], dtype=np.float64)
    height, width = image_shape
    return MatchSpread(
        len(matches),
        float(xs.min()),
        float(ys.min()),
        float(xs.max()),
        float(ys.max()),
        float((xs.max() - xs.min()) / width),
        float((ys.max() - ys.min()) / height),
    )


def _concentrated(spread: MatchSpread | None) -> bool:
    if spread is None:
        return False
    return spread.width_fraction < SPREAD_FRACTION and spread.height_fraction < SPREAD_FRACTION


def _rotation_deg(rotation: np.ndarray) -> float:
    return rotation_angle_deg(rotation)


def _read_gray(path: Path) -> np.ndarray | None:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        return None
    return np.asarray(image)


def _read_color(path: Path, gray: np.ndarray) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    return np.asarray(image)


def _load_depth_mm(
    dataset: Path,
    partner: DepthMatch | None,
    depth_units: float,
) -> np.ndarray | None:
    if partner is None:
        return None
    raw = cv2.imread(str(dataset / "depth" / partner.frame.filename), cv2.IMREAD_UNCHANGED)
    if raw is None:
        return None
    return color_depth_mm(np.asarray(raw), depth_units)


def _depth_timing(
    frame: Frame,
    paired: dict[int, DepthMatch | None],
    depth_frames: list[Frame],
) -> tuple[str, float | None]:
    match = paired.get(frame.index)
    if match is not None:
        return DEPTH_OK, match.gap_ns / 1_000_000
    if not depth_frames:
        return "no_depth", None
    stamps = [item.global_timestamp_ns for item in depth_frames]
    nearest = nearest_stamp(stamps, frame.global_timestamp_ns, max_gap_ns=10**18)
    if nearest is None:
        return REASON_SOURCE_DEPTH_GAP, None
    gap_ms = abs(stamps[nearest] - frame.global_timestamp_ns) / 1_000_000
    return "depth_time_gap", gap_ms


def _depth_reason(status: str, *, source: bool) -> str:
    if status in {"depth_time_gap", "no_depth"}:
        return REASON_SOURCE_DEPTH_GAP if source else REASON_TARGET_DEPTH_GAP
    return REASON_SOURCE_DEPTH_IMAGE if source else REASON_TARGET_DEPTH_IMAGE


def _pair_fields(
    dataset: Path,
    source: Frame,
    target: Frame,
    origin: int,
    depth_units: float,
    recorded: bool,
    source_status: str,
    source_gap: float | None,
    target_status: str,
    target_gap: float | None,
    preview: np.ndarray | None,
) -> dict[str, object]:
    return {
        "dataset": dataset,
        "frame_a": source.index,
        "frame_b": target.index,
        "filename_a": source.filename,
        "filename_b": target.filename,
        "stamp_a": source.global_timestamp_ns,
        "stamp_b": target.global_timestamp_ns,
        "time_a_s": (source.global_timestamp_ns - origin) / 1e9,
        "time_b_s": (target.global_timestamp_ns - origin) / 1e9,
        "gap_s": (target.global_timestamp_ns - source.global_timestamp_ns) / 1e9,
        "depth_units": depth_units,
        "depth_units_recorded": recorded,
        "source_depth_status": source_status,
        "source_depth_gap_ms": source_gap,
        "target_depth_status": target_status,
        "target_depth_gap_ms": target_gap,
        "preview": preview,
    }


def _with_geometry(
    fields: dict[str, object],
    geometry: PairGeometry,
    success: bool,
    reason: str,
) -> LoopPairResult:
    return LoopPairResult(**fields, geometry=geometry, success=success, reason=reason)  # type: ignore[arg-type]


def _stopped(
    dataset: Path,
    frame_a: int,
    frame_b: int,
    by_index: dict[int, Frame],
    origin: int,
    depth_units: float,
    recorded: bool,
    reason: str,
    detail: str = "",
) -> LoopPairResult:
    source = by_index.get(frame_a)
    target = by_index.get(frame_b)
    time_a = None if source is None else (source.global_timestamp_ns - origin) / 1e9
    time_b = None if target is None else (target.global_timestamp_ns - origin) / 1e9
    gap = None
    if source is not None and target is not None:
        gap = (target.global_timestamp_ns - source.global_timestamp_ns) / 1e9
    full_reason = reason if not detail else f"{reason}: {detail}"
    return LoopPairResult(
        dataset,
        frame_a,
        frame_b,
        "" if source is None else source.filename,
        "" if target is None else target.filename,
        None if source is None else source.global_timestamp_ns,
        None if target is None else target.global_timestamp_ns,
        time_a,
        time_b,
        gap,
        depth_units,
        recorded,
        "not_checked",
        None,
        "not_checked",
        None,
        None,
        None,
        False,
        full_reason,
    )


def _preview(
    color_a: np.ndarray,
    color_b: np.ndarray,
    matches: tuple[MatchPair, ...],
    frame_a: int,
    frame_b: int,
) -> np.ndarray:
    if matches:
        points_a = [cv2.KeyPoint(float(item["x_a"]), float(item["y_a"]), 1) for item in matches]
        points_b = [cv2.KeyPoint(float(item["x_b"]), float(item["y_b"]), 1) for item in matches]
        pairs = [cv2.DMatch(index, index, 0) for index in range(len(matches))]
        canvas = cv2.drawMatches(color_a, points_a, color_b, points_b, pairs, None)
    else:
        canvas = cv2.hconcat([color_a, color_b])
    _draw_box(canvas, matches, "a", 0)
    _draw_box(canvas, matches, "b", color_a.shape[1])
    cv2.putText(
        canvas,
        f"a={frame_a} b={frame_b} ratio_matches={len(matches)}",
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return np.asarray(canvas)


def _draw_box(
    canvas: np.ndarray,
    matches: tuple[MatchPair, ...],
    side: str,
    x_offset: int,
) -> None:
    if not matches:
        return
    if side == "a":
        xs = [item["x_a"] for item in matches]
        ys = [item["y_a"] for item in matches]
    else:
        xs = [item["x_b"] for item in matches]
        ys = [item["y_b"] for item in matches]
    cv2.rectangle(
        canvas,
        (int(round(min(xs))) + x_offset, int(round(min(ys)))),
        (int(round(max(xs))) + x_offset, int(round(max(ys)))),
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )


def _summary(result: LoopPairResult) -> str:
    geometry = result.geometry
    lines = [
        f"recording: {result.dataset.name}",
        (
            f"source frame: {result.frame_a}  {result.filename_a}  "
            f"{_seconds(result.time_a_s)}  {_stamp(result.stamp_a)}"
        ),
        (
            f"target frame: {result.frame_b}  {result.filename_b}  "
            f"{_seconds(result.time_b_s)}  {_stamp(result.stamp_b)}"
        ),
        f"time_difference_s: {_seconds(result.gap_s)}",
        "status: "
        + (
            "geometric verification succeeded"
            if result.success
            else "geometric verification failed"
        ),
        f"reason: {_reason_text(result.reason)}",
        _units_line(result),
        f"source depth: {_depth_text(result.source_depth_status, result.source_depth_gap_ms)}",
        f"target depth: {_depth_text(result.target_depth_status, result.target_depth_gap_ms)}",
        f"SIFT points: source {_count(None if geometry is None else geometry.sift_points_a)}, "
        f"target {_count(None if geometry is None else geometry.sift_points_b)}",
        f"matches after ratio 0.8: {_count(None if geometry is None else geometry.ratio_matches)}",
        "matches with valid source depth: "
        + _count(None if geometry is None else geometry.with_depth),
        _inlier_line(geometry),
        "median reprojection error_px: "
        + _number(None if geometry is None else geometry.reprojection_px, 3),
        "target depth check samples: "
        + _count(None if geometry is None else geometry.depth_check_count),
        f"median 3D error_m: {_number(None if geometry is None else geometry.depth_check_m, 4)}",
        _spread_line(geometry),
        _pose_line(geometry),
        "pose direction: P_b = R_ba @ P_a + t_ba; points and translation are in meters",
        (
            f"solver requirement: at least {MIN_POINTS} inliers, "
            f"RANSAC reprojection threshold {RANSAC_PX:g} px. "
            "Meeting that count only means a pose was solved. Also check the inlier ratio, "
            "reprojection error, match spread, and target depth error."
        ),
    ]
    return "\n".join(lines)


def _reason_text(reason: str) -> str:
    if not reason:
        return "PnP returned a relative pose"
    code, _, detail = reason.partition(": ")
    text = _REASONS.get(code, code)
    return text if not detail else f"{text} ({detail})"


def _units_line(result: LoopPairResult) -> str:
    source = (
        "metadata.json"
        if result.depth_units_recorded
        else "not recorded in metadata.json; using 0.001"
    )
    return (
        f"depth units: {result.depth_units:.6f} m/count ({source}). "
        "The depth image is unaligned Depth_0, aligned into the color camera; "
        "PnP uses millimeters and the written pose uses meters."
    )


def _depth_text(status: str, gap_ms: float | None) -> str:
    gap = "" if gap_ms is None else f", time difference {gap_ms:.3f} ms"
    if status == DEPTH_OK:
        return f"matched{gap}, limit 40 ms"
    if status == "not_checked":
        return "not checked"
    if status == "no_depth":
        return "no depth frame"
    if status == "depth_time_gap":
        return f"more than 40 ms{gap}"
    return _REASONS.get(status, status) + gap


def _inlier_line(geometry: PairGeometry | None) -> str:
    if geometry is None or geometry.inlier_ratio is None:
        inliers = 0 if geometry is None else geometry.inliers
        return (
            f"PnP inliers: {inliers}, inlier ratio: none "
            "(the denominator is the valid source-depth matches sent to PnP)"
        )
    return (
        f"PnP inliers: {geometry.inliers} / {geometry.with_depth} = {geometry.inlier_ratio:.4f} "
        "(the denominator is the valid source-depth matches sent to PnP)"
    )


def _spread_line(geometry: PairGeometry | None) -> str:
    if geometry is None or geometry.source_spread is None:
        return "match spread: no matches, so concentration cannot be judged"
    source = geometry.source_spread
    target = geometry.target_spread
    target_text = (
        "none"
        if target is None
        else (
            f"x {target.x_min:.1f}-{target.x_max:.1f}, y {target.y_min:.1f}-{target.y_max:.1f}, "
            f"width {target.width_fraction:.1%}, height {target.height_fraction:.1%}"
        )
    )
    flag = "yes" if geometry.concentrated else "no"
    return (
        "match spread: "
        f"source x {source.x_min:.1f}-{source.x_max:.1f}, y {source.y_min:.1f}-{source.y_max:.1f}, "
        f"width {source.width_fraction:.1%}, height {source.height_fraction:.1%}; "
        f"target {target_text}. "
        f"concentrated when both source width and height are below {SPREAD_FRACTION:.0%} "
        f"of the image: {flag}"
    )


def _pose_line(geometry: PairGeometry | None) -> str:
    if geometry is None or geometry.rotation is None or geometry.translation is None:
        return "relative rotation: none\nrelative translation_m: none\ntarget camera center_m: none"
    rotation = geometry.rotation
    translation = geometry.translation
    center = geometry.camera_center_m
    center_text = "none" if center is None else _vector(center)
    rows = "; ".join(
        f"{rotation[row, 0]:+.6f} {rotation[row, 1]:+.6f} {rotation[row, 2]:+.6f}"
        for row in range(3)
    )
    return (
        f"relative rotation_deg: {_number(geometry.rotation_deg, 3)}, R_ba: {rows}\n"
        f"relative translation t_ba_m: {_vector(translation)}, "
        f"length {_number(float(np.linalg.norm(translation)), 4)} m\n"
        f"target camera center (source coordinates, -R_ba.T @ t_ba)_m: {center_text}"
    )


def _result_row(result: LoopPairResult) -> dict[str, str]:
    geometry = result.geometry
    rotation = None if geometry is None else geometry.rotation
    translation = None if geometry is None else geometry.translation
    center = None if geometry is None else geometry.camera_center_m
    source = None if geometry is None else geometry.source_spread
    target = None if geometry is None else geometry.target_spread
    return {
        "frame_a": str(result.frame_a),
        "frame_b": str(result.frame_b),
        "filename_a": result.filename_a,
        "filename_b": result.filename_b,
        "stamp_a": _stamp(result.stamp_a),
        "stamp_b": _stamp(result.stamp_b),
        "time_a_s": _seconds(result.time_a_s),
        "time_b_s": _seconds(result.time_b_s),
        "gap_s": _seconds(result.gap_s),
        "status": (
            "geometric verification succeeded"
            if result.success
            else "geometric verification failed"
        ),
        "reason": result.reason,
        "depth_units_m_per_count": f"{result.depth_units:.6f}",
        "source_depth_status": result.source_depth_status,
        "source_depth_gap_ms": _number(result.source_depth_gap_ms, 3),
        "target_depth_status": result.target_depth_status,
        "target_depth_gap_ms": _number(result.target_depth_gap_ms, 3),
        "sift_points_a": _count(None if geometry is None else geometry.sift_points_a),
        "sift_points_b": _count(None if geometry is None else geometry.sift_points_b),
        "ratio_matches": _count(None if geometry is None else geometry.ratio_matches),
        "with_depth": _count(None if geometry is None else geometry.with_depth),
        "inliers": _count(None if geometry is None else geometry.inliers),
        "inlier_ratio": _number(None if geometry is None else geometry.inlier_ratio, 6),
        "reprojection_px": _number(None if geometry is None else geometry.reprojection_px, 6),
        "depth_check_count": _count(None if geometry is None else geometry.depth_check_count),
        "depth_check_m": _number(None if geometry is None else geometry.depth_check_m, 6),
        "source_x_min": "" if source is None else f"{source.x_min:.3f}",
        "source_y_min": "" if source is None else f"{source.y_min:.3f}",
        "source_x_max": "" if source is None else f"{source.x_max:.3f}",
        "source_y_max": "" if source is None else f"{source.y_max:.3f}",
        "source_width_fraction": "" if source is None else f"{source.width_fraction:.6f}",
        "source_height_fraction": "" if source is None else f"{source.height_fraction:.6f}",
        "target_width_fraction": "" if target is None else f"{target.width_fraction:.6f}",
        "target_height_fraction": "" if target is None else f"{target.height_fraction:.6f}",
        "concentrated": "" if geometry is None else ("yes" if geometry.concentrated else "no"),
        "rotation_deg": _precise(None if geometry is None else geometry.rotation_deg),
        "r00": _matrix(rotation, 0, 0),
        "r01": _matrix(rotation, 0, 1),
        "r02": _matrix(rotation, 0, 2),
        "r10": _matrix(rotation, 1, 0),
        "r11": _matrix(rotation, 1, 1),
        "r12": _matrix(rotation, 1, 2),
        "r20": _matrix(rotation, 2, 0),
        "r21": _matrix(rotation, 2, 1),
        "r22": _matrix(rotation, 2, 2),
        "tx_m": _item(translation, 0),
        "ty_m": _item(translation, 1),
        "tz_m": _item(translation, 2),
        "translation_m": ""
        if translation is None
        else format_float64(float(np.linalg.norm(translation))),
        "camera_center_x_m": _item(center, 0),
        "camera_center_y_m": _item(center, 1),
        "camera_center_z_m": _item(center, 2),
        "camera_center_m": "" if center is None else format_float64(float(np.linalg.norm(center))),
        "min_points": str(MIN_POINTS),
        "pose_direction": "P_b = R_ba @ P_a + t_ba",
        "camera_center_direction": "-R_ba.T @ t_ba",
    }


def _write_row(path: Path, row: dict[str, str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)


def _seconds(value: float | None) -> str:
    return "" if value is None else f"{value:.6f}"


def _stamp(value: int | None) -> str:
    return "" if value is None else str(value)


def _count(value: int | None) -> str:
    return "" if value is None else str(value)


def _number(value: float | None, digits: int) -> str:
    if value is None or not math.isfinite(value):
        return ""
    return f"{value:.{digits}f}"


def _vector(value: np.ndarray) -> str:
    return f"{value[0]:+.4f}, {value[1]:+.4f}, {value[2]:+.4f}"


def _precise(value: float | None) -> str:
    if value is None or not math.isfinite(value):
        return ""
    return format_float64(value)


def _matrix(rotation: np.ndarray | None, row: int, column: int) -> str:
    if rotation is None:
        return ""
    return format_float64(float(rotation[row, column]))


def _item(value: np.ndarray | None, index: int) -> str:
    if value is None:
        return ""
    return format_float64(float(value[index]))


if __name__ == "__main__":
    raise SystemExit(main())
