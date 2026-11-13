"""Chain two-frame RGB-D poses into one camera trajectory.

``estimate_pose`` returns ``P_b = R_ba P_a + t_ba`` in meters. Those relative
poses compose as ``T_b0 = T_ba T_a0``. The camera center in the first frame is
``C_b = -R_b0.T @ t_b0``.

Recorded frames use one registry method, ``orb`` or ``sift``. The default is
ORB, matching ``scripts/make_report_figs.py``: mutual nearest neighbor, Lowe
ratio 0.8, then EPnP-RANSAC. Depth is aligned onto the color camera before
PnP. A failed target stays off the trajectory.
``--reliability off`` keeps that path. ``residual`` and ``spatial`` rank the
same SIFT pairs with the IMU prediction and keep 90% of the pairs that can
be scored. ``random`` drops the same count by a seeded draw. The pose is
still RGB-D PnP.
The next target tries again from the latest frame that already has a pose,
while the gap stays inside ``MAX_BRIDGE_NS``.

    .venv/bin/python -m features.loop_vo \\
        --dataset out/source/20261030_174702 \\
        --out out/feature/loop_vo/20261030_174702
"""

# imread is not fully typed in the OpenCV stubs.
# pyright: reportUnknownMemberType=false

from __future__ import annotations

import argparse
import csv
import html
import json
import math
import shlex
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import cv2
import numpy as np

from imu.io import load_imu_csv
from imu.types import ImuReading
from simulate.camera import COLOR

from .depth_align import align_depth_to_color
from .errors import FeatureError
from .match import Frame
from .match_reliability import (
    KEEP_FRACTION,
    RELIABILITY_MODES,
    SELECTION_LABEL,
    filter_scored_matches,
    score_match_pairs,
)
from .motion_support import assess_motion
from .recording_score import MAX_DEPTH_GAP_NS, nearest_stamp
from .registry import match_method
from .reliability import PredictedMotion
from .selection import select_matches
from .vo import DEPTH_UNIT_M, MIN_POINTS, PoseEstimate, estimate_pose, format_float64

# A later frame may attach to the latest successful frame inside this gap.
MAX_BRIDGE_NS = 500_000_000
VO_METHODS = ("orb", "sift")

REASON_DEPTH_GAP = "depth_time_gap"
REASON_IMAGE = "image_read_failed"
REASON_MATCHES = "too_few_matches"
REASON_DEPTH_POINTS = "too_few_valid_depth"
REASON_POSE = "pose_failed"
REASON_BRIDGE = "bridge_interval_exceeded"

_REASON_TEXT = {
    REASON_DEPTH_GAP: "depth timestamp gap is outside the allowed range",
    REASON_IMAGE: "image could not be read",
    REASON_MATCHES: "fewer than 6 matches",
    REASON_DEPTH_POINTS: "fewer than 6 points with valid depth",
    REASON_POSE: "pose estimation failed",
    REASON_BRIDGE: "gap from the latest successful frame exceeds the allowed time",
}


@dataclass(frozen=True)
class StepEstimate:
    """One source-to-target pose attempt."""

    ok: bool
    reason: str
    matches: int
    with_depth: int
    inliers: int
    rotation: np.ndarray | None
    translation: np.ndarray | None
    reprojection_px: float | None
    candidates: int = 0
    scorable: int = 0
    kept_scored: int = 0
    unscorable: int = 0


@dataclass(frozen=True)
class AttemptRecord:
    source_index: int
    target_index: int
    source_timestamp_ns: int
    target_timestamp_ns: int
    gap_ns: int
    ok: bool
    reason: str
    matches: int
    with_depth: int
    inliers: int
    reprojection_px: float | None
    candidates: int = 0
    scorable: int = 0
    kept_scored: int = 0
    unscorable: int = 0


@dataclass(frozen=True)
class TrajectoryNode:
    """Camera pose of one frame expressed in the first frame."""

    index: int
    timestamp_ns: int
    source_index: int | None
    rotation: np.ndarray
    translation: np.ndarray
    position: np.ndarray


@dataclass(frozen=True)
class PlotMark:
    """An extra labelled frame on the trajectory plot, drawn as a diamond."""

    index: int
    label: str
    color: str


@dataclass(frozen=True)
class PlotSeries:
    """One polyline in the first camera frame. ``breaks[i]`` skips the segment into point i+1."""

    name: str
    color: str
    positions: np.ndarray
    breaks: tuple[bool, ...] = ()


@dataclass(frozen=True)
class TimeSeries:
    """One orientation-versus-time line. ``breaks[i]`` skips the segment into sample i+1."""

    name: str
    color: str
    times_s: np.ndarray
    values: np.ndarray
    breaks: tuple[bool, ...] = ()


_FONT = 'font-family="Helvetica, Arial, sans-serif"'


@dataclass(frozen=True)
class ChainResult:
    nodes: tuple[TrajectoryNode, ...]
    attempts: tuple[AttemptRecord, ...]


@dataclass(frozen=True)
class DepthMatch:
    frame: Frame
    gap_ns: int


@dataclass(frozen=True)
class LoopSummary:
    recording: str
    method: str
    dataset: Path
    output: Path
    status: str
    distance_m: float | None
    connected: bool
    covers_end: bool
    attempts: int
    successes: int
    failures: int
    localized: int
    last_index: int
    last_timestamp_ns: int
    last_offset_s: float
    last_position: tuple[float, float, float]
    recording_frames: int
    sampled_frames: int
    recording_last_index: int
    recording_last_timestamp_ns: int
    origin_timestamp_ns: int
    stride: int
    frame_limit: int
    max_depth_gap_ns: int
    max_bridge_ns: int
    depth_units: float | None
    reasons: tuple[tuple[str, int], ...]
    stall: str
    command: str
    elapsed_s: float
    reliability: str = "off"
    keep_fraction: float = KEEP_FRACTION
    candidate_matches: int = 0
    scorable_matches: int = 0
    kept_scored_matches: int = 0
    unscorable_matches: int = 0
    random_seed: int | None = None

    def text(self) -> str:
        distance = "" if self.distance_m is None else f"{self.distance_m:.6f}"
        limit = "all" if self.frame_limit == 0 else f"first {self.frame_limit} frames"
        if self.depth_units is None:
            units = "missing from metadata.json; using 0.001"
        else:
            units = f"{self.depth_units:.6f}"
        lines = [
            f"recording: {self.recording}",
            f"method: {self.method}",
            f"dataset: {self.dataset}",
            f"output: {self.output}",
            f"status: {self.status}",
            f"connected_to_end: {'yes' if self.connected else 'no'}",
            f"return_distance_m: {distance}",
            f"last_localized_frame: {self.last_index}",
            f"last_localized_timestamp_ns: {self.last_timestamp_ns}",
            f"last_localized_time_from_start_s: {self.last_offset_s:.6f}",
            (
                "last_localized_position_m: "
                f"{self.last_position[0]:.6f}, "
                f"{self.last_position[1]:.6f}, "
                f"{self.last_position[2]:.6f}"
            ),
            f"recording_frames: {self.recording_frames}",
            f"tested_frames: {self.sampled_frames}",
            f"recording_last_frame: {self.recording_last_index}",
            f"recording_last_timestamp_ns: {self.recording_last_timestamp_ns}",
            f"attempts: {self.attempts}",
            f"successes: {self.successes}",
            f"failures: {self.failures}",
            f"localized_frames: {self.localized}",
            f"sampling: stride={self.stride}, frames={limit}",
            f"max_depth_gap_ms: {self.max_depth_gap_ns / 1_000_000:g}",
            f"max_depth_gap_ns: {self.max_depth_gap_ns}",
            f"max_bridge_ms: {self.max_bridge_ns / 1_000_000:g}",
            f"max_bridge_ns: {self.max_bridge_ns}",
            f"depth_units: {units}",
            "depth_alignment: depth-camera pixels are projected into the color camera; "
            "PnP samples color-camera Z in millimeters",
            "pose_units: estimate_pose multiplies millimeter depth by 0.001; translation is meters",
            "intrinsics: simulate.camera.COLOR "
            f"fx={COLOR.fx:.8f} fy={COLOR.fy:.8f} cx={COLOR.cx:.8f} cy={COLOR.cy:.8f}",
            "pose_direction: P_b = R_ba @ P_a + t_ba",
            "trajectory_composition: T_b0 = T_ba @ T_a0",
            "camera_center: C_b = -R_b0.T @ t_b0, in the first tested frame",
            "pose_inputs: RGB, aligned depth, timestamps, color-camera intrinsics",
            *_selection_lines(self),
            f"note: {self._prose()}",
            f"stall: {self.stall}",
            "failure_reasons:",
        ]
        if self.reasons:
            for reason, count in self.reasons:
                gloss = _REASON_TEXT.get(reason, reason)
                lines.append(f"  {reason}: {count} ({gloss})")
        else:
            lines.append("  none")
        lines.extend(
            [
                "rerun_extract:",
                f"  .venv/bin/python -m extract_bag data/{self.recording}.db3 "
                f"--output out/source/{self.recording}",
                "rerun_trajectory:",
                f"  {self.command}",
                f"elapsed_s: {self.elapsed_s:.1f}",
            ]
        )
        return "\n".join(lines) + "\n"

    def _prose(self) -> str:
        if self.status == "complete":
            assert self.distance_m is not None
            return (
                "The trajectory connects the first frame to the last frame. "
                f"The return distance is {self.distance_m:.4f} m, "
                "the straight-line distance between those camera centers in one frame."
            )
        if self.status == "partial":
            return (
                "The last recording frame was tested, but it is not on the trajectory "
                "connected to the start. The return distance is left empty. "
                f"The last localized frame is {self.last_index}."
            )
        return (
            f"This is a sample run of {self.sampled_frames} frames and does not include "
            "the last recording frame. The return distance is left for a full run."
        )


def estimate_feature_pose(
    method: str,
    gray_a: np.ndarray,
    gray_b: np.ndarray,
    depth_mm: np.ndarray,
    camera_matrix: np.ndarray,
) -> PoseEstimate:
    """Pose from one registered feature method.

    Mutual nearest neighbor, Lowe ratio 0.8, then EPnP-RANSAC on the matches
    that pass the ratio test. ``depth_mm`` is color-aligned depth in
    millimeters. The returned pose is ``P_b = R @ P_a + t`` in meters.
    ``method`` is ``orb`` or ``sift`` from the feature registry.
    """
    if method not in VO_METHODS:
        known = ", ".join(VO_METHODS)
        raise FeatureError(f"unknown method {method!r}. Available: {known}")
    matched = match_method(method, gray_a, gray_b)
    kept = select_matches(matched["matches"]).ratio_kept
    return estimate_pose(kept, depth_mm, camera_matrix)


def estimate_orb_pose(
    gray_a: np.ndarray,
    gray_b: np.ndarray,
    depth_mm: np.ndarray,
    camera_matrix: np.ndarray,
) -> PoseEstimate:
    """ORB pose used by the recorded-frame report figure."""
    return estimate_feature_pose("orb", gray_a, gray_b, depth_mm, camera_matrix)


def failure_reason(estimate: PoseEstimate) -> str:
    """Why ``estimate`` has no pose. Matches the early exits in ``estimate_pose``."""
    if estimate.matches < MIN_POINTS:
        return REASON_MATCHES
    if estimate.with_depth < MIN_POINTS:
        return REASON_DEPTH_POINTS
    return REASON_POSE


def compose_pose(
    rotation_ba: np.ndarray,
    translation_ba: np.ndarray,
    rotation_a0: np.ndarray,
    translation_a0: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """``T_b0 = T_ba @ T_a0`` for ``P = R @ point + t``."""
    rotation_ba_m = np.asarray(rotation_ba, dtype=np.float64)
    translation_ba_m = np.asarray(translation_ba, dtype=np.float64).reshape(3)
    rotation_a0_m = np.asarray(rotation_a0, dtype=np.float64)
    translation_a0_m = np.asarray(translation_a0, dtype=np.float64).reshape(3)
    rotation = rotation_ba_m @ rotation_a0_m
    translation = rotation_ba_m @ translation_a0_m + translation_ba_m
    return rotation, translation


def camera_center(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    """Camera origin in the frame where ``P_cam = rotation @ P + translation``."""
    rotation_m = np.asarray(rotation, dtype=np.float64)
    translation_m = np.asarray(translation, dtype=np.float64).reshape(3)
    return -rotation_m.T @ translation_m


def chain_frames(
    frames: Sequence[Frame],
    estimate: Callable[[Frame, Frame], StepEstimate],
    max_bridge_ns: int,
) -> ChainResult:
    """Walk ``frames`` in order and keep one pose chain from the first frame.

    A target that fails does not become a later source. The next target tries
    the latest successful frame again. A gap longer than ``max_bridge_ns`` is
    recorded and does not call ``estimate``.
    """
    if max_bridge_ns < 0:
        raise ValueError("max_bridge_ns must be >= 0")
    if not frames:
        raise ValueError("need at least one frame")
    origin = frames[0]
    eye = np.eye(3, dtype=np.float64)
    zero = np.zeros(3, dtype=np.float64)
    nodes = [
        TrajectoryNode(
            origin.index,
            origin.global_timestamp_ns,
            None,
            eye,
            zero,
            camera_center(eye, zero),
        )
    ]
    attempts: list[AttemptRecord] = []
    source = origin
    source_rotation = eye
    source_translation = zero
    for target in frames[1:]:
        gap_ns = target.global_timestamp_ns - source.global_timestamp_ns
        if gap_ns < 0:
            raise ValueError("frames must be in time order")
        if gap_ns > max_bridge_ns:
            attempts.append(_attempt(source, target, gap_ns, False, REASON_BRIDGE, 0, 0, 0, None))
            continue
        step = estimate(source, target)
        usable = step.ok and step.rotation is not None and step.translation is not None
        reason = "" if usable else (step.reason or REASON_POSE)
        attempts.append(
            _attempt(
                source,
                target,
                gap_ns,
                usable,
                reason,
                step.matches,
                step.with_depth,
                step.inliers,
                step.reprojection_px,
                step.candidates,
                step.scorable,
                step.kept_scored,
                step.unscorable,
            )
        )
        if not usable or step.rotation is None or step.translation is None:
            continue
        rotation, translation = compose_pose(
            step.rotation, step.translation, source_rotation, source_translation
        )
        nodes.append(
            TrajectoryNode(
                target.index,
                target.global_timestamp_ns,
                source.index,
                np.asarray(rotation, dtype=np.float64).copy(),
                np.asarray(translation, dtype=np.float64).copy(),
                np.asarray(camera_center(rotation, translation), dtype=np.float64).copy(),
            )
        )
        source = target
        source_rotation = rotation
        source_translation = translation
    return ChainResult(tuple(nodes), tuple(attempts))


def sample_frames(frames: Sequence[Frame], stride: int, limit: int) -> tuple[Frame, ...]:
    """Take every ``stride``-th frame. The last frame of the chosen range stays in."""
    if stride < 1:
        raise ValueError("stride must be >= 1")
    if limit < 0:
        raise ValueError("limit must be >= 0")
    if not frames:
        raise ValueError("no frames")
    pool = list(frames) if limit == 0 else list(frames[:limit])
    if not pool:
        raise ValueError("frame limit excludes every frame")
    picked = pool[::stride]
    if picked[-1] is not pool[-1]:
        picked.append(pool[-1])
    return tuple(picked)


def bridge_flags(
    nodes: Sequence[TrajectoryNode],
    sampled: Sequence[Frame],
) -> tuple[bool, ...]:
    """True when a trajectory step skips at least one frame of ``sampled``."""
    position = {frame.index: index for index, frame in enumerate(sampled)}
    flags: list[bool] = []
    for previous, current in zip(nodes, nodes[1:], strict=False):
        flags.append(position[current.index] - position[previous.index] > 1)
    return tuple(flags)


def endpoint_distance(
    nodes: Sequence[TrajectoryNode],
    start_index: int,
    end_index: int,
) -> float | None:
    """Straight-line distance between two localized frames, in meters."""
    located = {node.index: node for node in nodes}
    start = located.get(start_index)
    end = located.get(end_index)
    if start is None or end is None:
        return None
    return float(np.linalg.norm(end.position - start.position))


def read_frames(path: Path) -> list[Frame]:
    """Timestamp rows sorted by ``global_timestamp_ns``. The original index stays."""
    if not path.is_file():
        raise FeatureError(f"timestamp table not found: {path}")
    frames: list[Frame] = []
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            index = row.get("index") or ""
            filename = row.get("filename") or ""
            stamp = row.get("global_timestamp_ns") or ""
            if not index or not filename or not stamp:
                raise FeatureError(f"{path} has a row without index, filename, or global time")
            frames.append(Frame(int(index), filename, int(stamp)))
    if not frames:
        raise FeatureError(f"no frames in {path}")
    frames.sort(key=lambda frame: (frame.global_timestamp_ns, frame.index))
    return frames


def pair_depth(
    color: Sequence[Frame],
    depth: Sequence[Frame],
    max_gap_ns: int,
) -> dict[int, DepthMatch | None]:
    """Nearest depth frame for each color frame, or None past ``max_gap_ns``."""
    ordered = sorted(depth, key=lambda frame: (frame.global_timestamp_ns, frame.index))
    stamps = [frame.global_timestamp_ns for frame in ordered]
    paired: dict[int, DepthMatch | None] = {}
    for frame in color:
        found = nearest_stamp(stamps, frame.global_timestamp_ns, max_gap_ns)
        if found is None:
            paired[frame.index] = None
            continue
        partner = ordered[found]
        gap_ns = abs(partner.global_timestamp_ns - frame.global_timestamp_ns)
        paired[frame.index] = DepthMatch(partner, gap_ns)
    return paired


def recorded_depth_units(dataset: Path) -> float | None:
    """Depth scale from extraction metadata, in meters per raw unit."""
    path = dataset / "metadata.json"
    if not path.is_file():
        return None
    loaded: object = json.loads(path.read_text())
    streams = _json_field(loaded, "streams")
    depth = _json_field(streams, "depth")
    text = _json_field(depth, "depth_units")
    if not isinstance(text, str) or not text:
        return None
    return float(text)


def estimate_between(
    dataset: Path,
    source: Frame,
    target: Frame,
    depth_of: Mapping[int, DepthMatch | None],
    camera_matrix: np.ndarray,
    cache: dict[int, tuple[np.ndarray, np.ndarray]],
    method: str = "orb",
    reliability: str = "off",
    imu: tuple[Sequence[ImuReading], Sequence[ImuReading]] | None = None,
    reliability_seed: int = 11,
) -> StepEstimate:
    """Pose of ``target`` from ``source``. Only this pair's images are loaded."""
    partner = depth_of.get(source.index)
    if partner is None:
        return _failed(REASON_DEPTH_GAP)
    if source.index not in cache:
        cache.clear()
        gray = _read_gray(dataset / "rgb" / source.filename)
        depth = _read_depth(dataset / "depth" / partner.frame.filename)
        if gray is None or depth is None:
            return _failed(REASON_IMAGE)
        cache[source.index] = (gray, align_depth_to_color(depth))
    gray_b = _read_gray(dataset / "rgb" / target.filename)
    if gray_b is None:
        return _failed(REASON_IMAGE)
    gray_a, depth_mm = cache[source.index]
    if reliability == "off":
        pose = estimate_feature_pose(method, gray_a, gray_b, depth_mm, camera_matrix)
        return _pose_step(pose, pose.matches, 0, 0, 0)
    if reliability not in RELIABILITY_MODES:
        raise FeatureError(f"unknown reliability {reliability!r}")
    matched = match_method(method, gray_a, gray_b)
    kept = select_matches(matched["matches"]).ratio_kept
    motion = None
    if imu is not None:
        motion = color_motion(
            imu[0],
            imu[1],
            source.global_timestamp_ns,
            target.global_timestamp_ns,
        )
    scores = score_match_pairs(kept, depth_mm, motion, camera_matrix)
    decision = filter_scored_matches(
        kept,
        scores,
        reliability,
        seed=reliability_seed,
        source_index=source.index,
        target_index=target.index,
    )
    pose = estimate_pose(decision.kept, depth_mm, camera_matrix)
    return _pose_step(
        pose,
        decision.candidates,
        decision.scorable,
        decision.kept_scored,
        decision.unscorable,
    )


def write_trajectory_csv(path: Path, nodes: Sequence[TrajectoryNode]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        rotation_fields = [f"r{row}{column}" for row in range(3) for column in range(3)]
        writer.writerow(
            ["frame", "timestamp_ns", "x_m", "y_m", "z_m", "source_frame", *rotation_fields]
        )
        for node in nodes:
            source = "" if node.source_index is None else str(node.source_index)
            x_m, y_m, z_m = (float(value) for value in node.position)
            rotation = np.asarray(node.rotation, dtype=np.float64)
            pose_fields = [
                format_float64(x_m),
                format_float64(y_m),
                format_float64(z_m),
                source,
            ]
            pose_fields.extend(
                format_float64(float(rotation[row, column]))
                for row in range(3)
                for column in range(3)
            )
            writer.writerow([node.index, node.timestamp_ns, *pose_fields])


def write_attempts_csv(
    path: Path,
    attempts: Sequence[AttemptRecord],
    depth_of: Mapping[int, DepthMatch | None],
) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "source_frame",
                "target_frame",
                "source_timestamp_ns",
                "target_timestamp_ns",
                "gap_ns",
                "success",
                "reason",
                "matches",
                "with_depth",
                "inliers",
                "median_reprojection_px",
                "depth_frame",
                "depth_gap_ns",
                "candidates",
                "scorable",
                "kept_scored",
                "unscorable",
            ]
        )
        for attempt in attempts:
            partner = depth_of.get(attempt.source_index)
            if partner is None:
                depth_frame, depth_gap = "", ""
            else:
                depth_frame, depth_gap = str(partner.frame.index), str(partner.gap_ns)
            if attempt.reprojection_px is None:
                reprojection = ""
            else:
                reprojection = f"{attempt.reprojection_px:.6f}"
            writer.writerow(
                [
                    attempt.source_index,
                    attempt.target_index,
                    attempt.source_timestamp_ns,
                    attempt.target_timestamp_ns,
                    attempt.gap_ns,
                    "success" if attempt.ok else "failure",
                    attempt.reason,
                    attempt.matches,
                    attempt.with_depth,
                    attempt.inliers,
                    reprojection,
                    depth_frame,
                    depth_gap,
                    attempt.candidates,
                    attempt.scorable,
                    attempt.kept_scored,
                    attempt.unscorable,
                ]
            )


def write_trajectory_plot(
    path: Path,
    nodes: Sequence[TrajectoryNode],
    bridged: Sequence[bool],
    title: str,
    marks: Sequence[PlotMark] = (),
    extra: Sequence[PlotSeries] = (),
) -> None:
    """Top view (x, z) and side view (x, y) in meters, in the first camera frame.

    ``marks`` that name a frame without a pose are listed in the legend only.
    ``extra`` lines share the same axes. An empty extra list draws no second trajectory.
    """
    if len(bridged) != max(0, len(nodes) - 1):
        raise ValueError("bridged flags must match the steps between nodes")
    for series in extra:
        _check_breaks(series.positions, series.breaks, series.name)
    width, height = 1180, 760 if extra else 720
    parts = _svg_header(width, height, title)
    positions = np.vstack([node.position for node in nodes])
    for left, label, y_axis in (
        (80, "Top view: x right, z forward", 2),
        (680, "Side view: x right, y down", 1),
    ):
        _draw_panel(
            parts, positions, bridged, nodes, left, 56, 480, 460, label, 0, y_axis, marks, extra
        )
    _draw_legend(parts, 80, 620, extra)
    if marks:
        _draw_mark_legend(parts, marks, {node.index for node in nodes}, 80, 700 if extra else 655)
    parts.append("</svg>")
    path.write_text("\n".join(parts) + "\n")


def write_series_plot(
    path: Path,
    series: Sequence[PlotSeries],
    title: str,
    *,
    origin: np.ndarray | None = None,
    end: np.ndarray | None = None,
    end_label: str = "",
) -> None:
    """Top and side views of named polylines, in meters, with one shared equal scale."""
    if not series:
        raise ValueError("a spatial plot needs at least one series")
    for item in series:
        _check_breaks(item.positions, item.breaks, item.name)
    width, height = 1180, 720
    parts = _svg_header(width, height, title)
    for left, label, y_axis in (
        (80, "Top view: x right, z forward", 2),
        (680, "Side view: x right, y down", 1),
    ):
        _draw_series_panel(
            parts, series, left, 56, 480, 460, label, 0, y_axis, origin, end, end_label
        )
    _draw_series_legend(parts, series, 80, 640, origin is not None, end is not None)
    parts.append("</svg>")
    path.write_text("\n".join(parts) + "\n")


def write_orientation_plot(
    path: Path,
    series: Sequence[TimeSeries],
    title: str,
    marks: Sequence[tuple[float, str, str]] = (),
) -> None:
    """Rotation from the shared start, in degrees, against time in seconds."""
    if not series:
        raise ValueError("an orientation plot needs at least one series")
    for item in series:
        _check_breaks(item.values, item.breaks, item.name)
        if len(item.times_s) != len(item.values):
            raise ValueError(f"{item.name} times and values have different lengths")
    width, height = 1100, 640
    parts = _svg_header(width, height, title)
    _draw_time_panel(parts, series, marks, 90, 56, 960, 480)
    _draw_series_legend(parts, series, 90, 590, False, False)
    parts.append("</svg>")
    path.write_text("\n".join(parts) + "\n")


def _svg_header(width: int, height: int, title: str) -> list[str]:
    return [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" xml:lang="en">',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="{width / 2:.1f}" y="32" text-anchor="middle" {_FONT} font-size="18">'
        f"{html.escape(title)}</text>",
    ]


def _check_breaks(values: np.ndarray, breaks: tuple[bool, ...], name: str) -> None:
    if len(values) == 0:
        raise ValueError(f"{name} has no points")
    if breaks and len(breaks) != len(values) - 1:
        raise ValueError(f"{name} breaks must match the segments between points")


def run(
    dataset: Path,
    output: Path,
    *,
    stride: int = 1,
    frame_limit: int = 0,
    max_depth_gap_ns: int = MAX_DEPTH_GAP_NS,
    max_bridge_ns: int = MAX_BRIDGE_NS,
    command: str = "",
    method: str = "orb",
    reliability: str = "off",
    reliability_seed: int = 11,
) -> LoopSummary:
    """Estimate one trajectory and write the plot, CSVs, and summary."""
    started = time.perf_counter()
    if max_depth_gap_ns < 0 or max_bridge_ns < 0:
        raise FeatureError("time limits must be >= 0")
    if method not in VO_METHODS:
        known = ", ".join(VO_METHODS)
        raise FeatureError(f"unknown method {method!r}. Available: {known}")
    if reliability not in RELIABILITY_MODES:
        known = ", ".join(RELIABILITY_MODES)
        raise FeatureError(f"unknown reliability {reliability!r}. Available: {known}")
    color = read_frames(dataset / "rgb_timestamps.csv")
    depth = read_frames(dataset / "depth_timestamps.csv")
    depth_units = _checked_depth_units(dataset)
    depth_of = pair_depth(color, depth, max_depth_gap_ns)
    sampled = sample_frames(color, stride, frame_limit)
    camera_matrix = COLOR.matrix()
    cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    imu = None if reliability == "off" else load_recording_imu(dataset)
    total = max(0, len(sampled) - 1)
    done = {"n": 0, "localized": 1}

    def estimate(source: Frame, target: Frame) -> StepEstimate:
        step = estimate_between(
            dataset,
            source,
            target,
            depth_of,
            camera_matrix,
            cache,
            method,
            reliability,
            imu,
            reliability_seed,
        )
        done["n"] += 1
        if step.ok:
            done["localized"] += 1
        if done["n"] == 1 or done["n"] % 50 == 0 or done["n"] == total:
            print(
                f"pose {done['n']}/{total}: frame {source.index} -> {target.index} "
                f"localized {done['localized']}",
                flush=True,
            )
        return step

    print(
        f"{dataset.name}: {len(sampled)} test frames from {len(color)} RGB frames, "
        f"method {method}, reliability {reliability}, seed {reliability_seed}, stride {stride}, "
        f"depth gap {max_depth_gap_ns / 1_000_000:g} ms, "
        f"bridge {max_bridge_ns / 1_000_000:g} ms",
        flush=True,
    )
    chain = chain_frames(sampled, estimate, max_bridge_ns)
    summary = _summary(
        dataset,
        output,
        color,
        sampled,
        chain,
        stride,
        frame_limit,
        max_depth_gap_ns,
        max_bridge_ns,
        depth_units,
        command,
        time.perf_counter() - started,
        method,
        reliability,
        reliability_seed if reliability == "random" else None,
    )
    output.mkdir(parents=True, exist_ok=True)
    write_trajectory_csv(output / "trajectory.csv", chain.nodes)
    write_attempts_csv(output / "attempts.csv", chain.attempts, depth_of)
    write_trajectory_plot(
        output / "trajectory.svg",
        chain.nodes,
        bridge_flags(chain.nodes, sampled),
        _plot_title(dataset.name, method, reliability, reliability_seed, summary.status),
    )
    (output / "summary.txt").write_text(summary.text())
    print(summary.text(), end="")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Chain RGB-D poses for one extracted recording.")
    parser.add_argument("--dataset", type=Path, default=None, help="Extracted recording directory")
    parser.add_argument("--list", action="store_true", help="List extracted recordings.")
    parser.add_argument("--bag", action="append", default=None, help="Recording id.")
    parser.add_argument("--all", action="store_true", help="Run every extracted recording.")
    parser.add_argument("--input", type=Path, default=None, help="One extracted recording.")
    parser.add_argument("--source", type=Path, default=None, help="Folder of extracts.")
    parser.add_argument("--out", type=Path, default=None, help="Output directory")
    parser.add_argument("--stride", type=int, default=1, help="Keep every Nth RGB frame")
    parser.add_argument("--frames", type=int, default=0, help="First N RGB frames; 0 means all")
    parser.add_argument(
        "--method",
        choices=VO_METHODS,
        default="orb",
        help="Feature method. Omitted commands keep ORB.",
    )
    parser.add_argument(
        "--max-depth-gap-ms",
        type=float,
        default=MAX_DEPTH_GAP_NS / 1_000_000,
        help="Largest RGB-to-depth timestamp gap, in milliseconds",
    )
    parser.add_argument(
        "--max-bridge-ms",
        type=float,
        default=MAX_BRIDGE_NS / 1_000_000,
        help="Largest gap a pose may span back to the last success, in milliseconds",
    )
    parser.add_argument(
        "--reliability",
        choices=RELIABILITY_MODES,
        default="off",
        help="off keeps every ratio-tested pair. The other modes keep 90 percent of scored pairs.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=11,
        help="Seed for --reliability random. Combined with the source and target frame.",
    )
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    if args.stride < 1 or args.frames < 0:
        print("error: --stride must be >= 1 and --frames must be >= 0", file=sys.stderr)
        return 1
    if args.max_depth_gap_ms < 0 or args.max_bridge_ms < 0:
        print("error: time limits must be >= 0", file=sys.stderr)
        return 1
    if args.seed < 0:
        print("error: --seed must be >= 0", file=sys.stderr)
        return 1
    from .cli_select import REPO, extract_ids, selected_extracts

    source = args.source or (REPO / "out" / "source")
    if args.list:
        found = extract_ids(source)
        if not found:
            print(f"No extracts in {source}")
        for name in found:
            print(name)
        return 0
    given = args.dataset or args.input
    if given is None and (args.bag or args.all):
        try:
            datasets = selected_extracts(None, args.bag, args.all, source)
        except (FileNotFoundError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        for dataset in datasets:
            forwarded = [
                "--dataset",
                str(dataset),
                "--stride",
                str(args.stride),
                "--frames",
                str(args.frames),
                "--method",
                str(args.method),
                "--max-depth-gap-ms",
                f"{args.max_depth_gap_ms:g}",
                "--max-bridge-ms",
                f"{args.max_bridge_ms:g}",
                "--reliability",
                str(args.reliability),
                "--seed",
                str(args.seed),
            ]
            if args.out is not None:
                destination = args.out / dataset.name if len(datasets) > 1 else args.out
                forwarded.extend(["--out", str(destination)])
            code = main(forwarded)
            if code != 0:
                return code
        return 0
    if given is None:
        print(
            "No recording selected. Use --dataset, --input, --bag, --all, or --list.",
            file=sys.stderr,
        )
        return 2
    dataset = given
    output = args.out or Path("out/feature/loop_vo") / dataset.name
    command_argv = [
        ".venv/bin/python",
        "-m",
        "features.loop_vo",
        "--dataset",
        str(dataset),
        "--out",
        str(output),
        "--stride",
        str(args.stride),
        "--frames",
        str(args.frames),
        "--method",
        str(args.method),
        "--max-depth-gap-ms",
        f"{args.max_depth_gap_ms:g}",
        "--max-bridge-ms",
        f"{args.max_bridge_ms:g}",
        "--reliability",
        str(args.reliability),
    ]
    if args.reliability == "random":
        command_argv.extend(["--seed", str(args.seed)])
    command = shlex.join(command_argv)
    try:
        run(
            dataset,
            output,
            stride=args.stride,
            frame_limit=args.frames,
            max_depth_gap_ns=int(round(args.max_depth_gap_ms * 1_000_000)),
            max_bridge_ns=int(round(args.max_bridge_ms * 1_000_000)),
            command=command,
            method=str(args.method),
            reliability=str(args.reliability),
            reliability_seed=int(args.seed),
        )
    except FeatureError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


def _attempt(
    source: Frame,
    target: Frame,
    gap_ns: int,
    ok: bool,
    reason: str,
    matches: int,
    with_depth: int,
    inliers: int,
    reprojection_px: float | None,
    candidates: int = 0,
    scorable: int = 0,
    kept_scored: int = 0,
    unscorable: int = 0,
) -> AttemptRecord:
    return AttemptRecord(
        source.index,
        target.index,
        source.global_timestamp_ns,
        target.global_timestamp_ns,
        gap_ns,
        ok,
        reason,
        matches,
        with_depth,
        inliers,
        reprojection_px,
        candidates,
        scorable,
        kept_scored,
        unscorable,
    )


def _failed(reason: str) -> StepEstimate:
    return StepEstimate(False, reason, 0, 0, 0, None, None, None)


def _pose_step(
    pose: PoseEstimate,
    candidates: int = 0,
    scorable: int = 0,
    kept_scored: int = 0,
    unscorable: int = 0,
) -> StepEstimate:
    ok = pose.ok and pose.rotation is not None and pose.translation is not None
    return StepEstimate(
        ok,
        "" if ok else failure_reason(pose),
        pose.matches,
        pose.with_depth,
        pose.inliers,
        pose.rotation,
        pose.translation,
        pose.median_reprojection_px,
        candidates,
        scorable,
        kept_scored,
        unscorable,
    )


def load_recording_imu(
    dataset: Path,
) -> tuple[tuple[ImuReading, ...], tuple[ImuReading, ...]] | None:
    """Gyro and accelerometer used to predict the color-camera motion, or None."""
    gyro_path = dataset / "gyro.csv"
    accel_path = dataset / "accel.csv"
    if not gyro_path.is_file() or not accel_path.is_file():
        return None
    return (tuple(load_imu_csv(gyro_path, "gyro")), tuple(load_imu_csv(accel_path, "accel")))


def color_motion(
    gyro: Sequence[ImuReading],
    accel: Sequence[ImuReading],
    start_ns: int,
    end_ns: int,
) -> PredictedMotion | None:
    """Color-camera motion for scoring, or None when the IMU does not cover the interval.

    A positive duration is not enough. Both sensors need a sample inside
    ``[start_ns, end_ns]``. The returned value is only for ranking landmarks.
    Angular evaluation uses :func:`features.motion_support.assess_motion`.
    """
    return assess_motion(gyro, accel, start_ns, end_ns).prediction()


def _plot_title(
    recording: str,
    method: str,
    reliability: str,
    seed: int,
    status: str,
) -> str:
    if reliability == "random":
        return f"{recording} {method} random seed {seed} {status}"
    return f"{recording} {method} {reliability} {status}"


def _selection_lines(summary: LoopSummary) -> list[str]:
    if summary.reliability == "off":
        return ["selection: off"]
    fraction = f"{summary.keep_fraction:.0%}"
    labels = {
        "residual": "pixel residual only",
        "spatial": "two-frame neighborhood score",
        "random": "same count drawn at random",
    }
    label = labels.get(summary.reliability, summary.reliability)
    if summary.reliability == "random":
        selection = (
            f"selection: random ({label}; keep {fraction} of scorable pairs without replacement)"
        )
    else:
        selection = (
            f"selection: {summary.reliability} ({label}; keep the top {fraction} of scorable pairs)"
        )
    lines = [
        selection,
        f"estimate: {SELECTION_LABEL}",
    ]
    if summary.reliability == "random":
        lines.append(f"random_seed: {summary.random_seed}")
        lines.append("draw: SeedSequence([seed, source frame, target frame]) without replacement")
    lines.extend(
        [
            "score inputs: source and target SIFT pixels; depth is the shared aligned "
            "source depth, millimeters times 0.001",
            "motion prediction: basic IMU, mapped into the color camera with "
            "motion_imu_to_color; the interval is this attempt's two timestamps",
            "unscorable: missing valid depth, missing IMU prediction, or fewer than 4 "
            "neighbors. Those pairs are not ranked and all go into PnP",
        ]
    )
    if summary.candidate_matches == 0:
        lines.append("scorable_fraction: missing (no candidate pairs)")
        lines.append("excluded_fraction: missing")
        return lines
    scored = summary.scorable_matches / summary.candidate_matches
    lines.append(
        f"scorable_fraction: {scored:.6f} ({summary.scorable_matches}/{summary.candidate_matches})"
    )
    lines.append(f"unscorable_pairs: {summary.unscorable_matches}")
    if summary.scorable_matches == 0:
        lines.append("excluded_fraction: missing (no scorable pairs)")
        return lines
    excluded = summary.scorable_matches - summary.kept_scored_matches
    lines.append(
        f"excluded_fraction: {excluded / summary.scorable_matches:.6f} "
        f"({excluded}/{summary.scorable_matches})"
    )
    lines.append(f"kept_fraction: {summary.kept_scored_matches / summary.scorable_matches:.6f}")
    return lines


def _read_gray(path: Path) -> np.ndarray | None:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        return None
    return np.asarray(image)


def _read_depth(path: Path) -> np.ndarray | None:
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        return None
    return np.asarray(image)


def _json_field(value: object, key: str) -> object | None:
    if not isinstance(value, dict):
        return None
    return cast("dict[object, object]", value).get(key)


def _checked_depth_units(dataset: Path) -> float | None:
    units = recorded_depth_units(dataset)
    if units is None:
        return None
    if abs(units - DEPTH_UNIT_M) > 1e-6:
        raise FeatureError(
            f"{dataset} depth_units is {units}, while pose estimation uses {DEPTH_UNIT_M}"
        )
    return units


def _summary(
    dataset: Path,
    output: Path,
    color: Sequence[Frame],
    sampled: Sequence[Frame],
    chain: ChainResult,
    stride: int,
    frame_limit: int,
    max_depth_gap_ns: int,
    max_bridge_ns: int,
    depth_units: float | None,
    command: str,
    elapsed_s: float,
    method: str,
    reliability: str,
    random_seed: int | None,
) -> LoopSummary:
    last = chain.nodes[-1]
    origin = chain.nodes[0]
    covers_end = sampled[0].index == color[0].index and sampled[-1].index == color[-1].index
    distance = endpoint_distance(chain.nodes, color[0].index, color[-1].index)
    connected = covers_end and distance is not None
    if connected:
        status = "complete"
    elif covers_end:
        status = "partial"
        distance = None
    else:
        status = "sample"
        distance = None
    reasons: dict[str, int] = {}
    for attempt in chain.attempts:
        if attempt.ok:
            continue
        reasons[attempt.reason] = reasons.get(attempt.reason, 0) + 1
    successes = sum(1 for attempt in chain.attempts if attempt.ok)
    position = (float(last.position[0]), float(last.position[1]), float(last.position[2]))
    return LoopSummary(
        dataset.name,
        method,
        dataset,
        output,
        status,
        distance,
        connected,
        covers_end,
        len(chain.attempts),
        successes,
        len(chain.attempts) - successes,
        len(chain.nodes),
        last.index,
        last.timestamp_ns,
        (last.timestamp_ns - origin.timestamp_ns) / 1_000_000_000,
        (position[0], position[1], position[2]),
        len(color),
        len(sampled),
        color[-1].index,
        color[-1].global_timestamp_ns,
        origin.timestamp_ns,
        stride,
        frame_limit,
        max_depth_gap_ns,
        max_bridge_ns,
        depth_units,
        tuple(reasons.items()),
        _stall(chain),
        command,
        elapsed_s,
        reliability,
        KEEP_FRACTION,
        sum(attempt.candidates for attempt in chain.attempts),
        sum(attempt.scorable for attempt in chain.attempts),
        sum(attempt.kept_scored for attempt in chain.attempts),
        sum(attempt.unscorable for attempt in chain.attempts),
        random_seed,
    )


def _stall(chain: ChainResult) -> str:
    last = chain.nodes[-1]
    exceeded = [
        attempt
        for attempt in chain.attempts
        if attempt.reason == REASON_BRIDGE and attempt.source_index == last.index
    ]
    if exceeded:
        first = exceeded[0]
        return (
            f"Frame {first.target_index} is {first.gap_ns / 1_000_000:.1f} ms after the "
            f"latest success at frame {last.index}, past the bridge limit, so it stays "
            "off this trajectory."
        )
    failed = [attempt for attempt in chain.attempts if not attempt.ok]
    if failed:
        attempt = failed[-1]
        gloss = _REASON_TEXT.get(attempt.reason, attempt.reason)
        return (
            f"The last failure is frame {attempt.source_index} -> frame {attempt.target_index}: "
            f"{attempt.reason} ({gloss})."
        )
    return "Every tested frame is on the trajectory."


def _draw_panel(
    parts: list[str],
    positions: np.ndarray,
    bridged: Sequence[bool],
    nodes: Sequence[TrajectoryNode],
    left: float,
    top: float,
    plot_w: float,
    plot_h: float,
    label: str,
    x_axis: int,
    y_axis: int,
    marks: Sequence[PlotMark] = (),
    extra: Sequence[PlotSeries] = (),
) -> None:
    clouds = [positions[:, x_axis]]
    other = [positions[:, y_axis]]
    for series in extra:
        clouds.append(series.positions[:, x_axis])
        other.append(series.positions[:, y_axis])
    x_low, x_high, y_low, y_high = _equal_aspect(
        np.concatenate(clouds), np.concatenate(other), plot_w, plot_h
    )
    font = _FONT

    def sx(value: float) -> float:
        return left + (value - x_low) / (x_high - x_low) * plot_w

    def sy(value: float) -> float:
        return top + (y_high - value) / (y_high - y_low) * plot_h

    parts.append(
        f'<rect x="{left:.1f}" y="{top:.1f}" width="{plot_w:.1f}" height="{plot_h:.1f}" '
        'fill="#f8fafc" stroke="#cbd5e1"/>'
    )
    for tick in _ticks(x_low, x_high):
        x = sx(tick)
        parts.append(
            f'<line x1="{x:.1f}" y1="{top:.1f}" x2="{x:.1f}" y2="{top + plot_h:.1f}" '
            'stroke="#e2e8f0"/>'
        )
        parts.append(
            f'<text x="{x:.1f}" y="{top + plot_h + 18:.1f}" text-anchor="middle" {font} '
            f'font-size="12" fill="#334155">{_tick_label(tick, x_high - x_low)}</text>'
        )
    for tick in _ticks(y_low, y_high):
        y = sy(tick)
        parts.append(
            f'<line x1="{left:.1f}" y1="{y:.1f}" x2="{left + plot_w:.1f}" y2="{y:.1f}" '
            'stroke="#e2e8f0"/>'
        )
        parts.append(
            f'<text x="{left - 8:.1f}" y="{y + 4:.1f}" text-anchor="end" {font} '
            f'font-size="12" fill="#334155">{_tick_label(tick, y_high - y_low)}</text>'
        )
    names = ("x (m)", "y (m)", "z (m)")
    parts.append(
        f'<text x="{left + plot_w / 2:.1f}" y="{top + plot_h + 40:.1f}" text-anchor="middle" '
        f'{font} font-size="14">{names[x_axis]}</text>'
    )
    parts.append(
        f'<text x="{left - 52:.1f}" y="{top + plot_h / 2:.1f}" text-anchor="middle" {font} '
        f'font-size="14" transform="rotate(-90 {left - 52:.1f} {top + plot_h / 2:.1f})">'
        f"{names[y_axis]}</text>"
    )
    parts.append(
        f'<text x="{left + 12:.1f}" y="{top + 22:.1f}" {font} font-size="14" fill="#0f172a">'
        f"{html.escape(label)}</text>"
    )
    for index, is_bridged in enumerate(bridged):
        x1, y1 = float(positions[index, x_axis]), float(positions[index, y_axis])
        x2, y2 = float(positions[index + 1, x_axis]), float(positions[index + 1, y_axis])
        color = "#d97706" if is_bridged else "#1d4ed8"
        dash = ' stroke-dasharray="7 4"' if is_bridged else ""
        parts.append(
            f'<line x1="{sx(x1):.1f}" y1="{sy(y1):.1f}" x2="{sx(x2):.1f}" y2="{sy(y2):.1f}" '
            f'stroke="{color}" stroke-width="2"{dash}/>'
        )
    for series in extra:
        _append_polyline(
            parts,
            series.positions[:, x_axis],
            series.positions[:, y_axis],
            series.breaks,
            series.color,
            sx,
            sy,
        )
    start_x = float(positions[0, x_axis])
    start_y = float(positions[0, y_axis])
    end_x = float(positions[-1, x_axis])
    end_y = float(positions[-1, y_axis])
    parts.append(
        f'<circle cx="{sx(start_x):.1f}" cy="{sy(start_y):.1f}" r="6" '
        'fill="#15803d" stroke="#ffffff"/>'
    )
    parts.append(
        f'<rect x="{sx(end_x) - 5:.1f}" y="{sy(end_y) - 5:.1f}" width="10" height="10" '
        'fill="#b91c1c" stroke="#ffffff"/>'
    )
    parts.append(
        f'<text x="{sx(end_x) + 8:.1f}" y="{sy(end_y) - 8:.1f}" {font} '
        'font-size="12" fill="#7f1d1d">'
        f"frame {nodes[-1].index}</text>"
    )
    row_of = {node.index: row for row, node in enumerate(nodes)}
    for offset, mark in enumerate(marks):
        row = row_of.get(mark.index)
        if row is None:
            continue
        x = sx(float(positions[row, x_axis]))
        y = sy(float(positions[row, y_axis]))
        parts.append(
            f'<polygon points="{x:.1f},{y - 8:.1f} {x + 8:.1f},{y:.1f} {x:.1f},{y + 8:.1f} '
            f'{x - 8:.1f},{y:.1f}" fill="none" stroke="{mark.color}" stroke-width="2.5"/>'
        )
        parts.append(
            f'<text x="{x + 10:.1f}" y="{y + 16 + 14 * offset:.1f}" {font} '
            f'font-size="12" fill="{mark.color}">{html.escape(mark.label)}</text>'
        )


def _draw_mark_legend(
    parts: list[str],
    marks: Sequence[PlotMark],
    located: set[int],
    left: float,
    top: float,
) -> None:
    font = _FONT
    x = left
    for mark in marks:
        text = mark.label if mark.index in located else f"{mark.label} (not localized)"
        parts.append(
            f'<polygon points="{x + 14:.1f},{top - 7:.1f} {x + 21:.1f},{top:.1f} '
            f'{x + 14:.1f},{top + 7:.1f} {x + 7:.1f},{top:.1f}" fill="none" '
            f'stroke="{mark.color}" stroke-width="2.5"/>'
        )
        parts.append(
            f'<text x="{x + 34:.1f}" y="{top + 4:.1f}" {font} font-size="13">'
            f"{html.escape(text)}</text>"
        )
        x += 34 + 14 * len(text) + 30


def _draw_legend(
    parts: list[str], left: float, top: float, extra: Sequence[PlotSeries] = ()
) -> None:
    font = _FONT
    entries = [
        ("#1d4ed8", "RGB-D VO", False),
        ("#d97706", "Bridged gap", True),
        ("#15803d", "Start", False),
        ("#b91c1c", "Last localized frame", False),
    ]
    x = left
    for color, label, dashed in entries:
        dash = ' stroke-dasharray="7 4"' if dashed else ""
        parts.append(
            f'<line x1="{x:.1f}" y1="{top:.1f}" x2="{x + 28:.1f}" y2="{top:.1f}" '
            f'stroke="{color}" stroke-width="3"{dash}/>'
        )
        parts.append(
            f'<text x="{x + 34:.1f}" y="{top + 4:.1f}" {font} font-size="13">'
            f"{html.escape(label)}</text>"
        )
        x += 180
    x = left
    y = top + 28
    for series in extra:
        parts.append(
            f'<line x1="{x:.1f}" y1="{y:.1f}" x2="{x + 28:.1f}" y2="{y:.1f}" '
            f'stroke="{series.color}" stroke-width="3"/>'
        )
        parts.append(
            f'<text x="{x + 34:.1f}" y="{y + 4:.1f}" {font} font-size="13">'
            f"{html.escape(series.name)}</text>"
        )
        x += 36 + 7 * len(series.name)


def _append_polyline(
    parts: list[str],
    x_values: np.ndarray,
    y_values: np.ndarray,
    breaks: tuple[bool, ...],
    color: str,
    sx: Callable[[float], float],
    sy: Callable[[float], float],
) -> None:
    for index in range(len(x_values) - 1):
        if breaks and breaks[index]:
            continue
        parts.append(
            f'<line x1="{sx(float(x_values[index])):.1f}" y1="{sy(float(y_values[index])):.1f}" '
            f'x2="{sx(float(x_values[index + 1])):.1f}" y2="{sy(float(y_values[index + 1])):.1f}" '
            f'stroke="{color}" stroke-width="2.5"/>'
        )


def _draw_series_panel(
    parts: list[str],
    series: Sequence[PlotSeries],
    left: float,
    top: float,
    plot_w: float,
    plot_h: float,
    label: str,
    x_axis: int,
    y_axis: int,
    origin: np.ndarray | None,
    end: np.ndarray | None,
    end_label: str,
) -> None:
    x_low, x_high, y_low, y_high = _equal_aspect(
        np.concatenate([item.positions[:, x_axis] for item in series]),
        np.concatenate([item.positions[:, y_axis] for item in series]),
        plot_w,
        plot_h,
    )
    sx, sy = _mappers(left, top, plot_w, plot_h, x_low, x_high, y_low, y_high)
    _draw_axes(
        parts,
        left,
        top,
        plot_w,
        plot_h,
        label,
        x_axis,
        y_axis,
        x_low,
        x_high,
        y_low,
        y_high,
        sx,
        sy,
    )
    for item in series:
        _append_polyline(
            parts,
            item.positions[:, x_axis],
            item.positions[:, y_axis],
            item.breaks,
            item.color,
            sx,
            sy,
        )
    if origin is not None:
        parts.append(
            f'<circle cx="{sx(float(origin[x_axis])):.1f}" cy="{sy(float(origin[y_axis])):.1f}" '
            'r="6" fill="#15803d" stroke="#ffffff"/>'
        )
    if end is not None:
        x = sx(float(end[x_axis]))
        y = sy(float(end[y_axis]))
        parts.append(
            f'<rect x="{x - 5:.1f}" y="{y - 5:.1f}" width="10" height="10" '
            'fill="#b91c1c" stroke="#ffffff"/>'
        )
        if end_label:
            parts.append(
                f'<text x="{x + 8:.1f}" y="{y - 8:.1f}" {_FONT} font-size="12" fill="#7f1d1d">'
                f"{html.escape(end_label)}</text>"
            )


def _draw_time_panel(
    parts: list[str],
    series: Sequence[TimeSeries],
    marks: Sequence[tuple[float, str, str]],
    left: float,
    top: float,
    plot_w: float,
    plot_h: float,
) -> None:
    times = np.concatenate([item.times_s for item in series])
    values = np.concatenate([item.values for item in series])
    x_low, x_high, y_low, y_high = _loose_limits(times, values)
    sx, sy = _mappers(left, top, plot_w, plot_h, x_low, x_high, y_low, y_high)
    parts.append(
        f'<rect x="{left:.1f}" y="{top:.1f}" width="{plot_w:.1f}" height="{plot_h:.1f}" '
        'fill="#f8fafc" stroke="#cbd5e1"/>'
    )
    for tick in _ticks(x_low, x_high):
        x = sx(tick)
        parts.append(
            f'<line x1="{x:.1f}" y1="{top:.1f}" x2="{x:.1f}" y2="{top + plot_h:.1f}" '
            'stroke="#e2e8f0"/>'
        )
        parts.append(
            f'<text x="{x:.1f}" y="{top + plot_h + 18:.1f}" text-anchor="middle" {_FONT} '
            f'font-size="12" fill="#334155">{_tick_label(tick, x_high - x_low)}</text>'
        )
    for tick in _ticks(y_low, y_high):
        y = sy(tick)
        parts.append(
            f'<line x1="{left:.1f}" y1="{y:.1f}" x2="{left + plot_w:.1f}" y2="{y:.1f}" '
            'stroke="#e2e8f0"/>'
        )
        parts.append(
            f'<text x="{left - 8:.1f}" y="{y + 4:.1f}" text-anchor="end" {_FONT} '
            f'font-size="12" fill="#334155">{_tick_label(tick, y_high - y_low)}</text>'
        )
    parts.append(
        f'<text x="{left + plot_w / 2:.1f}" y="{top + plot_h + 40:.1f}" text-anchor="middle" '
        f'{_FONT} font-size="14">Time from start (s)</text>'
    )
    parts.append(
        f'<text x="{left - 58:.1f}" y="{top + plot_h / 2:.1f}" text-anchor="middle" {_FONT} '
        f'font-size="14" transform="rotate(-90 {left - 58:.1f} {top + plot_h / 2:.1f})">'
        "Rotation from start (deg)</text>"
    )
    for time_s, mark_label, color in marks:
        x = sx(time_s)
        parts.append(
            f'<line x1="{x:.1f}" y1="{top:.1f}" x2="{x:.1f}" y2="{top + plot_h:.1f}" '
            f'stroke="{color}" stroke-dasharray="4 4"/>'
        )
        parts.append(
            f'<text x="{x + 4:.1f}" y="{top + 16:.1f}" {_FONT} font-size="12" fill="{color}">'
            f"{html.escape(mark_label)}</text>"
        )
    for item in series:
        _append_polyline(parts, item.times_s, item.values, item.breaks, item.color, sx, sy)


def _draw_series_legend(
    parts: list[str],
    series: Sequence[PlotSeries | TimeSeries],
    left: float,
    top: float,
    show_start: bool,
    show_end: bool,
) -> None:
    x = left
    entries: list[tuple[str, str]] = [(item.color, item.name) for item in series]
    if show_start:
        entries.append(("#15803d", "Start"))
    if show_end:
        entries.append(("#b91c1c", "Last frame"))
    for color, label in entries:
        parts.append(
            f'<line x1="{x:.1f}" y1="{top:.1f}" x2="{x + 28:.1f}" y2="{top:.1f}" '
            f'stroke="{color}" stroke-width="3"/>'
        )
        parts.append(
            f'<text x="{x + 34:.1f}" y="{top + 4:.1f}" {_FONT} font-size="13">'
            f"{html.escape(label)}</text>"
        )
        x += 36 + 8 * len(label) + 28


def _mappers(
    left: float,
    top: float,
    plot_w: float,
    plot_h: float,
    x_low: float,
    x_high: float,
    y_low: float,
    y_high: float,
) -> tuple[Callable[[float], float], Callable[[float], float]]:
    def sx(value: float) -> float:
        return left + (value - x_low) / (x_high - x_low) * plot_w

    def sy(value: float) -> float:
        return top + (y_high - value) / (y_high - y_low) * plot_h

    return sx, sy


def _draw_axes(
    parts: list[str],
    left: float,
    top: float,
    plot_w: float,
    plot_h: float,
    label: str,
    x_axis: int,
    y_axis: int,
    x_low: float,
    x_high: float,
    y_low: float,
    y_high: float,
    sx: Callable[[float], float],
    sy: Callable[[float], float],
) -> None:
    parts.append(
        f'<rect x="{left:.1f}" y="{top:.1f}" width="{plot_w:.1f}" height="{plot_h:.1f}" '
        'fill="#f8fafc" stroke="#cbd5e1"/>'
    )
    for tick in _ticks(x_low, x_high):
        x = sx(tick)
        parts.append(
            f'<line x1="{x:.1f}" y1="{top:.1f}" x2="{x:.1f}" y2="{top + plot_h:.1f}" '
            'stroke="#e2e8f0"/>'
        )
        parts.append(
            f'<text x="{x:.1f}" y="{top + plot_h + 18:.1f}" text-anchor="middle" {_FONT} '
            f'font-size="12" fill="#334155">{_tick_label(tick, x_high - x_low)}</text>'
        )
    for tick in _ticks(y_low, y_high):
        y = sy(tick)
        parts.append(
            f'<line x1="{left:.1f}" y1="{y:.1f}" x2="{left + plot_w:.1f}" y2="{y:.1f}" '
            'stroke="#e2e8f0"/>'
        )
        parts.append(
            f'<text x="{left - 8:.1f}" y="{y + 4:.1f}" text-anchor="end" {_FONT} '
            f'font-size="12" fill="#334155">{_tick_label(tick, y_high - y_low)}</text>'
        )
    names = ("x (m)", "y (m)", "z (m)")
    parts.append(
        f'<text x="{left + plot_w / 2:.1f}" y="{top + plot_h + 40:.1f}" text-anchor="middle" '
        f'{_FONT} font-size="14">{names[x_axis]}</text>'
    )
    parts.append(
        f'<text x="{left - 52:.1f}" y="{top + plot_h / 2:.1f}" text-anchor="middle" {_FONT} '
        f'font-size="14" transform="rotate(-90 {left - 52:.1f} {top + plot_h / 2:.1f})">'
        f"{names[y_axis]}</text>"
    )
    parts.append(
        f'<text x="{left + 12:.1f}" y="{top + 22:.1f}" {_FONT} font-size="14" fill="#0f172a">'
        f"{html.escape(label)}</text>"
    )


def _loose_limits(x_values: np.ndarray, y_values: np.ndarray) -> tuple[float, float, float, float]:
    x_low, x_high = _padded(x_values)
    y_low, y_high = _padded(y_values)
    return x_low, x_high, y_low, y_high


def _equal_aspect(
    x_values: np.ndarray,
    y_values: np.ndarray,
    plot_w: float,
    plot_h: float,
) -> tuple[float, float, float, float]:
    x_low, x_high = _padded(x_values)
    y_low, y_high = _padded(y_values)
    data_w = x_high - x_low
    data_h = y_high - y_low
    panel_aspect = plot_w / plot_h
    data_aspect = data_w / data_h
    if data_aspect > panel_aspect:
        extra = data_w / panel_aspect - data_h
        y_low -= extra / 2
        y_high += extra / 2
    else:
        extra = data_h * panel_aspect - data_w
        x_low -= extra / 2
        x_high += extra / 2
    return x_low, x_high, y_low, y_high


def _padded(values: np.ndarray) -> tuple[float, float]:
    low = float(np.min(values))
    high = float(np.max(values))
    if high - low < 1e-6:
        mid = (low + high) / 2
        return mid - 0.5, mid + 0.5
    pad = 0.08 * (high - low)
    return low - pad, high + pad


def _ticks(low: float, high: float) -> list[float]:
    span = high - low
    if span <= 0:
        return [low]
    raw = span / 4
    magnitude = 10 ** math.floor(math.log10(raw))
    step = magnitude
    for factor in (1, 2, 2.5, 5, 10):
        step = factor * magnitude
        if span / step <= 6:
            break
    start = math.ceil(low / step - 1e-9) * step
    ticks: list[float] = []
    value = start
    while value <= high + step * 1e-6:
        if value >= low - step * 1e-6:
            ticks.append(value)
        value += step
    return ticks or [low, high]


def _tick_label(value: float, span: float) -> str:
    if span >= 5:
        return f"{value:.1f}"
    if span >= 0.5:
        return f"{value:.2f}"
    return f"{value:.3f}"


if __name__ == "__main__":
    raise SystemExit(main())
