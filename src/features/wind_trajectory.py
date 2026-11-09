"""Compare reliability selections with one IMU reference.

This is not a loop-closure check. Each selection starts from the same SIFT
pairs and re-estimates the RGB-D pose. ``spatial`` is the existing two-frame
score: neighborhood innovation and neighborhood spread, with temporal,
persistence, depth, and appearance held at 1. It is not the full track model.

The score uses the per-pair ``basic`` IMU prediction, which starts from rest
on that pair. That prediction is not the evaluation reference.

The stationary-start reference is ``imu.trajectory``: one gyro bias and one
mean specific force from the stationary frames, then velocity zeroed at the
first evaluated frame. A clip with no reviewed stationary start uses an
uncalibrated gyro orientation instead, and its translation difference is
``unavailable``. The two references are not aligned to the visual trajectory.

    .venv/bin/python -m features.wind_trajectory
"""

# Numpy norm overloads are partially unknown.
# pyright: reportUnknownMemberType=false

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from imu.basic.method import GRAVITY_WINDOW_S
from imu.calibration import COLOR_TO_IMU
from imu.trajectory import (
    ImuPose,
    estimate_bias,
    integrate_from_rest,
    integrate_interval,
    integrate_orientation,
    integrate_trajectory,
    pose_in_frame,
)
from imu.types import ImuReading
from simulate.camera import COLOR

from .assumed_velocity import (
    ASSUMED_IMU_LEGEND,
    ASSUMED_METHOD,
    assumed_output,
    express_centers,
    integrate_assumed_zero,
    position_gap_m,
)
from .depth_align import align_depth_to_color
from .errors import FeatureError
from .loop_vo import (
    MAX_BRIDGE_NS,
    MAX_DEPTH_GAP_NS,
    REASON_BRIDGE,
    REASON_DEPTH_GAP,
    REASON_IMAGE,
    ChainResult,
    PlotSeries,
    StepEstimate,
    TimeSeries,
    TrajectoryNode,
    camera_center,
    chain_frames,
    color_motion,
    failure_reason,
    load_recording_imu,
    pair_depth,
    read_frames,
    recorded_depth_units,
    write_orientation_plot,
    write_series_plot,
)
from .match import Frame
from .match_reliability import (
    KEEP_FRACTION,
    MIN_NEIGHBORS,
    NEIGHBORHOOD_PX,
    RELIABILITY_MODES,
    filter_scored_matches,
    score_match_pairs,
)
from .registry import match_method
from .run_select import choose_recordings, selection_help
from .selection import select_matches
from .vo import estimate_pose, format_float64, rotation_angle_deg

_REPO = Path(__file__).resolve().parents[2]
DEFAULT_SEED = 11
SPATIAL_TERMS = (
    "Two-frame spatial: rank by neighborhood innovation (spatial) and neighborhood "
    "spread (deformation). Temporal, persistence, depth, and appearance stay at 1. "
    "This is not the full temporal track model. Keep the top 90% of scorable pairs; "
    "unscorable pairs stay in their original order."
)
DEFAULT_GYRO_REASON = (
    "Uncalibrated gyroscope reference: no stationary interval was supplied, so the bias is 0."
)
DEFAULT_TRANSLATION_REASON = (
    "No stationary start or other initial-velocity source, so translation differences are "
    "unavailable. Velocity is not reset to zero at the clip start."
)
UNAVAILABLE = "unavailable"


@dataclass(frozen=True)
class MotionReference:
    """One IMU reference shared by every selection in a clip."""

    rotation: dict[int, np.ndarray]
    pose: dict[int, ImuPose] | None
    gyro_reference: str
    translation_reference: str
    lines: tuple[str, ...]
    gyro_bias: np.ndarray | None = None
    specific_force: np.ndarray | None = None
    gyro_samples: int = 0
    accel_samples: int = 0
    stationary_pose: ImuPose | None = None

    @property
    def translation_available(self) -> bool:
        return self.pose is not None


def run(
    dataset: Path,
    output: Path,
    start_frame: int,
    end_frame: int,
    stationary_start_frame: int | None = None,
    stationary_end_frame: int | None = None,
    seed: int = DEFAULT_SEED,
    *,
    prepared_reference: MotionReference | None = None,
    gyro_reason: str = "",
    translation_reason: str = "",
) -> None:
    """Write trajectory, step, and summary tables for one wind clip.

    Passing both stationary frames keeps the original reference: bias from that
    interval, velocity zero at ``start_frame``. Omitting them integrates gyro
    rotation only, with no bias, and writes translation differences as
    ``unavailable``. ``prepared_reference`` is the carried-velocity reference
    used when a reviewed stationary interval precedes a walking clip.
    """
    if (stationary_start_frame is None) != (stationary_end_frame is None):
        raise ValueError("stationary start and end must be given together")
    if stationary_start_frame is not None and stationary_end_frame is not None:
        if not stationary_start_frame <= stationary_end_frame < start_frame <= end_frame:
            raise ValueError("expected stationary frames immediately before start <= end")
    elif start_frame > end_frame:
        raise ValueError("expected start <= end")
    rgb = read_frames(dataset / "rgb_timestamps.csv")
    by_index = {frame.index: frame for frame in rgb}
    needed = [start_frame, end_frame]
    if stationary_start_frame is not None and stationary_end_frame is not None:
        needed.extend((stationary_start_frame, stationary_end_frame))
    if any(index not in by_index for index in needed):
        raise ValueError("one of the requested frame indexes is missing")
    frames = [frame for frame in rgb if start_frame <= frame.index <= end_frame]
    if [frame.index for frame in frames] != list(range(start_frame, end_frame + 1)):
        raise ValueError("the evaluated frame range has a missing RGB index")
    imu_readings = load_recording_imu(dataset)
    if imu_readings is None:
        raise FeatureError("recording needs both gyro.csv and accel.csv")
    depth_units = recorded_depth_units(dataset)
    if depth_units is None:
        raise FeatureError("recording needs depth_units in metadata.json")
    if abs(depth_units - 0.001) > 1e-6:
        raise FeatureError(f"depth_units {depth_units} is not the 0.001 m/count VO path")
    timestamps = [frame.global_timestamp_ns for frame in frames]
    legacy = (
        prepared_reference is None
        and stationary_start_frame is not None
        and stationary_end_frame is not None
    )
    if prepared_reference is not None:
        reference = prepared_reference
    elif stationary_start_frame is None or stationary_end_frame is None:
        reference = _orientation_reference(
            imu_readings[0],
            timestamps,
            gyro_reason or DEFAULT_GYRO_REASON,
            translation_reason or DEFAULT_TRANSLATION_REASON,
        )
    else:
        reference = _legacy_reference(
            imu_readings,
            timestamps,
            by_index[stationary_start_frame].global_timestamp_ns,
        )
    if reference.pose is not None:
        missing_reference = [stamp for stamp in timestamps if stamp not in reference.rotation]
        if missing_reference:
            raise FeatureError("IMU reference is missing an evaluated frame timestamp")
    depth_frames = pair_depth(
        frames,
        read_frames(dataset / "depth_timestamps.csv"),
        MAX_DEPTH_GAP_NS,
    )
    matrix = COLOR.matrix()
    estimates: dict[tuple[int, int], dict[str, StepEstimate]] = {}
    images: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def load_source(frame: Frame) -> tuple[np.ndarray, np.ndarray] | None:
        cached = images.get(frame.index)
        if cached is not None:
            return cached
        partner = depth_frames[frame.index]
        if partner is None:
            return None
        gray = cv2.imread(str(dataset / "rgb" / frame.filename), cv2.IMREAD_GRAYSCALE)
        raw = cv2.imread(
            str(dataset / "depth" / partner.frame.filename),
            cv2.IMREAD_UNCHANGED,
        )
        if gray is None or raw is None:
            return None
        cached = (np.asarray(gray), align_depth_to_color(np.asarray(raw)))
        images[frame.index] = cached
        return cached

    def estimate(source: Frame, target: Frame, mode: str) -> StepEstimate:
        key = (source.index, target.index)
        if key not in estimates:
            estimates[key] = _estimate_pair(
                dataset,
                source,
                target,
                depth_frames[source.index] is not None,
                load_source(source),
                imu_readings,
                matrix,
                seed,
            )
            print(
                f"pose {source.index} -> {target.index}",
                flush=True,
            )
        return estimates[key][mode]

    chains = {
        mode: chain_frames(
            frames,
            lambda source, target, mode=mode: estimate(source, target, mode),
            MAX_BRIDGE_NS,
        )
        for mode in RELIABILITY_MODES
    }
    succeeded = {
        mode: {
            (attempt.source_index, attempt.target_index) for attempt in chain.attempts if attempt.ok
        }
        for mode, chain in chains.items()
    }
    common_pairs = set(succeeded["off"])
    for pairs in succeeded.values():
        common_pairs &= pairs
    common_frames = {node.index for node in chains["off"].nodes}
    for chain in chains.values():
        common_frames &= {node.index for node in chain.nodes}
    last_shared = _last_shared(frames, common_frames)
    output.mkdir(parents=True, exist_ok=True)
    _write_tables(
        output,
        dataset.name,
        frames,
        stationary_start_frame,
        chains,
        estimates,
        reference,
        common_pairs,
        common_frames,
        last_shared,
        seed,
    )
    if legacy:
        assert stationary_start_frame is not None and stationary_end_frame is not None
        assert reference.gyro_bias is not None and reference.specific_force is not None
        assert reference.stationary_pose is not None
        notes = _notes(
            dataset,
            frames,
            by_index[stationary_start_frame],
            by_index[stationary_end_frame],
            reference.gyro_bias,
            reference.specific_force,
            reference.gyro_samples,
            reference.accel_samples,
            reference.stationary_pose,
            seed,
            len(common_pairs),
            len(common_frames),
        )
    else:
        notes = _moving_notes(
            dataset,
            frames,
            seed,
            len(common_pairs),
            len(common_frames),
            reference,
        )
    (output / "notes.txt").write_text(notes, encoding="utf-8")
    print(notes)
    if not common_pairs:
        raise FeatureError("no frame pair succeeded in every selection")


def _estimate_pair(
    dataset: Path,
    source: Frame,
    target: Frame,
    depth_ok: bool,
    source_image: tuple[np.ndarray, np.ndarray] | None,
    imu_readings: tuple[tuple[ImuReading, ...], tuple[ImuReading, ...]],
    matrix: np.ndarray,
    seed: int,
) -> dict[str, StepEstimate]:
    if not depth_ok:
        return _missing(REASON_DEPTH_GAP)
    if source_image is None:
        return _missing(REASON_IMAGE)
    gray_target = cv2.imread(str(dataset / "rgb" / target.filename), cv2.IMREAD_GRAYSCALE)
    if gray_target is None:
        return _missing(REASON_IMAGE)
    gray_source, depth_mm = source_image
    matched = match_method("sift", gray_source, np.asarray(gray_target))
    candidates = select_matches(matched["matches"]).ratio_kept
    prediction = color_motion(
        imu_readings[0],
        imu_readings[1],
        source.global_timestamp_ns,
        target.global_timestamp_ns,
    )
    scores = score_match_pairs(candidates, depth_mm, prediction, matrix)
    scorable = sum(score.scorable for score in scores)
    results: dict[str, StepEstimate] = {}
    for selection in RELIABILITY_MODES:
        kept = candidates
        kept_scored = scorable
        if selection != "off":
            decision = filter_scored_matches(
                candidates,
                scores,
                selection,
                seed=seed,
                source_index=source.index,
                target_index=target.index,
            )
            kept = decision.kept
            kept_scored = decision.kept_scored
        cv2.setRNGSeed(seed)
        pose = estimate_pose(tuple(kept), depth_mm, matrix)
        results[selection] = StepEstimate(
            pose.ok,
            "" if pose.ok else failure_reason(pose),
            pose.matches,
            pose.with_depth,
            pose.inliers,
            None if pose.rotation is None else np.asarray(pose.rotation, dtype=np.float64).copy(),
            None
            if pose.translation is None
            else np.asarray(pose.translation, dtype=np.float64).reshape(3).copy(),
            pose.median_reprojection_px,
            len(candidates),
            scorable,
            kept_scored,
            len(candidates) - scorable,
        )
    return results


def _missing(reason: str) -> dict[str, StepEstimate]:
    step = StepEstimate(False, reason, 0, 0, 0, None, None, None)
    return dict.fromkeys(RELIABILITY_MODES, step)


def _last_shared(frames: Sequence[Frame], common_frames: set[int]) -> int | None:
    for frame in reversed(frames):
        if frame.index in common_frames and frame.index != frames[0].index:
            return frame.index
    return None


def _write_tables(
    output: Path,
    recording: str,
    frames: Sequence[Frame],
    stationary_start_frame: int | None,
    chains: dict[str, ChainResult],
    estimates: dict[tuple[int, int], dict[str, StepEstimate]],
    reference: MotionReference,
    common_pairs: set[tuple[int, int]],
    common_frames: set[int],
    last_shared: int | None,
    seed: int,
) -> None:
    position_rows: list[list[object]] = []
    step_rows: list[list[object]] = []
    summary_rows: list[list[object]] = []
    available = reference.translation_available
    coverage = f"{len(common_pairs)}/{max(0, len(frames) - 1)}"
    for frame in frames:
        position_rows.append(_reference_row(frame, reference))
    for mode in RELIABILITY_MODES:
        chain = chains[mode]
        step_positions: list[float] = []
        step_angles: list[float] = []
        failed = 0
        bridged_ok = 0
        bridge_rejected = 0
        for attempt in chain.attempts:
            if not attempt.ok:
                failed += 1
            if attempt.reason == REASON_BRIDGE:
                bridge_rejected += 1
            if attempt.ok and attempt.target_index - attempt.source_index > 1:
                bridged_ok += 1
            key = (attempt.source_index, attempt.target_index)
            step = estimates.get(key, {}).get(mode)
            position_gap: float | None = None
            angle_gap: float | None = None
            pose_ready = (
                step is not None
                and attempt.ok
                and step.rotation is not None
                and step.translation is not None
            )
            gyro_ready = (
                attempt.source_timestamp_ns in reference.rotation
                and attempt.target_timestamp_ns in reference.rotation
            )
            if pose_ready and gyro_ready:
                assert (
                    step is not None and step.rotation is not None and step.translation is not None
                )
                angle_gap = _rotation_gap(
                    step.rotation,
                    reference.rotation[attempt.source_timestamp_ns],
                    reference.rotation[attempt.target_timestamp_ns],
                )
                if available and reference.pose is not None:
                    relative_imu = pose_in_frame(
                        reference.pose[attempt.source_timestamp_ns],
                        reference.pose[attempt.target_timestamp_ns],
                    )
                    position_gap = _difference(
                        ImuPose(step.rotation, step.translation), relative_imu
                    )[0]
                if key in common_pairs:
                    step_angles.append(angle_gap)
                    if position_gap is not None:
                        step_positions.append(position_gap)
            step_rows.append(
                [
                    mode,
                    attempt.source_index,
                    attempt.target_index,
                    attempt.source_timestamp_ns,
                    attempt.target_timestamp_ns,
                    "yes" if attempt.ok else "no",
                    attempt.reason,
                    "yes" if key in common_pairs else "no",
                    attempt.candidates,
                    attempt.scorable,
                    attempt.kept_scored,
                    attempt.inliers,
                    _position_cell(position_gap, available),
                    "" if angle_gap is None else format_float64(angle_gap),
                ]
            )
        shared_positions: list[float] = []
        shared_rotations: list[float] = []
        endpoint_position = UNAVAILABLE if not available else ""
        endpoint_rotation = ""
        origin_node = next(
            (node for node in chain.nodes if node.timestamp_ns in reference.rotation),
            None,
        )
        for node in chain.nodes:
            position_rows.append(_visual_row(mode, node, reference, origin_node))
            if (
                origin_node is not None
                and node.index in common_frames
                and node.index != origin_node.index
                and node.timestamp_ns in reference.rotation
            ):
                shared_rotations.append(_origin_gap(node, origin_node, reference))
                if available and reference.pose is not None:
                    visual = ImuPose(node.rotation, node.translation)
                    shared_positions.append(
                        _difference(visual, reference.pose[node.timestamp_ns])[0]
                    )
        if last_shared is not None:
            endpoint = next(node for node in chain.nodes if node.index == last_shared)
            if (
                origin_node is not None
                and endpoint.timestamp_ns in reference.rotation
                and endpoint.index != origin_node.index
            ):
                endpoint_rotation = format_float64(_origin_gap(endpoint, origin_node, reference))
            vo_distance = format_float64(float(np.linalg.norm(endpoint.position)))
            if available and reference.pose is not None:
                endpoint_visual = ImuPose(endpoint.rotation, endpoint.translation)
                endpoint_position = format_float64(
                    _difference(endpoint_visual, reference.pose[endpoint.timestamp_ns])[0]
                )
                imu_center = camera_center(
                    reference.pose[endpoint.timestamp_ns].rotation,
                    reference.pose[endpoint.timestamp_ns].translation,
                )
                imu_distance = format_float64(float(np.linalg.norm(imu_center)))
            else:
                imu_distance = UNAVAILABLE
        else:
            vo_distance = ""
            imu_distance = "" if available else UNAVAILABLE
        summary_rows.append(
            [
                recording,
                frames[0].index,
                frames[-1].index,
                "" if stationary_start_frame is None else stationary_start_frame,
                mode,
                len(chain.nodes),
                len(frames),
                chain.nodes[-1].index,
                len(common_pairs),
                max(0, len(common_frames) - 1),
                "" if last_shared is None else last_shared,
                _position_stat(step_positions, available),
                _median(step_angles),
                _position_stat(shared_positions, available),
                endpoint_position,
                endpoint_rotation,
                vo_distance,
                imu_distance,
                failed,
                bridged_ok,
                bridge_rejected,
                _percentile(step_angles, 0.95),
                _median(shared_rotations),
                reference.gyro_reference,
                reference.translation_reference,
                coverage,
                seed,
            ]
        )
    _write(
        output / "trajectory.csv",
        (
            "mode",
            "frame",
            "timestamp_ns",
            "x_m",
            "y_m",
            "z_m",
            *(f"r{row}{column}" for row in range(3) for column in range(3)),
            "imu_position_difference_m",
            "imu_rotation_difference_deg",
        ),
        position_rows,
    )
    _write(
        output / "steps.csv",
        (
            "mode",
            "source_frame",
            "target_frame",
            "source_timestamp_ns",
            "target_timestamp_ns",
            "success",
            "reason",
            "common_pair",
            "candidates",
            "scorable",
            "kept_scored",
            "inliers",
            "imu_position_difference_m",
            "imu_rotation_difference_deg",
        ),
        step_rows,
    )
    _write(
        output / "summary.csv",
        (
            "recording",
            "start_frame",
            "end_frame",
            "stationary_start_frame",
            "mode",
            "localized_frames",
            "requested_frames",
            "last_localized_frame",
            "common_steps",
            "common_nonorigin_frames",
            "last_common_frame",
            "median_step_difference_m",
            "median_step_rotation_difference_deg",
            "median_trajectory_difference_m",
            "final_position_difference_m",
            "final_rotation_difference_deg",
            "vo_final_distance_from_start_m",
            "imu_final_distance_from_start_m",
            "failed_attempts",
            "bridged_successes",
            "bridge_rejections",
            "p95_step_rotation_difference_deg",
            "median_trajectory_rotation_difference_deg",
            "gyro_reference",
            "translation_reference",
            "comparison_coverage",
            "random_seed",
        ),
        summary_rows,
    )


def _difference(visual: ImuPose, reference: ImuPose) -> tuple[float, float]:
    delta = camera_center(visual.rotation, visual.translation) - camera_center(
        reference.rotation, reference.translation
    )
    return float(np.linalg.norm(delta)), rotation_angle_deg(visual.rotation @ reference.rotation.T)


def _reference_row(frame: Frame, reference: MotionReference) -> list[object]:
    if frame.global_timestamp_ns not in reference.rotation:
        return [
            "imu",
            frame.index,
            frame.global_timestamp_ns,
            UNAVAILABLE,
            UNAVAILABLE,
            UNAVAILABLE,
            *([""] * 9),
            UNAVAILABLE,
            "",
        ]
    rotation = reference.rotation[frame.global_timestamp_ns]
    if reference.pose is None:
        place: list[object] = [UNAVAILABLE, UNAVAILABLE, UNAVAILABLE]
        position_gap: object = UNAVAILABLE
    else:
        pose = reference.pose[frame.global_timestamp_ns]
        place = [
            format_float64(float(item)) for item in camera_center(pose.rotation, pose.translation)
        ]
        position_gap = format_float64(0.0)
    flat = [format_float64(float(item)) for item in np.asarray(rotation).reshape(9)]
    return [
        "imu",
        frame.index,
        frame.global_timestamp_ns,
        *place,
        *flat,
        position_gap,
        format_float64(0.0),
    ]


def _visual_row(
    mode: str,
    node: TrajectoryNode,
    reference: MotionReference,
    origin: TrajectoryNode | None,
) -> list[object]:
    center = camera_center(node.rotation, node.translation)
    if (
        origin is None
        or node.timestamp_ns not in reference.rotation
        or origin.timestamp_ns not in reference.rotation
    ):
        angle_cell: object = ""
    else:
        angle_cell = format_float64(_origin_gap(node, origin, reference))
    if reference.pose is None:
        position_gap: object = UNAVAILABLE
    else:
        visual = ImuPose(node.rotation, node.translation)
        position_gap = format_float64(_difference(visual, reference.pose[node.timestamp_ns])[0])
    flat = [format_float64(float(item)) for item in np.asarray(node.rotation).reshape(9)]
    xyz = [format_float64(float(item)) for item in center]
    return [
        mode,
        node.index,
        node.timestamp_ns,
        *xyz,
        *flat,
        position_gap,
        angle_cell,
    ]


def _origin_gap(node: TrajectoryNode, origin: TrajectoryNode, reference: MotionReference) -> float:
    visual = node.rotation @ origin.rotation.T
    imu = reference.rotation[node.timestamp_ns] @ reference.rotation[origin.timestamp_ns].T
    return rotation_angle_deg(visual @ imu.T)


def _rotation_gap(visual: np.ndarray, source: np.ndarray, target: np.ndarray) -> float:
    relative = target @ source.T
    return rotation_angle_deg(visual @ relative.T)


def _position_cell(value: float | None, available: bool) -> str:
    if not available:
        return UNAVAILABLE
    if value is None:
        return ""
    return format_float64(value)


def _position_stat(values: Sequence[float], available: bool) -> str:
    if not available:
        return UNAVAILABLE
    return _median(values)


def _percentile(values: Sequence[float], fraction: float) -> str:
    if not values:
        return ""
    ordered = sorted(values)
    if len(ordered) == 1:
        return format_float64(ordered[0])
    rank = (len(ordered) - 1) * fraction
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        value = ordered[low]
    else:
        weight = rank - low
        value = ordered[low] * (1.0 - weight) + ordered[high] * weight
    return format_float64(value)


def _median(values: Sequence[float]) -> str:
    if not values:
        return ""
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return format_float64(ordered[mid])
    return format_float64(0.5 * (ordered[mid - 1] + ordered[mid]))


def _write(path: Path, header: Sequence[str], rows: Sequence[Sequence[object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def _notes(
    dataset: Path,
    frames: Sequence[Frame],
    stationary_start: Frame,
    stationary_end: Frame,
    gyro_bias: np.ndarray,
    specific_force: np.ndarray,
    gyro_samples: int,
    accel_samples: int,
    stationary_pose: ImuPose,
    seed: int,
    common_steps: int,
    common_frames: int,
) -> str:
    origin = frames[0]
    final = frames[-1]
    center = camera_center(stationary_pose.rotation, stationary_pose.translation)
    displacement = float(np.linalg.norm(center))
    rotation = rotation_angle_deg(stationary_pose.rotation)
    force = float(np.linalg.norm(specific_force))
    lines = [
        f"recording: {dataset.name}",
        f"evaluated_frames: {origin.index}-{final.index}",
        (
            f"evaluated_time_ns: {origin.global_timestamp_ns}-{final.global_timestamp_ns}"
            f" ({(final.global_timestamp_ns - origin.global_timestamp_ns) / 1e9:.6f} s)"
        ),
        f"stationary_frames: {stationary_start.index}-{stationary_end.index}",
        (
            "stationary_time_ns: "
            f"{stationary_start.global_timestamp_ns}-{origin.global_timestamp_ns} "
            "(excludes the evaluated start, "
            f"{(origin.global_timestamp_ns - stationary_start.global_timestamp_ns) / 1e9:.6f} s)"
        ),
        "depth: unaligned Depth_0, depth_units 0.001 m/count, aligned color-camera Z "
        "in millimeters into PnP.",
        "visual: SIFT, mutual nearest neighbor, Lowe ratio 0.8, EPnP-RANSAC. "
        "Each selection re-estimates the pose from the points it keeps.",
        SPATIAL_TERMS,
        "residual: rank by the pixel residual against the IMU prediction and keep the top 90%.",
        (
            f"random: drop the same count from the same scorable set, seed {seed}, "
            "SeedSequence([seed, source frame, target frame])."
        ),
        _prediction_line(),
        (
            "The reference is one integral after the evaluated start. The stationary interval "
            "estimates only the gyro bias and mean specific force. Initial velocity is 0, "
            "and velocity is carried across frames."
        ),
        "frame: color camera, P_now = R @ P_start + t, meters. The visual trajectory is not "
        "fit to the IMU.",
        (
            "Common successes are source-to-target pairs that succeeded for off, spatial, "
            "residual, and random. Trajectory medians omit the shared origin."
        ),
        f"common_steps: {common_steps}; "
        f"common frames after the origin: {max(0, common_frames - 1)}.",
        (
            "initialization: gyro bias "
            f"[{format_float64(float(gyro_bias[0]))}, "
            f"{format_float64(float(gyro_bias[1]))}, "
            f"{format_float64(float(gyro_bias[2]))}] rad/s, "
            f"{gyro_samples} gyro samples, {accel_samples} accel samples."
        ),
        (
            "mean specific force "
            f"[{format_float64(float(specific_force[0]))}, "
            f"{format_float64(float(specific_force[1]))}, "
            f"{format_float64(float(specific_force[2]))}] m/s^2, "
            f"magnitude {format_float64(force)} m/s^2."
        ),
        (
            "The same bias and zero initial velocity, integrated to the evaluated start: "
            f"color-camera displacement {format_float64(displacement)} m, "
            f"rotation {format_float64(rotation)} deg. "
            "That displacement is not part of the reference. "
            "It only checks the near-still assumption."
        ),
        "",
    ]
    return "\n".join(lines)


def _legacy_reference(
    readings: tuple[tuple[ImuReading, ...], tuple[ImuReading, ...]],
    timestamps: Sequence[int],
    stationary_start_ns: int,
) -> MotionReference:
    imu = integrate_trajectory(*readings, timestamps, stationary_start_ns)
    bias = estimate_bias(*readings, stationary_start_ns, timestamps[0])
    stationary_pose = integrate_interval(*readings, stationary_start_ns, timestamps[0], bias)
    rotations = {
        stamp: np.asarray(pose.rotation, dtype=np.float64).copy() for stamp, pose in imu.items()
    }
    return MotionReference(
        rotations,
        imu,
        "bias_corrected",
        "available",
        (),
        np.asarray(bias.gyro_bias_rad_s, dtype=np.float64).copy(),
        np.asarray(bias.specific_force_m_s2, dtype=np.float64).copy(),
        bias.gyro_samples,
        bias.accel_samples,
        stationary_pose,
    )


def _orientation_reference(
    gyro: Sequence[ImuReading],
    timestamps: Sequence[int],
    gyro_reason: str,
    translation_reason: str,
) -> MotionReference:
    covered = _covered_stamps(gyro, timestamps)
    rotations = integrate_orientation(gyro, covered)
    outside = len(timestamps) - len(covered)
    lines = (
        *_coverage_lines(gyro, timestamps[0], timestamps[-1]),
        (
            f"Evaluated frames with a gyro sample at or before and at or after the timestamp: "
            f"{len(covered)} of {len(timestamps)}. Frames outside that coverage have no gyro "
            f"rotation ({outside})."
        ),
        gyro_reason,
        translation_reason,
        _extrinsic_line(),
        _prediction_line(),
    )
    return MotionReference(rotations, None, "uncalibrated", UNAVAILABLE, lines)


def _covered_stamps(gyro: Sequence[ImuReading], timestamps: Sequence[int]) -> list[int]:
    times = [row["timestamp_ns"] for row in gyro]
    if len(times) < 2:
        raise FeatureError("gyro.csv needs at least two samples")
    first, last = min(times), max(times)
    covered = [stamp for stamp in timestamps if first <= stamp <= last]
    if len(covered) < 2:
        raise FeatureError("gyro samples do not cover two evaluated frames")
    return covered


def carried_reference(
    dataset: Path,
    frames: Sequence[Frame],
    stationary_start: int,
    stationary_end: int,
    readings: tuple[tuple[ImuReading, ...], tuple[ImuReading, ...]],
) -> MotionReference:
    """Zero velocity at a reviewed stationary frame, then carry it into the clip."""
    rgb = read_frames(dataset / "rgb_timestamps.csv")
    by_index = {frame.index: frame for frame in rgb}
    start = by_index[stationary_start]
    following = [frame for frame in rgb if frame.index > stationary_end]
    if not following:
        raise FeatureError(f"stationary frame {stationary_end} has no following RGB frame")
    exclusive = following[0].global_timestamp_ns
    bias = estimate_bias(*readings, start.global_timestamp_ns, exclusive)
    clip_stamps = [frame.global_timestamp_ns for frame in frames]
    if start.global_timestamp_ns >= clip_stamps[0]:
        raise FeatureError("the stationary interval must start before the evaluated clip")
    poses = integrate_from_rest(
        *readings,
        [start.global_timestamp_ns, *clip_stamps],
        bias,
    )
    origin = poses[clip_stamps[0]]
    expressed = {stamp: pose_in_frame(origin, poses[stamp]) for stamp in clip_stamps}
    rotations = {
        stamp: np.asarray(pose.rotation, dtype=np.float64).copy()
        for stamp, pose in expressed.items()
    }
    lines = (
        "Gyro bias is estimated on reviewed stationary frames "
        f"{stationary_start}-{stationary_end}.",
        "Velocity starts at 0 there, is integrated through the frames in between, and is then "
        "expressed in the evaluated clip's start frame.",
        "Velocity is not reset at the start of an already walking clip, "
        "and no extra alignment is fit.",
        *_coverage_lines(readings[0], clip_stamps[0], clip_stamps[-1]),
        (
            "gyro bias "
            f"[{format_float64(float(bias.gyro_bias_rad_s[0]))}, "
            f"{format_float64(float(bias.gyro_bias_rad_s[1]))}, "
            f"{format_float64(float(bias.gyro_bias_rad_s[2]))}] rad/s, "
            f"{bias.gyro_samples} gyro samples, {bias.accel_samples} accel samples."
        ),
        _extrinsic_line(),
        _prediction_line(),
    )
    return MotionReference(
        rotations,
        expressed,
        "bias_corrected",
        "available",
        lines,
        np.asarray(bias.gyro_bias_rad_s, dtype=np.float64).copy(),
        np.asarray(bias.specific_force_m_s2, dtype=np.float64).copy(),
        bias.gyro_samples,
        bias.accel_samples,
    )


def _moving_notes(
    dataset: Path,
    frames: Sequence[Frame],
    seed: int,
    common_steps: int,
    common_frames: int,
    reference: MotionReference,
) -> str:
    origin = frames[0]
    final = frames[-1]
    duration = (final.global_timestamp_ns - origin.global_timestamp_ns) / 1e9
    lines = [
        f"recording: {dataset.name}",
        f"evaluated_frames: {origin.index}-{final.index}",
        (
            f"evaluated_time_ns: {origin.global_timestamp_ns}-{final.global_timestamp_ns}"
            f" ({duration:.6f} s)"
        ),
        "depth: unaligned Depth_0, depth_units 0.001 m/count, aligned color-camera Z "
        "in millimeters into PnP.",
        "preprocessing: grayscale read, no CLAHE or other enhancement.",
        "visual: SIFT, mutual nearest neighbor, Lowe ratio 0.8, EPnP-RANSAC.",
        "All four selections use the same candidates and each re-estimates only its kept points.",
        "Unscorable pairs are not ranked and are kept by every selection.",
        SPATIAL_TERMS,
        (
            "residual: rank by the residual_only pixel residual on the same scorable set as "
            f"spatial and random. Each keeps ceil({KEEP_FRACTION:g} times the scorable count)."
        ),
        (
            f"random: drop the same count from that set, seed {seed}, "
            "SeedSequence([seed, source frame, target frame])."
        ),
        (
            f"neighborhood: radius {NEIGHBORHOOD_PX:g} px, at least {MIN_NEIGHBORS} other points. "
            "spatial uses neighborhood innovation and spread; temporal, persistence, depth, "
            "and appearance stay at 1."
        ),
        *reference.lines,
        "frame: color camera, P_now = R @ P_start + t. "
        "The visual trajectory is not fit to the IMU.",
        "Common successes are the same source-to-target pairs "
        "for off, spatial, residual, and random.",
        f"common_steps: {common_steps}; "
        f"common frames after the origin: {max(0, common_frames - 1)}.",
        (
            f"comparison_coverage: {common_steps}/{max(0, len(frames) - 1)} "
            "(pairs that succeeded in every selection / adjacent pairs)."
        ),
        "",
    ]
    return "\n".join(lines)


def _prediction_line() -> str:
    return (
        "The scoring IMU is the per-pair basic prediction. Each pair resets velocity to 0 and "
        f"takes gravity as the mean acceleration over the {GRAVITY_WINDOW_S:g} s before the pair "
        "(or the first 10 samples when that window is empty). "
        "It assumes that window has no linear acceleration. "
        "The evaluation reference does not use it."
    )


def _extrinsic_line() -> str:
    rotation = np.asarray(COLOR_TO_IMU[:3, :3], dtype=np.float64).reshape(9)
    translation = np.asarray(COLOR_TO_IMU[:3, 3], dtype=np.float64).reshape(3)
    rotation_text = ", ".join(format_float64(float(item)) for item in rotation)
    translation_text = ", ".join(format_float64(float(item)) for item in translation)
    return (
        "extrinsic: imu.calibration.COLOR_TO_IMU, p_imu = R p_color + t. "
        f"R=[{rotation_text}], t=[{translation_text}] m. "
        "Rotation is mapped into the color camera with motion_imu_to_color. "
        "Lever-arm camera translation is not used as a translation reference."
    )


def _coverage_lines(
    gyro: Sequence[ImuReading], stamps_start: int, stamps_end: int
) -> tuple[str, ...]:
    times = [row["timestamp_ns"] for row in gyro]
    if not times:
        raise FeatureError("gyro.csv has no samples")
    inside = sum(1 for stamp in times if stamps_start <= stamp <= stamps_end)
    duration = (stamps_end - stamps_start) / 1e9
    covers_start = min(times) <= stamps_start
    covers_end = max(times) >= stamps_end
    return (
        (
            f"gyro samples inside the evaluated interval, including the ends: {inside}. "
            f"First sample {min(times)}, last sample {max(times)}."
        ),
        (
            f"evaluated_time_ns: {stamps_start}-{stamps_end} ({duration:.6f} s). "
            f"start covered: {'yes' if covers_start else 'no'}; "
            f"end covered: {'yes' if covers_end else 'no'}."
        ),
    )


@dataclass(frozen=True)
class SegmentRow:
    recording: str
    start_frame: int
    end_frame: int
    camera_motion: str
    camera_detail: str
    wind: str
    lighting: str
    review_state: str


@dataclass(frozen=True)
class ClipSpec:
    recording: str
    start_frame: int
    end_frame: int
    role: str
    lighting: str
    wind: str


@dataclass(frozen=True)
class TakeSpec:
    """One continuous estimate. Its clips are labeled portions of that estimate."""

    recording: str
    clips: tuple[ClipSpec, ...]

    @property
    def start_frame(self) -> int:
        return self.clips[0].start_frame

    @property
    def end_frame(self) -> int:
        return self.clips[-1].end_frame

    @property
    def role(self) -> str:
        return self.clips[0].role


@dataclass(frozen=True)
class ReferencePolicy:
    calibrated: bool
    stationary_start: int | None
    stationary_end: int | None
    translation: bool
    gyro_reason: str
    translation_reason: str


_WIND_LABELS = {"visible_wind", "no_visible_wind"}
_LIGHTING = {"stable", "uncertain"}
PLOT_SELECTION = "off"
_NO_WIND_COLOR = "#0f766e"
_WIND_COLOR = "#c2410c"
_IMU_COLOR = "#334155"


def read_segments(path: Path) -> list[SegmentRow]:
    if not path.is_file():
        raise FeatureError(f"segment table not found: {path}")
    rows: list[SegmentRow] = []
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        expected = (
            "recording",
            "start_frame",
            "end_frame",
            "camera_motion",
            "camera_detail",
            "wind",
            "lighting",
            "review_state",
        )
        missing = [name for name in expected if name not in (reader.fieldnames or [])]
        if missing:
            raise FeatureError(f"{path} is missing columns: {', '.join(missing)}")
        for row in reader:
            rows.append(
                SegmentRow(
                    row["recording"],
                    int(row["start_frame"]),
                    int(row["end_frame"]),
                    row["camera_motion"],
                    row["camera_detail"],
                    row["wind"],
                    row["lighting"],
                    row["review_state"],
                )
            )
    return rows


def discover_takes(rows: Sequence[SegmentRow]) -> list[TakeSpec]:
    """Reviewed handheld walks with a wind label, grouped into continuous chains.

    Stable light and uncertain light stay in separate chains. A chain with both
    wind labels is a combined comparison. A chain with one label is reported
    on its own. Frames between eligible segments are not pulled into the chain.
    """
    eligible = [
        row
        for row in rows
        if row.review_state == "reviewed"
        and row.camera_motion == "moving"
        and row.camera_detail == "handheld_walk"
        and row.wind in _WIND_LABELS
        and row.lighting in _LIGHTING
    ]
    grouped: dict[tuple[str, str], list[SegmentRow]] = {}
    order: list[tuple[str, str]] = []
    for row in eligible:
        key = (row.recording, row.lighting)
        if key not in grouped:
            order.append(key)
        grouped.setdefault(key, []).append(row)
    takes: list[TakeSpec] = []
    for key in order:
        runs = _contiguous(grouped[key])
        for run in runs:
            winds = {row.wind for row in run}
            role = "combined" if len(winds) == 2 else "per_condition"
            clips = tuple(
                ClipSpec(
                    row.recording,
                    row.start_frame,
                    row.end_frame,
                    role,
                    row.lighting,
                    row.wind,
                )
                for row in run
            )
            takes.append(TakeSpec(run[0].recording, clips))
    return takes


def discover_clips(rows: Sequence[SegmentRow]) -> tuple[ClipSpec, ...]:
    return tuple(clip for take in discover_takes(rows) for clip in take.clips)


def format_take_list(takes: Sequence[TakeSpec]) -> str:
    lines = ["Eligible walking takes:"]
    for index, take in enumerate(takes, start=1):
        portions = "; ".join(
            f"{clip.wind} {clip.start_frame}-{clip.end_frame}" for clip in take.clips
        )
        lines.append(
            f"{index}. {take.recording}  frames {take.start_frame}-{take.end_frame}  "
            f"{take.clips[0].lighting} light  {take.role}  {portions}"
        )
    return "\n".join(lines)


def _contiguous(rows: Sequence[SegmentRow]) -> list[list[SegmentRow]]:
    ordered = sorted(rows, key=lambda row: row.start_frame)
    runs: list[list[SegmentRow]] = []
    for row in ordered:
        if row.end_frame < row.start_frame:
            raise FeatureError(
                f"{row.recording} ends at frame {row.end_frame} before {row.start_frame}."
            )
        if runs and row.start_frame <= runs[-1][-1].end_frame:
            raise FeatureError(
                f"{row.recording} frames {row.start_frame}-{row.end_frame} overlap "
                f"{runs[-1][-1].start_frame}-{runs[-1][-1].end_frame}."
            )
        if runs and row.start_frame == runs[-1][-1].end_frame + 1:
            runs[-1].append(row)
        else:
            runs.append([row])
    return runs


def check_clip(rows: Sequence[SegmentRow], clip: ClipSpec) -> SegmentRow:
    matches = [
        row
        for row in rows
        if row.recording == clip.recording
        and row.start_frame == clip.start_frame
        and row.end_frame == clip.end_frame
    ]
    if len(matches) != 1:
        raise FeatureError(
            f"{clip.recording} frames {clip.start_frame}–{clip.end_frame} "
            f"matched {len(matches)} segment rows"
        )
    row = matches[0]
    if row.review_state != "reviewed":
        raise FeatureError(f"{clip.recording} {clip.start_frame}–{clip.end_frame} is not reviewed")
    if row.camera_motion != "moving" or row.camera_detail != "handheld_walk":
        raise FeatureError(f"{clip.recording} {clip.start_frame}–{clip.end_frame} is not a walk")
    if row.wind != clip.wind:
        raise FeatureError(
            f"{clip.recording} {clip.start_frame}-{clip.end_frame} wind is {row.wind}, "
            f"expected {clip.wind}"
        )
    if row.lighting != clip.lighting:
        raise FeatureError(
            f"{clip.recording} {clip.start_frame}–{clip.end_frame} lighting is {row.lighting}"
        )
    return row


def reference_policy(
    rows: Sequence[SegmentRow], recording: str, start_frame: int
) -> ReferencePolicy:
    """Use a reviewed stationary interval when one precedes the clip. Do not invent one."""
    same = [row for row in rows if row.recording == recording and row.end_frame < start_frame]
    stationary = [
        row for row in same if row.camera_motion == "stationary" and row.review_state == "reviewed"
    ]
    if stationary:
        chosen = max(stationary, key=lambda row: row.end_frame)
        return ReferencePolicy(
            True,
            chosen.start_frame,
            chosen.end_frame,
            True,
            (
                f"Gyro bias is estimated on reviewed stationary frames "
                f"{chosen.start_frame}-{chosen.end_frame} and then held for the evaluated clip."
            ),
            (
                "Translation integrates from rest at reviewed stationary frame "
                f"{chosen.start_frame}. "
                "Velocity is carried into the clip and then expressed in the clip-start frame."
            ),
        )
    gyro_reason = (
        "Uncalibrated gyroscope reference: this recording has no reviewed stationary interval "
        "before the evaluated start, so the bias is 0."
    )
    parts = ["No reviewed stationary start, so translation differences are unavailable."]
    slow = [
        row
        for row in same
        if row.camera_detail == "handheld_slow" and row.review_state == "reviewed"
    ]
    if slow:
        spans = ", ".join(f"{row.start_frame}-{row.end_frame}" for row in slow)
        parts.append(
            f"Frames {spans} are handheld and nearly still (camera_motion=moving) and are "
            "not treated as a known zero velocity."
        )
    if any(row.camera_motion == "moving" and row.review_state == "reviewed" for row in same):
        parts.append(
            "The camera was already moving before the evaluated clip, so velocity is not "
            "reset at the clip start."
        )
    else:
        parts.append("There is no other explainable initial-velocity source.")
    return ReferencePolicy(False, None, None, False, gyro_reason, " ".join(parts))


def position_initialization(
    rows: Sequence[SegmentRow],
    recording: str,
    start_frame: int,
    gyro: Sequence[ImuReading] | None,
    first_rgb_ns: int | None,
) -> tuple[bool, str]:
    """Decide whether an IMU position path has a documented initial velocity.

    A reviewed ``camera_motion=stationary`` interval before the clip is the only
    source used here. Samples before the first RGB frame are reported, but a
    low rate or a handheld nearly-still label is not treated as rest.
    """
    policy = reference_policy(rows, recording, start_frame)
    if policy.translation:
        return (
            True,
            "position_overlay_available = true. "
            f"{policy.translation_reason} "
            "The IMU position is integrated from that rest, carried through later frames, "
            "and expressed in the first evaluated camera frame. "
            "No transform or scale is fit to the RGB-D path.",
        )
    return (
        False,
        "position_overlay_available = false. "
        f"{policy.translation_reason} {_imu_lead_text(gyro, first_rgb_ns)} "
        f"{_opening_text(rows, recording, start_frame)} "
        "A low gyroscope reading is not a zero-velocity start. "
        "Velocity is not set to zero at an already-moving clip, "
        "and the RGB-D VO path is not used to initialize an IMU position.",
    )


def _imu_lead_text(gyro: Sequence[ImuReading] | None, first_rgb_ns: int | None) -> str:
    if gyro is None or first_rgb_ns is None or len(gyro) < 2:
        return "Gyroscope timestamps were not available before the first RGB frame."
    before = [row for row in gyro if row["timestamp_ns"] < first_rgb_ns]
    if not before:
        delta_ms = (gyro[0]["timestamp_ns"] - first_rgb_ns) / 1e6
        return (
            "No gyroscope sample exists before the first RGB frame. "
            f"The first gyro sample is {delta_ms:.1f} ms after that frame."
        )
    span_ms = (first_rgb_ns - before[0]["timestamp_ns"]) / 1e6
    return (
        f"{len(before)} gyroscope samples span {span_ms:.1f} ms before the first RGB frame. "
        "They are not a reviewed stationary interval, so they are not a zero-velocity start."
    )


def _opening_text(rows: Sequence[SegmentRow], recording: str, start_frame: int) -> str:
    covering = [
        row
        for row in rows
        if row.recording == recording and row.start_frame <= start_frame <= row.end_frame
    ]
    if not covering:
        return f"No segment covers frame {start_frame}."
    row = covering[0]
    return (
        f"The segment covering frame {start_frame} is camera_motion={row.camera_motion}, "
        f"camera_detail={row.camera_detail}, review_state={row.review_state}."
    )


def run_comparisons(
    output: Path,
    extracts: Path,
    labels: Path,
    data: Path,
    seed: int = DEFAULT_SEED,
    takes: Sequence[TakeSpec] | None = None,
    selection: str = "",
    *,
    assume_zero_initial_velocity: bool = False,
    reuse_from: Path | None = None,
) -> None:
    """Run each reviewed take as one chain and write the comparison report."""
    rows = read_segments(labels)
    chosen = discover_takes(rows) if takes is None else list(takes)
    output.mkdir(parents=True, exist_ok=True)
    written: list[tuple[TakeSpec, Path]] = []
    for take in chosen:
        for clip in take.clips:
            check_clip(rows, clip)
        policy = reference_policy(rows, take.recording, take.start_frame)
        dataset = extracts / take.recording
        if not (dataset / "rgb_timestamps.csv").is_file():
            bag = data / f"{take.recording}.db3"
            if not bag.is_file():
                raise FeatureError(f"missing extract {dataset} and bag {bag}")
            from extract_bag.main import extract

            extract(bag, dataset, preview=False)
        destination = output / f"{take.recording}_{take.start_frame}_{take.end_frame}"
        print(
            f"{take.recording} frames {take.start_frame}-{take.end_frame}",
            flush=True,
        )
        canonical = None if reuse_from is None else reuse_from / destination.name
        prepared = None
        if policy.translation:
            assert policy.stationary_start is not None and policy.stationary_end is not None
            readings = load_recording_imu(dataset)
            if readings is None:
                raise FeatureError(f"{dataset} needs both gyro.csv and accel.csv")
            rgb = read_frames(dataset / "rgb_timestamps.csv")
            clip_frames = [
                frame for frame in rgb if take.start_frame <= frame.index <= take.end_frame
            ]
            prepared = carried_reference(
                dataset,
                clip_frames,
                policy.stationary_start,
                policy.stationary_end,
                readings,
            )
        if _reusable(destination, take, seed):
            print(f"reusing {destination}", flush=True)
        elif canonical is not None and _reusable(canonical, take, seed):
            _copy_chain(canonical, destination)
            print(f"reusing {canonical}", flush=True)
        else:
            run(
                dataset,
                destination,
                take.start_frame,
                take.end_frame,
                seed=seed,
                prepared_reference=prepared,
                gyro_reason=policy.gyro_reason,
                translation_reason=policy.translation_reason,
            )
            _write_settings(destination, take, seed)
        _check_shared_counts(destination / "steps.csv")
        readings = load_recording_imu(dataset)
        rgb = read_frames(dataset / "rgb_timestamps.csv")
        available, reason = position_initialization(
            rows,
            take.recording,
            take.start_frame,
            None if readings is None else readings[0],
            rgb[0].global_timestamp_ns,
        )
        drew = write_condition_plots(destination, take, overlay_available=available)
        if available and not drew:
            reason = (
                "position_overlay_available = false. "
                "The reviewed stationary interval did not produce numeric IMU positions. "
                + reason.removeprefix("position_overlay_available = true. ")
            )
        (destination / "overlay.txt").write_text(reason + "\n", encoding="utf-8")
        written.append((take, destination))
    overlays: list[RecordingOverlay] = []
    if assume_zero_initial_velocity:
        overlays = _write_assumed_overlays(output, extracts, written)
    report = _comparison_report(written, seed, selection, overlays)
    (output / "report.md").write_text(report, encoding="utf-8")
    print(output / "report.md")


_CHAIN_FILES = (
    "trajectory.csv",
    "steps.csv",
    "summary.csv",
    "notes.txt",
    "comparison_settings.json",
    "orientation.svg",
    "orientation.csv",
    "trajectory_portions.svg",
)


def _copy_chain(source: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    for name in _CHAIN_FILES:
        src = source / name
        if src.is_file():
            shutil.copy2(src, destination / name)


@dataclass(frozen=True)
class RecordingOverlay:
    recording: str
    path: Path | None
    text: str


def _write_assumed_overlays(
    output: Path,
    extracts: Path,
    written: Sequence[tuple[TakeSpec, Path]],
) -> list[RecordingOverlay]:
    grouped: dict[str, list[tuple[TakeSpec, Path]]] = {}
    for take, path in written:
        grouped.setdefault(take.recording, []).append((take, path))
    return [
        _one_assumed_overlay(output, extracts / recording, items)
        for recording, items in grouped.items()
    ]


def _one_assumed_overlay(
    output: Path,
    dataset: Path,
    items: Sequence[tuple[TakeSpec, Path]],
) -> RecordingOverlay:
    """One IMU integral for the recording, drawn with every labeled portion."""
    recording = dataset.name
    folder = output / recording
    folder.mkdir(parents=True, exist_ok=True)
    plot = folder / "trajectory_comparison.svg"
    reviewed = any(
        _read_csv(path / "summary.csv")[0]["translation_reference"] == "available"
        for _, path in items
    )
    if reviewed:
        text = (
            "position_overlay_available = true. A reviewed stationary interval supplies "
            "the initial velocity, so the assumed zero-velocity path was not substituted. "
            "The take folder contains that overlay."
        )
        (folder / "overlay.txt").write_text(text + "\n", encoding="utf-8")
        plot.unlink(missing_ok=True)
        return RecordingOverlay(recording, None, text)
    readings = load_recording_imu(dataset)
    if readings is None or not (dataset / "rgb_timestamps.csv").is_file():
        text = (
            "position_overlay_available = false. gyro.csv, accel.csv, or rgb_timestamps.csv "
            f"is missing from {dataset}."
        )
        (folder / "overlay.txt").write_text(text + "\n", encoding="utf-8")
        plot.unlink(missing_ok=True)
        return RecordingOverlay(recording, None, text)
    frames = read_frames(dataset / "rgb_timestamps.csv")
    assumed, text = integrate_assumed_zero(frames, readings[0], readings[1], enabled=True)
    indexed, labels = _labeled_visual(items)
    expressed = None if assumed is None else express_centers(indexed, assumed.poses)
    if assumed is None or expressed is None or not indexed:
        reason = text if assumed is None else (
            "position_overlay_available = false. The visual frames and the IMU integral "
            "do not share two timestamps."
        )
        (folder / "overlay.txt").write_text(reason + "\n", encoding="utf-8")
        plot.unlink(missing_ok=True)
        return RecordingOverlay(recording, None, reason)
    origin_frame, visual, imu_frames, imu = expressed
    series = _assumed_plot_series(indexed, labels, visual, imu_frames, imu)
    write_series_plot(
        plot,
        series,
        f"{recording}: {ASSUMED_IMU_LEGEND} and RGB-D VO",
        origin=visual[0],
        end=visual[-1],
        end_label=f"frame {indexed[-1][0]}",
    )
    full = text + _portion_gaps(indexed, labels, visual, imu_frames, imu)
    (folder / "overlay.txt").write_text(full + "\n", encoding="utf-8")
    _write_assumed_csv(
        folder / "imu_position.csv",
        recording,
        assumed.frame,
        assumed.timestamp_ns,
        origin_frame,
        indexed,
        visual,
        imu_frames,
        imu,
    )
    return RecordingOverlay(recording, plot, full)


def _labeled_visual(
    items: Sequence[tuple[TakeSpec, Path]],
) -> tuple[list[tuple[int, int, np.ndarray, np.ndarray]], list[str]]:
    indexed: list[tuple[int, int, np.ndarray, np.ndarray]] = []
    labels: list[str] = []
    for take, path in items:
        for row in _off_rows(path):
            frame = int(row["frame"])
            wind = _label_at(take.clips, frame)
            if wind not in _WIND_LABELS:
                continue
            rotation = _matrix(row)
            center = _center(row)
            indexed.append((frame, int(row["timestamp_ns"]), rotation, -rotation @ center))
            labels.append(wind)
    order = sorted(range(len(indexed)), key=lambda position: indexed[position][0])
    return [indexed[position] for position in order], [labels[position] for position in order]


def _off_rows(path: Path) -> list[dict[str, str]]:
    return [row for row in _read_csv(path / "trajectory.csv") if row["mode"] == PLOT_SELECTION]


def _assumed_plot_series(
    indexed: Sequence[tuple[int, int, np.ndarray, np.ndarray]],
    labels: Sequence[str],
    visual: np.ndarray,
    imu_frames: Sequence[int],
    imu: np.ndarray,
) -> list[PlotSeries]:
    imu_breaks = tuple(
        imu_frames[index + 1] - imu_frames[index] > 1 for index in range(len(imu_frames) - 1)
    )
    series = [PlotSeries(ASSUMED_IMU_LEGEND, _IMU_COLOR, imu, imu_breaks)]
    for wind in ("visible_wind", "no_visible_wind"):
        chosen = [
            (indexed[index][0], visual[index])
            for index, label in enumerate(labels)
            if label == wind
        ]
        if len(chosen) < 2:
            continue
        frames = [frame for frame, _ in chosen]
        positions = np.vstack([xyz for _, xyz in chosen])
        breaks = tuple(
            frames[index + 1] - frames[index] > 1 for index in range(len(frames) - 1)
        )
        series.append(PlotSeries(_vo_position_label(wind), _wind_color(wind), positions, breaks))
    return series


def _portion_gaps(
    indexed: Sequence[tuple[int, int, np.ndarray, np.ndarray]],
    labels: Sequence[str],
    visual: np.ndarray,
    imu_frames: Sequence[int],
    imu: np.ndarray,
) -> str:
    visual_by = {indexed[index][0]: visual[index] for index in range(len(indexed))}
    imu_by = {frame: imu[index] for index, frame in enumerate(imu_frames)}
    wanted: list[int] = []
    for wind in ("visible_wind", "no_visible_wind"):
        frames = [indexed[index][0] for index, label in enumerate(labels) if label == wind]
        if frames:
            wanted.append(frames[-1])
    if indexed:
        wanted.append(indexed[-1][0])
    parts: list[str] = []
    seen: set[int] = set()
    for frame in wanted:
        if frame in seen or frame not in visual_by or frame not in imu_by:
            continue
        seen.add(frame)
        gap = position_gap_m(visual_by[frame], imu_by[frame])
        parts.append(f" At frame {frame} the position gap is {gap:.3f} m.")
    return "".join(parts)


def _write_assumed_csv(
    path: Path,
    recording: str,
    init_frame: int,
    init_timestamp_ns: int,
    coordinate_frame: int,
    indexed: Sequence[tuple[int, int, np.ndarray, np.ndarray]],
    visual: np.ndarray,
    imu_frames: Sequence[int],
    imu: np.ndarray,
) -> None:
    imu_by = {frame: imu[index] for index, frame in enumerate(imu_frames)}
    rows: list[list[object]] = []
    for index, (frame, stamp, _, _) in enumerate(indexed):
        center = visual[index]
        gap = ""
        if frame in imu_by:
            gap = format_float64(position_gap_m(center, imu_by[frame]))
        rows.append(
            _assumed_csv_row(
                recording, frame, stamp, "rgb_d_vo", center, gap, init_frame, init_timestamp_ns,
                coordinate_frame,
            )
        )
    visual_by = {
        indexed[index][0]: (indexed[index][1], visual[index]) for index in range(len(indexed))
    }
    for frame in imu_frames:
        stamp, visual_center = visual_by[frame]
        center = imu_by[frame]
        gap = format_float64(position_gap_m(visual_center, center))
        rows.append(
            _assumed_csv_row(
                recording, frame, stamp, "imu", center, gap, init_frame, init_timestamp_ns,
                coordinate_frame,
            )
        )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "recording",
                "frame",
                "timestamp_ns",
                "source",
                "x_m",
                "y_m",
                "z_m",
                "initialization",
                "init_frame",
                "init_timestamp_ns",
                "coordinate_frame",
                "position_gap_m",
            ]
        )
        writer.writerows(rows)


def _assumed_csv_row(
    recording: str,
    frame: int,
    stamp: int,
    source: str,
    center: np.ndarray,
    gap: str,
    init_frame: int,
    init_timestamp_ns: int,
    coordinate_frame: int,
) -> list[object]:
    return [
        recording,
        frame,
        stamp,
        source,
        format_float64(float(center[0])),
        format_float64(float(center[1])),
        format_float64(float(center[2])),
        ASSUMED_METHOD,
        init_frame,
        init_timestamp_ns,
        coordinate_frame,
        gap,
    ]


def _write_settings(destination: Path, take: TakeSpec, seed: int) -> None:
    payload = {
        "recording": take.recording,
        "start_frame": take.start_frame,
        "end_frame": take.end_frame,
        "seed": seed,
        "clips": [
            [clip.start_frame, clip.end_frame, clip.wind, clip.lighting] for clip in take.clips
        ],
    }
    (destination / "comparison_settings.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )


def _reusable(destination: Path, take: TakeSpec, seed: int) -> bool:
    """Reuse a chain whose frames and seed match. Do not recompute its poses."""
    needed = ("trajectory.csv", "steps.csv", "summary.csv")
    if not all((destination / name).is_file() for name in needed):
        return False
    settings = destination / "comparison_settings.json"
    if settings.is_file():
        loaded = json.loads(settings.read_text(encoding="utf-8"))
        return (
            loaded.get("recording") == take.recording
            and loaded.get("start_frame") == take.start_frame
            and loaded.get("end_frame") == take.end_frame
            and loaded.get("seed") == seed
        )
    rows = _read_csv(destination / "trajectory.csv")
    frames = [int(row["frame"]) for row in rows if row["mode"] == PLOT_SELECTION]
    return bool(frames) and frames[0] == take.start_frame and frames[-1] == take.end_frame


def _check_shared_counts(path: Path) -> None:
    """residual, spatial, and random keep the same scored pairs on a shared attempt."""
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    grouped: dict[tuple[str, str], dict[str, dict[str, str]]] = {}
    for row in rows:
        grouped.setdefault((row["source_frame"], row["target_frame"]), {})[row["mode"]] = row
    for pair, modes in grouped.items():
        present = [modes[name] for name in ("residual", "spatial", "random") if name in modes]
        if len(present) != 3:
            continue
        scorable = {row["scorable"] for row in present}
        kept = {row["kept_scored"] for row in present}
        if len(scorable) != 1 or len(kept) != 1:
            raise FeatureError(
                f"{path} pair {pair[0]}->{pair[1]} does not share one scorable set and keep count"
            )


def write_condition_plots(folder: Path, take: TakeSpec, *, overlay_available: bool = False) -> bool:
    """VO portions, and a position overlay only when an IMU position was estimated."""
    trajectory = _read_csv(folder / "trajectory.csv")
    by_mode: dict[str, list[dict[str, str]]] = {}
    for row in trajectory:
        by_mode.setdefault(row["mode"], []).append(row)
    visual = sorted(by_mode[PLOT_SELECTION], key=lambda row: int(row["frame"]))
    imu = sorted(by_mode["imu"], key=lambda row: int(row["frame"]))
    portions = labeled_series(visual, take.clips, _vo_position_label)
    position = imu_position_series(imu) if overlay_available else None
    origin = _center(visual[0])
    end = _center(visual[-1])
    spatial_title = (
        f"{take.recording} frames {take.start_frame}-{take.end_frame}: "
        f"RGB-D VO only ({PLOT_SELECTION})"
    )
    if position is None:
        spatial_title += "; IMU position overlay unavailable"
    write_series_plot(
        folder / "trajectory_portions.svg",
        portions,
        spatial_title,
        origin=origin,
        end=end,
        end_label=f"frame {visual[-1]['frame']}",
    )
    comparison = folder / "trajectory_comparison.svg"
    if position is None:
        comparison.unlink(missing_ok=True)
    else:
        write_series_plot(
            comparison,
            [position, *portions],
            (
                f"{take.recording} frames {take.start_frame}-{take.end_frame}: "
                "IMU position estimate and RGB-D VO"
            ),
            origin=origin,
            end=end,
            end_label=f"frame {visual[-1]['frame']}",
        )
    origin_visual, origin_imu = _shared_orientation_origin(visual, imu)
    covered_imu = [row for row in imu if _has_rotation(row)]
    t0 = int(visual[0]["timestamp_ns"])
    time_series = [
        _time_series(
            "Gyroscope",
            _IMU_COLOR,
            covered_imu,
            origin_imu,
            t0,
        )
    ]
    time_series.extend(
        _time_series(
            item.name,
            item.color,
            _rows_for_series(visual, take.clips, item.name),
            origin_visual,
            t0,
        )
        for item in labeled_series(visual, take.clips)
    )
    write_orientation_plot(
        folder / "orientation.svg",
        time_series,
        f"{take.recording} frames {take.start_frame}-{take.end_frame}: rotation from start",
    )
    _write_orientation_csv(folder / "orientation.csv", visual, imu, take)
    return position is not None


def imu_position_series(rows: Sequence[dict[str, str]]) -> PlotSeries | None:
    """Return the IMU polyline, or None when translation was not estimated."""
    if not rows or any(row["x_m"] == UNAVAILABLE for row in rows):
        return None
    return _position_series("IMU position estimate", _IMU_COLOR, rows)


def labeled_series(
    rows: Sequence[dict[str, str]],
    clips: Sequence[ClipSpec],
    label: Callable[[str], str] | None = None,
) -> list[PlotSeries]:
    """Color each reviewed label. Consecutive labels share their boundary point."""
    ordered = sorted(rows, key=lambda row: int(row["frame"]))
    by_frame = {int(row["frame"]): row for row in ordered}
    series: list[PlotSeries] = []
    for clip in clips:
        chosen = [row for row in ordered if clip.start_frame <= int(row["frame"]) <= clip.end_frame]
        if not chosen:
            continue
        nxt = by_frame.get(int(chosen[-1]["frame"]) + 1)
        if nxt is not None and int(nxt["frame"]) > clip.end_frame:
            chosen = [*chosen, nxt]
        namer = label or _wind_label
        series.append(_position_series(namer(clip.wind), _wind_color(clip.wind), chosen))
    return series


def _has_rotation(row: dict[str, str]) -> bool:
    return row.get("r00", "") not in ("",)


def _shared_orientation_origin(
    visual: Sequence[dict[str, str]], imu: Sequence[dict[str, str]]
) -> tuple[dict[str, str], dict[str, str]]:
    """First frame that has both an RGB-D pose and a gyro rotation."""
    imu_by_frame = {int(row["frame"]): row for row in imu}
    for row in visual:
        gyro = imu_by_frame.get(int(row["frame"]))
        if gyro is not None and _has_rotation(row) and _has_rotation(gyro):
            return row, gyro
    raise FeatureError("no frame has both an RGB-D pose and a gyro rotation")


def _position_series(name: str, color: str, rows: Sequence[dict[str, str]]) -> PlotSeries:
    frames = [int(row["frame"]) for row in rows]
    positions = np.vstack([_center(row) for row in rows])
    breaks = tuple(frames[index + 1] - frames[index] > 1 for index in range(len(frames) - 1))
    return PlotSeries(name, color, positions, breaks)


def _time_series(
    name: str,
    color: str,
    rows: Sequence[dict[str, str]],
    origin: dict[str, str],
    t0: int,
) -> TimeSeries:
    ordered = sorted(rows, key=lambda row: int(row["timestamp_ns"]))
    times = np.array([(int(row["timestamp_ns"]) - t0) / 1e9 for row in ordered], dtype=np.float64)
    values = np.array(
        [rotation_angle_deg(_matrix(row) @ _matrix(origin).T) for row in ordered],
        dtype=np.float64,
    )
    frames = [int(row["frame"]) for row in ordered]
    breaks = tuple(frames[index + 1] - frames[index] > 1 for index in range(len(frames) - 1))
    return TimeSeries(name, color, times, values, breaks)


def _rows_for_series(
    rows: Sequence[dict[str, str]], clips: Sequence[ClipSpec], name: str
) -> list[dict[str, str]]:
    """The same samples drawn in ``name``, including a shared boundary sample."""
    for series_clip in clips:
        if _wind_label(series_clip.wind) != name:
            continue
        return _clip_rows_with_boundary(rows, clips, series_clip)
    return []


def _clip_rows_with_boundary(
    rows: Sequence[dict[str, str]], clips: Sequence[ClipSpec], clip: ClipSpec
) -> list[dict[str, str]]:
    ordered = sorted(rows, key=lambda row: int(row["frame"]))
    by_frame = {int(row["frame"]): row for row in ordered}
    chosen = [row for row in ordered if clip.start_frame <= int(row["frame"]) <= clip.end_frame]
    if not chosen:
        return []
    nxt = by_frame.get(int(chosen[-1]["frame"]) + 1)
    if nxt is not None and int(nxt["frame"]) == clip.end_frame + 1:
        chosen = [*chosen, nxt]
    _ = clips
    return chosen


def _write_orientation_csv(
    path: Path,
    visual: Sequence[dict[str, str]],
    imu: Sequence[dict[str, str]],
    take: TakeSpec,
) -> None:
    imu_by_frame = {int(row["frame"]): row for row in imu}
    origin_visual, origin_imu = _shared_orientation_origin(visual, imu)
    t0 = int(visual[0]["timestamp_ns"])
    rows: list[list[object]] = []
    for row in visual:
        frame = int(row["frame"])
        gyro = imu_by_frame[frame]
        gyro_angle: object = ""
        if _has_rotation(gyro):
            gyro_angle = format_float64(
                rotation_angle_deg(_matrix(gyro) @ _matrix(origin_imu).T)
            )
        rows.append(
            [
                frame,
                row["timestamp_ns"],
                format_float64((int(row["timestamp_ns"]) - t0) / 1e9),
                _label_at(take.clips, frame),
                format_float64(rotation_angle_deg(_matrix(row) @ _matrix(origin_visual).T)),
                gyro_angle,
            ]
        )
    _write(
        path,
        (
            "frame",
            "timestamp_ns",
            "time_s",
            "wind",
            "vo_rotation_from_start_deg",
            "gyro_rotation_from_start_deg",
        ),
        rows,
    )


def _comparison_report(
    written: Sequence[tuple[TakeSpec, Path]],
    seed: int,
    selection: str = "",
    overlays: Sequence[RecordingOverlay] = (),
) -> str:
    if overlays:
        position_sentence = (
            "With `--assume-zero-initial-velocity`, each recording has one "
            "`trajectory_comparison.svg`. IMU velocity is zero only at the first RGB "
            "timestamp covered by both sensors, then carried into later clips and across "
            "wind boundaries. A reviewed stationary interval is still preferred when one "
            "exists. `orientation.svg` is rotation versus time."
        )
    else:
        position_sentence = (
            "`trajectory_comparison.svg` is written only when a reviewed stationary interval "
            "supplies the IMU initial velocity. `orientation.svg` is rotation versus time."
        )
    lines = [
        "# Moving camera: VO compared with one IMU reference",
        "",
        "Rerun: `.venv/bin/python -m features.wind_trajectory --all"
        + (" --assume-zero-initial-velocity`" if overlays else "`"),
        "",
        "Each continuous take is one chain. The plotted RGB-D line uses selection `off`.",
        "Visible wind and no visible wind are labeled portions of that chain, "
        "not separate estimates.",
        position_sentence,
        f"Random seed {seed}. `spatial` is the two-frame neighborhood filter, "
        "not the full temporal model.",
        "",
        "## What each selection uses",
        "",
        "- `off`: keep every pair that passed the Lowe ratio 0.8 test.",
        (
            "- `spatial` (two-frame neighborhood filter): rank by neighborhood innovation "
            "and spread. "
            f"Radius {NEIGHBORHOOD_PX:g} px, at least {MIN_NEIGHBORS} other neighbors. "
            "Temporal, persistence, depth, and appearance stay at 1. "
            f"Keep the top {KEEP_FRACTION:.0%} of scorable pairs; unscorable pairs stay in order."
        ),
        "- `residual`: rank by pixel residual only, on the same scorable set and keep count.",
        "- `random`: draw that count from the same set, "
        "SeedSequence([seed, source frame, target frame]).",
        "",
        "## Two IMU quantities",
        "",
        _prediction_line(),
        "The evaluation reference is separate. Every selection in a take shares one reference:",
        "time alignment, the color-camera extrinsic, and one common start. "
        "No per-selection alignment.",
        "The IMU also takes part in `spatial` and `residual` scoring, "
        "so these are differences from the IMU.",
        "",
        "A missing rotation stays blank. It is not filled with 0.",
        "Comparison coverage is the number of source-to-target pairs "
        "that succeeded in every selection,",
        "divided by the number of adjacent pairs in that labeled interval.",
        "The plotted VO is `off`. The tables still compare all four selections "
        "on each labeled interval,",
        "with rotation accumulated from that interval's first frame.",
        "",
    ]
    if selection:
        lines.insert(4, selection)
        lines.insert(5, "")
    if overlays:
        lines.extend(_overlay_section(overlays))
    stable = [(take, path) for take, path in written if take.clips[0].lighting == "stable"]
    uncertain = [(take, path) for take, path in written if take.clips[0].lighting == "uncertain"]
    lines.extend(["## Stable light", ""])
    if not stable:
        lines.append("No stable-light take was selected.")
        lines.append("")
    for take, path in stable:
        lines.extend(_take_lines(take, path, assumed=bool(overlays)))
    lines.extend(
        [
            "## Uncertain light",
            "",
            "Uncertain light is reported separately from stable light.",
            "",
        ]
    )
    if not uncertain:
        lines.append("No uncertain-light take was selected.")
        lines.append("")
    for take, path in uncertain:
        lines.extend(_take_lines(take, path, assumed=bool(overlays)))
    lines.extend(_answer_lines(stable, uncertain))
    return "\n".join(lines) + "\n"


def _overlay_section(overlays: Sequence[RecordingOverlay]) -> list[str]:
    lines = [
        "## Position overlay",
        "",
        "One figure per recording. The two RGB-D colors are labeled portions of one path. "
        "Unclassified intervals are left uncolored. The position gap is the distance between "
        "the RGB-D estimate and the IMU estimate under the stated initialization. "
        "It is not a ground-truth error.",
        "",
    ]
    for overlay in overlays:
        lines.append(f"### {overlay.recording}")
        lines.append("")
        lines.append(overlay.text)
        lines.append("")
        if overlay.path is not None:
            relative = overlay.path.parent.name + "/" + overlay.path.name
            lines.append(f"![IMU and RGB-D position overlay]({relative})")
            lines.append("")
    return lines


def _take_lines(take: TakeSpec, path: Path, *, assumed: bool = False) -> list[str]:
    summary = _read_csv(path / "summary.csv")
    first = summary[0]
    relative = path.name
    lines = [
        f"### {take.recording} frames {take.start_frame}-{take.end_frame}",
        "",
        f"Directory: `{relative if assumed else 'out/feature/wind_trajectory/' + relative}`.",
        (
            f"Gyroscope reference: {first['gyro_reference']}. "
            f"Translation reference: {first['translation_reference']}. "
            f"Whole-take coverage: {first['comparison_coverage']}."
        ),
        "",
        f"![RGB-D VO only]({relative}/trajectory_portions.svg)",
        "",
        f"![Rotation versus time]({relative}/orientation.svg)",
        "",
    ]
    overlay_path = path / "overlay.txt"
    if overlay_path.is_file() and not assumed:
        lines.append(overlay_path.read_text(encoding="utf-8").strip())
    elif assumed:
        lines.append(
            "The take tables above keep the gyro-only reference. "
            f"The position overlay is `{take.recording}/trajectory_comparison.svg`."
        )
    elif first["translation_reference"] == UNAVAILABLE:
        lines.append("position_overlay_available = false")
    else:
        lines.append("position_overlay_available = true")
    comparison = path / "trajectory_comparison.svg"
    if comparison.is_file():
        lines.extend(
            [
                "",
                f"![IMU and RGB-D position overlay]({relative}/trajectory_comparison.svg)",
                "",
                "`trajectory_comparison.svg` is the position overlay in meters. "
                "`orientation.svg` is rotation versus time and is not that overlay.",
            ]
        )
    elif assumed:
        lines.append(
            "`orientation.svg` is rotation versus time and is not the position overlay."
        )
    else:
        lines.append(
            "`trajectory_portions.svg` is the RGB-D path only. "
            "`orientation.svg` is rotation versus time and is not a position overlay. "
            "No `trajectory_comparison.svg` was written."
        )
    lines.append("")
    steps = _read_csv(path / "steps.csv")
    trajectory = _read_csv(path / "trajectory.csv")
    for clip in take.clips:
        lines.extend(_portion_lines(clip, steps, trajectory))
    return lines


def _portion_lines(
    clip: ClipSpec,
    steps: Sequence[dict[str, str]],
    trajectory: Sequence[dict[str, str]],
) -> list[str]:
    rows = _portion_summary(clip, steps, trajectory)
    lines = [
        f"#### {_wind_label(clip.wind)} frames {clip.start_frame}-{clip.end_frame}",
        "",
        f"Lighting: `{clip.lighting}`. Wind label: `{clip.wind}`.",
        "",
        (
            "| Mode | Localized frames | Failed pairs | Bridged successes | Bridge rejections "
            "| Median step rotation (deg) | Step rotation p95 (deg) "
            "| Median accumulated rotation (deg) | Last common frame (deg) | Translation (m) |"
        ),
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        lines.append(
            "| {mode} | {localized_frames}/{requested_frames} | {failed_attempts} | "
            "{bridged_successes} | {bridge_rejections} | {median_step_rotation_difference_deg} | "
            "{p95_step_rotation_difference_deg} | {median_trajectory_rotation_difference_deg} | "
            "{final_rotation_difference_deg} | {final_position_difference_m} |".format(**row)
        )
    lines.extend(["", _change_line(rows), ""])
    return lines


def _portion_summary(
    clip: ClipSpec,
    steps: Sequence[dict[str, str]],
    trajectory: Sequence[dict[str, str]],
) -> list[dict[str, str]]:
    """Four-mode comparison inside one label, accumulated from that label's first frame."""
    grouped: dict[tuple[str, str], dict[str, dict[str, str]]] = {}
    for row in steps:
        if row["mode"] not in RELIABILITY_MODES:
            continue
        source = int(row["source_frame"])
        target = int(row["target_frame"])
        if source < clip.start_frame or target > clip.end_frame:
            continue
        grouped.setdefault((row["source_frame"], row["target_frame"]), {})[row["mode"]] = row
    common = {
        pair
        for pair, modes in grouped.items()
        if all(modes.get(name, {}).get("success") == "yes" for name in RELIABILITY_MODES)
    }
    by_mode: dict[str, list[dict[str, str]]] = {}
    for row in trajectory:
        by_mode.setdefault(row["mode"], []).append(row)
    imu = {int(row["frame"]): row for row in by_mode.get("imu", [])}
    requested = clip.end_frame - clip.start_frame + 1
    adjacent = clip.end_frame - clip.start_frame
    result: list[dict[str, str]] = []
    for mode in RELIABILITY_MODES:
        mode_steps = [modes[mode] for modes in grouped.values() if mode in modes]
        failed = sum(row["success"] != "yes" for row in mode_steps)
        bridged = sum(
            row["success"] == "yes" and int(row["target_frame"]) - int(row["source_frame"]) > 1
            for row in mode_steps
        )
        rejected = sum(row["reason"] == REASON_BRIDGE for row in mode_steps)
        angles = [
            float(row["imu_rotation_difference_deg"])
            for pair, row in (
                (pair, modes[mode]) for pair, modes in grouped.items() if mode in modes
            )
            if pair in common and row["imu_rotation_difference_deg"] not in ("", UNAVAILABLE)
        ]
        nodes = [
            row
            for row in by_mode.get(mode, [])
            if clip.start_frame <= int(row["frame"]) <= clip.end_frame
        ]
        accumulated = _accumulated_gaps(nodes, imu, clip.start_frame)
        translation = UNAVAILABLE
        if nodes and nodes[0]["imu_position_difference_m"] != UNAVAILABLE:
            translation = nodes[-1]["imu_position_difference_m"]
        result.append(
            {
                "mode": mode,
                "localized_frames": str(len(nodes)),
                "requested_frames": str(requested),
                "failed_attempts": str(failed),
                "bridged_successes": str(bridged),
                "bridge_rejections": str(rejected),
                "median_step_rotation_difference_deg": _median(angles),
                "p95_step_rotation_difference_deg": _percentile(angles, 0.95),
                "median_trajectory_rotation_difference_deg": _median(accumulated),
                "final_rotation_difference_deg": ""
                if not accumulated
                else format_float64(accumulated[-1]),
                "final_position_difference_m": translation,
                "comparison_coverage": f"{len(common)}/{adjacent}",
            }
        )
    return result


def _accumulated_gaps(
    nodes: Sequence[dict[str, str]], imu: Mapping[int, dict[str, str]], origin_frame: int
) -> list[float]:
    """Rotation gaps from the first frame at or after ``origin_frame`` that both estimates cover."""
    by_frame = {int(row["frame"]): row for row in nodes}
    origin: dict[str, str] | None = None
    imu_origin: dict[str, str] | None = None
    shared_frame = -1
    for frame in sorted(frame for frame in by_frame if frame >= origin_frame):
        candidate = imu.get(frame)
        if (
            candidate is not None
            and _has_rotation(by_frame[frame])
            and _has_rotation(candidate)
        ):
            origin = by_frame[frame]
            imu_origin = candidate
            shared_frame = frame
            break
    if origin is None or imu_origin is None:
        return []
    gaps: list[float] = []
    for frame in sorted(by_frame):
        candidate = imu.get(frame)
        if frame == shared_frame or candidate is None or not _has_rotation(candidate):
            continue
        visual = _matrix(by_frame[frame]) @ _matrix(origin).T
        reference = _matrix(candidate) @ _matrix(imu_origin).T
        gaps.append(rotation_angle_deg(visual @ reference.T))
    return gaps


def _change_line(rows: Sequence[dict[str, str]]) -> str:
    by_mode = {row["mode"]: row for row in rows}
    delta = _delta(by_mode, "spatial", "off", "median_step_rotation_difference_deg")
    parts = [
        f"`off` to `spatial` changes the median step rotation difference by {delta} deg "
        "(negative means `spatial` is closer to the gyroscope)."
    ]
    for other in ("residual", "random"):
        gap = _delta(by_mode, "spatial", other, "median_step_rotation_difference_deg")
        parts.append(f"`spatial` minus `{other}` is {gap} deg.")
    located = ", ".join(
        f"{mode} {by_mode[mode]['localized_frames']}/{by_mode[mode]['requested_frames']}"
        for mode in RELIABILITY_MODES
        if mode in by_mode
    )
    parts.append(f"Localized frames: {located}.")
    return " ".join(parts)


def _delta(rows: Mapping[str, Mapping[str, str]], left: str, right: str, column: str) -> str:
    first = rows[left][column]
    second = rows[right][column]
    if not first or not second or first == UNAVAILABLE or second == UNAVAILABLE:
        return "missing"
    return format_float64(float(first) - float(second))


def _answer_lines(
    main_blocks: Sequence[tuple[TakeSpec, Path]],
    extra_blocks: Sequence[tuple[TakeSpec, Path]],
) -> list[str]:
    lines = [
        "## Answers",
        "",
        "**(1) Is the neighborhood filter closer to the gyroscope than the other selections?**",
        "",
        "Stable light, per labeled interval:",
    ]
    main_tables: list[tuple[str, list[dict[str, str]]]] = []
    for take, path in main_blocks:
        steps = _read_csv(path / "steps.csv")
        trajectory = _read_csv(path / "trajectory.csv")
        for clip in take.clips:
            table = _portion_summary(clip, steps, trajectory)
            main_tables.append(
                (f"{take.recording} {clip.wind} {clip.start_frame}-{clip.end_frame}", table)
            )
            lines.append(f"- {main_tables[-1][0]}: {_change_line(table)}")
    lines.extend(["", _all_closer(main_tables), ""])
    if extra_blocks:
        lines.append("Uncertain light, kept separate from the stable-light answer:")
        for take, path in extra_blocks:
            steps = _read_csv(path / "steps.csv")
            trajectory = _read_csv(path / "trajectory.csv")
            for clip in take.clips:
                table = _portion_summary(clip, steps, trajectory)
                lines.append(
                    f"- {take.recording} {clip.wind} {clip.start_frame}-{clip.end_frame}: "
                    f"{_change_line(table)}"
                )
        lines.append("")
    lines.extend(["**(2) Which intervals support a translation comparison?**", ""])
    blocks = list(main_blocks) + list(extra_blocks)
    translations = [
        _read_csv(path / "summary.csv")[0]["translation_reference"] for _, path in blocks
    ]
    if translations and all(item == UNAVAILABLE for item in translations):
        names = ", ".join(
            f"{take.recording} {take.start_frame}-{take.end_frame}" for take, _ in blocks
        )
        lines.append(
            f"{names} have no reviewed stationary start and no other initial-velocity source. "
            "Handheld near-still is not used as zero velocity. "
            "These intervals are rotation-only. Translation differences are unavailable."
        )
    else:
        for take, path in blocks:
            reference = _read_csv(path / "summary.csv")[0]["translation_reference"]
            lines.append(
                f"- {take.recording} {take.start_frame}-{take.end_frame}: "
                f"translation reference {reference}."
            )
    lines.append("")
    return lines


def _all_closer(blocks: Sequence[tuple[str, list[dict[str, str]]]]) -> str:
    wins = 0
    checked = 0
    for _name, rows in blocks:
        by_mode = {row["mode"]: row for row in rows}
        spatial = by_mode["spatial"]["median_step_rotation_difference_deg"]
        if not spatial:
            continue
        for other in ("off", "residual", "random"):
            other_value = by_mode[other]["median_step_rotation_difference_deg"]
            if not other_value:
                continue
            checked += 1
            if float(spatial) < float(other_value):
                wins += 1
    if checked == 0:
        return "The main intervals have no comparable step rotation differences."
    if wins == checked:
        return (
            f"On the median step rotation difference, `spatial` is closer to the gyroscope "
            f"in {wins}/{checked} main comparisons. The degree values are above. "
            "These are differences from the IMU, not an independent ground truth."
        )
    return (
        f"On the median step rotation difference, `spatial` is closer to the gyroscope "
        f"in {wins}/{checked} main comparisons and not closer in the rest. "
        "The two-frame neighborhood filter is not consistently closer than keeping every match, "
        "ranking by residual, or deleting points at random."
    )


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _matrix(row: Mapping[str, str]) -> np.ndarray:
    return np.array(
        [float(row[f"r{r}{c}"]) for r in range(3) for c in range(3)], dtype=np.float64
    ).reshape(3, 3)


def _center(row: Mapping[str, str]) -> np.ndarray:
    return np.array([float(row["x_m"]), float(row["y_m"]), float(row["z_m"])], dtype=np.float64)


def _wind_label(wind: str) -> str:
    if wind == "no_visible_wind":
        return "No visible wind"
    if wind == "visible_wind":
        return "Visible wind"
    return wind


def _vo_position_label(wind: str) -> str:
    if wind == "no_visible_wind":
        return "RGB-D VO — No visible wind"
    if wind == "visible_wind":
        return "RGB-D VO — Visible wind"
    return wind


def _wind_color(wind: str) -> str:
    if wind == "no_visible_wind":
        return _NO_WIND_COLOR
    return _WIND_COLOR


def _label_at(clips: Sequence[ClipSpec], frame: int) -> str:
    for clip in clips:
        if clip.start_frame <= frame <= clip.end_frame:
            return clip.wind
    return ""


def _comparison_main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m features.wind_trajectory",
        description=(
            "Compare off, two-frame spatial, residual, and random selections against one "
            "IMU reference on reviewed handheld walks with and without visible wind."
        ),
        epilog=(
            "selection: --list, repeatable --bag ID, or --all. With no selection, an "
            "interactive terminal shows a menu; any other terminal prints the flags and exits.\n"
            "A --bag run writes under <default>/selected unless --out is set.\n"
            "A custom clip still uses --dataset, --start-frame, --end-frame, and the "
            "stationary frame flags."
        ),
    )
    default_out = _REPO / "out" / "feature" / "wind_trajectory"
    parser.add_argument("--list", action="store_true", help="Show eligible takes and exit")
    parser.add_argument("--all", action="store_true", help="Run every eligible take")
    parser.add_argument(
        "--bag",
        action="append",
        default=None,
        help="Run this recording; repeat for several. The summary contains only these.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output directory (default: out/feature/wind_trajectory, or .../selected with --bag)",
    )
    parser.add_argument("--extracts", type=Path, default=_REPO / "out" / "source")
    parser.add_argument("--data", type=Path, default=_REPO / "data")
    parser.add_argument(
        "--labels",
        type=Path,
        default=_REPO / "data" / "recording_labels" / "segments.csv",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--assume-zero-initial-velocity",
        action="store_true",
        help=(
            "When no reviewed stationary interval exists, set IMU velocity to zero once "
            "at the first covered RGB frame and draw one position overlay per recording. "
            "Writes under out/feature/wind_trajectory/assumed_zero_velocity unless --out is set."
        ),
    )
    args = parser.parse_args(argv)
    try:
        takes = discover_takes(read_segments(args.labels))
        if args.list:
            print(format_take_list(takes))
            print(f"Labels: {args.labels}")
            return 0
        run_all = args.all or (args.assume_zero_initial_velocity and not args.bag)
        chosen = choose_recordings(
            tuple(dict.fromkeys(take.recording for take in takes)), args.bag, run_all
        )
        if chosen is None:
            print(selection_help("python -m features.wind_trajectory"))
            return 2
        selected = [take for take in takes if take.recording in chosen]
        output = assumed_output(
            default_out,
            args.out,
            partial=bool(args.bag) and not args.all,
            assume=args.assume_zero_initial_velocity,
        )
        selection = (
            f"Labels: {args.labels}. Selected: {', '.join(dict.fromkeys(chosen))}."
        )
        if args.assume_zero_initial_velocity:
            selection += (
                " Initialization: assumed zero initial velocity when no reviewed rest exists."
            )
        print(selection)
        run_comparisons(
            output,
            args.extracts,
            args.labels,
            args.data,
            args.seed,
            selected,
            selection,
            assume_zero_initial_velocity=args.assume_zero_initial_velocity,
            reuse_from=None if output == default_out else default_out,
        )
    except (FeatureError, ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--dataset" not in argv:
        return _comparison_main(argv)
    parser = argparse.ArgumentParser(
        description="Compare reliability selections on one clip against one IMU reference."
    )
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--start-frame", type=int, required=True)
    parser.add_argument("--end-frame", type=int, required=True)
    parser.add_argument("--stationary-start-frame", type=int, required=True)
    parser.add_argument(
        "--stationary-end-frame",
        type=int,
        required=True,
        help="Last frame of the near-still interval. The evaluated start frame is not included.",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)
    try:
        run(
            args.dataset,
            args.out,
            args.start_frame,
            args.end_frame,
            args.stationary_start_frame,
            args.stationary_end_frame,
            args.seed,
        )
    except (FeatureError, ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
