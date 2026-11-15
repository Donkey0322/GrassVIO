# Third-party stubs type OpenCV, NumPy, Matplotlib, or SciPy values as Unknown.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
"""IMU versus RGB-D motion on reviewed moving clips with no visible wind.

Translation is the distance between camera centers from ``imu.trajectory``.
Velocity is zero once on a reviewed stationary interval before the clip and
is then carried. A clip without that interval still shows the RGB-D
translation and leaves the IMU translation blank.

    .venv/bin/python scripts/carried_motion_comparison.py \
        --out out/analysis/visual_inertial/compare_pairs
"""

from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np

from channels.rgbd.pose.pairs import pose_match_list
from extract.repo import repo_root

REPO = repo_root()
SRC = REPO / "src"


from channels.imu.integration.trajectory import ImuPose, center_displacement_m  # noqa: E402
from channels.rgbd.method.errors import FeatureError  # noqa: E402
from channels.rgbd.method.registry import METHOD_NAMES, match_method  # noqa: E402
from channels.rgbd.method.selection import select_matches  # noqa: E402
from channels.rgbd.pose.depth_alignment import align_depth_to_color  # noqa: E402
from channels.rgbd.pose.pnp import RANSAC_PX, rotation_angle_deg  # noqa: E402
from channels.rgbd.trajectory.odometry import (  # noqa: E402
    camera_center,
    load_recording_imu,
    read_frames,
)
from extract.frames import Frame, read_gray  # noqa: E402
from extract.timestamps import depth_row_for_rgb, load_stamp_table  # noqa: E402
from scripts.analysis.support.segments import SegmentRow, read_segments  # noqa: E402
from scripts.analysis.visual_inertial.align import (  # noqa: E402
    ALIGNED_LEGEND,
    ALIGNED_METHOD,
    ALIGNED_NOTE,
    ensure_alignment,
)
from scripts.analysis.visual_inertial.assumed_velocity import (  # noqa: E402
    ASSUMED_METHOD,
    integrate_assumed_zero,
    integrate_carried,
)
from scripts.analysis.visual_inertial.carried import (  # noqa: E402
    AdjacentStep,
    ClipMotion,
    clip_motion,
    moving_no_wind_clips,
)
from scripts.analysis.visual_inertial.initial_velocity import (  # noqa: E402
    RGBD_METHOD,
    estimate_rgbd_initial_velocity,
)  # noqa: E402

EXPLICIT = "20260926_155419"
CSV_FIELDS = (
    "recording",
    "start_frame",
    "end_frame",
    "included_because",
    "method",
    "pair_index",
    "t0_ns",
    "t1_ns",
    "visual_status",
    "visual_rotation_deg",
    "visual_translation_mm",
    "imu_rotation_deg",
    "imu_translation_mm",
    "imu_translation",
    "stationary_start",
    "stationary_end",
    "velocity_source",
    "initialization_mode",
    "initialization_frame",
    "imu_translation_reason",
    "imu_translation_legend",
    "initial_vx_m_s",
    "initial_vy_m_s",
    "initial_vz_m_s",
    "velocity_source_pair",
    "velocity_dt_s",
)


@dataclass(frozen=True)
class Job:
    row: SegmentRow
    reason: str
    frames: tuple[Frame, ...]
    motion: ClipMotion
    initialization_mode: str = "unavailable"
    initialization_frame: int | None = None
    initialization_text: str = ""
    translation_legend: str = ""
    initial_velocity_m_s: tuple[float, float, float] | None = None
    velocity_pair: tuple[int, int] | None = None
    velocity_dt_s: float | None = None
    missing_reasons: dict[int, str] = field(default_factory=dict)


def _frames(dataset: Path, start: int, end: int) -> tuple[Frame, ...]:
    selected = [
        frame
        for frame in read_frames(dataset / "rgb_timestamps.csv")
        if start <= frame.index <= end
    ]
    expected = list(range(start, end + 1))
    if [frame.index for frame in selected] != expected:
        raise FeatureError(f"{dataset.name} is missing an RGB frame in {start}-{end}")
    return tuple(selected)


def _jobs(
    rows: list[SegmentRow],
    source: Path,
    extra_recordings: tuple[str, ...] = (EXPLICIT,),
    velocity_mode: str | None = None,
) -> list[Job]:
    chosen: list[tuple[SegmentRow, str]] = [
        (row, "reviewed moving camera, no visible wind") for row in moving_no_wind_clips(rows)
    ]
    for recording in extra_recordings:
        explicit = [row for row in rows if row.recording == recording]
        if not explicit:
            raise FeatureError(f"{recording} is not in the segment table")
        chosen.extend((row, "explicit check") for row in explicit)
    jobs: list[Job] = []
    for row, reason in chosen:
        dataset = source / row.recording
        frames = _frames(dataset, row.start_frame, row.end_frame)
        jobs.append(_make_job(row, reason, frames, rows, dataset, velocity_mode))
    return jobs


def _recording_job(
    rows: list[SegmentRow],
    source: Path,
    recording: str,
    velocity_mode: str | None,
) -> Job:
    """One recording over every RGB frame, including an uncertain wind label."""
    matched = [row for row in rows if row.recording == recording]
    if not matched:
        raise FeatureError(f"{recording} is not in the segment table")
    dataset = source / recording
    timestamps = dataset / "rgb_timestamps.csv"
    if not timestamps.is_file():
        raise FeatureError(f"No extract at {dataset}. Run poe extract --bag {recording}.")
    frames = tuple(read_frames(timestamps))
    if len(frames) < 2:
        raise FeatureError(f"{recording} needs at least two RGB frames")
    labels = ", ".join(
        f"{row.start_frame}-{row.end_frame} wind={row.wind} review={row.review_state}"
        for row in matched
    )
    span = replace(matched[0], start_frame=frames[0].index, end_frame=frames[-1].index)
    return _make_job(
        span,
        f"explicit recording, full RGB range; segment labels: {labels}",
        frames,
        rows,
        dataset,
        velocity_mode,
    )


def _make_job(
    row: SegmentRow,
    reason: str,
    frames: tuple[Frame, ...],
    rows: list[SegmentRow],
    dataset: Path,
    velocity_mode: str | None,
) -> Job:
    motion = clip_motion(dataset, frames, rows)
    mode = "reviewed_stationary" if motion.translation_available else "unavailable"
    init_frame = motion.stationary_start
    text = motion.velocity_source
    legend = ""
    velocity: tuple[float, float, float] | None = None
    pair: tuple[int, int] | None = None
    dt: float | None = None
    reasons: dict[int, str] = {}
    if velocity_mode == "zero" and not motion.translation_available:
        motion, mode, init_frame, text, legend = _assumed_motion(dataset, frames, motion)
        if mode == ASSUMED_METHOD:
            velocity = (0.0, 0.0, 0.0)
    elif velocity_mode == "rgbd" and not motion.translation_available:
        motion, mode, init_frame, text, legend, velocity, pair, dt = _rgbd_motion(
            dataset, frames, motion
        )
    elif velocity_mode is None:
        motion, mode, text, legend, reasons = _aligned_motion(dataset, frames, motion)
        init_frame = None
    return Job(
        row,
        reason,
        frames,
        motion,
        mode,
        init_frame,
        text,
        legend,
        velocity,
        pair,
        dt,
        reasons,
    )


def _aligned_motion(
    dataset: Path,
    frames: tuple[Frame, ...],
    motion: ClipMotion,
) -> tuple[ClipMotion, str, str, str, dict[int, str]]:
    """Replace the plotted IMU series with the shared visual-inertial alignment color-frame poses."""  # noqa: E501
    table = ensure_alignment(dataset)
    by_time = table.by_interval()
    reasons: dict[int, str] = {}
    steps: list[AdjacentStep] = []
    for left, right in zip(frames[:-1], frames[1:], strict=True):
        pair = by_time.get((left.global_timestamp_ns, right.global_timestamp_ns))
        if pair is None or pair.imu_rotation is None or pair.imu_translation is None:
            reason = (
                pair.imu_reason
                if pair is not None and pair.imu_reason
                else "No visual-inertial alignment pose for this RGB timestamp pair."
            )
            reasons[left.index] = reason
            steps.append(AdjacentStep(left.index, None, None))
            continue
        angle = rotation_angle_deg(pair.imu_rotation)
        millimetres = (
            float(np.linalg.norm(camera_center(pair.imu_rotation, pair.imu_translation))) * 1000.0
        )
        steps.append(AdjacentStep(left.index, angle, millimetres))
    updated = replace(
        motion,
        translation_available=any(step.translation_mm is not None for step in steps),
        stationary_start=None,
        stationary_end=None,
        velocity_source=ALIGNED_NOTE,
        steps=tuple(steps),
    )
    return updated, ALIGNED_METHOD, ALIGNED_NOTE, ALIGNED_LEGEND, reasons


def _assumed_motion(
    dataset: Path,
    frames: tuple[Frame, ...],
    motion: ClipMotion,
) -> tuple[ClipMotion, str, int | None, str, str]:
    """Keep the gyro rotation and fill translation from one zero-velocity start."""
    readings = load_recording_imu(dataset)
    if readings is None:
        text = "gyro.csv or accel.csv is missing, so the assumed position path is unavailable."
        return motion, "unavailable", None, text, ""
    assumed, text = integrate_assumed_zero(frames, readings[0], readings[1], enabled=True)
    if assumed is None:
        return motion, "unavailable", None, text, ""
    steps = _translation_steps(motion, frames, assumed.poses, assumed.frame)
    updated = replace(
        motion,
        translation_available=any(step.translation_mm is not None for step in steps),
        stationary_start=None,
        stationary_end=None,
        velocity_source=text,
        steps=steps,
    )
    legend = f"IMU (assumed zero initial velocity at frame {assumed.frame})"
    return updated, ASSUMED_METHOD, assumed.frame, text, legend


def _translation_steps(
    motion: ClipMotion,
    frames: tuple[Frame, ...],
    poses: dict[int, ImuPose],
    start_frame: int,
) -> tuple[AdjacentStep, ...]:
    steps: list[AdjacentStep] = []
    for step, left, right in zip(motion.steps, frames[:-1], frames[1:], strict=True):
        translation = None
        if (
            left.index >= start_frame
            and left.global_timestamp_ns in poses
            and right.global_timestamp_ns in poses
        ):
            translation = (
                center_displacement_m(
                    poses[left.global_timestamp_ns],
                    poses[right.global_timestamp_ns],
                )
                * 1000.0
            )
        steps.append(AdjacentStep(step.source_index, step.rotation_deg, translation))
    return tuple(steps)


def _rgbd_motion(
    dataset: Path,
    frames: tuple[Frame, ...],
    motion: ClipMotion,
) -> tuple[
    ClipMotion,
    str,
    int | None,
    str,
    str,
    tuple[float, float, float],
    tuple[int, int],
    float,
]:
    """One SIFT velocity, shared by every descriptor. A failed pose is an error."""
    readings = load_recording_imu(dataset)
    if readings is None:
        raise FeatureError(
            "gyro.csv or accel.csv is missing, so an RGB-D initial velocity cannot be integrated."
        )
    estimate = estimate_rgbd_initial_velocity(dataset, frames, readings[0], readings[1])
    velocity = (
        float(estimate.velocity_m_s[0]),
        float(estimate.velocity_m_s[1]),
        float(estimate.velocity_m_s[2]),
    )
    pair = (estimate.source_frame, estimate.target_frame)
    dt = estimate.dt_s
    detail = estimate.text + " ORB, SIFT, HOG, and BFM share this one IMU curve."
    assumed, text = integrate_carried(
        frames,
        readings[0],
        readings[1],
        initial_velocity_m_s=np.asarray(velocity, dtype=np.float64),
    )
    if assumed is None:
        raise FeatureError(f"{text} RGB-D initial velocity was not replaced with zero.")
    if pair[0] != assumed.frame:
        raise FeatureError(
            f"The RGB-D velocity was estimated on frames {pair[0]}→{pair[1]}, "
            f"but integration starts at frame {assumed.frame}."
        )
    successor = next(frame for frame in frames if frame.index == pair[1])
    if successor.global_timestamp_ns not in assumed.poses:
        raise FeatureError(
            f"Frames {pair[0]}→{pair[1]} are not both inside the IMU integral, "
            "so the RGB-D initial velocity was not applied."
        )
    steps = _translation_steps(motion, frames, assumed.poses, assumed.frame)
    note = f"{text} {detail}"
    updated = replace(
        motion,
        translation_available=any(step.translation_mm is not None for step in steps),
        stationary_start=None,
        stationary_end=None,
        velocity_source=note,
        steps=steps,
    )
    legend = f"IMU (RGB-D initial velocity at frame {assumed.frame})"
    return updated, RGBD_METHOD, assumed.frame, note, legend, velocity, pair, dt


def _translation_reason(job: Job, source_index: int, translation_mm: float | None) -> str:
    if translation_mm is not None:
        return ""
    if (
        job.initialization_mode in {ASSUMED_METHOD, RGBD_METHOD}
        and job.initialization_frame is not None
        and source_index < job.initialization_frame
    ):
        if job.initialization_mode == RGBD_METHOD:
            return (
                f"IMU translation is blank. The RGB-D initial velocity is set once at frame "
                f"{job.initialization_frame} and carried forward. This pair starts at frame "
                f"{source_index}, before that initialization."
            )
        return (
            f"IMU translation is blank. Velocity is set to zero once at frame "
            f"{job.initialization_frame} and carried forward. This pair starts at frame "
            f"{source_index}, before that initialization."
        )
    if job.initialization_mode == ALIGNED_METHOD:
        return job.missing_reasons.get(
            source_index, "No visual-inertial alignment pose for this RGB timestamp pair."
        )
    if job.initialization_mode in {ASSUMED_METHOD, RGBD_METHOD}:
        return (
            "IMU translation is unavailable because this pair is outside the integrated coverage."
        )
    return job.motion.velocity_source


def _write_qualification(path: Path, jobs: list[Job]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "recording",
                "start_frame",
                "end_frame",
                "included_because",
                "review_state",
                "camera_motion",
                "wind",
                "imu_translation",
                "stationary_start",
                "stationary_end",
                "velocity_source",
                "gyro_source",
                "coverage",
            ),
        )
        writer.writeheader()
        for job in jobs:
            motion = job.motion
            writer.writerow(
                {
                    "recording": job.row.recording,
                    "start_frame": job.row.start_frame,
                    "end_frame": job.row.end_frame,
                    "included_because": job.reason,
                    "review_state": job.row.review_state,
                    "camera_motion": job.row.camera_motion,
                    "wind": job.row.wind,
                    "imu_translation": (
                        "available" if motion.translation_available else "unavailable"
                    ),
                    "stationary_start": (
                        "" if motion.stationary_start is None else motion.stationary_start
                    ),
                    "stationary_end": (
                        "" if motion.stationary_end is None else motion.stationary_end
                    ),
                    "velocity_source": motion.velocity_source,
                    "gyro_source": motion.gyro_source,
                    "coverage": motion.coverage,
                }
            )
    print(f"wrote {path}")


def _depth(
    dataset: Path,
    stamp_ns: int,
    depth_rows: list[dict[str, str]],
    cache: dict[str, np.ndarray | None],
) -> tuple[np.ndarray | None, str]:
    partner = depth_row_for_rgb(depth_rows, stamp_ns)
    if partner is None:
        return None, "depth_gap"
    path = dataset / "depth" / partner[0]["filename"]
    key = str(path)
    if key not in cache:
        raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        cache[key] = None if raw is None else align_depth_to_color(raw)
    image = cache[key]
    if image is None:
        return None, "missing_depth"
    return image, ""


def _velocity_fields(job: Job) -> dict[str, str]:
    velocity = job.initial_velocity_m_s
    pair = job.velocity_pair
    return {
        "initial_vx_m_s": "" if velocity is None else _fmt(velocity[0], 8),
        "initial_vy_m_s": "" if velocity is None else _fmt(velocity[1], 8),
        "initial_vz_m_s": "" if velocity is None else _fmt(velocity[2], 8),
        "velocity_source_pair": "" if pair is None else f"{pair[0]}-{pair[1]}",
        "velocity_dt_s": "" if job.velocity_dt_s is None else _fmt(job.velocity_dt_s, 9),
    }


def _fmt(value: float | None, digits: int) -> str:
    if value is None:
        return ""
    return f"{value:.{digits}f}"


def _pose_clip(
    dataset: Path,
    job: Job,
    cache: dict[str, np.ndarray | None],
) -> tuple[list[dict[str, str]], dict[str, int]]:
    depth_rows = load_stamp_table(dataset / "depth_timestamps.csv")
    by_index = {step.source_index: step for step in job.motion.steps}
    counts = {method: 0 for method in METHOD_NAMES}
    rows: list[dict[str, str]] = []
    motion = job.motion
    for method in METHOD_NAMES:
        for left, right in zip(job.frames[:-1], job.frames[1:], strict=True):
            step = by_index[left.index]
            depth, skip = _depth(dataset, left.global_timestamp_ns, depth_rows, cache)
            status = skip
            rotation: float | None = None
            translation: float | None = None
            if depth is not None:
                matches = select_matches(
                    match_method(
                        method,
                        read_gray(dataset / "rgb" / left.filename),
                        read_gray(dataset / "rgb" / right.filename),
                    )["matches"]
                ).ratio_kept
                estimate = pose_match_list(matches, depth, RANSAC_PX)
                pose_ok = estimate.rotation is not None and estimate.translation is not None
                status = "success" if pose_ok else "pose_failed"
                if pose_ok:
                    assert estimate.rotation is not None and estimate.translation is not None
                    rotation = rotation_angle_deg(estimate.rotation)
                    center = camera_center(estimate.rotation, estimate.translation)
                    translation = float(np.linalg.norm(center)) * 1000.0
                    counts[method] += 1
            rows.append(
                {
                    "recording": job.row.recording,
                    "start_frame": str(job.row.start_frame),
                    "end_frame": str(job.row.end_frame),
                    "included_because": job.reason,
                    "method": method,
                    "pair_index": str(left.index),
                    "t0_ns": str(left.global_timestamp_ns),
                    "t1_ns": str(right.global_timestamp_ns),
                    "visual_status": status,
                    "visual_rotation_deg": _fmt(rotation, 6),
                    "visual_translation_mm": _fmt(translation, 4),
                    "imu_rotation_deg": _fmt(step.rotation_deg, 6),
                    "imu_translation_mm": _fmt(step.translation_mm, 4),
                    "imu_translation": (
                        "available" if step.translation_mm is not None else "unavailable"
                    ),
                    "stationary_start": ""
                    if motion.stationary_start is None
                    else str(motion.stationary_start),
                    "stationary_end": ""
                    if motion.stationary_end is None
                    else str(motion.stationary_end),
                    "velocity_source": motion.velocity_source,
                    "initialization_mode": job.initialization_mode,
                    "initialization_frame": (
                        "" if job.initialization_frame is None else str(job.initialization_frame)
                    ),
                    "imu_translation_reason": _translation_reason(
                        job, left.index, step.translation_mm
                    ),
                    "imu_translation_legend": job.translation_legend,
                    **_velocity_fields(job),
                }
            )
        posed = counts[method]
        print(
            f"{job.row.recording} {job.row.start_frame}-{job.row.end_frame} {method}: posed {posed}"
        )
    return rows, counts


def _report(
    path: Path,
    jobs: list[Job],
    posed: dict[tuple[str, int, int], dict[str, int]],
    command: str | None = None,
) -> None:
    usable = [job for job in jobs if job.motion.translation_available]
    lines = [
        "# Carried IMU translation versus RGB-D",
        "",
        "Clips are reviewed segments with a moving camera and no visible wind.",
        f"`{EXPLICIT}` is included as an explicit check.",
        "Depth is the frame nearest in `global_timestamp_ns`, aligned onto RGB once.",
        "The RANSAC threshold is 2 px.",
        "",
        "IMU translation is the distance between adjacent camera centers, in millimetres.",
        "With a reviewed stationary interval, gyro bias and gravity come from that",
        "interval and velocity is zero once there. Without that interval,",
        "`--initial-velocity zero` and `--assume-zero-initial-velocity` set velocity",
        "to zero once at the first RGB frame covered by both gyro and accelerometer.",
        "`--initial-velocity rgbd` uses one SIFT pose on the next frame pair as a",
        "shared initial velocity. Both modes use the same IMU samples, initialization",
        "time, gravity estimate, and bias. Gravity is the mean specific force over",
        "the next 0.5 s. That window is not known to be still, so the position is",
        "an estimate. Each plotted point is one RGB pair.",
        "The per-pair Basic method is unchanged and is still the reliability scorer.",
        "It is not the translation drawn here.",
        "With neither velocity flag, the IMU series is visual-inertial alignment to the",
        "whole-sequence SIFT RGB-D poses. The gap is post-alignment agreement.",
        "",
        "## Which clips have an IMU translation",
        "",
    ]
    if usable:
        lines.append(f"{len(usable)} clip(s) have a carried IMU translation.")
    else:
        lines.append(
            "No evaluated clip has a usable IMU translation. "
            "None has a reviewed stationary interval before the motion."
        )
    lines.extend(
        [
            "",
            "| recording | frames | why included | IMU translation | initial velocity |",
            "|---|---|---|---|---|",
        ]
    )
    for job in jobs:
        motion = job.motion
        state = "available" if motion.translation_available else "unavailable"
        source = motion.velocity_source.replace("|", "/")
        lines.append(
            f"| {job.row.recording} | {job.row.start_frame}-{job.row.end_frame} | "
            f"{job.reason} | {state} | {source} |"
        )
    notes = [job for job in jobs if job.motion.coverage]
    if notes:
        lines.extend(["", "IMU streams that do not cover the whole clip:", ""])
        for job in notes:
            lines.append(
                f"- {job.row.recording} {job.row.start_frame}-{job.row.end_frame}: "
                f"{job.motion.coverage}"
            )
    lines.extend(["", "## Initialization", ""])
    assumed = [job for job in jobs if job.initialization_mode == ASSUMED_METHOD]
    if assumed:
        lines.append(
            "Where a reviewed stationary interval is missing and "
            "`--assume-zero-initial-velocity` is set, velocity is zero once at the "
            "first RGB frame covered by both the gyroscope and the accelerometer. "
            "It is then integrated forward and kept. Gravity is the mean specific "
            "force over the following 0.5 s. The camera is not known to be still in "
            "that window, so the position is an estimate, not a ground-truth reference."
        )
        lines.append("")
    if any(job.initialization_mode == ALIGNED_METHOD for job in jobs):
        lines.append(ALIGNED_NOTE)
        lines.append("")
    if any(job.initialization_mode == RGBD_METHOD for job in jobs):
        lines.append(
            "`--initial-velocity rgbd` estimates one shared velocity with SIFT on the "
            "first covered RGB frame and the next RGB frame. The pose convention is "
            "P_b = R_ba @ P_a + t_ba, and the camera-center displacement is "
            "-R_ba.T @ t_ba. COLOR_TO_IMU converts that relative camera pose into the "
            "IMU frame. The IMU-center displacement divided by the frame timestamp gap "
            "is the initial velocity in m/s. That value is the average velocity of the "
            "first interval and approximates the velocity at the start of the interval. "
            "It is set once; later velocity comes from the integral. ORB, SIFT, HOG, "
            "and BFM share this IMU curve. The same IMU samples, initialization time, "
            "gravity estimate, and bias are used as in the zero-velocity mode. If the "
            "pose fails, the run reports the reason and does not substitute zero velocity."
        )
        lines.append("")
    for job in jobs:
        frame = "" if job.initialization_frame is None else str(job.initialization_frame)
        filled = sum(step.translation_mm is not None for step in job.motion.steps)
        lines.append(
            f"- {job.row.recording} frames {job.row.start_frame}-{job.row.end_frame}: "
            f"mode={job.initialization_mode}, initialization frame={frame or 'none'}, "
            f"IMU translation on {filled}/{len(job.motion.steps)} frame pairs."
        )
        if job.initialization_mode == RGBD_METHOD and job.initial_velocity_m_s is not None:
            vector = ", ".join(f"{item:.8f}" for item in job.initial_velocity_m_s)
            pair = (
                "none"
                if job.velocity_pair is None
                else (f"{job.velocity_pair[0]}→{job.velocity_pair[1]}")
            )
            dt = "none" if job.velocity_dt_s is None else f"{job.velocity_dt_s:.9f}"
            lines.append(
                f"  Initial velocity [{vector}] m/s from frames {pair}, dt={dt} s. "
                "This is the average velocity of that first interval, used as the "
                "velocity at its start."
            )
        if job.initialization_text:
            lines.append(f"  {job.initialization_text}")
    lines.extend(["", "## 20260926_155419", ""])
    checks = [job for job in jobs if job.row.recording == EXPLICIT]
    if not checks:
        lines.append(f"{EXPLICIT} was not evaluated.")
    for job in checks:
        lines.append(
            f"Frames {job.row.start_frame}-{job.row.end_frame} are "
            f"review_state={job.row.review_state}, camera_motion={job.row.camera_motion}, "
            f"wind={job.row.wind}. "
            f"IMU translation is "
            f"{'available' if job.motion.translation_available else 'unavailable'}. "
            f"Initialization mode: {job.initialization_mode}. "
            f"Initialization frame: "
            f"{'none' if job.initialization_frame is None else job.initialization_frame}."
        )
        if job.initialization_text:
            lines.append("")
            lines.append(job.initialization_text)
        blank = [step.source_index for step in job.motion.steps if step.translation_mm is None]
        if blank:
            lines.append("")
            lines.append(
                "Frame pairs with no IMU translation, named by the source frame: "
                + ", ".join(str(index) for index in blank)
                + "."
            )
        if job.motion.coverage:
            lines.append("")
            lines.append(f"IMU coverage: {job.motion.coverage}")
    lines.extend(["", "## Visual poses", ""])
    lines.append("| recording | frames | " + " | ".join(METHOD_NAMES) + " |")
    lines.append("|---|---|" + "|".join("---" for _ in METHOD_NAMES) + "|")
    for job in jobs:
        counts = posed.get((job.row.recording, job.row.start_frame, job.row.end_frame), {})
        cells = " | ".join(str(counts.get(method, 0)) for method in METHOD_NAMES)
        lines.append(
            f"| {job.row.recording} | {job.row.start_frame}-{job.row.end_frame} | {cells} |"
        )
    lines.extend(
        [
            "",
            "A blank IMU translation series means that quantity is unavailable.",
            "The RGB-D translation is still drawn. IMU rotation is the continuous gyro",
            "orientation on the timestamps the gyro covers. With no reviewed stationary",
            "interval the bias is zero. Pairs before the first gyro sample have no IMU rotation.",
            "",
            "## Command",
            "",
            "```bash",
            (command or ".venv/bin/python scripts/carried_motion_comparison.py").rstrip(),
            "```",
            "",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {path}")


def run(
    source: Path,
    labels: Path,
    output: Path,
    extra_recordings: tuple[str, ...] = (EXPLICIT,),
    only_recordings: tuple[str, ...] | None = None,
    velocity_mode: str | None = None,
    recording: str | None = None,
    command: str | None = None,
    compare_with: Path | None = None,
) -> None:
    output.mkdir(parents=True, exist_ok=True)
    segments = read_segments(labels)
    if recording is not None:
        jobs = [_recording_job(segments, source, recording, velocity_mode)]
    else:
        jobs = _jobs(segments, source, extra_recordings, velocity_mode)
    if only_recordings is not None:
        wanted = set(only_recordings)
        present = {job.row.recording for job in jobs}
        missing = sorted(wanted - present)
        if missing:
            raise FeatureError(
                "No reviewed moving, no-visible-wind clip for "
                + ", ".join(missing)
                + ". Run poe compare-motion --list."
            )
        jobs = [job for job in jobs if job.row.recording in wanted]
    _write_qualification(output / "qualification.csv", jobs)
    posed: dict[tuple[str, int, int], dict[str, int]] = {}
    pairs_path = output / "pairs.csv"
    with pairs_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        caches: dict[str, dict[str, np.ndarray | None]] = {}
        for job in jobs:
            dataset = source / job.row.recording
            cache = caches.setdefault(job.row.recording, {})
            rows, counts = _pose_clip(dataset, job, cache)
            writer.writerows(rows)  # pyright: ignore[reportArgumentType]
            handle.flush()
            posed[(job.row.recording, job.row.start_frame, job.row.end_frame)] = counts
    recorded = command or (
        ".venv/bin/python scripts/carried_motion_comparison.py \\\n"
        "  --out out/analysis/visual_inertial/compare_pairs\n"
    )
    (output / "commands.sh").write_text(
        f"#!/bin/sh\ncd {REPO}\n" + recorded,
        encoding="utf-8",
    )
    _report(output / "report.md", jobs, posed, command)
    from scripts.plot.motion import plot_directory

    plot_directory(output)
    if compare_with is not None:
        compare_saved(output, compare_with)
    print(f"wrote {pairs_path}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Compare per-pair RGB-D and continuous-IMU rotation and translation "
            "on reviewed walks with no visible wind."
        )
    )
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--bag", action="append", default=None)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--input", type=Path, default=None, help="Extract root. Same as --source.")
    parser.add_argument("--source", type=Path, default=REPO / "out" / "extract")
    parser.add_argument(
        "--labels",
        type=Path,
        default=REPO / "data" / "recording_labels" / "segments.csv",
    )
    parser.add_argument(
        "--out", type=Path, default=REPO / "out" / "analysis" / "visual_inertial" / "compare_pairs"
    )
    parser.add_argument(
        "--recording",
        default=None,
        help="One recording over its full RGB range. An uncertain wind label is allowed.",
    )
    parser.add_argument(
        "--assume-zero-initial-velocity",
        action="store_true",
        help=(
            "Same as --initial-velocity zero. Without a reviewed rest, set velocity to "
            "zero once at the first RGB frame covered by both gyro and accelerometer."
        ),
    )
    parser.add_argument(
        "--initial-velocity",
        choices=("zero", "rgbd"),
        default=None,
        help=(
            "Older experiments. zero sets the carried velocity to zero once. rgbd "
            "estimates one shared velocity from the first covered SIFT pair and does "
            "not fall back to zero. Omitting both velocity flags uses visual-inertial alignment."
        ),
    )
    parser.add_argument(
        "--compare-with",
        type=Path,
        default=None,
        help=(
            "A finished zero or rgbd output directory. After this run, draw the "
            "three-curve Fig. 6 comparison into the rgbd directory."
        ),
    )
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    velocity_mode, mode_error = _velocity_mode(args)
    if mode_error is not None:
        print(f"error: {mode_error}", file=sys.stderr)
        return 2
    source = args.input or args.source
    clips = moving_no_wind_clips(read_segments(args.labels))
    if args.list:
        if not clips:
            print(f"No reviewed moving, no-visible-wind clips in {args.labels}")
        seen: set[str] = set()
        for clip in clips:
            if clip.recording in seen:
                continue
            seen.add(clip.recording)
            print(
                f"{clip.recording}  frames {clip.start_frame}-{clip.end_frame}  "
                f"{clip.camera_motion}  {clip.wind}"
            )
        return 0
    if args.recording and (args.all or args.bag):
        print("error: Use --recording by itself, or use --bag / --all.", file=sys.stderr)
        return 2
    if args.all and args.bag:
        print("error: Use either --all or --bag.", file=sys.stderr)
        return 2
    if args.recording is None and not args.all and not args.bag:
        print(
            "No recording selected. Use --list, --bag ID, --all, or --recording ID.",
            file=sys.stderr,
        )
        return 2
    command = _command(args)
    try:
        run(
            source,
            args.labels,
            args.out,
            extra_recordings=(),
            only_recordings=None if args.all or args.recording else tuple(args.bag),
            velocity_mode=velocity_mode,
            recording=args.recording,
            command=command,
            compare_with=args.compare_with,
        )
    except FeatureError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


def _command(args: argparse.Namespace) -> str:
    parts = [".venv/bin/python scripts/carried_motion_comparison.py"]
    if args.recording:
        parts.append(f"--recording {args.recording}")
    if args.all:
        parts.append("--all")
    for bag in args.bag or []:
        parts.append(f"--bag {bag}")
    if args.assume_zero_initial_velocity:
        parts.append("--assume-zero-initial-velocity")
    if args.initial_velocity:
        parts.append(f"--initial-velocity {args.initial_velocity}")
    if args.compare_with is not None:
        parts.append(f"--compare-with {args.compare_with}")
    parts.append(f"--out {args.out}")
    return " \\\n  ".join(parts) + "\n"


def _velocity_mode(args: argparse.Namespace) -> tuple[str | None, str | None]:
    chosen = args.initial_velocity
    if args.assume_zero_initial_velocity and chosen == "rgbd":
        return None, (
            "--assume-zero-initial-velocity selects zero initial velocity and "
            "conflicts with --initial-velocity rgbd."
        )
    if args.assume_zero_initial_velocity and chosen is None:
        chosen = "zero"
    return chosen, None


def compare_saved(left: Path, right: Path) -> Path:
    """Draw RGB-D, zero-IMU, and RGB-D-IMU steps and write the median summary."""
    rows_left = _read_pairs(left)
    rows_right = _read_pairs(right)
    mode_left = rows_left[0]["initialization_mode"]
    mode_right = rows_right[0]["initialization_mode"]
    if {mode_left, mode_right} != {ASSUMED_METHOD, RGBD_METHOD}:
        raise FeatureError(
            "The comparison needs one assumed_zero_initial_velocity run and one "
            f"rgbd_initial_velocity run. Found {mode_left} and {mode_right}."
        )
    rgbd_dir = left if mode_left == RGBD_METHOD else right
    zero_dir = right if rgbd_dir is left else left
    from scripts.plot.motion import plot_initial_velocity_comparison

    figure = rgbd_dir / "initial_velocity_comparison.png"
    try:
        plot_initial_velocity_comparison(zero_dir, rgbd_dir, figure)
    except ValueError as exc:
        raise FeatureError(str(exc)) from exc
    text = _velocity_summary(zero_dir, rgbd_dir, figure)
    (rgbd_dir / "initial_velocity_comparison.md").write_text(text, encoding="utf-8")
    print(text, end="" if text.endswith("\n") else "\n")
    print(f"wrote {figure}")
    return figure


def _read_pairs(path: Path) -> list[dict[str, str]]:
    table = path / "pairs.csv" if path.is_dir() else path
    if not table.is_file():
        raise FeatureError(f"No pairs.csv at {table}")
    with table.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise FeatureError(f"{table} has no pair rows")
    return rows


def _velocity_summary(zero_dir: Path, rgbd_dir: Path, figure: Path) -> str:
    zero_rows = _read_pairs(zero_dir)
    rgbd_rows = _read_pairs(rgbd_dir)
    sample = rgbd_rows[0]
    pair = sample.get("velocity_source_pair", "")
    excluded = int(pair.split("-", 1)[0]) if pair else None
    vector = ", ".join(
        sample.get(name, "") for name in ("initial_vx_m_s", "initial_vy_m_s", "initial_vz_m_s")
    )
    shown = pair.replace("-", "→") if pair else "unknown"
    lines = [
        "# Initial velocity comparison",
        "",
        f"Recording {sample['recording']}.",
        f"RGB-D initial velocity uses SIFT on frames {shown}.",
        f"Vector in the initialization IMU frame: [{vector}] m/s.",
        f"Interval: {sample.get('velocity_dt_s', '')} s.",
        "This is the average velocity of that first interval, used as the velocity at its start.",
        "It approximates the starting velocity.",
        "",
        "The medians use frame pairs that have an RGB-D translation and an IMU translation",
        "in both modes. The pair used to estimate the initial velocity is excluded.",
        "Each value is the median absolute difference between that method's RGB-D step",
        "and the IMU step, in millimetres. A smaller difference means the two estimates",
        "agree more closely. Accuracy still needs an independent reference.",
        "",
        "| method | pairs | median abs RGB-D minus zero IMU (mm) | "
        "median abs RGB-D minus RGB-D IMU (mm) |",
        "|---|---:|---:|---:|",
    ]
    zero_by_key = {(row["method"], row["pair_index"]): row for row in zero_rows}
    for method in METHOD_NAMES:
        zero_gaps: list[float] = []
        rgbd_gaps: list[float] = []
        for row in rgbd_rows:
            if row["method"] != method:
                continue
            if excluded is not None and int(row["pair_index"]) == excluded:
                continue
            other = zero_by_key.get((method, row["pair_index"]))
            if other is None:
                continue
            visual = row.get("visual_translation_mm", "")
            imu_rgbd = row.get("imu_translation_mm", "")
            imu_zero = other.get("imu_translation_mm", "")
            if not visual or not imu_rgbd or not imu_zero:
                continue
            zero_gaps.append(abs(float(visual) - float(imu_zero)))
            rgbd_gaps.append(abs(float(visual) - float(imu_rgbd)))
        if not zero_gaps:
            lines.append(f"| {method} | 0 |  |  |")
            continue
        lines.append(
            f"| {method} | {len(zero_gaps)} | {float(np.median(zero_gaps)):.4f} | "
            f"{float(np.median(rgbd_gaps)):.4f} |"
        )
    lines.extend(
        [
            "",
            f"Figure: `{figure}`",
            "The figure includes the initialization pair. The medians above do not.",
            "",
        ]
    )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
