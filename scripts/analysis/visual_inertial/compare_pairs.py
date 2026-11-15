# Third-party stubs type OpenCV, NumPy, Matplotlib, or SciPy values as Unknown.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
"""IMU versus RGB-D motion on reviewed moving clips with no visible wind.

IMU translation is the whole-sequence SIFT visual-inertial alignment. A pair
the alignment does not cover stays blank.

    .venv/bin/python -m scripts.analysis.visual_inertial.compare_pairs \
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


from channels.rgbd.method.errors import FeatureError  # noqa: E402
from channels.rgbd.method.registry import METHOD_NAMES, match_method  # noqa: E402
from channels.rgbd.method.selection import select_matches  # noqa: E402
from channels.rgbd.pose.depth_alignment import align_depth_to_color  # noqa: E402
from channels.rgbd.pose.pnp import RANSAC_PX, rotation_angle_deg  # noqa: E402
from channels.rgbd.trajectory.odometry import (  # noqa: E402
    camera_center,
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
from scripts.analysis.visual_inertial.carried import (  # noqa: E402
    AdjacentStep,
    ClipMotion,
    clip_motion,
    moving_no_wind_clips,
)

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
        jobs.append(_make_job(row, reason, frames, rows, dataset))
    return jobs


def _recording_job(
    rows: list[SegmentRow],
    source: Path,
    recording: str,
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
    )


def _make_job(
    row: SegmentRow,
    reason: str,
    frames: tuple[Frame, ...],
    rows: list[SegmentRow],
    dataset: Path,
) -> Job:
    motion = clip_motion(dataset, frames, rows)
    motion, mode, text, legend, reasons = _aligned_motion(dataset, frames, motion)
    return Job(row, reason, frames, motion, mode, None, text, legend, reasons)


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


def _translation_reason(job: Job, source_index: int, translation_mm: float | None) -> str:
    if translation_mm is not None:
        return ""
    if job.initialization_mode == ALIGNED_METHOD:
        return job.missing_reasons.get(
            source_index, "No visual-inertial alignment pose for this RGB timestamp pair."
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
        "The IMU series is visual-inertial alignment to the whole-sequence SIFT RGB-D poses.",
        "The gap is post-alignment agreement. A pair the alignment does not cover stays blank.",
        "The per-pair Basic method is unchanged and is still the reliability scorer.",
        "It is not the translation drawn here.",
        "",
        "## Which clips have an IMU translation",
        "",
    ]
    if usable:
        lines.append(f"{len(usable)} clip(s) have an aligned IMU translation.")
    else:
        lines.append("No evaluated clip has a usable aligned IMU translation.")
    lines.extend(
        [
            "",
            "| recording | frames | why included | IMU translation | source |",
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
    lines.extend(["", "## Initialization", "", ALIGNED_NOTE, ""])
    for job in jobs:
        frame = "" if job.initialization_frame is None else str(job.initialization_frame)
        filled = sum(step.translation_mm is not None for step in job.motion.steps)
        lines.append(
            f"- {job.row.recording} frames {job.row.start_frame}-{job.row.end_frame}: "
            f"mode={job.initialization_mode}, initialization frame={frame or 'none'}, "
            f"IMU translation on {filled}/{len(job.motion.steps)} frame pairs."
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
            (
                command or ".venv/bin/python -m scripts.analysis.visual_inertial.compare_pairs"
            ).rstrip(),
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
    recording: str | None = None,
    command: str | None = None,
) -> None:
    output.mkdir(parents=True, exist_ok=True)
    segments = read_segments(labels)
    if recording is not None:
        jobs = [_recording_job(segments, source, recording)]
    else:
        jobs = _jobs(segments, source, extra_recordings)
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
        ".venv/bin/python -m scripts.analysis.visual_inertial.compare_pairs \\\n"
        "  --out out/analysis/visual_inertial/compare_pairs\n"
    )
    (output / "commands.sh").write_text(
        f"#!/bin/sh\ncd {REPO}\n" + recorded,
        encoding="utf-8",
    )
    _report(output / "report.md", jobs, posed, command)
    from scripts.plot.motion import plot_directory

    plot_directory(output)
    print(f"wrote {pairs_path}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Compare per-pair RGB-D rotation and translation with the whole-sequence "
            "SIFT visual-inertial alignment on reviewed walks with no visible wind."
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
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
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
            recording=args.recording,
            command=command,
        )
    except FeatureError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


def _command(args: argparse.Namespace) -> str:
    parts = [".venv/bin/python -m scripts.analysis.visual_inertial.compare_pairs"]
    if args.recording:
        parts.append(f"--recording {args.recording}")
    if args.all:
        parts.append("--all")
    for bag in args.bag or []:
        parts.append(f"--bag {bag}")
    parts.append(f"--out {args.out}")
    return " \\\n  ".join(parts) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
