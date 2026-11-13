"""IMU versus RGB-D motion on reviewed moving clips with no visible wind.

Translation is the distance between camera centers from ``imu.trajectory``.
Velocity is zero once on a reviewed stationary interval before the clip and
is then carried. A clip without that interval still shows the RGB-D
translation and leaves the IMU translation blank.

    .venv/bin/python scripts/carried_motion_comparison.py \
        --out out/feature/motion_carried
"""

from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from motion_diagnostics import pose_matches  # noqa: E402

from features.carried_motion import ClipMotion, clip_motion, moving_no_wind_clips  # noqa: E402
from features.depth_align import align_depth_to_color  # noqa: E402
from features.errors import FeatureError  # noqa: E402
from features.loop_vo import read_frames  # noqa: E402
from features.match import Frame, read_gray  # noqa: E402
from features.registry import METHOD_NAMES, match_method  # noqa: E402
from features.segment_policy import SegmentRow, read_segments  # noqa: E402
from features.selection import select_matches  # noqa: E402
from features.time_pair import depth_row_for_rgb, load_stamp_table  # noqa: E402
from features.vo import RANSAC_PX, rotation_angle_deg  # noqa: E402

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
)


@dataclass(frozen=True)
class Job:
    row: SegmentRow
    reason: str
    frames: tuple[Frame, ...]
    motion: ClipMotion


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
        jobs.append(Job(row, reason, frames, clip_motion(dataset, frames, rows)))
    return jobs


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
    available = "available" if motion.translation_available else "unavailable"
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
                pose = pose_matches(matches, depth, RANSAC_PX)
                status = pose.status
                if pose.rotation is not None and pose.translation is not None:
                    rotation = rotation_angle_deg(pose.rotation)
                    translation = float(np.linalg.norm(pose.translation)) * 1000.0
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
                    "imu_translation": available,
                    "stationary_start": ""
                    if motion.stationary_start is None
                    else str(motion.stationary_start),
                    "stationary_end": ""
                    if motion.stationary_end is None
                    else str(motion.stationary_end),
                    "velocity_source": motion.velocity_source,
                }
            )
        posed = counts[method]
        print(
            f"{job.row.recording} {job.row.start_frame}-{job.row.end_frame} {method}: posed {posed}"
        )
    return rows, counts


def _report(path: Path, jobs: list[Job], posed: dict[tuple[str, int, int], dict[str, int]]) -> None:
    usable = [job for job in jobs if job.motion.translation_available]
    lines = [
        "# Carried IMU translation versus RGB-D",
        "",
        "Clips are reviewed segments with a moving camera and no visible wind.",
        f"`{EXPLICIT}` is included as an explicit check.",
        "Depth is the frame nearest in `global_timestamp_ns`, aligned onto RGB once.",
        "The RANSAC threshold is 2 px.",
        "",
        "IMU translation is the distance between camera centers from the continuous",
        "integrator in `imu.trajectory`. Gyro bias and gravity come from a reviewed",
        "stationary interval before the clip. Velocity is zero once on that interval",
        "and is carried through the walking frames. Each plotted point is one RGB",
        "pair: the magnitude of the center difference, in millimetres.",
        "The per-pair Basic method is unchanged and is still the reliability scorer.",
        "It is not the translation drawn here.",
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
            f"{job.motion.velocity_source}"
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
            ".venv/bin/python scripts/carried_motion_comparison.py \\",
            "  --out out/feature/motion_carried",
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
) -> None:
    output.mkdir(parents=True, exist_ok=True)
    jobs = _jobs(read_segments(labels), source, extra_recordings)
    if only_recordings is not None:
        wanted = set(only_recordings)
        present = {job.row.recording for job in jobs}
        missing = sorted(wanted - present)
        if missing:
            raise FeatureError(
                "No reviewed moving, no-visible-wind clip for "
                + ", ".join(missing)
                + ". Run grassvio-rgbd-compare-imu --list."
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
            writer.writerows(rows)
            handle.flush()
            posed[(job.row.recording, job.row.start_frame, job.row.end_frame)] = counts
    (output / "commands.sh").write_text(
        "#!/bin/sh\n"
        f"cd {REPO}\n"
        ".venv/bin/python scripts/carried_motion_comparison.py \\\n"
        "  --out out/feature/motion_carried\n",
        encoding="utf-8",
    )
    _report(output / "report.md", jobs, posed)
    from plot_motion import plot_directory

    plot_directory(output)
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
    parser.add_argument("--source", type=Path, default=REPO / "out" / "source")
    parser.add_argument(
        "--labels",
        type=Path,
        default=REPO / "data" / "recording_labels" / "segments.csv",
    )
    parser.add_argument("--out", type=Path, default=REPO / "out" / "feature" / "motion_carried")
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
    if args.all and args.bag:
        print("error: Use either --all or --bag.", file=sys.stderr)
        return 2
    if not args.all and not args.bag:
        print(
            "No recording selected. Use --list, --bag ID, or --all.",
            file=sys.stderr,
        )
        return 2
    try:
        run(
            source,
            args.labels,
            args.out,
            extra_recordings=(),
            only_recordings=None if args.all else tuple(args.bag),
        )
    except FeatureError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=REPO / "out" / "source")
    parser.add_argument(
        "--labels",
        type=Path,
        default=REPO / "data" / "recording_labels" / "segments.csv",
    )
    parser.add_argument("--out", type=Path, default=REPO / "out" / "feature" / "motion_carried")
    direct = parser.parse_args()
    run(direct.source, direct.labels, direct.out)

