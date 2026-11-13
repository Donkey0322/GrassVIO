"""Index of the current GrassVIO evidence.

It reads finished products and does not recompute poses.
"""

from __future__ import annotations

import csv
import json
import shutil
import subprocess
import sys
from argparse import ArgumentParser
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from imu.io import load_imu_csv

from .loop_vo import read_frames
from .motion_support import assess_motion
from .segment_policy import SegmentRow, read_segments
from .selection_figures import poses_from_trajectory, write_mode_summary, write_selection_figures
from .time_pair import depth_pairing_summary, load_stamp_table

_REPO = Path(__file__).resolve().parents[2]

_REGION_FRAMES = (
    ("20261106_084542", (170, 180, 195), "pair_170_180_195.jpg"),
    ("20261106_084741", (140, 150, 165), "pair_140_150_165.jpg"),
    ("20261106_084852", (395, 410), "pair_395_410.jpg"),
)

_HISTORICAL = (
    (
        "20261106_085224_0_209",
        "Stored chain is frames 0-209. The requested window is 95-209. "
        "Frame 0 to 1 ends before the first gyro and accelerometer samples, and the "
        "stored steps still count those landmarks as scorable. This file is the old chain, "
        "not a fresh estimate of frames 95-209.",
    ),
    (
        "20261106_085301_123_229",
        "Stored chain is frames 123-229. The requested window is 185-229. "
        "Translation reference is unavailable. This file is the old chain.",
    ),
    (
        "20261106_085453_0_29",
        "Short recorded chain used as a smoke-sized historical product, frames 0-29.",
    ),
)


def build(out: Path) -> None:
    """Write ``index.md``, the manifest, and reports that only read existing files."""
    if not out.is_absolute():
        out = _REPO / out
    out.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, object] = {
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git": _git(),
        "depth_pairing": _depth_check(),
        "early_imu": _early_imu(),
        "historical_chains": [name for name, _note in _HISTORICAL],
        "recomputed_vo": False,
        "protected": [
            "report/reliability_model.tex",
            "report/reliability_model.pdf",
            "data/*.db3",
            "data/recording_labels/",
            "out/feature/",
        ],
    }
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    reliability = _reliability_report()
    (out / "reliability").mkdir(parents=True, exist_ok=True)
    (out / "reliability" / "report.md").write_text(reliability, encoding="utf-8")
    _dataset_summary(out / "dataset_summary.csv")
    pose_notes = _historical_poses(out / "pose")
    (out / "index.md").write_text(_index(out, manifest, pose_notes), encoding="utf-8")


def _git() -> dict[str, object]:
    def run(*args: str) -> str:
        completed = subprocess.run(
            ["git", *args],
            cwd=_REPO,
            check=False,
            capture_output=True,
            text=True,
        )
        return completed.stdout.strip()

    dirty = [line for line in run("status", "--porcelain").splitlines() if line]
    return {
        "head": run("rev-parse", "HEAD"),
        "branch": run("branch", "--show-current"),
        "dirty": dirty,
    }


def _depth_check() -> dict[str, object]:
    dataset = _REPO / "out" / "source" / "20260926_155419"
    rgb = dataset / "rgb_timestamps.csv"
    depth = dataset / "depth_timestamps.csv"
    if not rgb.is_file() or not depth.is_file():
        return {"status": "missing_extract", "dataset": str(dataset)}
    summary = depth_pairing_summary(load_stamp_table(rgb), load_stamp_table(depth))
    return {"status": "measured", "dataset": dataset.name, **summary}


def _early_imu() -> dict[str, object]:
    dataset = _REPO / "out" / "source" / "20261106_085224"
    rgb_path = dataset / "rgb_timestamps.csv"
    if not rgb_path.is_file() or not (dataset / "gyro.csv").is_file():
        return {"status": "missing_extract", "dataset": str(dataset)}
    frames = read_frames(rgb_path)
    gyro = tuple(load_imu_csv(dataset / "gyro.csv", "gyro"))
    accel = tuple(load_imu_csv(dataset / "accel.csv", "accel"))
    contract = assess_motion(
        gyro,
        accel,
        frames[0].global_timestamp_ns,
        frames[1].global_timestamp_ns,
    )
    return {
        "status": "measured",
        "pair": "0->1",
        "scoring": contract.scoring,
        "evaluation_rotation": contract.evaluation_rotation,
        "reason": contract.reason,
        "gyro_inside": contract.gyro_inside,
        "accel_inside": contract.accel_inside,
    }


def _reliability_report() -> str:
    review = _REPO / "data" / "recording_labels" / "wind_point_review.csv"
    segments = read_segments(_REPO / "data" / "recording_labels" / "segments.csv")
    rows = list(csv.DictReader(review.open(newline="", encoding="utf-8")))
    labels = Counter((row.get("human_label") or "").strip() or "blank" for row in rows)
    included = Counter(
        (row.get("human_label") or "").strip()
        for row in rows
        if (row.get("include") or "").strip() == "yes"
    )
    moving_included = [
        row for row in rows if row.get("human_label") == "moving" and row.get("include") == "yes"
    ]
    lines = [
        "# Grass reliability",
        "",
        "Region evidence and point evidence are separate. A region label says a patch of grass",
        "moved. It does not make every point inside that patch a moving positive.",
        "Point labels come from `data/recording_labels/wind_point_review.csv`.",
        "This report does not assign point truth from a reliability score, from optical flow,",
        "or from the recording date.",
        "",
        "## Region frames",
        "",
        "These aligned frames are the review packet. Region polygons are not in the label table.",
        "",
    ]
    for recording, frames, name in _REGION_FRAMES:
        image = _REPO / "out" / "feature" / "recording_labels" / recording / name
        state = "present" if image.is_file() else "missing"
        covered = ", ".join(
            _frame_segment(segments, recording, frame) for frame in frames
        )
        listed = ", ".join(str(frame) for frame in frames)
        lines.append(
            f"- `{recording}` frames {listed}: image {state} at `{image.relative_to(_REPO)}`. "
            f"{covered}."
        )
    lines.extend(
        [
            "",
            "`20261106_084741` frames 198-251 include a blower nozzle. Keep that span separate",
            "from the grass-motion span.",
            "",
            "## Point funnel",
            "",
            "Counts are review rows, not tracked points. `eligible` is the review `include` field.",
            "A computed score, when one exists, does not change that field.",
            "",
            "| human_label | rows | include=yes |",
            "|---|---:|---:|",
        ]
    )
    for label, count in sorted(labels.items()):
        lines.append(f"| {label} | {count} | {included.get(label, 0)} |")
    lines.extend(["", "## Moving points that the review includes", ""])
    if not moving_included:
        lines.append("No reviewed row is both `moving` and `include=yes`.")
    for row in moving_included:
        lines.append(
            f"- `{row['recording']}` `{row['point_id']}` `{row.get('object_id', '')}` "
            f"frames {row['source_frame']}->{row['target_frame']}. {row.get('basis', '')}"
        )
    grass_moving = [
        row
        for row in moving_included
        if "leaf" not in (row.get("object_id") or "") and row["point_id"] != "L03"
    ]
    lines.extend(
        [
            "",
            "## Main comparison",
            "",
            "Hold the still-point keep rate fixed and ask how many reviewed moving grass",
            "points are removed. That comparison is not reported here.",
            "",
        ]
    )
    if len(moving_included) <= 1 and not grass_moving:
        lines.append(
            f"insufficient_data: {len(moving_included)} reviewed moving point is included, "
            "and it is the fallen-leaf case. Grass-blade recall needs more reviewed points "
            "of the same part, with coordinates, before a rate is meaningful."
        )
    else:
        lines.append(
            f"Reviewed moving points with include=yes: {len(moving_included)}. "
            "Keep the still-point retention fixed before comparing scores."
        )
    lines.extend(
        [
            "",
            "The current score weights and thresholds stay as they are. A new cue or threshold",
            "needs its own settings file. CLAHE remains a separate illumination diagnostic.",
            "",
            "Simulation results that use a known warp, and results that use the real tracker,",
            "stay in `out/feature/reliability_validation/report.md`. A simulated point that was",
            "lost by the tracker is not a detected moving blade.",
            "",
        ]
    )
    return "\n".join(lines)


def _frame_segment(segments: Sequence[SegmentRow], recording: str, frame: int) -> str:
    matches = [
        row
        for row in segments
        if row.recording == recording and row.start_frame <= frame <= row.end_frame
    ]
    if not matches:
        return f"frame {frame} has no segment row"
    row = matches[0]
    return (
        f"frame {frame} is in {row.start_frame}-{row.end_frame} "
        f"({row.camera_motion}, {row.wind}, review {row.review_state})"
    )


def _dataset_summary(path: Path) -> None:
    segments = read_segments(_REPO / "data" / "recording_labels" / "segments.csv")
    counts: Counter[tuple[str, str, str]] = Counter()
    for row in segments:
        counts[(row.review_state, row.camera_motion, row.wind)] += 1
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["review_state", "camera_motion", "wind", "segments"])
        for key, count in sorted(counts.items()):
            writer.writerow([*key, count])


def _historical_poses(folder: Path) -> list[str]:
    notes: list[str] = []
    root = _REPO / "out" / "feature" / "wind_trajectory"
    for name, note in _HISTORICAL:
        source = root / name
        if not (source / "trajectory.csv").is_file() or not (source / "steps.csv").is_file():
            notes.append(f"- `{name}`: missing, so no pose figure was derived. {note}")
            continue
        destination = folder / name
        destination.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / "trajectory.csv", destination / "trajectory.csv")
        poses_from_trajectory(source / "trajectory.csv", source / "steps.csv", destination)
        write_mode_summary(destination / "pair_poses.csv", destination)
        write_selection_figures(destination, f"{name} historical chain")
        notes.append(
            f"- `{name}`: derived `pair_poses.csv` with provenance `trajectory_composition`. {note}"
        )
    return notes


def _index(out: Path, manifest: dict[str, object], pose_notes: list[str]) -> str:
    depth = manifest["depth_pairing"]
    early = manifest["early_imu"]
    lines = [
        "# GrassVIO experiment index",
        "",
        "This index reads finished files. It does not replace a VO run.",
        f"Manifest: `{out.relative_to(_REPO) / 'run_manifest.json'}`.",
        "",
        "## What was checked without rerunning VO",
        "",
        f"- Depth pairing on 20260926_155419: `{json.dumps(depth)}`.",
        f"- IMU coverage for 20261106_085224 frames 0 to 1: `{json.dumps(early)}`.",
        "",
        "## Reports",
        "",
        f"- Reliability: `{out.relative_to(_REPO) / 'reliability' / 'report.md'}`.",
        "- Descriptor study: `out/feature/combined/analysis.md`.",
        "- Fixed-camera wind scores: `out/feature/reliability_validation/report.md`.",
        "- Walking selection: `out/feature/wind_trajectory/report.md`.",
        "- Loop return: `out/feature/loop_drift/report.md`.",
        "- Synthetic exact/near/open: `out/feature/loop_drift/synthetic/comparison.csv`.",
        "",
        "## Historical pose chains",
        "",
        *pose_notes,
        "",
        "Four-mode figures in those folders are drawn from the stored trajectory.",
        "A blank rotation-gap cell means the reference was unavailable. It is not zero.",
        "Position error is filled only where the stored chain had a translation reference.",
        "",
        "The requested fresh windows, 085224 frames 95-209 and 085301 frames 185-229,",
        "are not these stored chains. Recompute them with gyro-only comparison:",
        "",
        "```bash",
        ".venv/bin/python -m features.wind_trajectory \\",
        "  --dataset out/source/20261106_085224 --out out/experiments/clips/085224_95_209 \\",
        "  --start-frame 95 --end-frame 209",
        ".venv/bin/python -m features.wind_trajectory \\",
        "  --dataset out/source/20261106_085301 --out out/experiments/clips/085301_185_229 \\",
        "  --start-frame 185 --end-frame 229",
        "```",
        "",
        "Pass both `--stationary-start-frame` and `--stationary-end-frame`, or neither.",
        "The assumed-zero-velocity overlay stays a separate sensitivity figure.",
        "",
        "## Rerun",
        "",
        "```bash",
        ".venv/bin/python scripts/run_experiments.py --list",
        ".venv/bin/python scripts/run_experiments.py --only reliability-validation --dry-run",
        ".venv/bin/python scripts/run_experiments.py --report-only --out out/experiments/current",
        "```",
        "",
        "VINS-Fusion, appearance weights, and a refit of the score weights are later work.",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = ArgumentParser(description="Write the experiment index from existing products.")
    parser.add_argument("--out", type=Path, default=_REPO / "out" / "experiments" / "current")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Same products as a report-only run. The name marks the short acceptance path.",
    )
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    build(args.out)
    print(args.out / "index.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
