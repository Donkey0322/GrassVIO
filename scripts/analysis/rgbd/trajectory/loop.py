"""Accumulated drift of frame-to-frame RGB-D VO on the loop recordings.

    .venv/bin/python -m scripts.analysis.rgbd.trajectory.loop

Each recording is run once from its first to its last RGB frame with
``scripts.analysis.rgbd.trajectory.odometry`` (SIFT, ``--reliability off``, stride 1). The labelled
revisit frame and the last video frame are then read from that one trajectory.
Distances use camera centers in the first camera frame; angles use the
relative rotation ``R_t0 @ R_s0.T``. Real recordings have no exact ground
truth, so these are estimated poses relative to the start, not errors.

The synthetic exact / near / open routes of ``scripts/synthetic_loop.py`` are
read the same way and reported separately against their ground truth.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shlex
import shutil
import sys
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import cast

import numpy as np

from channels.imu.integration.trajectory import ImuPose, integrate_orientation
from channels.imu.types import ImuReading
from channels.rgbd.method.errors import FeatureError
from channels.rgbd.pose.pnp import format_float64, rotation_angle_deg
from channels.rgbd.trajectory.odometry import (
    REASON_BRIDGE,
    PlotMark,
    PlotSeries,
    TimeSeries,
    TrajectoryNode,
    bridge_flags,
    camera_center,
    load_recording_imu,
    read_frames,
    run,
    write_orientation_plot,
    write_trajectory_plot,
)
from extract.frames import Frame
from extract.recording import ensure_extract
from extract.repo import repo_root
from scripts.analysis.support.choose import choose_recordings, selection_help
from scripts.analysis.support.segments import (
    position_initialization,
    read_segments,
    reference_policy,
)
from scripts.analysis.visual_inertial.assumed_velocity import (
    ASSUMED_IMU_LEGEND,
    ASSUMED_METHOD,
    assumed_output,
    express_centers,
    integrate_assumed_zero,
    integrate_carried,
    position_gap_m,
    uses_assumed_zero,
)
from scripts.analysis.visual_inertial.initial_velocity import (
    RGBD_IMU_LEGEND,
    RGBD_METHOD,
    estimate_rgbd_initial_velocity,
)
from scripts.analysis.visual_inertial.reference import carried_poses

_REPO = repo_root()
DEFAULT_OUT = _REPO / "out" / "analysis" / "rgbd" / "trajectory" / "loop"
COMPARE_OUT = _REPO / "out" / "analysis" / "visual_inertial" / "compare_trajectories"
DEFAULT_SOURCE = _REPO / "out" / "extract"
DEFAULT_DATA = _REPO / "data"
DEFAULT_LABELS = _REPO / "data" / "recording_labels" / "revisits.csv"
DEFAULT_SEGMENTS = _REPO / "data" / "recording_labels" / "segments.csv"
DEFAULT_SYNTHETIC = DEFAULT_OUT / "synthetic"
LEGACY_LOOP_VO = _REPO / "out" / "analysis" / "rgbd" / "trajectory" / "odometry"

VO_SETTINGS: dict[str, object] = {
    "method": "sift",
    "reliability": "off",
    "stride": 1,
    "frames": 0,
    "max_depth_gap_ms": 40.0,
    "max_bridge_ms": 500.0,
}
_ROTATION_FIELDS = tuple(f"r{row}{column}" for row in range(3) for column in range(3))
_REVISIT_COLOR = "#7c3aed"
_END_COLOR = "#0f172a"

CATEGORY_TEXT = {
    "visual_revisit": "reviewed visual return to the start",
    "assumed_loop_visible_return": "assumed_loop; reviewed view of the start area",
    "assumed_loop_unlocated": "assumed_loop; return to the start is not located",
    "mid_route": "reviewed mid-route revisit, not a return to the start",
}
KIND_TEXT = {
    "labeled_revisit": "labeled revisit",
    "mid_route": "mid-route revisit",
    "video_end": "last frame",
}

SUMMARY_FIELDS = (
    "recording",
    "start_frame",
    "target_frame",
    "target_kind",
    "target_time_s",
    "label_category",
    "label_loop_status",
    "label_source",
    "label_review_state",
    "status",
    "distance_m",
    "rotation_deg",
    "dx_m",
    "dy_m",
    "dz_m",
    "localized_frames",
    "expected_frames",
    "last_success_frame",
    "last_success_time_s",
    "reached_target",
    "failed_attempts",
    "bridged_steps",
    "longest_bridge_frames",
    "bridge_limit_exceeded",
    "initialization",
    "init_frame",
    "init_timestamp_ns",
    "note",
)


@dataclass(frozen=True)
class LoopTarget:
    """One labeled return. A mid-route target is not a return to the start."""

    kind: str
    frame: int | None
    first_frame: int | None
    loop_status: str
    source: str
    review_state: str
    note: str


@dataclass(frozen=True)
class LoopSpec:
    """One recording and the labeled returns discovered from revisits.csv."""

    recording: str
    revisit_type: str
    revisit_frame: int | None
    category: str
    note: str
    targets: tuple[LoopTarget, ...] = ()


_REVISIT_FIELDS = (
    "recording",
    "loop_status",
    "revisit_type",
    "first_frame",
    "second_frame",
    "evidence_source",
    "review_state",
)


@dataclass(frozen=True)
class Label:
    loop_status: str
    source: str
    review_state: str


@dataclass(frozen=True)
class Pose:
    index: int
    timestamp_ns: int
    source_index: int | None
    rotation: np.ndarray
    center: np.ndarray


@dataclass(frozen=True)
class Attempt:
    target_index: int
    ok: bool
    reason: str


@dataclass(frozen=True)
class Measure:
    """Pose of ``target`` relative to ``start`` on one trajectory, plus tracking diagnostics."""

    start_index: int
    target_index: int
    target_time_s: float
    available: bool
    distance_m: float | None
    rotation_deg: float | None
    displacement_m: tuple[float, float, float] | None
    localized: int
    expected: int
    last_success_index: int
    last_success_time_s: float
    failed_attempts: int
    bridged_steps: int
    longest_bridge_frames: int
    bridge_exceeded: int


def discover_loops(path: Path) -> list[LoopSpec]:
    """Eligible loops from revisits.csv, in file order.

    A reviewed ``return_to_start`` and every ``assumed_loop`` row are eligible.
    A reviewed ``mid_route`` is evaluated on its own and is not treated as a
    return to the start. Other rows are left out.
    """
    if not path.is_file():
        raise FeatureError(f"label table not found: {path}")
    grouped: dict[str, list[dict[str, str]]] = {}
    order: list[str] = []
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        missing = [name for name in _REVISIT_FIELDS if name not in (reader.fieldnames or [])]
        if missing:
            raise FeatureError(f"{path} is missing columns: {', '.join(missing)}")
        for line, row in enumerate(reader, start=2):
            recording = (row.get("recording") or "").strip()
            if not recording:
                raise FeatureError(f"{path}:{line} has an empty recording id.")
            _checked_frames(path, line, row)
            if recording not in grouped:
                order.append(recording)
            grouped.setdefault(recording, []).append(row)
    specs: list[LoopSpec] = []
    for recording in order:
        spec = _loop_spec(path, recording, grouped[recording])
        if spec is not None:
            specs.append(spec)
    if not specs:
        raise FeatureError(
            f"{path} has no eligible loop. Add a reviewed return_to_start or an assumed_loop row."
        )
    return specs


def format_loop_list(specs: Sequence[LoopSpec]) -> str:
    lines = ["Eligible loop recordings:"]
    for index, spec in enumerate(specs, start=1):
        lines.append(f"{index}. {spec.recording}  {spec.note}")
    return "\n".join(lines)


def _checked_frames(path: Path, line: int, row: dict[str, str]) -> None:
    first = (row.get("first_frame") or "").strip()
    second = (row.get("second_frame") or "").strip()
    if not first and not second:
        return
    if not first or not second:
        raise FeatureError(
            f"{path}:{line} {row.get('recording')} has only one of first_frame and second_frame. "
            "Fill both, or leave both empty for an unlocated return."
        )
    try:
        start, end = int(first), int(second)
    except ValueError as exc:
        raise FeatureError(
            f"{path}:{line} frames {first!r} and {second!r} are not integers."
        ) from exc
    if end < start:
        raise FeatureError(f"{path}:{line} second_frame {end} is before first_frame {start}.")


def _frame(row: dict[str, str], name: str) -> int | None:
    text = (row.get(name) or "").strip()
    return None if not text else int(text)


def _loop_spec(path: Path, recording: str, rows: Sequence[dict[str, str]]) -> LoopSpec | None:
    returns = [
        row
        for row in rows
        if row.get("revisit_type") == "return_to_start"
        and row.get("review_state") == "reviewed"
        and row.get("loop_status") in {"visible_revisit", "assumed_loop"}
    ]
    assumed = [row for row in rows if row.get("loop_status") == "assumed_loop"]
    unlocated = [row for row in assumed if row.get("revisit_type") == "unlocated"]
    mid_reviewed = [
        row
        for row in rows
        if row.get("revisit_type") == "mid_route" and row.get("review_state") == "reviewed"
    ]
    mid_pending = [
        row
        for row in rows
        if row.get("revisit_type") == "mid_route" and row.get("review_state") != "reviewed"
    ]
    if not returns and not assumed and not mid_reviewed:
        return None
    for row in returns:
        if _frame(row, "first_frame") != 0 or _frame(row, "second_frame") is None:
            raise FeatureError(
                f"{path}: {recording} reviewed return_to_start must name frames 0 and "
                "the revisit frame."
            )
    if len(returns) > 1:
        raise FeatureError(f"{path}: {recording} has more than one reviewed return_to_start.")
    if unlocated and returns:
        raise FeatureError(
            f"{path}: {recording} has both a located return and an unlocated assumed loop."
        )
    for row in unlocated:
        if _frame(row, "first_frame") is not None:
            raise FeatureError(
                f"{path}: {recording} unlocated assumed loop has frames. "
                "Clear them, or set revisit_type to return_to_start."
            )
    targets: list[LoopTarget] = []
    if returns:
        row = returns[0]
        frame = _frame(row, "second_frame")
        if row.get("loop_status") == "assumed_loop":
            category = "assumed_loop_visible_return"
            note = f"assumed loop, reviewed return at frame {frame}"
        else:
            category = "visual_revisit"
            note = f"reviewed return to the start at frame {frame}"
        targets.append(
            LoopTarget(
                "return_to_start",
                frame,
                0,
                row.get("loop_status", ""),
                row.get("evidence_source", ""),
                row.get("review_state", ""),
                note,
            )
        )
        revisit_type = "return_to_start"
        revisit_frame = frame
    elif unlocated:
        row = unlocated[0]
        category = "assumed_loop_unlocated"
        note = "assumed loop, no located return frame"
        if mid_pending:
            spans = ", ".join(
                f"{_frame(item, 'first_frame')}-{_frame(item, 'second_frame')}"
                for item in mid_pending
            )
            note += (
                f". Mid-route {spans} is {mid_pending[0].get('review_state')} "
                "and is not a return to the start"
            )
        targets.append(
            LoopTarget(
                "unlocated",
                None,
                None,
                row.get("loop_status", ""),
                row.get("evidence_source", ""),
                row.get("review_state", ""),
                note,
            )
        )
        revisit_type = "unlocated"
        revisit_frame = None
    else:
        category = "mid_route"
        note = "reviewed mid-route revisit, not a return to the start"
        revisit_type = "mid_route"
        revisit_frame = None
    for row in mid_reviewed:
        first = _frame(row, "first_frame")
        second = _frame(row, "second_frame")
        if first is None or second is None:
            raise FeatureError(
                f"{path}: {recording} reviewed mid_route is missing its frame numbers."
            )
        targets.append(
            LoopTarget(
                "mid_route",
                second,
                first,
                row.get("loop_status", ""),
                row.get("evidence_source", ""),
                row.get("review_state", ""),
                f"mid-route revisit frames {first}-{second}, not a return to the start",
            )
        )
        if revisit_frame is None and not unlocated:
            revisit_frame = second
    if not targets:
        return None
    primary = targets[0]
    if returns:
        full_note = primary.note
    elif unlocated:
        full_note = primary.note
    else:
        full_note = "; ".join(target.note for target in targets)
    return LoopSpec(
        recording,
        revisit_type,
        revisit_frame,
        category,
        full_note,
        tuple(targets),
    )


def read_labels(path: Path, spec: LoopSpec) -> Label:
    """The revisits.csv row for ``spec``. The frames must match what this study compares."""
    if not path.is_file():
        raise FeatureError(f"label table not found: {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        rows = [
            row
            for row in csv.DictReader(handle)
            if row.get("recording") == spec.recording
            and row.get("revisit_type") == spec.revisit_type
        ]
    if len(rows) != 1:
        raise FeatureError(
            f"{path}: expected one {spec.revisit_type} row for {spec.recording}, found {len(rows)}"
        )
    row = rows[0]
    first = row.get("first_frame") or ""
    second = row.get("second_frame") or ""
    if spec.revisit_frame is None:
        if first or second:
            raise FeatureError(
                f"{path}: {spec.recording} unlocated row now has frames {first}↔{second}"
            )
    elif first != "0" or second != str(spec.revisit_frame):
        raise FeatureError(
            f"{path}: {spec.recording} labels {first}↔{second}, "
            f"this study compares 0↔{spec.revisit_frame}"
        )
    return Label(
        row.get("loop_status", ""), row.get("evidence_source", ""), row.get("review_state", "")
    )


def read_trajectory(path: Path) -> list[Pose]:
    if not path.is_file():
        raise FeatureError(f"trajectory not found: {path}")
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        missing = [field for field in _ROTATION_FIELDS if field not in (reader.fieldnames or [])]
        if missing:
            raise FeatureError(
                f"{path} has no rotation columns; rerun scripts.analysis.rgbd.trajectory.odometry"
            )
        poses: list[Pose] = []
        for row in reader:
            source = row["source_frame"]
            poses.append(
                Pose(
                    int(row["frame"]),
                    int(row["timestamp_ns"]),
                    int(source) if source else None,
                    np.array(
                        [float(row[field]) for field in _ROTATION_FIELDS], dtype=np.float64
                    ).reshape(3, 3),
                    np.array([float(row["x_m"]), float(row["y_m"]), float(row["z_m"])]),
                )
            )
    if not poses:
        raise FeatureError(f"no poses in {path}")
    return poses


def read_attempts(path: Path) -> list[Attempt]:
    if not path.is_file():
        raise FeatureError(f"attempts not found: {path}")
    with path.open(newline="") as handle:
        return [
            Attempt(int(row["target_frame"]), row["success"] == "success", row["reason"])
            for row in csv.DictReader(handle)
        ]


def measure(
    frames: Sequence[Frame],
    poses: Sequence[Pose],
    attempts: Sequence[Attempt],
    start_index: int,
    target_index: int,
) -> Measure:
    """Relative pose from ``start_index`` to ``target_index`` on one chained trajectory.

    ``frames`` are every RGB frame in time order, as ``loop_vo`` walked them.
    """
    order = {frame.index: position for position, frame in enumerate(frames)}
    if start_index not in order or target_index not in order:
        raise FeatureError(f"frame {start_index} or {target_index} is not in the recording")
    first, last = order[start_index], order[target_index]
    if last < first:
        raise FeatureError(f"target frame {target_index} comes before start {start_index}")
    by_index = {pose.index: pose for pose in poses}
    start = by_index.get(start_index)
    if start is None:
        raise FeatureError(f"start frame {start_index} has no pose")
    in_range = [pose for pose in poses if first <= order[pose.index] <= last]
    last_pose = in_range[-1]
    bridges = [
        order[current.index] - order[previous.index] - 1
        for previous, current in zip(in_range, in_range[1:], strict=False)
        if order[current.index] - order[previous.index] > 1
    ]
    window = [attempt for attempt in attempts if first < order[attempt.target_index] <= last]
    origin_ns = frames[first].global_timestamp_ns
    target = by_index.get(target_index)
    distance = rotation = displacement = None
    if target is not None:
        delta = target.center - start.center
        distance = math.sqrt(float(np.sum(delta * delta)))
        rotation = rotation_angle_deg(target.rotation @ start.rotation.T)
        local = start.rotation @ delta
        displacement = (float(local[0]), float(local[1]), float(local[2]))
    return Measure(
        start_index,
        target_index,
        (frames[last].global_timestamp_ns - origin_ns) / 1e9,
        target is not None,
        distance,
        rotation,
        displacement,
        len(in_range),
        last - first + 1,
        last_pose.index,
        (last_pose.timestamp_ns - origin_ns) / 1e9,
        sum(1 for attempt in window if not attempt.ok),
        len(bridges),
        max(bridges, default=0),
        sum(1 for attempt in window if attempt.reason == REASON_BRIDGE),
    )


def summary_row(
    spec: LoopSpec,
    label: Label,
    kind: str,
    result: Measure,
    initialization: str = "unavailable",
    init_frame: str = "",
    init_timestamp_ns: str = "",
) -> dict[str, str]:
    note = spec.note
    if not result.available:
        note = (
            f"Target frame was not localized. Last localized frame {result.last_success_index} "
            f"is diagnostic only. {note}"
        )
    if kind == "video_end" and spec.revisit_frame is None:
        note = f"Start-to-end pose under the project assumption. {note}"
    shift: tuple[float | None, ...] = result.displacement_m or (None, None, None)
    return {
        "recording": spec.recording,
        "start_frame": str(result.start_index),
        "target_frame": str(result.target_index),
        "target_kind": kind,
        "target_time_s": f"{result.target_time_s:.3f}",
        "label_category": spec.category,
        "label_loop_status": label.loop_status,
        "label_source": label.source,
        "label_review_state": label.review_state,
        "status": "available" if result.available else "unavailable",
        "distance_m": _number(result.distance_m),
        "rotation_deg": _number(result.rotation_deg),
        "dx_m": _number(shift[0]),
        "dy_m": _number(shift[1]),
        "dz_m": _number(shift[2]),
        "localized_frames": str(result.localized),
        "expected_frames": str(result.expected),
        "last_success_frame": str(result.last_success_index),
        "last_success_time_s": f"{result.last_success_time_s:.3f}",
        "reached_target": "yes" if result.available else "no",
        "failed_attempts": str(result.failed_attempts),
        "bridged_steps": str(result.bridged_steps),
        "longest_bridge_frames": str(result.longest_bridge_frames),
        "bridge_limit_exceeded": str(result.bridge_exceeded),
        "initialization": initialization,
        "init_frame": init_frame,
        "init_timestamp_ns": init_timestamp_ns,
        "note": note,
    }


@dataclass(frozen=True)
class Recording:
    spec: LoopSpec
    label: Label
    folder: Path
    frames: tuple[Frame, ...]
    poses: tuple[Pose, ...]
    revisit: Measure | None
    end: Measure
    revisit_to_end: Measure | None
    reused: bool
    target_results: tuple[tuple[LoopTarget, Measure], ...] = ()
    imu_positions: np.ndarray | None = None
    imu_frames: tuple[int, ...] = ()
    comparison_centers: np.ndarray | None = None
    imu_legend: str = "IMU position estimate"
    initialization: str = "unavailable"
    init_frame: int | None = None
    init_timestamp_ns: int | None = None
    coordinate_frame: int | None = None
    imu_note: str = ""
    position_overlay_available: bool = False
    position_overlay_reason: str = ""
    initial_velocity_m_s: tuple[float, float, float] | None = None
    velocity_pair: tuple[int, int] | None = None
    velocity_dt_s: float | None = None


def vo_command(dataset: Path, output: Path) -> str:
    return shlex.join(
        [
            ".venv/bin/python",
            "-m",
            "scripts.analysis.rgbd.trajectory.odometry",
            "--dataset",
            str(dataset),
            "--out",
            str(output),
            "--stride",
            str(VO_SETTINGS["stride"]),
            "--frames",
            str(VO_SETTINGS["frames"]),
            "--method",
            str(VO_SETTINGS["method"]),
            "--max-depth-gap-ms",
            f"{VO_SETTINGS['max_depth_gap_ms']:g}",
            "--max-bridge-ms",
            f"{VO_SETTINGS['max_bridge_ms']:g}",
            "--reliability",
            str(VO_SETTINGS["reliability"]),
        ]
    )


def _settings_record(dataset: Path) -> dict[str, object]:
    return {**VO_SETTINGS, "dataset": str(dataset)}


def _reuse_vo(dataset: Path, source: Path, destination: Path) -> None:
    """Copy an existing trajectory so an assumed run does not recompute VO."""
    if source.resolve() == destination.resolve():
        return
    if _vo_current(dataset, destination) or not _vo_current(dataset, source):
        return
    destination.mkdir(parents=True, exist_ok=True)
    for name in (
        "trajectory.csv",
        "attempts.csv",
        "summary.txt",
        "vo_settings.json",
        "trajectory.svg",
    ):
        src = source / name
        if src.is_file():
            shutil.copy2(src, destination / name)


def _vo_current(dataset: Path, folder: Path) -> bool:
    record = folder / "vo_settings.json"
    if not record.is_file() or not (folder / "attempts.csv").is_file():
        return False
    try:
        read_trajectory(folder / "trajectory.csv")
        loaded: object = json.loads(record.read_text())
    except (FeatureError, ValueError, OSError):
        return False
    return loaded == _settings_record(dataset)


def _vo_job(job: tuple[str, str]) -> str:
    """Run one full trajectory. Top-level so worker processes can import it."""
    dataset, folder = Path(job[0]), Path(job[1])
    run(
        dataset,
        folder,
        stride=int(str(VO_SETTINGS["stride"])),
        frame_limit=int(str(VO_SETTINGS["frames"])),
        max_depth_gap_ns=int(float(str(VO_SETTINGS["max_depth_gap_ms"])) * 1_000_000),
        max_bridge_ns=int(float(str(VO_SETTINGS["max_bridge_ms"])) * 1_000_000),
        command=vo_command(dataset, folder),
        method=str(VO_SETTINGS["method"]),
        reliability=str(VO_SETTINGS["reliability"]),
    )
    (folder / "vo_settings.json").write_text(json.dumps(_settings_record(dataset), indent=2) + "\n")
    return folder.name


def load_recording(
    spec: LoopSpec, label: Label, dataset: Path, folder: Path, reused: bool
) -> Recording:
    frames = tuple(read_frames(dataset / "rgb_timestamps.csv"))
    poses = tuple(read_trajectory(folder / "trajectory.csv"))
    attempts = read_attempts(folder / "attempts.csv")
    start = frames[0].index
    end = measure(frames, poses, attempts, start, frames[-1].index)
    measured: list[tuple[LoopTarget, Measure]] = []
    for target in spec.targets:
        if target.frame is None:
            continue
        measured.append((target, measure(frames, poses, attempts, start, target.frame)))
    revisit = next((item for target, item in measured if target.kind == "return_to_start"), None)
    if revisit is None and spec.revisit_frame is not None and not spec.targets:
        revisit = measure(frames, poses, attempts, start, spec.revisit_frame)
    revisit_to_end = None
    if revisit is not None and revisit.available:
        revisit_to_end = measure(frames, poses, attempts, revisit.target_index, frames[-1].index)
    return Recording(
        spec,
        label,
        folder,
        frames,
        poses,
        revisit,
        end,
        revisit_to_end,
        reused,
        tuple(measured),
    )


def _plot_marks(recording: Recording) -> list[PlotMark]:
    marks: list[PlotMark] = []
    targets = recording.spec.targets
    if not targets and recording.spec.revisit_frame is not None:
        marks.append(
            PlotMark(
                recording.spec.revisit_frame,
                f"Labeled revisit, frame {recording.spec.revisit_frame}",
                _REVISIT_COLOR,
            )
        )
    for target in targets:
        if target.frame is None:
            continue
        if target.kind == "mid_route":
            marks.append(
                PlotMark(
                    target.frame,
                    f"Mid-route revisit, frame {target.frame}",
                    "#0369a1",
                )
            )
        elif target.kind == "return_to_start":
            marks.append(
                PlotMark(
                    target.frame,
                    f"Labeled revisit, frame {target.frame}",
                    _REVISIT_COLOR,
                )
            )
    end = recording.frames[-1].index
    marks.append(PlotMark(end, f"Last frame {end}", _END_COLOR))
    return marks


def write_marked_plot(recording: Recording) -> Path:
    nodes = [
        TrajectoryNode(
            pose.index,
            pose.timestamp_ns,
            pose.source_index,
            pose.rotation,
            -pose.rotation @ pose.center,
            pose.center,
        )
        for pose in recording.poses
    ]
    marks = _plot_marks(recording)
    path = recording.folder / "trajectory_marked.svg"
    if recording.position_overlay_available:
        title = f"{recording.spec.recording}: RGB-D VO, labeled revisit, and last frame"
    else:
        title = (
            f"{recording.spec.recording}: RGB-D VO only; IMU position overlay unavailable. "
            "Labeled revisit and last frame"
        )
    write_trajectory_plot(
        path,
        nodes,
        bridge_flags(nodes, recording.frames),
        title,
        marks,
    )
    return path


def write_position_overlay(recording: Recording) -> Path | None:
    """Draw IMU and RGB-D positions together only when the IMU path was initialized."""
    path = recording.folder / "trajectory_comparison.svg"
    (recording.folder / "overlay.txt").write_text(
        recording.position_overlay_reason + "\n", encoding="utf-8"
    )
    if not recording.position_overlay_available or recording.imu_positions is None:
        path.unlink(missing_ok=True)
        _position_csv(recording.folder).unlink(missing_ok=True)
        return None
    nodes = [_comparison_node(pose, recording) for pose in recording.poses]
    marks = _plot_marks(recording)
    imu_frames = recording.imu_frames or tuple(node.index for node in nodes)
    gaps = tuple(
        imu_frames[index + 1] - imu_frames[index] > 1 for index in range(len(imu_frames) - 1)
    )
    write_trajectory_plot(
        path,
        nodes,
        bridge_flags(nodes, recording.frames),
        f"{recording.spec.recording}: {recording.imu_legend} and RGB-D VO",
        marks,
        [PlotSeries(recording.imu_legend, "#334155", recording.imu_positions, gaps)],
    )
    _write_position_csv(recording)
    return path


def _comparison_node(pose: Pose, recording: Recording) -> TrajectoryNode:
    row = {item.index: position for position, item in enumerate(recording.poses)}
    center = pose.center
    if recording.comparison_centers is not None:
        center = recording.comparison_centers[row[pose.index]]
    return TrajectoryNode(
        pose.index,
        pose.timestamp_ns,
        pose.source_index,
        pose.rotation,
        -pose.rotation @ center,
        center,
    )


def _position_csv(folder: Path) -> Path:
    return folder / "imu_position.csv"


def _write_position_csv(recording: Recording) -> None:
    """Record both estimates and the initialization that produced the IMU path."""
    assert recording.imu_positions is not None
    imu_frames = recording.imu_frames or tuple(pose.index for pose in recording.poses)
    by_pose = {pose.index: pose for pose in recording.poses}
    visual_by_frame: dict[int, np.ndarray] = {}
    for position, pose in enumerate(recording.poses):
        center = pose.center
        if recording.comparison_centers is not None:
            center = recording.comparison_centers[position]
        visual_by_frame[pose.index] = center
    imu_by_frame = {
        frame: recording.imu_positions[position] for position, frame in enumerate(imu_frames)
    }
    rows: list[list[object]] = []
    for pose in recording.poses:
        center = visual_by_frame[pose.index]
        gap = ""
        if pose.index in imu_by_frame:
            gap = format_float64(position_gap_m(center, imu_by_frame[pose.index]))
        rows.append(
            _position_csv_row(recording, pose.index, pose.timestamp_ns, "rgb_d_vo", center, gap)
        )
    for frame, center in imu_by_frame.items():
        pose = by_pose[frame]
        gap = format_float64(position_gap_m(visual_by_frame[frame], center))
        rows.append(_position_csv_row(recording, frame, pose.timestamp_ns, "imu", center, gap))
    path = _position_csv(recording.folder)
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
                "initial_vx_m_s",
                "initial_vy_m_s",
                "initial_vz_m_s",
                "velocity_source_pair",
                "velocity_dt_s",
            ]
        )
        writer.writerows(rows)


def _velocity_cell(
    velocity: tuple[float, float, float] | None,
    axis: int,
) -> str:
    if velocity is None:
        return ""
    return format_float64(velocity[axis])


def _position_csv_row(
    recording: Recording,
    frame: int,
    timestamp_ns: int,
    source: str,
    center: np.ndarray,
    gap: str,
) -> list[object]:
    return [
        recording.spec.recording,
        frame,
        timestamp_ns,
        source,
        format_float64(float(center[0])),
        format_float64(float(center[1])),
        format_float64(float(center[2])),
        recording.initialization,
        "" if recording.init_frame is None else recording.init_frame,
        "" if recording.init_timestamp_ns is None else recording.init_timestamp_ns,
        "" if recording.coordinate_frame is None else recording.coordinate_frame,
        gap,
        _velocity_cell(recording.initial_velocity_m_s, 0),
        _velocity_cell(recording.initial_velocity_m_s, 1),
        _velocity_cell(recording.initial_velocity_m_s, 2),
        ""
        if recording.velocity_pair is None
        else (f"{recording.velocity_pair[0]}-{recording.velocity_pair[1]}"),
        "" if recording.velocity_dt_s is None else format_float64(recording.velocity_dt_s),
    ]


def _with_alignment(note: str, aligned_sentence: str) -> str:
    if not aligned_sentence:
        return note
    return f"{note} {aligned_sentence}"


def write_imu_comparison(
    recording: Recording,
    dataset: Path,
    segments_path: Path,
    *,
    velocity_mode: str | None = None,
) -> Recording:
    """Add the gyro comparison. Draw an IMU position line only when one was estimated."""
    aligned_sentence = ""
    if velocity_mode is None:
        from scripts.analysis.visual_inertial.align import write_aligned_trajectory

        aligned_sentence = write_aligned_trajectory(dataset, recording.folder)
    rows = read_segments(segments_path)
    readings = load_recording_imu(dataset)
    start = recording.frames[0].index if recording.frames else 0
    first_rgb = recording.frames[0].global_timestamp_ns if recording.frames else None
    available, reason = position_initialization(
        rows,
        recording.spec.recording,
        start,
        None if readings is None else readings[0],
        first_rgb,
    )
    poses = recording.poses
    if len(poses) < 2:
        return replace(
            recording,
            position_overlay_available=False,
            position_overlay_reason=reason,
            imu_note=_with_alignment(
                "Fewer than two localized frames, so no gyroscope comparison was written.",
                aligned_sentence,
            ),
        )
    if readings is None:
        return replace(
            recording,
            position_overlay_available=False,
            position_overlay_reason=reason,
            imu_note=_with_alignment(
                "gyro.csv or accel.csv is missing, so no gyroscope comparison was written.",
                aligned_sentence,
            ),
        )
    stamps = [pose.timestamp_ns for pose in poses]
    covered, first_gyro_ns = _covered_stamps(readings[0], stamps)
    rotations = integrate_orientation(readings[0], covered)
    policy = reference_policy(rows, recording.spec.recording, poses[0].index)
    positions = None
    imu_frames: tuple[int, ...] = ()
    comparison_centers = None
    initialization = "unavailable"
    init_frame = None
    init_timestamp_ns = None
    coordinate_frame = None
    imu_legend = "IMU position estimate"
    initial_velocity: tuple[float, float, float] | None = None
    velocity_pair: tuple[int, int] | None = None
    velocity_dt: float | None = None
    uncovered = [pose.index for pose in poses if pose.timestamp_ns not in rotations]
    if (
        not uncovered
        and policy.translation
        and policy.stationary_start is not None
        and policy.stationary_end is not None
    ):
        located = {pose.index for pose in poses}
        frames = tuple(frame for frame in recording.frames if frame.index in located)
        expressed, _bias = carried_poses(
            dataset,
            frames,
            policy.stationary_start,
            policy.stationary_end,
            readings,
        )
        if expressed:
            positions = np.array(
                [
                    camera_center(
                        expressed[pose.timestamp_ns].rotation,
                        expressed[pose.timestamp_ns].translation,
                    )
                    for pose in poses
                ],
                dtype=np.float64,
            )
            initialization = "reviewed_stationary"
            init_frame = policy.stationary_start
    elif velocity_mode == "rgbd" and not policy.translation:
        estimate = estimate_rgbd_initial_velocity(
            dataset, recording.frames, readings[0], readings[1]
        )
        assumed, assumed_text = integrate_carried(
            recording.frames,
            readings[0],
            readings[1],
            initial_velocity_m_s=estimate.velocity_m_s,
        )
        if assumed is None:
            raise FeatureError(f"{assumed_text} RGB-D initial velocity was not replaced with zero.")
        if assumed.frame != estimate.source_frame:
            raise FeatureError(
                f"The RGB-D velocity was estimated on frames "
                f"{estimate.source_frame}→{estimate.target_frame}, "
                f"but integration starts at frame {assumed.frame}. "
                "RGB-D initial velocity was not replaced with zero."
            )
        expressed = _express_recording(poses, assumed.poses)
        successor = next(
            frame for frame in recording.frames if frame.index == estimate.target_frame
        )
        if expressed is None:
            raise FeatureError(
                "The localized frames and the IMU integral do not share two timestamps. "
                "RGB-D initial velocity was not replaced with zero."
            )
        if successor.global_timestamp_ns not in assumed.poses:
            raise FeatureError(
                f"Frames {estimate.source_frame}→{estimate.target_frame} are not both "
                "inside the IMU integral. RGB-D initial velocity was not replaced with zero."
            )
        coordinate_frame, comparison_centers, imu_frames, positions = expressed
        available = True
        initialization = RGBD_METHOD
        init_frame = assumed.frame
        init_timestamp_ns = assumed.timestamp_ns
        imu_legend = RGBD_IMU_LEGEND
        initial_velocity = (
            float(estimate.velocity_m_s[0]),
            float(estimate.velocity_m_s[1]),
            float(estimate.velocity_m_s[2]),
        )
        velocity_pair = (estimate.source_frame, estimate.target_frame)
        velocity_dt = estimate.dt_s
        wanted = [poses[-1].index]
        for target in recording.spec.targets:
            if target.frame is not None:
                wanted.append(target.frame)
        reason = (
            assumed_text
            + " "
            + estimate.text
            + " The zero-velocity integral uses this same IMU start, gravity estimate, "
            "and bias. Positions stay in the first common camera frame. "
            "The revisit frame is not used to align them."
            + _gap_sentence(poses, comparison_centers, imu_frames, positions, wanted)
        )
    elif uses_assumed_zero(policy.translation, velocity_mode == "zero"):
        assumed, assumed_text = integrate_assumed_zero(
            recording.frames, readings[0], readings[1], enabled=True
        )
        expressed = None if assumed is None else _express_recording(poses, assumed.poses)
        if assumed is None or expressed is None:
            available = False
            detail = (
                assumed_text
                if assumed is None
                else ("The localized frames and the IMU integral do not share two timestamps.")
            )
            reason = f"position_overlay_available = false. {detail}"
        else:
            coordinate_frame, comparison_centers, imu_frames, positions = expressed
            available = True
            initialization = ASSUMED_METHOD
            init_frame = assumed.frame
            init_timestamp_ns = assumed.timestamp_ns
            imu_legend = ASSUMED_IMU_LEGEND
            initial_velocity = (0.0, 0.0, 0.0)
            wanted = [poses[-1].index]
            for target in recording.spec.targets:
                if target.frame is not None:
                    wanted.append(target.frame)
            reason = assumed_text + _gap_sentence(
                poses, comparison_centers, imu_frames, positions, wanted
            )
    origin = next(pose for pose in poses if pose.timestamp_ns in rotations)
    origin_ns = poses[0].timestamp_ns
    times = np.array([(pose.timestamp_ns - origin_ns) / 1e9 for pose in poses], dtype=np.float64)
    vo_angles = np.array(
        [rotation_angle_deg(pose.rotation @ origin.rotation.T) for pose in poses],
        dtype=np.float64,
    )
    covered_poses = [pose for pose in poses if pose.timestamp_ns in rotations]
    gyro_times = np.array(
        [(pose.timestamp_ns - origin_ns) / 1e9 for pose in covered_poses], dtype=np.float64
    )
    gyro_angles = np.array(
        [
            rotation_angle_deg(rotations[pose.timestamp_ns] @ rotations[origin.timestamp_ns].T)
            for pose in covered_poses
        ],
        dtype=np.float64,
    )
    breaks = tuple(
        poses[index + 1].index - poses[index].index > 1 for index in range(len(poses) - 1)
    )
    gyro_breaks = tuple(
        covered_poses[index + 1].index - covered_poses[index].index > 1
        for index in range(len(covered_poses) - 1)
    )
    marks: list[tuple[float, str, str]] = []
    by_index = {pose.index: pose for pose in poses}
    for plot_mark in _plot_marks(recording):
        if plot_mark.index not in by_index or plot_mark.index == poses[-1].index:
            continue
        pose = by_index[plot_mark.index]
        marks.append(((pose.timestamp_ns - origin_ns) / 1e9, plot_mark.label, plot_mark.color))
    last = poses[-1]
    marks.append(((last.timestamp_ns - origin_ns) / 1e9, f"Last frame {last.index}", _END_COLOR))
    write_orientation_plot(
        recording.folder / "orientation.svg",
        (
            TimeSeries("RGB-D VO", "#1d4ed8", times, vo_angles, breaks),
            TimeSeries("Gyroscope", "#334155", gyro_times, gyro_angles, gyro_breaks),
        ),
        f"{recording.spec.recording}: rotation from start",
        marks,
    )
    with (recording.folder / "orientation.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "frame",
                "timestamp_ns",
                "time_s",
                "vo_rotation_from_start_deg",
                "gyro_rotation_from_start_deg",
            ]
        )
        for pose, time_s, vo_angle in zip(poses, times, vo_angles, strict=True):
            gyro_cell = ""
            if pose.timestamp_ns in rotations:
                gyro_cell = format_float64(
                    rotation_angle_deg(
                        rotations[pose.timestamp_ns] @ rotations[origin.timestamp_ns].T
                    )
                )
            writer.writerow(
                [
                    pose.index,
                    pose.timestamp_ns,
                    format_float64(float(time_s)),
                    format_float64(float(vo_angle)),
                    gyro_cell,
                ]
            )
    if initialization in {ASSUMED_METHOD, RGBD_METHOD}:
        note = f"{policy.gyro_reason} {reason}"
    else:
        note = f"{policy.gyro_reason} {policy.translation_reason}"
    if uncovered:
        delta_ms = (first_gyro_ns - poses[0].timestamp_ns) / 1e6
        note += (
            f" Frame {poses[0].index} is {delta_ms:.1f} ms before the first gyro sample. "
            f"Frames {uncovered} have no gyro rotation, and that gap is left blank rather than "
            f"zero. The orientation plot uses frame {origin.index} as the shared start."
        )
    if positions is None:
        available = False
        if reason.startswith("position_overlay_available = true"):
            reason = (
                "position_overlay_available = false. "
                "The reviewed stationary interval did not produce an IMU position "
                "for every localized frame. "
                + reason.removeprefix("position_overlay_available = true. ")
            )
        note += " IMU position is unavailable and is not drawn."
    return replace(
        recording,
        imu_positions=positions,
        imu_frames=imu_frames,
        comparison_centers=comparison_centers,
        imu_legend=imu_legend,
        initialization=initialization,
        init_frame=init_frame,
        init_timestamp_ns=init_timestamp_ns,
        coordinate_frame=coordinate_frame,
        imu_note=_with_alignment(note, aligned_sentence),
        position_overlay_available=available and positions is not None,
        position_overlay_reason=reason,
        initial_velocity_m_s=initial_velocity,
        velocity_pair=velocity_pair,
        velocity_dt_s=velocity_dt,
    )


def _express_recording(
    poses: Sequence[Pose], poses_by_stamp: dict[int, ImuPose]
) -> tuple[int, np.ndarray, tuple[int, ...], np.ndarray] | None:
    indexed = tuple(
        (pose.index, pose.timestamp_ns, pose.rotation, -pose.rotation @ pose.center)
        for pose in poses
    )
    return express_centers(indexed, poses_by_stamp)


def _gap_sentence(
    poses: Sequence[Pose],
    visual: np.ndarray,
    imu_frames: Sequence[int],
    imu: np.ndarray,
    wanted: Sequence[int],
) -> str:
    visual_by_frame = {pose.index: visual[position] for position, pose in enumerate(poses)}
    imu_by_frame = {frame: imu[position] for position, frame in enumerate(imu_frames)}
    parts: list[str] = []
    seen: set[int] = set()
    for frame in wanted:
        if frame in seen or frame not in visual_by_frame or frame not in imu_by_frame:
            continue
        seen.add(frame)
        gap = position_gap_m(visual_by_frame[frame], imu_by_frame[frame])
        parts.append(f" At frame {frame} the position gap is {gap:.3f} m.")
    return "".join(parts)


def _covered_stamps(gyro: Sequence[ImuReading], stamps: Sequence[int]) -> tuple[list[int], int]:
    times = [row["timestamp_ns"] for row in gyro]
    if len(times) < 2:
        raise FeatureError("gyro.csv needs at least two samples")
    first, last = min(times), max(times)
    covered = [stamp for stamp in stamps if first <= stamp <= last]
    if len(covered) < 2:
        raise FeatureError("gyro samples do not cover two localized frames")
    return covered, first


@dataclass(frozen=True)
class SyntheticRoute:
    route: str
    true_distance_m: float
    true_rotation_deg: float
    result: Measure
    accepted: str


def load_synthetic(root: Path) -> list[SyntheticRoute]:
    """Measure start to last frame on each synthetic route, beside its ground truth."""
    accepted: dict[str, str] = {}
    comparison = root / "comparison.csv"
    if comparison.is_file():
        with comparison.open(newline="", encoding="utf-8") as handle:
            accepted = {row["route"]: row["passed"] for row in csv.DictReader(handle)}
    routes: list[SyntheticRoute] = []
    for name in ("exact", "near", "open"):
        folder = root / name
        if not (folder / "vo" / "trajectory.csv").is_file():
            continue
        frames = read_frames(folder / "dataset" / "rgb_timestamps.csv")
        truth: object = json.loads((folder / "truth" / "endpoint.json").read_text())
        if not isinstance(truth, dict):
            raise FeatureError(f"{folder / 'truth' / 'endpoint.json'} is not an object")
        values = cast("dict[str, object]", truth)
        result = measure(
            frames,
            read_trajectory(folder / "vo" / "trajectory.csv"),
            read_attempts(folder / "vo" / "attempts.csv"),
            frames[0].index,
            frames[-1].index,
        )
        routes.append(
            SyntheticRoute(
                name,
                float(str(values["distance_m"])),
                float(str(values["rotation_deg"])),
                result,
                accepted.get(name, ""),
            )
        )
    return routes


def write_summary(path: Path, rows: Sequence[dict[str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list[str](SUMMARY_FIELDS))
        writer.writeheader()
        writer.writerows(rows)


def write_synthetic_summary(path: Path, routes: Sequence[SyntheticRoute]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "route",
                "target_frame",
                "true_distance_m",
                "true_rotation_deg",
                "vo_distance_m",
                "vo_rotation_deg",
                "distance_difference_m",
                "rotation_difference_deg",
                "localized_frames",
                "expected_frames",
                "reached_target",
                "synthetic_loop_passed",
            ]
        )
        for route in routes:
            result = route.result
            writer.writerow(
                [
                    route.route,
                    result.target_index,
                    format_float64(route.true_distance_m),
                    format_float64(route.true_rotation_deg),
                    _number(result.distance_m),
                    _number(result.rotation_deg),
                    _difference(result.distance_m, route.true_distance_m),
                    _difference(result.rotation_deg, route.true_rotation_deg),
                    result.localized,
                    result.expected,
                    "yes" if result.available else "no",
                    route.accepted,
                ]
            )


def write_report(
    path: Path,
    recordings: Sequence[Recording],
    synthetic: Sequence[SyntheticRoute],
    synthetic_root: Path,
    command: str,
    selection: str = "",
) -> None:
    lines = [
        "# Loop recordings: accumulated RGB-D drift",
        "",
        "Each recording is chained from its first RGB frame to its last. The labelled revisit",
        "and the last frame are then read as a camera-center distance and a relative rotation",
        "from frame 0.",
        "",
        "- VO: `scripts.analysis.rgbd.trajectory.odometry`, SIFT, `--reliability off`, `--stride 1`, every frame,",  # noqa: E501
        "  depth gap limit 40 ms, bridge limit 500 ms.",
        "- Distance: straight-line distance between camera centers in the first camera frame.",
        "- Angle: rotation angle of `R_t0 @ R_s0.T`.",
        "- `dx/dy/dz`: that displacement in the start camera (x right, y down, z forward).",
        "- Real recordings have no exact ground truth. A label says the image returns to an area;",
        "  the camera pose can still differ. The table is an estimated pose relative to the start.",
        "- `assumed_loop` labels are kept. They are project assumptions, not measured closures.",
        "- The gyroscope comparison in `orientation.svg` is rotation versus time.",
        "  An IMU position path is drawn in `trajectory_comparison.svg` when a reviewed",
        "  stationary interval supplies the initial velocity, or when this run was started",
        "  with `--initial-velocity zero` or `--assume-zero-initial-velocity`.",
        "  `--initial-velocity rgbd` uses one SIFT pose on the first covered frame pair",
        "  instead, and does not fall back to zero when that pose fails. Without a",
        "  reviewed rest and without one of these flags,",
        "  `position_overlay_available = false` and the marked plot is RGB-D VO only.",
        "  A position gap is the distance between the two estimates under the stated",
        "  initialization. It is not a ground-truth error.",
        "",
        "## Recordings",
        "",
        "| Recording | Target | Time (s) | Label | Status | Distance (m) | Rotation (deg) "
        "| Localized/expected | Last success | Failed attempts | Bridges |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    if selection:
        lines.insert(2, selection)
        lines.insert(3, "")
    for recording in recordings:
        for kind, result, target in _targets(recording):
            category = (
                "mid_route"
                if target is not None and target.kind == "mid_route"
                else recording.spec.category
            )
            review = target.review_state if target is not None else recording.label.review_state
            label = f"{CATEGORY_TEXT[category]}; {review}"
            lines.append(
                f"| {recording.spec.recording} | {KIND_TEXT[kind]}, frame {result.target_index} "
                f"| {result.target_time_s:.2f} | {label} "
                f"| {'available' if result.available else 'unavailable'} "
                f"| {_short(result.distance_m, 3)} | {_short(result.rotation_deg, 2)} "
                f"| {result.localized}/{result.expected} | {result.last_success_index} "
                f"| {result.failed_attempts} | {_bridge_text(result)} |"
            )
    lines.append("")
    for recording in recordings:
        lines.extend(_recording_section(recording))
    lines.extend(_synthetic_section(synthetic, synthetic_root))
    lines.extend(
        [
            "## Rerun",
            "",
            "```bash",
            command,
            ".venv/bin/python -m scripts.analysis.rgbd.trajectory.synthetic_loop "
            f"--out {_shown(synthetic_root)}",
            "```",
            "",
            "Each recording's VO command is in its `summary.txt`.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def _targets(recording: Recording) -> list[tuple[str, Measure, LoopTarget | None]]:
    targets: list[tuple[str, Measure, LoopTarget | None]] = []
    if recording.target_results:
        for target, result in recording.target_results:
            kind = "labeled_revisit" if target.kind == "return_to_start" else target.kind
            targets.append((kind, result, target))
    elif recording.revisit is not None:
        targets.append(("labeled_revisit", recording.revisit, None))
    targets.append(("video_end", recording.end, None))
    return targets


def _recording_section(recording: Recording) -> list[str]:
    spec = recording.spec
    end = recording.end
    lines = [
        f"### {spec.recording}",
        "",
        f"- Label: {CATEGORY_TEXT[spec.category]} (`{recording.label.loop_status}`, "
        f"source `{recording.label.source}`, {recording.label.review_state}). {spec.note}.",
        f"- Reached the last frame: {'yes' if end.available else 'no'}. "
        f"Localized {end.localized}/{end.expected} frames. "
        f"Last success is frame {end.last_success_index} ({end.last_success_time_s:.2f} s).",
    ]
    if end.available:
        lines.append(
            f"- Last frame {end.target_index} from the start: {_short(end.distance_m, 3)} m, "
            f"{_short(end.rotation_deg, 2)} deg, displacement {_vector(end.displacement_m)} m."
        )
    revisit = recording.revisit
    if revisit is not None:
        if revisit.available:
            lines.append(
                f"- Labeled revisit frame {revisit.target_index} from the start: "
                f"{_short(revisit.distance_m, 3)} m, {_short(revisit.rotation_deg, 2)} deg, "
                f"displacement {_vector(revisit.displacement_m)} m."
            )
        else:
            lines.append(
                f"- Labeled revisit frame {revisit.target_index} was not localized (unavailable). "
                f"Last success is frame {revisit.last_success_index}."
            )
    between = recording.revisit_to_end
    if revisit is not None and between is not None and between.available and end.available:
        assert revisit.distance_m is not None and end.distance_m is not None
        lines.append(
            f"- Revisit and last frame: the last frame is "
            f"{end.distance_m - revisit.distance_m:+.3f} m farther from the start "
            "than the revisit. "
            f"Between them ({between.expected - 1} steps, {between.target_time_s:.2f} s) "
            f"the distance is {_short(between.distance_m, 3)} m and the relative rotation is "
            f"{_short(between.rotation_deg, 2)} deg."
        )
    gaps = _bridge_text(end)
    lines.append(
        f"- Tracking: {end.failed_attempts} failed attempts, bridges {gaps}, "
        f"bridge limit exceeded {end.bridge_exceeded} times."
    )
    lines.append(f"- IMU: {recording.imu_note}")
    if (
        recording.initialization == RGBD_METHOD
        and recording.initial_velocity_m_s is not None
        and recording.velocity_pair is not None
        and recording.velocity_dt_s is not None
    ):
        vector = ", ".join(format_float64(item) for item in recording.initial_velocity_m_s)
        source, target = recording.velocity_pair
        lines.append(
            f"- Initial velocity [{vector}] m/s from frames {source}→{target}, "
            f"dt={format_float64(recording.velocity_dt_s)} s. "
            "This is the average velocity of that first interval, used as the velocity "
            "at its start. The RGB-D path and both IMU initializations stay in the first "
            "common camera frame. The revisit frame is not used to align them."
        )
    lines.append(f"- {recording.position_overlay_reason}")
    if recording.position_overlay_available:
        lines.append(
            "- `trajectory_comparison.svg` is the IMU and RGB-D position overlay in meters. "
            "`orientation.svg` is rotation versus time."
        )
    else:
        lines.append(
            "- `trajectory_marked.svg` is the RGB-D camera path only. "
            "`orientation.svg` is rotation versus time and is not a position overlay. "
            "No `trajectory_comparison.svg` was written."
        )
    legacy = _legacy_distance(spec.recording)
    if legacy is not None:
        lines.append(
            f"- Earlier `out/analysis/rgbd/trajectory/odometry/{spec.recording}_sift` (no rotation column) "  # noqa: E501
            f"recorded a return distance of {legacy} m."
        )
    reused = " Reused an existing trajectory with the same settings." if recording.reused else ""
    files = "`trajectory.csv`, `attempts.csv`, `summary.txt`, `trajectory_marked.svg`"
    if recording.position_overlay_available:
        files += ", `trajectory_comparison.svg`, `imu_position.csv`"
    files += ", `orientation.svg`, `orientation.csv`, `overlay.txt`"
    lines.append(f"- Output:{reused} `{_shown(recording.folder)}/` ({files}).")
    lines.append("")
    lines.append(f"![{spec.recording} trajectory]({spec.recording}/trajectory_marked.svg)")
    lines.append("")
    if recording.position_overlay_available:
        lines.append(
            f"![{spec.recording} position overlay]({spec.recording}/trajectory_comparison.svg)"
        )
        lines.append("")
    lines.append(f"![{spec.recording} orientation]({spec.recording}/orientation.svg)")
    lines.append("")
    return lines


def _synthetic_section(routes: Sequence[SyntheticRoute], root: Path) -> list[str]:
    lines = ["## Synthetic check (has ground truth; reported separately)", ""]
    if not routes:
        return [
            *lines,
            f"`{_shown(root)}` has no synthetic results. Run "
            f"`scripts/synthetic_loop.py --out {_shown(root)}` first.",
            "",
        ]
    lines.extend(
        [
            "`scripts/synthetic_loop.py` builds three known routes on a planar texture "
            "and estimates",
            "them with the same `scripts.analysis.rgbd.trajectory.odometry` (SIFT, off). This report reads the "  # noqa: E501
            "start-to-end pose",
            "with the same accumulation used for the recordings.",
            "",
            "| Route | True distance (m) | Estimated distance (m) | True rotation (deg) "
            "| Estimated rotation (deg) | Localized/expected | synthetic_loop |",
            "|---|---|---|---|---|---|---|",
        ]
    )
    for route in routes:
        result = route.result
        lines.append(
            f"| {route.route} | {route.true_distance_m:.3f} | {_short(result.distance_m, 4)} "
            f"| {route.true_rotation_deg:.2f} | {_short(result.rotation_deg, 3)} "
            f"| {result.localized}/{result.expected} | {route.accepted or '—'} |"
        )
    lines.extend(["", _separation_text(routes), ""])
    return lines


def _separation_text(routes: Sequence[SyntheticRoute]) -> str:
    by_name = {route.route: route for route in routes}
    if not all(name in by_name for name in ("exact", "near", "open")):
        return "The three routes were not all finished, so they cannot be compared."
    values = [by_name[name].result for name in ("exact", "near", "open")]
    if not all(value.distance_m is not None for value in values):
        return "A route did not reach its last frame, so they cannot be compared."
    worst = max(abs((route.result.distance_m or 0.0) - route.true_distance_m) for route in routes)
    exact, near, open_route = (value.distance_m or 0.0 for value in values)
    separated = exact < near < open_route
    verdict = "separates" if separated else "does not separate"
    return (
        f"Start-to-end distances are exact {exact:.4f} m, near {near:.4f} m, "
        f"open {open_route:.4f} m. The largest distance difference from truth is {worst:.5f} m. "
        f"The estimate {verdict} a return to the start, a near return, "
        "and a path that ends elsewhere."
    )


def _legacy_distance(recording: str) -> str | None:
    summary = LEGACY_LOOP_VO / f"{recording}_sift" / "summary.txt"
    if not summary.is_file():
        return None
    for line in summary.read_text(encoding="utf-8").splitlines():
        if line.startswith("return_distance_m:"):
            value = line.split(":", 1)[1].strip()
            return value or None
    return None


def _shown(path: Path) -> str:
    """Repo-relative when possible, so the report reads the same on every machine."""
    try:
        return str(path.resolve().relative_to(_REPO))
    except ValueError:
        return str(path)


def _bridge_text(result: Measure) -> str:
    if not result.bridged_steps:
        return "0"
    return f"{result.bridged_steps} (longest skip {result.longest_bridge_frames} frames)"


def _number(value: float | None) -> str:
    return "" if value is None else format_float64(value)


def _difference(value: float | None, truth: float) -> str:
    return "" if value is None else format_float64(value - truth)


def _short(value: float | None, digits: int) -> str:
    return "unavailable" if value is None else f"{value:.{digits}f}"


def _vector(value: tuple[float, float, float] | None) -> str:
    if value is None:
        return "unavailable"
    return f"({value[0]:+.3f}, {value[1]:+.3f}, {value[2]:+.3f})"


def _initial_velocity_mode(args: argparse.Namespace) -> tuple[str | None, str | None]:
    chosen = args.initial_velocity
    if args.assume_zero_initial_velocity and chosen == "rgbd":
        return None, (
            "--assume-zero-initial-velocity selects zero initial velocity and "
            "conflicts with --initial-velocity rgbd."
        )
    if args.assume_zero_initial_velocity and chosen is None:
        chosen = "zero"
    return chosen, None


def _velocity_output(
    explicit: Path | None, mode: str | None, partial: bool, base: Path = DEFAULT_OUT
) -> Path:
    if explicit is not None or mode != "rgbd":
        return assumed_output(base, explicit, partial, mode == "zero")
    velocity_root = base / "rgbd_initial_velocity"
    return velocity_root / "selected" if partial else velocity_root


def main(argv: list[str] | None = None, *, imu: bool = False) -> int:
    """RGB-D loop report. ``imu=True`` is the compare-trajectories entry."""
    from extract.recording import alias_input

    arguments = alias_input(list(sys.argv[1:] if argv is None else argv))
    base = COMPARE_OUT if imu else DEFAULT_OUT
    prog = (
        "python -m scripts.analysis.visual_inertial.compare_trajectories"
        if imu
        else "python -m scripts.analysis.rgbd.trajectory.loop"
    )
    if imu:
        description = (
            "Reuse the RGB-D loop trajectory, fit visual-inertial alignment, and compare "
            "the SIFT camera centers with the aligned IMU centers."
        )
        outputs = (
            "outputs: <out>/<recording>/ (trajectory.csv, attempts.csv, summary.txt, "
            "aligned_centers.csv, orientation.svg, trajectory_marked.svg), "
            "<out>/summary.csv, <out>/report.md. "
        )
    else:
        description = (
            "Run SIFT frame-to-frame RGB-D VO (reliability off, stride 1) over each eligible "
            "loop recording and report the estimated pose of each labeled return and the "
            "last frame relative to frame 0. IMU files are not required."
        )
        outputs = (
            "outputs: <out>/<recording>/ (trajectory.csv, attempts.csv, summary.txt, "
            "trajectory.svg, trajectory_marked.svg), "
            "<out>/summary.csv, <out>/report.md, "
            "<out>/synthetic_summary.csv when --synthetic holds results. "
        )
    parser = argparse.ArgumentParser(
        prog=prog,
        description=description,
        epilog=(
            "selection: --list, repeatable --bag ID, or --all. With no selection, an "
            "interactive terminal shows a menu; any other terminal prints the flags and exits.\n"
            + outputs
            + "A --bag run writes under <default>/selected unless --out is set. "
            "A trajectory is reused when vo_settings.json matches, including a trajectory "
            "already written by the RGB-D loop report. --force reruns it."
        ),
    )
    parser.add_argument("--list", action="store_true", help="Show eligible recordings and exit")
    parser.add_argument("--all", action="store_true", help="Run every eligible recording")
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
        help=f"Output directory (default: {base.relative_to(_REPO)}, or .../selected with --bag)",
    )
    parser.add_argument(
        "--extracts",
        type=Path,
        default=DEFAULT_SOURCE,
        help="Folder of <bag> extracts (default: out/extract)",
    )
    parser.add_argument("--input", type=Path, default=None, help="Same as --extracts.")
    parser.add_argument(
        "--data", type=Path, default=DEFAULT_DATA, help="Folder of <bag>.db3 (default: data)"
    )
    parser.add_argument(
        "--labels",
        type=Path,
        default=DEFAULT_LABELS,
        help="revisits.csv (default: data/recording_labels)",
    )
    parser.add_argument(
        "--segments",
        type=Path,
        default=DEFAULT_SEGMENTS,
        help="segments.csv used to decide whether an IMU position reference exists",
    )
    parser.add_argument(
        "--synthetic",
        type=Path,
        default=DEFAULT_SYNTHETIC,
        help="synthetic-loop output to report beside the recordings "
        "(default: out/analysis/rgbd/trajectory/loop/synthetic)",
    )
    parser.add_argument("--jobs", type=int, default=3, help="Recordings run at once (default: 3)")
    parser.add_argument(
        "--force", action="store_true", help="Rerun VO even when a matching result exists"
    )
    parser.add_argument(
        "--assume-zero-initial-velocity",
        action="store_true",
        help=(
            "Alias of --initial-velocity zero. When no reviewed stationary interval "
            "exists, set IMU velocity to zero once at the first covered RGB frame. "
            "Writes under out/analysis/rgbd/trajectory/loop/assumed_zero_velocity unless --out is set."  # noqa: E501
        ),
    )
    parser.add_argument(
        "--initial-velocity",
        choices=("zero", "rgbd"),
        default=None,
        help=(
            "Older IMU experiments, used by compare-trajectories. zero sets the carried "
            "velocity to zero once. rgbd estimates one velocity from the first covered "
            "SIFT pair and does not fall back to zero. Omitting both flags writes "
            "aligned_centers.csv from visual-inertial alignment."
        ),
    )
    args = parser.parse_args(arguments)
    velocity_mode, mode_error = _initial_velocity_mode(args)
    if mode_error is not None:
        print(f"error: {mode_error}", file=sys.stderr)
        return 2
    if not imu and velocity_mode is not None:
        print(
            "error: the RGB-D loop report does not estimate IMU velocity. "
            "Run python -m scripts.analysis.visual_inertial.compare_trajectories.",
            file=sys.stderr,
        )
        return 2
    if args.jobs < 1:
        print("error: --jobs must be >= 1", file=sys.stderr)
        return 1
    try:
        catalog = discover_loops(args.labels)
    except FeatureError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if args.list:
        print(format_loop_list(catalog))
        print(f"Labels: {args.labels}")
        return 0
    try:
        run_all = args.all or (velocity_mode is not None and not args.bag)
        chosen = choose_recordings(tuple(spec.recording for spec in catalog), args.bag, run_all)
    except FeatureError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if chosen is None:
        print(selection_help(prog))
        return 2
    specs = [spec for spec in catalog if spec.recording in chosen]
    out = _velocity_output(
        args.out,
        velocity_mode if imu else None,
        partial=bool(args.bag) and not args.all,
        base=base,
    )
    selection = f"Labels: {args.labels}. Selected: {', '.join(spec.recording for spec in specs)}."
    if not imu:
        selection += " RGB-D only. A missing gyro or accel file does not stop this report."
    elif velocity_mode == "zero":
        selection += " Initialization: assumed zero initial velocity when no reviewed rest exists."
    elif velocity_mode == "rgbd":
        selection += (
            " Initialization: RGB-D initial velocity from the first covered frame pair "
            "when no reviewed rest exists. A failed pose is reported and is not replaced by zero."
        )
    else:
        selection += (
            " visual-inertial alignment fits initial velocity, gravity, and bias to the "
            "whole-sequence SIFT poses. aligned_centers.csv is that comparison."
        )
    print(selection)
    try:
        labels = {
            spec.recording: Label(
                spec.targets[0].loop_status,
                spec.targets[0].source,
                spec.targets[0].review_state,
            )
            for spec in specs
        }
        datasets = {
            spec.recording: ensure_extract(spec.recording, args.extracts, args.data)
            for spec in specs
        }
        for spec in specs:
            _reuse_vo(datasets[spec.recording], DEFAULT_OUT / spec.recording, out / spec.recording)
        reused = {
            spec.recording: not args.force
            and _vo_current(datasets[spec.recording], out / spec.recording)
            for spec in specs
        }
        pending = [
            (str(datasets[spec.recording]), str(out / spec.recording))
            for spec in specs
            if not reused[spec.recording]
        ]
        if pending:
            with ProcessPoolExecutor(max_workers=min(args.jobs, len(pending))) as pool:
                for name in pool.map(_vo_job, pending):
                    print(f"trajectory done: {name}", flush=True)
        loaded = [
            load_recording(
                spec,
                labels[spec.recording],
                datasets[spec.recording],
                out / spec.recording,
                reused[spec.recording],
            )
            for spec in specs
        ]
        recordings = (
            [
                write_imu_comparison(
                    recording,
                    datasets[recording.spec.recording],
                    args.segments,
                    velocity_mode=velocity_mode,
                )
                for recording in loaded
            ]
            if imu
            else loaded
        )
        rows = [
            summary_row(
                recording.spec,
                Label(
                    target.loop_status,
                    target.source,
                    target.review_state,
                )
                if target is not None
                else recording.label,
                kind,
                result,
                recording.initialization,
                "" if recording.init_frame is None else str(recording.init_frame),
                "" if recording.init_timestamp_ns is None else str(recording.init_timestamp_ns),
            )
            for recording in recordings
            for kind, result, target in _targets(recording)
        ]
        out.mkdir(parents=True, exist_ok=True)
        plots = [write_marked_plot(recording) for recording in recordings]
        overlays = [write_position_overlay(recording) for recording in recordings]
        write_summary(out / "summary.csv", rows)
        synthetic = load_synthetic(args.synthetic) if args.synthetic.is_dir() else []
        if synthetic:
            write_synthetic_summary(out / "synthetic_summary.csv", synthetic)
        module = prog.removeprefix("python -m ")
        command = shlex.join([".venv/bin/python", "-m", module, *arguments])
        write_report(out / "report.md", recordings, synthetic, args.synthetic, command, selection)
    except FeatureError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print("wrote:")
    print(f"  summary:   {out / 'summary.csv'}")
    print(f"  report:    {out / 'report.md'}")
    if synthetic:
        print(f"  synthetic: {out / 'synthetic_summary.csv'}")
    for recording in recordings:
        centers = recording.folder / "aligned_centers.csv"
        if centers.is_file():
            print(f"  aligned:   {centers}")
    for plot in plots:
        print(f"  plot:      {plot}")
    for overlay in overlays:
        if overlay is not None:
            print(f"  overlay:   {overlay}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
