"""Four-mode pose tables and figures.

``pair_poses.csv`` stores the pose each selection actually produced. A gap stays
empty. Nothing is filled with zero to make the lines meet.
"""

# Numpy, matplotlib, and OpenCV stubs are partially unknown.
# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false
# pyright: reportUnknownVariableType=false

from __future__ import annotations

import csv
import math
from collections.abc import Mapping, Sequence
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from channels.rgbd.pose.pnp import format_float64
from channels.rgbd.reliability.matches import RELIABILITY_MODES
from channels.rgbd.trajectory.odometry import (
    ChainResult,
    PlotSeries,
    StepEstimate,
    TimeSeries,
    write_orientation_plot,
    write_series_plot,
)
from scripts.analysis.trajectory_world import (
    WORLD_ROTATION_COLUMNS,
    published_kind,
    spatial_frame,
)
from scripts.plot.trajectory_frames import WORLD_COLUMNS

MODE_COLORS = {
    "off": "#1d4ed8",
    "residual": "#0f766e",
    "spatial": "#c2410c",
    "random": "#7c3aed",
}
UNAVAILABLE = "unavailable"
PAIR_FIELDS = (
    "mode",
    "source_frame",
    "target_frame",
    "source_timestamp_ns",
    "target_timestamp_ns",
    "pair_kind",
    "success",
    "reason",
    "candidates",
    "with_depth",
    "inliers",
    "reprojection_px",
    "scorable",
    "kept_scored",
    "unscorable",
    "reference_rotation",
    "reference_translation",
    "reference_reason",
    "provenance",
    *(f"r{row}{column}" for row in range(3) for column in range(3)),
    "tx_m",
    "ty_m",
    "tz_m",
    "vo_translation_m",
    "rotation_gap_deg",
    "translation_gap_m",
)


def write_estimated_pairs(
    path: Path,
    chains: Mapping[str, ChainResult],
    estimates: Mapping[tuple[int, int], Mapping[str, StepEstimate]],
    *,
    translation_available: bool,
    translation_reason: str,
    gaps: Mapping[tuple[str, int, int], tuple[str, str]] | None = None,
) -> None:
    """Write one row per selection attempt from the pose that was estimated.

    ``gaps`` maps ``(mode, source, target)`` to ``(rotation_gap, translation_gap)``
    text already computed against the evaluation reference. Missing entries stay
    empty rather than becoming zero.
    """
    known: Mapping[tuple[str, int, int], tuple[str, str]] = {} if gaps is None else gaps
    rows: list[list[object]] = []
    for mode in RELIABILITY_MODES:
        chain = chains[mode]
        for attempt in chain.attempts:
            step = estimates.get((attempt.source_index, attempt.target_index), {}).get(mode)
            rotation_gap, translation_gap = known.get(
                (mode, attempt.source_index, attempt.target_index),
                ("", ""),
            )
            rows.append(
                _estimate_row(
                    mode,
                    attempt.source_index,
                    attempt.target_index,
                    attempt.source_timestamp_ns,
                    attempt.target_timestamp_ns,
                    attempt.ok,
                    attempt.reason,
                    attempt.with_depth,
                    attempt.inliers,
                    attempt.reprojection_px,
                    attempt.candidates,
                    attempt.scorable,
                    attempt.kept_scored,
                    attempt.unscorable,
                    step.rotation if step is not None else None,
                    step.translation if step is not None else None,
                    translation_available,
                    translation_reason,
                    "step_estimate",
                    rotation_gap,
                    translation_gap,
                )
            )
    _write_rows(path, rows)


def poses_from_trajectory(trajectory: Path, steps: Path, destination: Path) -> None:
    """Recover relative poses from a stored chain that did not write ``pair_poses.csv``.

    The relative pose is ``T_target @ inverse(T_source)`` in the first camera.
    ``provenance`` is ``trajectory_composition``, which is the pose the chain
    applied, not a new estimate.
    """
    nodes = _nodes(trajectory)
    with steps.open(newline="", encoding="utf-8") as handle:
        attempts = list(csv.DictReader(handle))
    rows: list[list[object]] = []
    for attempt in attempts:
        mode = attempt["mode"]
        source = nodes.get((mode, int(attempt["source_frame"])))
        target = nodes.get((mode, int(attempt["target_frame"])))
        rotation = translation = None
        if source is not None and target is not None:
            rotation, translation = _relative(target[0], target[1], source[0], source[1])
        translation_cell = attempt.get("imu_position_difference_m", "")
        translation_available = translation_cell not in ("", UNAVAILABLE)
        rows.append(
            _estimate_row(
                mode,
                int(attempt["source_frame"]),
                int(attempt["target_frame"]),
                int(attempt["source_timestamp_ns"]),
                int(attempt["target_timestamp_ns"]),
                attempt["success"] == "yes",
                attempt.get("reason", ""),
                "",
                int(attempt["inliers"]) if attempt.get("inliers") else 0,
                "",
                int(attempt.get("candidates") or 0),
                int(attempt.get("scorable") or 0),
                int(attempt.get("kept_scored") or 0),
                "",
                rotation,
                translation,
                translation_available,
                "" if translation_available else "translation reference unavailable",
                "trajectory_composition",
                rotation_gap=attempt.get("imu_rotation_difference_deg", ""),
                translation_gap=translation_cell,
            )
        )
    destination.mkdir(parents=True, exist_ok=True)
    _write_rows(destination / "pair_poses.csv", rows)


def write_mode_summary(pair_poses: Path, destination: Path) -> None:
    """Per-mode success, shared adjacent coverage, and gaps where a reference exists."""
    with pair_poses.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    by_mode: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        by_mode.setdefault(row["mode"], []).append(row)
    adjacent = {
        mode: {
            (row["source_frame"], row["target_frame"])
            for row in by_mode.get(mode, [])
            if row["pair_kind"] == "adjacent" and row["success"] == "yes"
        }
        for mode in RELIABILITY_MODES
    }
    shared = set.intersection(*(adjacent[mode] for mode in RELIABILITY_MODES)) if rows else set()
    expected = 0
    if rows:
        first = rows[0]["mode"]
        expected = len(
            {
                (row["source_frame"], row["target_frame"])
                for row in rows
                if row["mode"] == first and row["pair_kind"] == "adjacent"
            }
        )
    summary: list[list[object]] = []
    for mode in RELIABILITY_MODES:
        items = by_mode.get(mode, [])
        successes = [row for row in items if row["success"] == "yes"]
        angles = [_float(row["rotation_gap_deg"]) for row in items]
        angles = [value for value in angles if value is not None]
        reasons: dict[str, int] = {}
        for row in items:
            if row["success"] == "yes":
                continue
            label = row["reason"] or "unspecified"
            reasons[label] = reasons.get(label, 0) + 1
        reason_text = "; ".join(f"{name}:{count}" for name, count in sorted(reasons.items()))
        summary.append(
            [
                mode,
                len(items),
                len(successes),
                sum(row["pair_kind"] == "bridge" and row["success"] == "yes" for row in items),
                len(items) - len(successes),
                reason_text,
                len(shared),
                expected,
                f"{len(shared)}/{expected}" if expected else "",
                _median(angles),
                _percentile(angles, 0.95),
            ]
        )
    _write(
        destination / "mode_summary.csv",
        (
            "mode",
            "attempts",
            "successes",
            "bridged_successes",
            "failures",
            "failure_reasons",
            "common_adjacent_successes",
            "expected_adjacent",
            "common_adjacent_coverage",
            "median_rotation_gap_deg",
            "p95_rotation_gap_deg",
        ),
        summary,
    )


def write_selection_figures(folder: Path, title: str) -> None:
    """Draw four VO paths and the rotation gap from ``pair_poses.csv`` and ``trajectory.csv``."""
    trajectory = _read(folder / "trajectory.csv")
    kind = published_kind(folder, trajectory)
    if kind is None:
        raise ValueError(f"{folder}: selection figures require a world trajectory")
    pairs = _read(folder / "pair_poses.csv")
    _plot_paths(folder / "trajectory_modes.svg", trajectory, title, kind)
    _plot_rotation_gap(folder / "rotation_gap.svg", pairs, title)
    _plot_components(folder / "components.png", pairs, trajectory, title)


def _estimate_row(
    mode: str,
    source: int,
    target: int,
    source_ns: int,
    target_ns: int,
    ok: bool,
    reason: str,
    with_depth: int | str,
    inliers: int,
    reprojection: float | None | str,
    candidates: int,
    scorable: int,
    kept: int,
    unscorable: int | str,
    rotation: np.ndarray | None,
    translation: np.ndarray | None,
    translation_available: bool,
    translation_reason: str,
    provenance: str,
    rotation_gap: str = "",
    translation_gap: str = "",
) -> list[object]:
    kind = "adjacent" if target == source + 1 else "bridge"
    pose_ok = ok and rotation is not None and translation is not None
    if pose_ok:
        assert rotation is not None and translation is not None
        flat = [format_float64(float(value)) for value in np.asarray(rotation).reshape(9)]
        vector = np.asarray(translation, dtype=np.float64).reshape(3)
        flat.extend(format_float64(float(value)) for value in vector)
        distance = format_float64(float(np.linalg.norm(vector)))
    else:
        flat = [""] * 12
        distance = ""
    if isinstance(reprojection, float):
        reprojection_cell: object = f"{reprojection:.6f}"
    else:
        reprojection_cell = "" if reprojection is None else reprojection
    rotation_cell = rotation_gap
    if rotation_cell == "":
        rotation_cell = "" if pose_ok else UNAVAILABLE
    translation_cell = translation_gap
    if not translation_available:
        translation_cell = UNAVAILABLE
    reason_cell = translation_reason if not translation_available else ""
    return [
        mode,
        source,
        target,
        source_ns,
        target_ns,
        kind,
        "yes" if ok else "no",
        reason,
        candidates,
        with_depth,
        inliers,
        reprojection_cell,
        scorable,
        kept,
        unscorable,
        "available" if rotation_cell not in ("", UNAVAILABLE) else UNAVAILABLE,
        "available" if translation_available else UNAVAILABLE,
        reason_cell,
        provenance,
        *flat,
        distance,
        rotation_cell,
        translation_cell,
    ]


def _relative(
    rotation_b: np.ndarray,
    translation_b: np.ndarray,
    rotation_a: np.ndarray,
    translation_a: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    rotation = rotation_b @ rotation_a.T
    translation = translation_b - rotation @ translation_a
    return rotation, translation


def _nodes(path: Path) -> dict[tuple[str, int], tuple[np.ndarray, np.ndarray]]:
    found: dict[tuple[str, int], tuple[np.ndarray, np.ndarray]] = {}
    for row in _read(path):
        columns = (
            WORLD_ROTATION_COLUMNS
            if WORLD_ROTATION_COLUMNS[0] in row
            else tuple(f"r{r}{c}" for r in range(3) for c in range(3))
        )
        if row["mode"] == "imu" or not row.get(columns[0]):
            continue
        rotation = np.array([float(row[key]) for key in columns]).reshape(3, 3)
        if columns == WORLD_ROTATION_COLUMNS:
            rotation = rotation.T
        translation = _translation_from_center(rotation, row)
        found[(row["mode"], int(row["frame"]))] = (rotation, translation)
    return found


def _translation_from_center(rotation: np.ndarray, row: dict[str, str]) -> np.ndarray:
    """Invert ``center = -R.T @ t`` when the chain stored the camera center."""
    columns = WORLD_COLUMNS if WORLD_COLUMNS[0] in row else ("x_m", "y_m", "z_m")
    center = np.array([float(row[key]) for key in columns], dtype=np.float64)
    return -rotation @ center


def _plot_paths(path: Path, rows: Sequence[dict[str, str]], title: str, kind: str) -> None:
    series: list[PlotSeries] = []
    origin = None
    end = None
    for mode in RELIABILITY_MODES:
        chosen = [
            row
            for row in rows
            if row["mode"] == mode and row[WORLD_COLUMNS[0]] not in ("", UNAVAILABLE)
        ]
        if len(chosen) < 2:
            continue
        positions = np.array(
            [[float(row[key]) for key in WORLD_COLUMNS] for row in chosen],
            dtype=np.float64,
        )
        frames = [int(row["frame"]) for row in chosen]
        breaks = tuple(frames[index + 1] - frames[index] > 1 for index in range(len(frames) - 1))
        series.append(PlotSeries(mode, MODE_COLORS[mode], positions, breaks))
        if origin is None:
            origin = positions[0]
            end = positions[-1]
    if not series or origin is None or end is None:
        return
    write_series_plot(
        path,
        series,
        title,
        origin=origin,
        end=end,
        end_label="last shared draw",
        frame=spatial_frame(kind),
    )


def _plot_rotation_gap(path: Path, rows: Sequence[dict[str, str]], title: str) -> None:
    series: list[TimeSeries] = []
    origin_ns = None
    for row in rows:
        if row["success"] == "yes":
            origin_ns = int(row["source_timestamp_ns"])
            break
    if origin_ns is None:
        return
    for mode in RELIABILITY_MODES:
        chosen = [row for row in rows if row["mode"] == mode and row["pair_kind"] == "adjacent"]
        if not chosen:
            continue
        times: list[float] = []
        values: list[float] = []
        breaks: list[bool] = []
        kept_frame: int | None = None
        for row in chosen:
            gap = _float(row["rotation_gap_deg"])
            if gap is None:
                continue
            frame = int(row["target_frame"])
            if kept_frame is not None:
                breaks.append(frame - kept_frame > 1)
            times.append((int(row["target_timestamp_ns"]) - origin_ns) / 1e9)
            values.append(gap)
            kept_frame = frame
        if len(values) < 2:
            continue
        series.append(
            TimeSeries(
                mode,
                MODE_COLORS[mode],
                np.asarray(times),
                np.asarray(values),
                tuple(breaks),
            )
        )
    if series:
        write_orientation_plot(path, series, f"{title}: rotation gap vs gyro")


def _plot_components(
    path: Path,
    rows: Sequence[dict[str, str]],
    trajectory: Sequence[dict[str, str]],
    title: str,
) -> None:
    names = (
        *(f"World rotation vector {ax} (deg)" for ax in "XYZ"),
        *(f"World displacement Δ{ax} (m)" for ax in "XYZ"),
    )
    nodes = {
        (row["mode"], int(row["frame"])): row
        for row in trajectory
        if row["mode"] != "imu" and row[WORLD_COLUMNS[0]] not in ("", UNAVAILABLE)
    }
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.2), sharex=True)
    origin_ns = None
    for row in rows:
        if row.get("r00"):
            origin_ns = int(row["source_timestamp_ns"])
            break
    if origin_ns is None:
        plt.close(fig)
        return
    for mode in RELIABILITY_MODES:
        chosen = [
            row
            for row in rows
            if row["mode"] == mode and row["pair_kind"] == "adjacent" and row.get("r00")
        ]
        if not chosen:
            continue
        components, times = [], []
        for row in chosen:
            a, b = (nodes.get((mode, int(row[f"{key}_frame"]))) for key in ("source", "target"))
            if a is None or b is None:
                continue
            components.append(_components(a, b))
            times.append((int(row["target_timestamp_ns"]) - origin_ns) / 1e9)
        if not components:
            continue
        stacked = np.vstack(components)
        for axis, name in enumerate(names):
            axes[axis // 3, axis % 3].plot(
                times,
                stacked[:, axis],
                color=MODE_COLORS[mode],
                lw=1.2,
                label=mode,
            )
            axes[axis // 3, axis % 3].set_title(name)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(title, y=1.02)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def _components(a: dict[str, str], b: dict[str, str]) -> np.ndarray:
    qa, qb = (
        np.array([float(row[key]) for key in WORLD_ROTATION_COLUMNS]).reshape(3, 3)
        for row in (a, b)
    )
    rvec, _ = cv2.Rodrigues(qb @ qa.T)
    degrees = np.degrees(np.asarray(rvec, dtype=np.float64).reshape(3))
    translation = np.array([float(b[key]) - float(a[key]) for key in WORLD_COLUMNS])
    return np.concatenate([degrees, translation])


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _write_rows(path: Path, rows: Sequence[Sequence[object]]) -> None:
    _write(path, PAIR_FIELDS, rows)


def _write(path: Path, fields: Sequence[str], rows: Sequence[Sequence[object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(list(fields))
        writer.writerows(rows)


def _float(text: str) -> float | None:
    text = text.strip()
    if not text or text == UNAVAILABLE:
        return None
    return float(text)


def _median(values: Sequence[float]) -> str:
    if not values:
        return ""
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return format_float64(ordered[mid])
    return format_float64(0.5 * (ordered[mid - 1] + ordered[mid]))


def _percentile(values: Sequence[float], fraction: float) -> str:
    if not values:
        return ""
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, math.ceil(fraction * len(ordered)) - 1))
    return format_float64(ordered[index])
