# Third-party stubs type OpenCV, NumPy, Matplotlib, or SciPy values as Unknown.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
"""Redraw a loop or wind trajectory from saved tables.

Reads trajectory CSV, optional IMU position rows, and the label tables.
Does not extract, match, estimate a pose, or integrate.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import textwrap
from collections.abc import Sequence
from pathlib import Path

import matplotlib

from extract.repo import repo_root

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes

from channels.geometry import rotation_angle_deg  # noqa: E402
from channels.rgbd.trajectory.drawing import (  # noqa: E402
    write_orientation_plot,
    write_series_plot,
    write_trajectory_plot,
)
from channels.rgbd.trajectory.model import (  # noqa: E402
    PlotMark,
    PlotSeries,
    TimeSeries,
    TrajectoryNode,
)

_REPO = repo_root()
_WIND = "#c2410c"
_STILL = "#0f766e"
_IMU = "#334155"
_START = "#15803d"
_REVISIT = "#0369a1"
_END = "#b91c1c"
_VO = "#1d4ed8"
_IMU_ESTIMATE = "#ea580c"
_IMU_ZERO = "#0f766e"
_ZERO_INIT = "assumed_zero_initial_velocity"
_RGBD_INIT = "rgbd_initial_velocity"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Redraw loop or wind trajectory figures from saved CSV files."
    )
    parser.add_argument(
        "--input", type=Path, required=True, help="A result directory, or a parent of several."
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Directory for the figures. Default: each input directory.",
    )
    parser.add_argument(
        "--labels",
        type=Path,
        default=None,
        help="revisits.csv for a loop, or segments.csv for wind. Defaults follow the table kind.",
    )
    parser.add_argument(
        "--loop-overview",
        action="store_true",
        help=(
            "Write trajectory_overview.png from a saved loop_drift result. "
            "Reads imu_position.csv and the revisit labels. Does not rerun VO or the IMU."
        ),
    )
    parser.add_argument(
        "--aligned-overview",
        action="store_true",
        help=(
            "Write trajectory_aligned.png from aligned_centers.csv. "
            "Marks the start and the last frame. Does not rerun VO or the IMU."
        ),
    )
    parser.add_argument(
        "--compare-with",
        type=Path,
        default=None,
        help=(
            "Second loop_drift directory. With --loop-overview, overlay RGB-D VO, "
            "the zero-velocity IMU, and the RGB-D-velocity IMU."
        ),
    )
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    if args.aligned_overview:
        if args.loop_overview or args.compare_with is not None:
            print("error: --aligned-overview is separate from --loop-overview.", file=sys.stderr)
            return 1
        destination = args.out or args.input
        try:
            written = aligned_overview(args.input, destination)
        except (OSError, ValueError, KeyError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        for path in written:
            print(f"wrote {path}")
        return 0
    if args.compare_with is not None:
        if not args.loop_overview:
            print("error: --compare-with is used with --loop-overview.", file=sys.stderr)
            return 1
        destination = args.out or args.input
        try:
            written = loop_velocity_comparison(
                args.input, args.compare_with, destination, args.labels
            )
        except (OSError, ValueError, KeyError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        for path in written:
            print(f"wrote {path}")
        return 0
    folders = _folders(args.input)
    if not folders:
        print(f"error: no trajectory.csv under {args.input}", file=sys.stderr)
        return 1
    for folder in folders:
        destination = folder if args.out is None else args.out / folder.name
        try:
            if args.loop_overview:
                written = loop_overview(folder, destination, args.labels)
            else:
                written = redraw(folder, destination, args.labels)
        except (OSError, ValueError, KeyError) as exc:
            print(f"error: {folder}: {exc}", file=sys.stderr)
            return 1
        for path in written:
            print(f"wrote {path}")
    return 0


def redraw(folder: Path, destination: Path, labels: Path | None) -> list[Path]:
    table = folder / "trajectory.csv"
    with table.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"{table} is empty")
    destination.mkdir(parents=True, exist_ok=True)
    if "mode" in rows[0]:
        return _wind(folder, rows, destination, labels)
    return _loop(folder, rows, destination, labels)


def _folders(path: Path) -> list[Path]:
    if (path / "trajectory.csv").is_file():
        return [path]
    if path.is_file() and path.name == "trajectory.csv":
        return [path.parent]
    return sorted(item.parent for item in path.glob("*/trajectory.csv"))


def _loop(
    folder: Path, rows: list[dict[str, str]], destination: Path, labels: Path | None
) -> list[Path]:
    nodes = [_node(row) for row in rows if _has_position(row)]
    if len(nodes) < 2:
        raise ValueError(f"{folder} has fewer than two positioned frames")
    recording = folder.name
    revisit_path = labels or (_REPO / "data" / "recording_labels" / "revisits.csv")
    revisits = _revisit_frames(revisit_path, recording)
    marks = [PlotMark(nodes[0].index, f"Start, frame {nodes[0].index}", _START)]
    for frame in revisits:
        marks.append(PlotMark(frame, f"Labeled revisit, frame {frame}", _REVISIT))
    marks.append(PlotMark(nodes[-1].index, f"Last frame {nodes[-1].index}", _END))
    imu_rows = _imu_rows(folder)
    extra: list[PlotSeries] = []
    title = f"{recording}: RGB-D VO, labeled revisit, and last frame"
    if imu_rows:
        positions = np.vstack(
            [[float(row["x_m"]), float(row["y_m"]), float(row["z_m"])] for row in imu_rows]
        )
        extra.append(PlotSeries("IMU position", _IMU, positions))
        title = f"{recording}: IMU position and RGB-D VO"
    else:
        title += "; IMU position unavailable"
    breaks = tuple(
        nodes[index + 1].index - nodes[index].index > 1 for index in range(len(nodes) - 1)
    )
    spatial = destination / "trajectory_marked.svg"
    write_trajectory_plot(spatial, nodes, breaks, title, marks, extra)
    orientation = destination / "orientation.svg"
    _orientation(nodes, rows, destination, orientation, "RGB-D rotation", ())
    return [spatial, orientation]


def _wind(
    folder: Path,
    rows: list[dict[str, str]],
    destination: Path,
    labels: Path | None,
) -> list[Path]:
    settings = _settings(folder)
    selection = str(settings.get("plotted_selection", "off"))
    visual = [row for row in rows if row.get("mode") == selection and _has_position(row)]
    if len(visual) < 2:
        raise ValueError(f"{folder} has no positioned rows for selection {selection}")
    recording = visual[0].get("recording") or _recording_name(folder)
    segment_path = labels or (_REPO / "data" / "recording_labels" / "segments.csv")
    clips = _wind_clips(segment_path, recording)
    series = _wind_series(visual, clips)
    imu = [row for row in rows if row.get("mode") == "imu" and _has_position(row)]
    imu_rotation = [row for row in rows if row.get("mode") == "imu" and _has_rotation(row)]
    origin = _center(visual[0])
    end = _center(visual[-1])
    spatial = destination / "trajectory_portions.svg"
    title = f"{recording}: RGB-D VO selection {selection}. " + _filter_note(settings)
    if not imu:
        title += " IMU position unavailable."
    write_series_plot(
        spatial, series, title, origin=origin, end=end, end_label=f"frame {visual[-1]['frame']}"
    )
    written = [spatial]
    if imu:
        comparison = destination / "trajectory_comparison.svg"
        imu_positions = np.vstack([_center(row) for row in imu])
        overlay = [PlotSeries("IMU position", _IMU, imu_positions), *series]
        write_series_plot(
            comparison,
            overlay,
            f"{recording}: IMU position and RGB-D VO ({selection})",
            origin=origin,
            end=end,
            end_label=f"frame {visual[-1]['frame']}",
        )
        written.append(comparison)
    orientation = destination / "orientation.svg"
    _wind_orientation(visual, imu_rotation, clips, orientation)
    written.append(orientation)
    return written


def _node(row: dict[str, str]) -> TrajectoryNode:
    rotation = _rotation(row)
    position = np.array([float(row["x_m"]), float(row["y_m"]), float(row["z_m"])], dtype=np.float64)
    translation = -rotation @ position
    source = row.get("source_frame") or ""
    return TrajectoryNode(
        int(row["frame"]),
        int(row["timestamp_ns"]) if row.get("timestamp_ns") else 0,
        None if source == "" else int(source),
        rotation,
        translation,
        position,
    )


def _rotation(row: dict[str, str]) -> np.ndarray:
    values = [float(row[f"r{r}{c}"]) for r in range(3) for c in range(3)]
    return np.array(values, dtype=np.float64).reshape(3, 3)


def _has_rotation(row: dict[str, str]) -> bool:
    try:
        for r in range(3):
            for c in range(3):
                float(row.get(f"r{r}{c}") or "")
    except ValueError:
        return False
    return True


def _has_position(row: dict[str, str]) -> bool:
    try:
        float(row.get("x_m") or "")
        float(row.get("y_m") or "")
        float(row.get("z_m") or "")
    except ValueError:
        return False
    return True


def _center(row: dict[str, str]) -> np.ndarray:
    return np.array([float(row["x_m"]), float(row["y_m"]), float(row["z_m"])], dtype=np.float64)


def _imu_rows(folder: Path) -> list[dict[str, str]]:
    path = folder / "imu_position.csv"
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return [row for row in rows if row.get("source") == "imu" and _has_position(row)]


def _revisit_frames(path: Path, recording: str) -> list[int]:
    if not path.is_file():
        return []
    frames: list[int] = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("recording") != recording:
                continue
            text = (row.get("second_frame") or "").strip()
            if text:
                frames.append(int(text))
    return frames


def _wind_clips(path: Path, recording: str) -> list[tuple[int, int, str]]:
    if not path.is_file():
        return []
    clips: list[tuple[int, int, str]] = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("recording") != recording:
                continue
            if row.get("wind") not in {"visible_wind", "no_visible_wind"}:
                continue
            clips.append((int(row["start_frame"]), int(row["end_frame"]), row["wind"]))
    return clips


def _wind_series(rows: list[dict[str, str]], clips: list[tuple[int, int, str]]) -> list[PlotSeries]:
    grouped: dict[str, list[np.ndarray]] = {}
    for row in rows:
        frame = int(row["frame"])
        label = _label_at(clips, frame)
        if not label:
            continue
        grouped.setdefault(label, []).append(_center(row))
    series: list[PlotSeries] = []
    for label, color, title in (
        ("visible_wind", _WIND, "RGB-D VO — Visible wind"),
        ("no_visible_wind", _STILL, "RGB-D VO — No visible wind"),
    ):
        points = grouped.get(label)
        if points:
            series.append(PlotSeries(title, color, np.vstack(points)))
    if not series:
        series.append(PlotSeries("RGB-D VO", "#1d4ed8", np.vstack([_center(row) for row in rows])))
    return series


def _label_at(clips: list[tuple[int, int, str]], frame: int) -> str:
    for start, end, wind in clips:
        if start <= frame <= end:
            return wind
    return ""


def _settings(folder: Path) -> dict[str, object]:
    path = folder / "comparison_settings.json"
    if not path.is_file():
        return {"plotted_selection": "off"}
    loaded = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        return {"plotted_selection": "off"}
    loaded.setdefault("plotted_selection", "off")
    return loaded


def _filter_note(settings: dict[str, object]) -> str:
    selection = settings.get("plotted_selection", "off")
    schema = settings.get("schema", "")
    detail = f"Plotted selection: {selection}."
    if schema:
        detail += f" Settings schema: {schema}."
    return detail


def _recording_name(folder: Path) -> str:
    summary = folder / "summary.csv"
    if summary.is_file():
        with summary.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        if rows and rows[0].get("recording"):
            return rows[0]["recording"]
    parts = folder.name.split("_")
    if len(parts) >= 3 and parts[-1].isdigit() and parts[-2].isdigit():
        return "_".join(parts[:-2])
    return folder.name


def _orientation(
    nodes: list[TrajectoryNode],
    rows: list[dict[str, str]],
    destination: Path,
    path: Path,
    name: str,
    extra: tuple[TimeSeries, ...],
) -> None:
    del destination
    origin = nodes[0].rotation
    t0 = nodes[0].timestamp_ns
    times = np.array([(node.timestamp_ns - t0) / 1e9 for node in nodes], dtype=np.float64)
    angles = np.array(
        [rotation_angle_deg(node.rotation @ origin.T) for node in nodes],
        dtype=np.float64,
    )
    series = [TimeSeries(name, "#1d4ed8", times, angles), *extra]
    del rows
    write_orientation_plot(path, series, "Rotation from the first drawn frame")


def _wind_orientation(
    visual: list[dict[str, str]],
    imu: list[dict[str, str]],
    clips: list[tuple[int, int, str]],
    path: Path,
) -> None:
    series: list[TimeSeries] = []
    if len(imu) >= 2:
        series.append(_time_series("Gyroscope", _IMU, imu))
    for label, color, title in (
        ("visible_wind", _WIND, "Visible wind"),
        ("no_visible_wind", _STILL, "No visible wind"),
    ):
        chosen = [
            row for row in visual if _label_at(clips, int(row["frame"])) == label and row.get("r00")
        ]
        if len(chosen) >= 2:
            series.append(_time_series(title, color, chosen))
    if not series and all(row.get("r00") for row in visual):
        series.append(_time_series("RGB-D rotation", "#1d4ed8", visual))
    if series:
        write_orientation_plot(path, series, "Rotation from the first drawn sample")


def _time_series(name: str, color: str, rows: list[dict[str, str]]) -> TimeSeries:
    origin = _rotation(rows[0])
    t0 = int(rows[0]["timestamp_ns"])
    times = np.array([(int(row["timestamp_ns"]) - t0) / 1e9 for row in rows], dtype=np.float64)
    angles = np.array(
        [rotation_angle_deg(_rotation(row) @ origin.T) for row in rows],
        dtype=np.float64,
    )
    return TimeSeries(name, color, times, angles)


def aligned_overview(folder: Path, destination: Path) -> list[Path]:
    """Equal-scale RGB-D and IMU paths, plus a zoomed RGB-D panel.

    Both series come from ``aligned_centers.csv``. Only the start and the last
    common frame are marked.
    """
    path = _aligned_csv(folder)
    rows = list(csv.DictReader(path.open(newline="", encoding="utf-8")))
    visual = _aligned_series(rows, "rgbd")
    inertial = _aligned_series(rows, "imu")
    if len(visual) < 2 or len(inertial) < 2:
        raise ValueError(f"{path} needs both an RGB-D path and an IMU path")
    common_frames = {item[0] for item in visual} & {item[0] for item in inertial}
    start = min(common_frames)
    last = max(common_frames)
    visual = [item for item in visual if start <= item[0] <= last]
    inertial = [item for item in inertial if start <= item[0] <= last]
    coordinate = rows[0]["coordinate_frame"]
    recording = path.parent.name
    visual_last = _aligned_xyz(visual, last)
    imu_last = _aligned_xyz(inertial, last)
    visual_m = float(np.linalg.norm(visual_last))
    imu_m = float(np.linalg.norm(imu_last))
    gap_m = float(np.linalg.norm(visual_last - imu_last))
    footer = (
        f"Last frame {last} from the start: RGB-D {visual_m:.4f} m, "
        f"IMU {imu_m:.4f} m. Distance between the trajectories at the last frame: {gap_m:.4f} m."
    )
    destination.mkdir(parents=True, exist_ok=True)
    output = destination / "trajectory_aligned.png"
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2))
    _draw_aligned(axes[0], visual, inertial, start, last, zoom=False)
    _draw_aligned(axes[1], visual, inertial, start, last, zoom=True)
    fig.suptitle(
        f"{recording}\ncamera frame of frame {coordinate}; IMU aligned to SIFT RGB-D",
        fontsize=12,
    )
    fig.text(0.5, 0.01, "\n".join(textwrap.wrap(footer, 110)), ha="center", va="bottom", fontsize=8)
    fig.tight_layout(rect=(0, 0.08, 1, 0.90))
    fig.savefig(output, dpi=160)
    plt.close(fig)
    print(f"recording: {recording}")
    print(f"coordinate frame: camera of frame {coordinate}")
    print(f"start frame {start} timestamp_ns {visual[0][1]}")
    print(f"last frame {last} timestamp_ns {_aligned_stamp(visual, last)}")
    print("units: metres")
    print(footer)
    return [output]


def _aligned_csv(folder: Path) -> Path:
    direct = folder / "aligned_centers.csv"
    if direct.is_file():
        return direct
    found = sorted(folder.glob("*/aligned_centers.csv"))
    if len(found) == 1:
        return found[0]
    raise ValueError(f"no aligned_centers.csv under {folder}")


def _aligned_series(rows: list[dict[str, str]], source: str) -> list[tuple[int, int, np.ndarray]]:
    series = [
        (
            int(row["frame"]),
            int(row["timestamp_ns"]),
            np.array([float(row["x_m"]), float(row["y_m"]), float(row["z_m"])]),
        )
        for row in rows
        if row["source"] == source
    ]
    series.sort(key=lambda item: item[0])
    return series


def _aligned_xyz(series: list[tuple[int, int, np.ndarray]], frame: int) -> np.ndarray:
    return next(item[2] for item in series if item[0] == frame)


def _aligned_stamp(series: list[tuple[int, int, np.ndarray]], frame: int) -> int:
    return next(item[1] for item in series if item[0] == frame)


def _draw_aligned(
    axis: Axes,
    visual: list[tuple[int, int, np.ndarray]],
    inertial: list[tuple[int, int, np.ndarray]],
    start: int,
    last: int,
    *,
    zoom: bool,
) -> None:
    drawn = visual if zoom else visual + inertial
    xs = np.array([item[2][0] for item in drawn])
    zs = np.array([item[2][2] for item in drawn])
    pad = 0.05 * max(float(np.ptp(xs)), float(np.ptp(zs)), 1e-3)
    axis.plot(
        [item[2][0] for item in visual],
        [item[2][2] for item in visual],
        color=_VO,
        lw=1.5,
        label="RGB-D",
    )
    if not zoom:
        axis.plot(
            [item[2][0] for item in inertial],
            [item[2][2] for item in inertial],
            color=_IMU_ESTIMATE,
            lw=1.5,
            label="IMU aligned to SIFT RGB-D",
        )
    start_xyz = _aligned_xyz(visual, start)
    last_points = [_aligned_xyz(visual, last)]
    if not zoom:
        last_points.append(_aligned_xyz(inertial, last))
    axis.scatter([start_xyz[0]], [start_xyz[2]], c=_START, s=36, zorder=3, label=f"start {start}")
    axis.scatter(
        [item[0] for item in last_points],
        [item[2] for item in last_points],
        c=_END,
        s=36,
        zorder=3,
        label=f"last {last}",
    )
    axis.set_xlim(float(xs.min()) - pad, float(xs.max()) + pad)
    axis.set_ylim(float(zs.min()) - pad, float(zs.max()) + pad)
    axis.set_aspect("equal", adjustable="box")
    axis.set_xlabel("x (m)")
    axis.set_ylabel("z (m)")
    axis.set_title("RGB-D" if zoom else "RGB-D and IMU")
    axis.legend(fontsize=7)


def loop_overview(folder: Path, destination: Path, labels: Path | None) -> list[Path]:
    """Two-panel x–z overview from a saved loop result.

    Both paths are read from ``imu_position.csv`` when that table exists.
    A missing IMU position still draws the RGB-D path and states the reason.
    """
    destination.mkdir(parents=True, exist_ok=True)
    revisit_path = labels or (_REPO / "data" / "recording_labels" / "revisits.csv")
    saved = _saved_positions(folder)
    visual, imu, initialization = _split_saved(saved)
    recording = _overview_recording(folder, saved)
    revisits = _revisit_frames(revisit_path, recording)
    reason = ""
    if not imu:
        reason = _imu_missing_reason(folder)
        if not visual:
            visual = _trajectory_positions(folder)
    if len(visual) < 2:
        raise ValueError(f"{folder} has fewer than two RGB-D positions")
    common = _common_start(visual, imu)
    drawn_visual = _from_frame(visual, common) if imu else visual
    drawn_imu = _from_frame(imu, common)
    last = drawn_visual[-1][0]
    footer = _revisit_gap(revisits, visual, imu)
    subtitle = _overview_subtitle(common, initialization, imu)
    output = destination / "trajectory_overview.png"
    _draw_overview(
        output,
        recording,
        subtitle,
        footer,
        drawn_visual,
        drawn_imu,
        revisits,
        last,
        reason,
    )
    print(f"recording: {recording}")
    print(f"common start frame: {common if imu else 'unavailable'}")
    print(f"last frame: {last}")
    print(footer)
    if not imu:
        print(f"IMU position unavailable: {reason}")
    return [output]


def _draw_overview(
    output: Path,
    recording: str,
    subtitle: str,
    footer: str,
    visual: list[tuple[int, np.ndarray]],
    imu: list[tuple[int, np.ndarray]],
    revisits: list[int],
    last: int,
    reason: str,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 6.8))
    fig.suptitle(recording, fontsize=16, y=0.98)
    fig.text(0.5, 0.925, subtitle, ha="center", va="center", fontsize=11)
    if imu:
        _draw_pair(axes[0], visual, imu)
    else:
        _draw_missing(axes[0], reason)
    _draw_vo_detail(axes[1], visual, revisits, last)
    fig.text(0.5, 0.02, footer, ha="center", va="center", fontsize=11)
    fig.tight_layout(rect=(0.0, 0.08, 1.0, 0.90))
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def _draw_pair(
    axis: Axes,
    visual: list[tuple[int, np.ndarray]],
    imu: list[tuple[int, np.ndarray]],
) -> None:
    vo = _stack(visual)
    inertial = _stack(imu)
    axis.plot(vo[:, 0], vo[:, 2], color=_VO, lw=1.6, label="RGB-D VO")
    axis.plot(inertial[:, 0], inertial[:, 2], color=_IMU_ESTIMATE, lw=1.6, label="IMU estimate")
    end = inertial[-1]
    axis.scatter(
        [end[0]],
        [end[2]],
        s=42,
        color=_IMU_ESTIMATE,
        marker="s",
        zorder=4,
        label="IMU end",
    )
    _equal_xz(axis, np.vstack([vo, inertial]))
    axis.set_title("RGB-D VO and IMU estimate")
    axis.legend(fontsize=8)


def _draw_vo_detail(
    axis: Axes,
    visual: list[tuple[int, np.ndarray]],
    revisits: list[int],
    last: int,
) -> None:
    points = _stack(visual)
    axis.plot(points[:, 0], points[:, 2], color=_VO, lw=1.6, label="RGB-D VO")
    start_frame, start = visual[0]
    _mark(axis, start, _START, f"Common start, frame {start_frame}")
    for frame in revisits:
        point = _point_at(visual, frame)
        if point is not None:
            _mark(axis, point, _REVISIT, f"Labeled revisit, frame {frame}")
    end = _point_at(visual, last)
    if end is not None:
        _mark(axis, end, _END, f"Last frame {last}")
    _equal_xz(axis, points)
    axis.set_title("RGB-D VO")
    axis.legend(fontsize=8)


def _draw_missing(axis: Axes, reason: str) -> None:
    axis.set_title("IMU position unavailable")
    axis.set_axis_off()
    wrapped = "\n".join(textwrap.wrap(reason, width=46)) or "IMU position unavailable."
    axis.text(0.5, 0.5, wrapped, ha="center", va="center", fontsize=10, transform=axis.transAxes)


def _equal_xz(axis: Axes, points: np.ndarray) -> None:
    x_min, x_max, z_min, z_max = _padded_limits(points)
    axis.set_xlim(x_min, x_max)
    axis.set_ylim(z_min, z_max)
    axis.set_aspect("equal", adjustable="box")
    axis.set_xlabel("x (m)")
    axis.set_ylabel("z (m)")
    axis.grid(True, color="#e2e8f0")


def _padded_limits(points: np.ndarray) -> tuple[float, float, float, float]:
    x_span = float(points[:, 0].max() - points[:, 0].min())
    z_span = float(points[:, 2].max() - points[:, 2].min())
    pad_x = max(x_span * 0.08, 0.05)
    pad_z = max(z_span * 0.08, 0.05)
    return (
        float(points[:, 0].min()) - pad_x,
        float(points[:, 0].max()) + pad_x,
        float(points[:, 2].min()) - pad_z,
        float(points[:, 2].max()) + pad_z,
    )


def _mark(axis: Axes, point: np.ndarray, color: str, label: str) -> None:
    axis.scatter([point[0]], [point[2]], s=36, color=color, zorder=4, label=label)


def _saved_positions(folder: Path) -> list[dict[str, str]]:
    path = folder / "imu_position.csv"
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _split_saved(
    rows: list[dict[str, str]],
) -> tuple[list[tuple[int, np.ndarray]], list[tuple[int, np.ndarray]], str]:
    visual = _indexed([row for row in rows if row.get("source") == "rgb_d_vo"])
    imu = _indexed([row for row in rows if row.get("source") == "imu"])
    initialization = ""
    for row in rows:
        if row.get("initialization"):
            initialization = row["initialization"]
            break
    return visual, imu, initialization


def _trajectory_positions(folder: Path) -> list[tuple[int, np.ndarray]]:
    path = folder / "trajectory.csv"
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if rows and "mode" in rows[0]:
        selection = str(_settings(folder).get("plotted_selection", "off"))
        rows = [row for row in rows if row.get("mode") == selection]
    return _indexed(rows)


def _indexed(rows: list[dict[str, str]]) -> list[tuple[int, np.ndarray]]:
    points = [(int(row["frame"]), _center(row)) for row in rows if _has_position(row)]
    points.sort(key=lambda item: item[0])
    return points


def _overview_recording(folder: Path, rows: list[dict[str, str]]) -> str:
    for row in rows:
        if row.get("recording"):
            return row["recording"]
    return _recording_name(folder)


def _common_start(visual: list[tuple[int, np.ndarray]], imu: list[tuple[int, np.ndarray]]) -> int:
    if not imu:
        return visual[0][0]
    shared = set(_frames(visual)) & set(_frames(imu))
    if not shared:
        return visual[0][0]
    return min(shared)


def _from_frame(points: list[tuple[int, np.ndarray]], frame: int) -> list[tuple[int, np.ndarray]]:
    return [item for item in points if item[0] >= frame]


def _frames(points: list[tuple[int, np.ndarray]]) -> list[int]:
    return [frame for frame, _point in points]


def _point_at(points: list[tuple[int, np.ndarray]], frame: int) -> np.ndarray | None:
    for index, point in points:
        if index == frame:
            return point
    return None


def _stack(points: list[tuple[int, np.ndarray]]) -> np.ndarray:
    return np.vstack([point for _frame, point in points])


def _revisit_gap(
    revisits: list[int],
    visual: list[tuple[int, np.ndarray]],
    imu: list[tuple[int, np.ndarray]],
) -> str:
    if not revisits:
        return "3D position difference at the labeled revisit: unavailable"
    lines: list[str] = []
    for frame in revisits:
        left = _point_at(visual, frame)
        right = _point_at(imu, frame)
        if left is None or right is None:
            value = "unavailable"
        else:
            value = f"{float(np.linalg.norm(left - right)):.2f} m"
        lines.append(f"3D position difference at labeled revisit frame {frame}: {value}")
    return "    ".join(lines)


def _overview_subtitle(common: int, initialization: str, imu: Sequence[object]) -> str:
    if not imu:
        return "IMU position unavailable"
    return f"Common start frame {common}. {_initialization_phrase(initialization)}"


def _initialization_phrase(initialization: str) -> str:
    if initialization == "assumed_zero_initial_velocity":
        return "IMU initial velocity assumed zero"
    if initialization == "rgbd_initial_velocity":
        return "IMU initial velocity from the first RGB-D frame pair"
    if initialization == "reviewed_stationary":
        return "IMU initial velocity from a reviewed stationary interval"
    if initialization:
        return "IMU initialization " + initialization.replace("_", " ")
    return "IMU initialization unavailable"


def _imu_missing_reason(folder: Path) -> str:
    overlay = folder / "overlay.txt"
    if overlay.is_file():
        text = overlay.read_text(encoding="utf-8").strip()
        if text:
            return text
    if not (folder / "imu_position.csv").is_file():
        return "imu_position.csv is missing, so the IMU position was not drawn."
    return "imu_position.csv has no IMU position rows."


def loop_velocity_comparison(
    first: Path,
    second: Path,
    destination: Path,
    labels: Path | None,
) -> list[Path]:
    """Overview of one RGB-D path and two IMU initializations."""
    left = _saved_positions(first)
    right = _saved_positions(second)
    if not left or not right:
        raise ValueError("Both directories need imu_position.csv with position rows.")
    mode_left = _saved_initialization(left)
    mode_right = _saved_initialization(right)
    if {mode_left, mode_right} != {_ZERO_INIT, _RGBD_INIT}:
        raise ValueError(
            "The comparison needs one assumed_zero_initial_velocity result and one "
            f"rgbd_initial_velocity result. Found {mode_left} and {mode_right}."
        )
    zero_rows = left if mode_left == _ZERO_INIT else right
    rgbd_rows = right if zero_rows is left else left
    zero_folder = first if mode_left == _ZERO_INIT else second
    visual, zero_imu, _zero_mode = _split_saved(zero_rows)
    other_visual, rgbd_imu, _rgbd_mode = _split_saved(rgbd_rows)
    if not _same_positions(visual, other_visual):
        raise ValueError(
            "The two folders do not share one RGB-D trajectory, so they were not drawn together."
        )
    common = _common_many(visual, zero_imu, rgbd_imu)
    drawn_visual = _from_frame(visual, common)
    drawn_zero = _from_frame(zero_imu, common)
    drawn_rgbd = _from_frame(rgbd_imu, common)
    if min(len(drawn_visual), len(drawn_zero), len(drawn_rgbd)) < 2:
        raise ValueError("Each path needs two positions from the common start.")
    recording = _overview_recording(zero_folder, zero_rows)
    revisit_path = labels or (_REPO / "data" / "recording_labels" / "revisits.csv")
    revisits = _revisit_frames(revisit_path, recording)
    last = drawn_visual[-1][0]
    frames: list[int] = []
    for frame in [*revisits, last]:
        if frame not in frames:
            frames.append(frame)
    footer_lines = [
        _comparison_line(frame, drawn_visual, drawn_zero, drawn_rgbd) for frame in frames
    ]
    subtitle = (
        f"Common start frame {common}. "
        "Zero initial velocity and RGB-D initial velocity, in the start camera frame."
    )
    destination.mkdir(parents=True, exist_ok=True)
    output = destination / "trajectory_overview.png"
    _draw_velocity_overview(
        output,
        recording,
        subtitle,
        "\n".join(footer_lines),
        drawn_visual,
        drawn_zero,
        drawn_rgbd,
        revisits,
        last,
    )
    print(f"recording: {recording}")
    print(f"common start frame: {common}")
    print(f"labeled revisit frames: {', '.join(str(frame) for frame in revisits) or 'none'}")
    print(f"last frame: {last}")
    for line in footer_lines:
        print(line)
    sample = next((row for row in rgbd_rows if row.get("initial_vx_m_s")), None)
    if sample is not None:
        print(
            "RGB-D initial velocity "
            f"[{sample.get('initial_vx_m_s')}, {sample.get('initial_vy_m_s')}, "
            f"{sample.get('initial_vz_m_s')}] m/s, "
            f"frames {sample.get('velocity_source_pair')}, "
            f"dt {sample.get('velocity_dt_s')} s."
        )
    return [output]


def _draw_velocity_overview(
    output: Path,
    recording: str,
    subtitle: str,
    footer: str,
    visual: list[tuple[int, np.ndarray]],
    zero_imu: list[tuple[int, np.ndarray]],
    rgbd_imu: list[tuple[int, np.ndarray]],
    revisits: list[int],
    last: int,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 7.4))
    fig.suptitle(recording, fontsize=16, y=0.98)
    fig.text(0.5, 0.935, subtitle, ha="center", va="center", fontsize=10)
    _draw_three(axes[0], visual, zero_imu, rgbd_imu)
    _draw_vo_detail(axes[1], visual, revisits, last)
    fig.text(0.5, 0.012, footer, ha="center", va="bottom", fontsize=8)
    fig.tight_layout(rect=(0.0, 0.14, 1.0, 0.90))
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def _draw_three(
    axis: Axes,
    visual: list[tuple[int, np.ndarray]],
    zero_imu: list[tuple[int, np.ndarray]],
    rgbd_imu: list[tuple[int, np.ndarray]],
) -> None:
    vo = _stack(visual)
    zero = _stack(zero_imu)
    rgbd = _stack(rgbd_imu)
    axis.plot(vo[:, 0], vo[:, 2], color=_VO, lw=1.6, label="RGB-D VO")
    axis.plot(zero[:, 0], zero[:, 2], color=_IMU_ZERO, lw=1.6, label="IMU (zero initial velocity)")
    axis.plot(
        rgbd[:, 0],
        rgbd[:, 2],
        color=_IMU_ESTIMATE,
        lw=1.6,
        label="IMU (RGB-D initial velocity)",
    )
    axis.scatter(
        [zero[-1, 0]],
        [zero[-1, 2]],
        s=36,
        color=_IMU_ZERO,
        marker="s",
        zorder=4,
        label="Zero IMU end",
    )
    axis.scatter(
        [rgbd[-1, 0]],
        [rgbd[-1, 2]],
        s=36,
        color=_IMU_ESTIMATE,
        marker="s",
        zorder=4,
        label="RGB-D IMU end",
    )
    _equal_xz(axis, np.vstack([vo, zero, rgbd]))
    axis.set_title("RGB-D VO and IMU estimates")
    axis.legend(fontsize=7)


def _saved_initialization(rows: list[dict[str, str]]) -> str:
    for row in rows:
        if row.get("source") == "imu" and row.get("initialization"):
            return row["initialization"]
    return ""


def _same_positions(
    left: list[tuple[int, np.ndarray]],
    right: list[tuple[int, np.ndarray]],
) -> bool:
    if [frame for frame, _point in left] != [frame for frame, _point in right]:
        return False
    if not left:
        return False
    return bool(
        np.allclose(
            np.vstack([point for _frame, point in left]),
            np.vstack([point for _frame, point in right]),
            rtol=0.0,
            atol=1e-6,
        )
    )


def _common_many(*paths: list[tuple[int, np.ndarray]]) -> int:
    shared = set(_frames(paths[0]))
    for path in paths[1:]:
        shared &= set(_frames(path))
    if not shared:
        return paths[0][0][0]
    return min(shared)


def _comparison_line(
    frame: int,
    visual: list[tuple[int, np.ndarray]],
    zero_imu: list[tuple[int, np.ndarray]],
    rgbd_imu: list[tuple[int, np.ndarray]],
) -> str:
    return (
        f"Frame {frame} from the common start: "
        f"RGB-D {_from_start(visual, frame)}, "
        f"zero IMU {_from_start(zero_imu, frame)}, "
        f"RGB-D IMU {_from_start(rgbd_imu, frame)}. "
        f"Same-frame 3D distance to RGB-D: "
        f"zero IMU {_between(visual, zero_imu, frame)}, "
        f"RGB-D IMU {_between(visual, rgbd_imu, frame)}."
    )


def _from_start(points: list[tuple[int, np.ndarray]], frame: int) -> str:
    point = _point_at(points, frame)
    if not points or point is None:
        return "unavailable"
    return f"{float(np.linalg.norm(point - points[0][1])):.2f} m"


def _between(
    left: list[tuple[int, np.ndarray]],
    right: list[tuple[int, np.ndarray]],
    frame: int,
) -> str:
    start = _point_at(left, frame)
    other = _point_at(right, frame)
    if start is None or other is None:
        return "unavailable"
    return f"{float(np.linalg.norm(start - other)):.2f} m"


if __name__ == "__main__":
    raise SystemExit(main())
