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
from dataclasses import replace
from pathlib import Path

import matplotlib

from extract.repo import repo_root

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes

from channels.geometry import rotation_angle_deg  # noqa: E402
from channels.rgbd.trajectory.drawing import (  # noqa: E402
    SpatialFrame,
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
from scripts.analysis.trajectory_world import (
    RECORDED_FORMAT,
    SIMULATION_FORMAT,
    WORLD_ROTATION_COLUMNS,
    published_kind,
    spatial_frame,
)
from scripts.plot.legacy_frames import convert_reference_camera  # noqa: E402
from scripts.plot.trajectory_frames import WORLD_COLUMNS, require_world_output

_REPO = repo_root()
_WIND = "#c2410c"
_STILL = "#0f766e"
_IMU = "#334155"
_START = "#15803d"
_REVISIT = "#0369a1"
_END = "#b91c1c"
_VO = "#1d4ed8"
_IMU_ESTIMATE = "#ea580c"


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
    parser.add_argument("--frame", choices=("grassvio-world", "simulation-world"))
    parser.add_argument(
        "--world-frame", type=Path, help="Verified GrassVIO v1 metadata for this recording"
    )
    supplied = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(supplied)
    require_world_output(parser, args, supplied)
    world_frame: Path | None = args.world_frame
    if args.aligned_overview:
        if args.loop_overview:
            print("error: --aligned-overview is separate from --loop-overview.", file=sys.stderr)
            return 1
        destination = args.out or args.input
        try:
            written = aligned_overview(
                args.input,
                destination,
                world_frame=world_frame,
                require_world=True,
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
                written = loop_overview(
                    folder,
                    destination,
                    args.labels,
                    world_frame=world_frame,
                    require_world=True,
                )
            else:
                written = redraw(
                    folder,
                    destination,
                    args.labels,
                    world_frame=world_frame,
                    require_world=True,
                )
        except (OSError, ValueError, KeyError) as exc:
            print(f"error: {folder}: {exc}", file=sys.stderr)
            return 1
        for path in written:
            print(f"wrote {path}")
    return 0


def redraw(
    folder: Path,
    destination: Path,
    labels: Path | None,
    *,
    world_frame: Path | None = None,
    require_world: bool = True,
) -> list[Path]:
    table = folder / "trajectory.csv"
    with table.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"{table} is empty")
    kind = published_kind(folder, rows)
    if require_world and kind is None and world_frame is None:
        raise ValueError(f"{table}: legacy poses need a verified --world-frame or migration")
    destination.mkdir(parents=True, exist_ok=True)
    if kind is None and world_frame is not None and folder.resolve() == destination.resolve():
        raise ValueError("world plots require a destination outside the source directory")
    if "mode" in rows[0]:
        return _wind(folder, rows, destination, labels, world_frame=world_frame)
    return _loop(folder, rows, destination, labels, world_frame=world_frame)


def _folders(path: Path) -> list[Path]:
    if (path / "trajectory.csv").is_file():
        return [path]
    if path.is_file() and path.name == "trajectory.csv":
        return [path.parent]
    return sorted(item.parent for item in path.glob("*/trajectory.csv"))


def _loop(
    folder: Path,
    rows: list[dict[str, str]],
    destination: Path,
    labels: Path | None,
    *,
    world_frame: Path | None = None,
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
    kind = published_kind(folder, rows)
    if imu_rows:
        if published_kind(folder, imu_rows) != kind:
            raise ValueError(f"{folder}: RGB-D and IMU positions use different coordinate frames")
        positions = np.vstack([_center(row) for row in imu_rows])
        extra.append(
            PlotSeries(
                "IMU position",
                _IMU,
                positions,
                tuple(
                    int(right["frame"]) != int(left["frame"]) + 1
                    for left, right in zip(imu_rows, imu_rows[1:], strict=False)
                ),
            )
        )
        title = f"{recording}: IMU position and RGB-D VO"
    else:
        title += "; IMU position unavailable"
    breaks = tuple(
        nodes[index + 1].index - nodes[index].index > 1 for index in range(len(nodes) - 1)
    )
    spatial = destination / "trajectory_marked.svg"
    frame = spatial_frame(kind) if kind else SpatialFrame.REFERENCE_CAMERA
    plotted_nodes = nodes
    if kind is None and world_frame is not None:
        if imu_rows:
            raise ValueError(f"{folder}: IMU overlay lacks a verified shared source pose")
        plotted = convert_reference_camera(
            world_frame,
            folder / "trajectory.csv",
            destination,
            recording,
            {"RGB-D VO": [(node.index, node.timestamp_ns, node.position) for node in nodes]},
            {node.index: node.rotation.T for node in nodes},
        )
        plotted_nodes = [
            replace(node, position=position)
            for node, (_, _, position) in zip(nodes, plotted["RGB-D VO"], strict=True)
        ]
        frame = SpatialFrame.GRASSVIO_WORLD
        title = f"{recording} · RGB-D VO · GrassVIO world frame"
    write_trajectory_plot(spatial, plotted_nodes, breaks, title, marks, extra, frame=frame)
    orientation = destination / "orientation.svg"
    _orientation(nodes, rows, destination, orientation, "RGB-D rotation", ())
    return [spatial, orientation]


def _wind(
    folder: Path,
    rows: list[dict[str, str]],
    destination: Path,
    labels: Path | None,
    *,
    world_frame: Path | None = None,
) -> list[Path]:
    settings = _settings(folder)
    selection = str(settings.get("plotted_selection", "off"))
    visual = [row for row in rows if row.get("mode") == selection and _has_position(row)]
    if len(visual) < 2:
        raise ValueError(f"{folder} has no positioned rows for selection {selection}")
    recording = visual[0].get("recording") or _recording_name(folder)
    segment_path = labels or (_REPO / "data" / "recording_labels" / "segments.csv")
    clips = _wind_clips(segment_path, recording)
    imu = [row for row in rows if row.get("mode") == "imu" and _has_position(row)]
    imu_rotation = [row for row in rows if row.get("mode") == "imu" and _has_rotation(row)]
    plotted_visual, plotted_imu = visual, imu
    kind = published_kind(folder, rows)
    frame = spatial_frame(kind) if kind else SpatialFrame.REFERENCE_CAMERA
    if kind is None and world_frame is not None:
        first = visual[0]
        series = {"RGB-D VO": _positions_with_stamps(visual)}
        if imu:
            series["IMU"] = _positions_with_stamps(imu)
        if (
            settings.get("recording") != recording
            or str(settings.get("start_frame")) != first["frame"]
            or not _has_rotation(first)
            or not np.allclose(_rotation(first), np.eye(3), atol=1e-8)
            or any(
                points[0][0] != int(first["frame"]) or not np.allclose(points[0][2], 0, atol=1e-8)
                for points in series.values()
            )
        ):
            raise ValueError(f"{folder}: saved wind paths do not verify a common start camera")
        converted = convert_reference_camera(
            world_frame,
            folder / "trajectory.csv",
            destination,
            recording,
            series,
            {int(row["frame"]): _rotation(row).T for row in visual if _has_rotation(row)},
        )
        plotted_visual = _world_rows(visual, converted["RGB-D VO"])
        if imu:
            plotted_imu = _world_rows(imu, converted["IMU"])
        frame = SpatialFrame.GRASSVIO_WORLD
    portions = _wind_series(plotted_visual, clips)
    origin = _center(plotted_visual[0])
    end = _center(plotted_visual[-1])
    spatial = destination / "trajectory_portions.svg"
    title = f"{recording} · RGB-D VO by wind segment"
    write_series_plot(
        spatial,
        portions,
        title,
        origin=origin,
        end=end,
        end_label=f"frame {visual[-1]['frame']}",
        frame=frame,
    )
    written = [spatial]
    if imu:
        comparison = destination / "trajectory_comparison.svg"
        overlay = [_position_series("IMU position", _IMU, plotted_imu), *portions]
        write_series_plot(
            comparison,
            overlay,
            f"{recording} · IMU position and RGB-D VO",
            origin=origin,
            end=end,
            end_label=f"frame {visual[-1]['frame']}",
            frame=frame,
        )
        written.append(comparison)
    orientation = destination / "orientation.svg"
    _wind_orientation(visual, imu_rotation, clips, orientation)
    written.append(orientation)
    return written


def _node(row: dict[str, str]) -> TrajectoryNode:
    rotation = _rotation(row)
    position = _center(row)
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
    if WORLD_ROTATION_COLUMNS[0] in row:
        return np.array([float(row[k]) for k in WORLD_ROTATION_COLUMNS]).reshape(3, 3).T
    values = [float(row[f"r{r}{c}"]) for r in range(3) for c in range(3)]
    return np.array(values, dtype=np.float64).reshape(3, 3)


def _has_rotation(row: dict[str, str]) -> bool:
    try:
        _rotation(row)
    except (KeyError, ValueError):
        return False
    return True


def _has_position(row: dict[str, str]) -> bool:
    try:
        return bool(np.all(np.isfinite(_center(row))))
    except (KeyError, ValueError):
        return False


def _center(row: dict[str, str]) -> np.ndarray:
    cols = WORLD_COLUMNS if WORLD_COLUMNS[0] in row else ("x_m", "y_m", "z_m")
    return np.array([float(row[name]) for name in cols], dtype=np.float64)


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


def _positions_with_stamps(rows: list[dict[str, str]]) -> list[tuple[int, int, np.ndarray]]:
    return [(int(row["frame"]), int(row["timestamp_ns"]), _center(row)) for row in rows]


def _world_rows(
    rows: list[dict[str, str]], converted: list[tuple[int, int, np.ndarray]]
) -> list[dict[str, str]]:
    return [
        {**row, **dict(zip(("x_m", "y_m", "z_m"), map(str, position.tolist()), strict=True))}
        for row, (_, _, position) in zip(rows, converted, strict=True)
    ]


def _position_series(name: str, color: str, rows: list[dict[str, str]]) -> PlotSeries:
    frames = [int(row["frame"]) for row in rows]
    breaks = tuple(right != left + 1 for left, right in zip(frames, frames[1:], strict=False))
    return PlotSeries(name, color, np.vstack([_center(row) for row in rows]), breaks)


def _wind_series(rows: list[dict[str, str]], clips: list[tuple[int, int, str]]) -> list[PlotSeries]:
    grouped: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        label = _label_at(clips, int(row["frame"]))
        if label:
            grouped.setdefault(label, []).append(row)
    series: list[PlotSeries] = []
    for label, color, title in (
        ("visible_wind", _WIND, "RGB-D VO — Visible wind"),
        ("no_visible_wind", _STILL, "RGB-D VO — No visible wind"),
    ):
        chosen = grouped.get(label)
        if chosen:
            series.append(_position_series(title, color, chosen))
    return series or [_position_series("RGB-D VO", "#1d4ed8", rows)]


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


def aligned_overview(
    folder: Path,
    destination: Path,
    *,
    world_frame: Path | None = None,
    require_world: bool = True,
) -> list[Path]:
    """Equal-scale RGB-D and IMU paths, plus a zoomed RGB-D panel.

    Both series come from ``aligned_centers.csv``. Only the start and the last
    common frame are marked.
    """
    path = _aligned_csv(folder)
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    kind = published_kind(path.parent, rows)
    if require_world and kind is None and world_frame is None:
        raise ValueError(f"{path}: reference-camera comparison needs a verified migration")
    visual = _aligned_series(rows, "rgbd")
    inertial = _aligned_series(rows, "imu")
    if len(visual) < 2 or len(inertial) < 2:
        raise ValueError(f"{path} needs both an RGB-D path and an IMU path")
    common_frames = {item[0] for item in visual} & {item[0] for item in inertial}
    start = min(common_frames)
    last = max(common_frames)
    visual = [item for item in visual if start <= item[0] <= last]
    inertial = [item for item in inertial if start <= item[0] <= last]
    coordinate = rows[0].get("coordinate_frame", "")
    recording = path.parent.name
    visual_last = _aligned_xyz(visual, last)
    imu_last = _aligned_xyz(inertial, last)
    visual_m = float(np.linalg.norm(visual_last - _aligned_xyz(visual, start)))
    imu_m = float(np.linalg.norm(imu_last - _aligned_xyz(inertial, start)))
    gap_m = float(np.linalg.norm(visual_last - imu_last))
    footer = (
        f"Last frame {last} from the start: RGB-D {visual_m:.4f} m, "
        f"IMU {imu_m:.4f} m. Distance between the trajectories at the last frame: {gap_m:.4f} m."
    )
    destination.mkdir(parents=True, exist_ok=True)
    output = destination / "trajectory_aligned.png"
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2))
    if kind == RECORDED_FORMAT:
        frame_label = "GrassVIO world frame · XZ"
        frame_sentence = "coordinate frame: GrassVIO world"
    elif kind == SIMULATION_FORMAT:
        frame_label = "Simulation world frame · XZ"
        frame_sentence = "coordinate frame: simulation world"
    else:
        frame_label = f"Reference-camera XZ · f{coordinate}"
        frame_sentence = f"coordinate frame: camera of frame {coordinate}"
    if kind is None and world_frame is not None:
        if path.parent.resolve() == destination.resolve():
            raise ValueError("world plots require a destination outside the source directory")
        if len({row["coordinate_frame"] for row in rows}) != 1:
            raise ValueError(f"{path}: rows do not share one reference camera")
        converted = convert_reference_camera(
            world_frame,
            path,
            destination,
            recording,
            {"RGB-D": visual, "IMU": inertial},
            {int(coordinate): np.eye(3)},
        )
        visual, inertial = converted["RGB-D"], converted["IMU"]
        frame_label = "GrassVIO world frame · XZ"
        frame_sentence = "coordinate frame: GrassVIO world"
    _draw_aligned(axes[0], visual, inertial, start, last, zoom=False)
    _draw_aligned(axes[1], visual, inertial, start, last, zoom=True)
    fig.suptitle(
        f"{recording} · {frame_label}",
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0.0, 1, 0.90))
    fig.savefig(output, dpi=160)
    plt.close(fig)
    print(f"recording: {recording}")
    print(frame_sentence)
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
            _center(row),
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


def loop_overview(
    folder: Path,
    destination: Path,
    labels: Path | None,
    *,
    world_frame: Path | None = None,
    require_world: bool = True,
) -> list[Path]:
    """Two-panel x–z overview from a saved loop result.

    Both paths are read from ``imu_position.csv`` when that table exists.
    A missing IMU position still draws the RGB-D path and states the reason.
    """
    destination.mkdir(parents=True, exist_ok=True)
    revisit_path = labels or (_REPO / "data" / "recording_labels" / "revisits.csv")
    saved = _saved_positions(folder)
    with (folder / "trajectory.csv").open(newline="") as stream:
        trajectory = list(csv.DictReader(stream))
    kind = published_kind(folder, trajectory)
    if saved and published_kind(folder, saved) != kind:
        raise ValueError(f"{folder}: RGB-D and IMU overview coordinates differ")
    if require_world and kind is None and world_frame is None:
        raise ValueError(f"{folder}: reference-camera overview needs a verified migration")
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
    frame_label = "Reference-camera XZ"
    if kind:
        frame_label = f"{spatial_frame(kind).value[1][0]}"
    elif world_frame is not None:
        if folder.resolve() == destination.resolve():
            raise ValueError("world plots require a destination outside the source directory")
        if imu:
            raise ValueError(f"{folder}: loop overview lacks a verified shared IMU source pose")
        source = folder / "trajectory.csv"
        with source.open(newline="", encoding="utf-8") as handle:
            nodes = {
                int(row["frame"]): _node(row)
                for row in csv.DictReader(handle)
                if _has_position(row) and _has_rotation(row)
            }
        if not all(
            index in nodes and np.allclose(nodes[index].position, point, atol=1e-8, rtol=0)
            for index, point in drawn_visual
        ):
            raise ValueError(f"{source}: the overview positions do not match the saved RGB-D poses")
        converted = convert_reference_camera(
            world_frame,
            source,
            destination,
            recording,
            {
                "RGB-D VO": [
                    (index, nodes[index].timestamp_ns, point) for index, point in drawn_visual
                ]
            },
            {index: node.rotation.T for index, node in nodes.items()},
        )
        drawn_visual = [(index, point) for index, _, point in converted["RGB-D VO"]]
        frame_label = "GrassVIO world frame · Side view (XZ)"
    output = destination / "trajectory_overview.png"
    _draw_overview(
        output,
        recording,
        drawn_visual,
        drawn_imu,
        revisits,
        last,
        reason,
        frame_label=frame_label,
    )
    print(f"recording: {recording}")
    print(subtitle)
    print(f"common start frame: {common if imu else 'unavailable'}")
    print(f"last frame: {last}")
    print(footer)
    if not imu:
        print(f"IMU position unavailable: {reason}")
    return [output]


def _draw_overview(
    output: Path,
    recording: str,
    visual: list[tuple[int, np.ndarray]],
    imu: list[tuple[int, np.ndarray]],
    revisits: list[int],
    last: int,
    reason: str,
    *,
    frame_label: str = "Reference-camera XZ",
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 6.8))
    fig.suptitle(f"{recording} · {frame_label}", fontsize=16, y=0.98)
    if imu:
        _draw_pair(axes[0], visual, imu)
    else:
        _draw_missing(axes[0], reason)
    _draw_vo_detail(axes[1], visual, revisits, last)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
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


if __name__ == "__main__":
    raise SystemExit(main())
