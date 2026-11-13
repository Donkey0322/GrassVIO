"""Redraw a loop or wind trajectory from saved tables.

Reads trajectory CSV, optional IMU position rows, and the label tables.
Does not extract, match, estimate a pose, or integrate.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

_SRC = Path(__file__).resolve().parents[1] / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from features.loop_vo import (  # noqa: E402
    PlotMark,
    PlotSeries,
    TimeSeries,
    TrajectoryNode,
    write_orientation_plot,
    write_series_plot,
    write_trajectory_plot,
)
from features.vo import rotation_angle_deg  # noqa: E402

_REPO = Path(__file__).resolve().parents[1]
_WIND = "#c2410c"
_STILL = "#0f766e"
_IMU = "#334155"
_START = "#15803d"
_REVISIT = "#0369a1"
_END = "#b91c1c"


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
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    folders = _folders(args.input)
    if not folders:
        print(f"error: no trajectory.csv under {args.input}", file=sys.stderr)
        return 1
    for folder in folders:
        destination = folder if args.out is None else args.out / folder.name
        try:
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


if __name__ == "__main__":
    raise SystemExit(main())
