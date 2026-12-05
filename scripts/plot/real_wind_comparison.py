# Third-party stubs type Matplotlib values as Unknown.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false
"""Redraw the real-wind three-trajectory comparison from saved tables."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from channels.camera_world import DEFAULT_GRASS_HEIGHT_M
from extract.repo import repo_root
from scripts.plot.display_labels import require_public
from scripts.plot.recorded_frames import add_frame_options, convert_comparison
from scripts.plot.trajectory_frames import consecutive_chunks, require_world_output

_REPO = repo_root()
COLOR_UNFILTERED = "#ea580c"
COLOR_FILTERED = "#16a34a"
COLOR_IMU = "#2563eb"
SERIES = (
    ("unfiltered", "RGB-D VO (unfiltered)", COLOR_UNFILTERED),
    ("filtered", "RGB-D VO (reliability filtered)", COLOR_FILTERED),
    ("imu", "IMU (RGB-D fitted)", COLOR_IMU),
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Plot unfiltered, reliability-filtered, and fitted-IMU trajectories."
    )
    parser.add_argument("--input", type=Path, required=True, help="Analysis run directory.")
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Figure directory. Default mirrors the analysis path under out/plots/...",
    )
    add_frame_options(parser)
    parser.set_defaults(allow_fitted_gravity=True)
    args = parser.parse_args(argv)
    require_world_output(parser, args, argv)
    source = args.input.resolve()
    if not (source / "trajectory.csv").is_file():
        print(f"error: {source} has no trajectory.csv", file=sys.stderr)
        return 1
    destination = args.out.resolve() if args.out is not None else _default_plot_dir(source)
    try:
        written = plot_run(
            source,
            destination,
            ground_world=args.frame == "grassvio-world",
            image_root=args.image_root,
            grass_depth_m=args.grass_depth_m,
            grass_height_m=args.grass_height_m,
            allow_fitted_gravity=args.allow_fitted_gravity,
        )
    except (OSError, ValueError, KeyError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    for path in written:
        print(path)
    return 0


def _default_plot_dir(source: Path) -> Path:
    marker = Path("out/analysis/visual_inertial/real_wind_comparison")
    try:
        relative = source.relative_to(_REPO / marker)
    except ValueError:
        return source / "plots"
    return _REPO / "out" / "plots" / "visual_inertial" / "real_wind_comparison" / relative


def plot_run(
    source: Path,
    destination: Path,
    *,
    ground_world: bool = True,
    image_root: Path | None = None,
    grass_depth_m: float | None = None,
    grass_height_m: float = DEFAULT_GRASS_HEIGHT_M,
    allow_fitted_gravity: bool = True,
) -> list[Path]:
    destination.mkdir(parents=True, exist_ok=True)
    rows = _read_csv(source / "trajectory.csv")
    diagnostics = _read_csv(source / "diagnostics.csv")
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    world = json.loads((source / "world_frame.json").read_text(encoding="utf-8"))
    segments = _wind_segments(manifest)
    if world.get("format") == "grassvio-world-frame-v1":
        from scripts.analysis.trajectory_world import published_kind

        if not published_kind(source, rows):
            raise ValueError(f"{source}: canonical world metadata without a world trajectory table")
    elif ground_world:
        if source.resolve() == destination.resolve():
            raise ValueError("world plots require a destination outside the source directory")
        rows = convert_comparison(
            rows,
            source,
            destination,
            manifest,
            world,
            dual=False,
            image_root=image_root,
            grass_depth_m=grass_depth_m,
            grass_height_m=grass_height_m,
            allow_fitted_gravity=allow_fitted_gravity,
            wind_segments=tuple(segments),
        )
    camera = not ground_world and world.get("frame") != "gravity"
    untransported = (
        not ground_world
        and world.get("gravity_source") == "rgbd_fitted_imu"
        and world.get("gravity_transported_to_anchor") is not True
    )
    frame_label = (
        "GrassVIO world frame"
        if ground_world
        else "Reference-camera frame"
        if camera
        else "Camera-origin frame with start-pose gravity"
        if untransported
        else "Gravity-aligned camera-origin frame"
    )
    grouped = {
        name: [row for row in rows if row["source"] == name] for name, _label, _color in SERIES
    }
    for name, _label, _color in SERIES:
        if not grouped[name]:
            raise ValueError(f"{source} is missing trajectory rows for {name}")
    note = (
        "IMU is fitted offline to unfiltered SIFT RGB-D; "
        "agreement is not independent accuracy validation."
    )
    written: list[Path] = []
    written.extend(
        _plot_full(
            grouped,
            world,
            manifest,
            destination / "trajectory_full",
            segments,
            frame_label,
            camera,
        )
    )
    if segments:
        written.extend(
            _plot_wind(
                grouped,
                destination / "trajectory_wind",
                segments,
                frame_label,
                camera,
            )
        )
    written.extend(
        _plot_diagnostics(
            diagnostics,
            destination / "diagnostics_selection",
            segments,
        )
    )
    wind_line = (
        "No wind segment was specified."
        if not segments
        else "Wind segment: " + ", ".join(f"{start}..{end}" for start, end in segments) + "."
    )
    (destination / "README.md").write_text(
        "\n".join(
            [
                f"# Real-wind trajectories for `{manifest['recording']}`",
                "",
                f"- frame: {frame_label} ({world.get('gravity_source')})",
                f"- depends_on_rgbd: {world.get('depends_on_rgbd')}",
                f"- common support: {world.get('common_support_frames', ['?'])[0]}"
                f"..{world.get('common_support_frames', ['?'])[-1]}",
                f"- last frames: {world.get('last_frames')}",
                f"- {wind_line}",
                "",
                note,
                "",
            ]
        ),
        encoding="utf-8",
    )
    (destination / "plot_manifest.json").write_text(
        json.dumps(
            {
                "source": str(source),
                "recording": manifest.get("recording"),
                "internal_run_id": manifest.get("run_id"),
                "internal_operating_method": manifest.get("operating_method"),
                "wind_segments": segments,
                "frame": frame_label,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return written


def _plot_full(
    grouped: dict[str, list[dict[str, str]]],
    world: dict[str, Any],
    manifest: dict[str, Any],
    stem: Path,
    segments: list[tuple[int, int]],
    frame_label: str = "Gravity-aligned camera-origin frame",
    camera: bool = False,
) -> list[Path]:
    figure, axes = plt.subplots(1, 2, figsize=(12.4, 5.8))
    last_frames = dict(world.get("last_frames") or {})
    common = list(world.get("common_support_frames") or [])
    ends: dict[str, list[tuple[np.ndarray, str]]] = {}
    for name, label, color in SERIES:
        rows = _ordered(grouped[name])
        points = _xyz(rows)
        wind_mask = np.array(
            [row["in_wind_segment"].lower() == "true" for row in rows],
            dtype=bool,
        )
        _trace(axes, points, rows, color, label, wind_mask=wind_mask)
        end_frame = str(last_frames.get(name, rows[-1]["frame"]))
        ends.setdefault(end_frame, []).append((points[-1], color))
    for end_frame, points in ends.items():
        end, color = points[0]
        axes[0].annotate(
            f"f{end_frame}",
            (float(end[0]), float(end[1])),
            textcoords="offset points",
            xytext=(4, 4),
            fontsize=7,
            color=color if len(points) == 1 else "#111827",
        )
    _decorate(axes[0], "X (m)", "Y (m)", "Reference-camera XY" if camera else "Top view (XY)")
    _decorate(axes[1], "X (m)", "Z (m)", "Reference-camera XZ" if camera else "Side view (XZ)")
    support = (
        f"common support f{common[0]}..f{common[-1]}" if common else "common support unavailable"
    )
    figure.suptitle(
        f"{manifest.get('recording')} · {frame_label}\n{support}",
        y=0.99,
        fontsize=11,
    )
    extra = None
    if segments:
        span = ", ".join(f"{start}–{end}" for start, end in segments)
        extra = (
            Line2D([0], [0], color="#111827", linewidth=2.8),
            f"Wind segment, frames {span}",
        )
    _legend(figure, axes[0], extra, anchor_y=0.845)
    figure.tight_layout(rect=(0.02, 0.07, 0.99, 0.80))
    return _save(figure, stem)


def _plot_wind(
    grouped: dict[str, list[dict[str, str]]],
    stem: Path,
    segments: list[tuple[int, int]],
    frame_label: str = "Gravity-aligned camera-origin frame",
    camera: bool = False,
) -> list[Path]:
    figure, axes = plt.subplots(1, 2, figsize=(12.4, 5.8))
    wind_rows = {
        name: [
            row
            for row in _ordered(grouped[name])
            if _frame_in_segments(int(row["frame"]), segments)
        ]
        for name, _, _ in SERIES
    }
    shared = set.intersection(
        *(
            {(int(row["frame"]), int(row.get("timestamp_ns") or 0)) for row in rows}
            for rows in wind_rows.values()
        )
    )
    if not shared:
        raise ValueError("no common frame in the specified wind segment")
    first = min(shared)
    for name, label, color in SERIES:
        rows = wind_rows[name]
        anchor = next(
            row for row in rows if (int(row["frame"]), int(row.get("timestamp_ns") or 0)) == first
        )
        points = _xyz(rows) - _xyz([anchor])[0]
        _trace(axes, points, rows, color, label, wind_mask=None, linewidth=2.0)
    _decorate(axes[0], "ΔX (m)", "ΔY (m)", "Reference-camera XY" if camera else "Top view (XY)")
    _decorate(axes[1], "ΔX (m)", "ΔZ (m)", "Reference-camera XZ" if camera else "Side view (XZ)")
    span = ", ".join(f"{start}–{end}" for start, end in segments)
    figure.suptitle(f"Wind segment f{span} · {frame_label}", y=0.98)
    _legend(figure, axes[0])
    figure.tight_layout(rect=(0.02, 0.07, 0.99, 0.90))
    return _save(figure, stem)


def _plot_diagnostics(
    rows: list[dict[str, str]], stem: Path, segments: list[tuple[int, int]]
) -> list[Path]:
    if not rows:
        raise ValueError("diagnostics.csv is empty")
    frames = np.array([int(row["frame_a"]) for row in rows], dtype=np.int64)
    span = ", ".join(f"{start}..{end}" for start, end in segments)
    requested = np.array([float(row["requested_kept_fraction"]) for row in rows])
    used = np.array([float(row["used_kept_fraction"]) for row in rows])
    valid = np.array([float(row["requested_valid_count"]) for row in rows])
    coverage = np.array([float(row["requested_coverage"]) for row in rows])
    branches = [row["branch"] for row in rows]
    figure, axes = plt.subplots(3, 1, figsize=(11.5, 8.5), sharex=True)
    for axis in axes:
        for start, end in segments:
            axis.axvspan(start, end, color="#fde68a", alpha=0.35, label=f"wind {span}")
    axes[0].plot(frames, requested, color=COLOR_FILTERED, label="requested keep fraction")
    axes[0].plot(frames, used, color=COLOR_IMU, linestyle="--", label="used keep fraction")
    axes[0].set_ylabel("keep fraction")
    axes[0].set_ylim(-0.05, 1.05)
    axes[0].legend(loc="lower right", fontsize=8, frameon=False)
    axes[1].plot(frames, valid, color="#7c3aed", label="requested valid depth")
    axes[1].plot(frames, coverage, color="#0f766e", label="requested coverage cells")
    axes[1].axhline(20, color="#7c3aed", linestyle=":", linewidth=1)
    axes[1].axhline(6, color="#0f766e", linestyle=":", linewidth=1)
    axes[1].set_ylabel("counts")
    axes[1].legend(loc="upper right", fontsize=8, frameon=False)
    branch_code = np.array(
        [{"keep": 2, "fallback": 1, "failed": 0}.get(name, -1) for name in branches],
        dtype=float,
    )
    axes[2].step(frames, branch_code, where="mid", color="#111827")
    axes[2].set_yticks([0, 1, 2], ["failed", "fallback", "keep"])
    axes[2].set_ylabel("branch")
    axes[2].set_xlabel("source frame")
    handles = [
        Patch(
            facecolor="#fde68a",
            alpha=0.35,
            label=f"reviewed wind {span}" if segments else "no wind segment",
        ),
        Line2D([0], [0], color="#111827", label="guard branch"),
    ]
    axes[2].legend(handles=handles, loc="upper right", fontsize=8, frameon=False)
    figure.suptitle("Reliability selection and guard diagnostics", y=0.98)
    figure.tight_layout(rect=(0, 0.02, 1, 0.96))
    return _save(figure, stem)


def _trace(
    axes: list[Axes] | np.ndarray,
    points: np.ndarray,
    rows: list[dict[str, str]],
    color: str,
    label: str,
    *,
    wind_mask: np.ndarray | None,
    linewidth: float = 1.6,
) -> None:
    frames = np.array([int(row["frame"]) for row in rows])
    if wind_mask is not None and np.any(wind_mask) and len(frames) > 1:
        layers = [
            (consecutive_chunks(frames, ~wind_mask), 1.3),
            (consecutive_chunks(frames, wind_mask), 2.8),
        ]
    else:
        layers = [(consecutive_chunks(frames), linewidth)]
    segments = [(chunk, width) for chunks, width in layers for chunk in chunks]
    for axis, north in ((axes[0], 1), (axes[1], 2)):
        for index, (chunk, width) in enumerate(segments):
            axis.plot(
                points[chunk, 0],
                points[chunk, north],
                "-",
                color=color,
                linewidth=width,
                label=label if index == 0 else None,
            )
        _mark(axis, points[0, 0], points[0, north], points[-1, 0], points[-1, north], color)


def _mark(
    axis: Axes,
    start_x: float,
    start_y: float,
    end_x: float,
    end_y: float,
    color: str,
) -> None:
    axis.scatter(
        [start_x],
        [start_y],
        s=36,
        marker="o",
        facecolors=color,
        edgecolors=color,
        zorder=5,
    )
    axis.scatter(
        [end_x],
        [end_y],
        s=42,
        marker="X",
        facecolors=color,
        edgecolors=color,
        zorder=5,
    )


def _decorate(axis: Axes, xlabel: str, ylabel: str, title: str) -> None:
    axis.set_xlabel(xlabel)
    axis.set_ylabel(ylabel)
    axis.set_title(title)
    axis.set_aspect("equal", adjustable="box")
    axis.grid(True, linewidth=0.4, alpha=0.4)


def _legend(
    figure: Figure,
    axis: Axes,
    extra: tuple[Line2D, str] | None = None,
    anchor_y: float = 0.90,
) -> None:
    handles, labels = axis.get_legend_handles_labels()
    # Deduplicate labels while preserving order.
    seen: set[str] = set()
    unique_handles: list[Any] = []
    unique_labels: list[str] = []
    for handle, label in zip(handles, labels, strict=False):
        text = str(label)
        if text in seen:
            continue
        seen.add(text)
        unique_handles.append(handle)
        unique_labels.append(text)
    if extra is not None:
        unique_handles.append(extra[0])
        unique_labels.append(extra[1])
    figure.legend(
        unique_handles,
        unique_labels,
        loc="lower center",
        ncol=4,
        fontsize=8,
        frameon=False,
        bbox_to_anchor=(0.5, anchor_y),
    )


def _ordered(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    return sorted(rows, key=lambda row: int(row["frame"]))


def _xyz(rows: list[dict[str, str]]) -> np.ndarray:
    return np.array(
        [
            [float(row["world_x_m"]), float(row["world_y_m"]), float(row["world_z_m"])]
            for row in rows
        ],
        dtype=np.float64,
    )


def _wind_segments(manifest: dict[str, Any]) -> list[tuple[int, int]]:
    raw = manifest.get("wind_segments", manifest.get("wind_segment_frames"))
    if not isinstance(raw, list) or not raw:
        return []
    first = raw[0]
    if isinstance(first, list):
        segments: list[tuple[int, int]] = []
        for item in raw:
            if not isinstance(item, list) or len(item) != 2:
                raise ValueError(f"wind segments in the manifest are not START,END pairs: {raw}")
            segments.append((_segment_bound(item[0]), _segment_bound(item[1])))
        return segments
    if len(raw) == 2:
        return [(_segment_bound(raw[0]), _segment_bound(raw[1]))]
    raise ValueError(f"wind segments in the manifest are not START,END pairs: {raw}")


def _segment_bound(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int | float | str):
        raise ValueError(f"wind segment bound is not an integer: {value!r}")
    return int(value)


def _frame_in_segments(frame: int, segments: list[tuple[int, int]]) -> bool:
    return any(start <= frame <= end for start, end in segments)


def _save(figure: Figure, stem: Path) -> list[Path]:
    stem.parent.mkdir(parents=True, exist_ok=True)
    require_public(figure)
    figure.savefig(stem.with_suffix(".png"), dpi=160)
    figure.savefig(stem.with_suffix(".pdf"))
    plt.close(figure)
    return [stem.with_suffix(".png"), stem.with_suffix(".pdf")]


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


if __name__ == "__main__":
    raise SystemExit(main())
