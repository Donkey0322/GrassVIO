# Third-party stubs type Matplotlib and NumPy values as Unknown.
# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false
"""Draw the dual-IMU frame comparison and the shared world trajectories.

The figure reads the normalized tables. It does not estimate motion or refit the IMU.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from channels.camera_world import DEFAULT_GRASS_HEIGHT_M
from channels.rgbd.method.registry import METHOD_COLORS, METHOD_NAMES
from scripts.plot.display_labels import require_public
from scripts.plot.recorded_frames import add_frame_options, convert_comparison
from scripts.plot.trajectory_frames import consecutive_chunks

IMU_ZERO_LIGHT_BLUE = "#60a5fa"
IMU_FIT_BLUE = "#2563eb"
RGBD_ORANGE = "#ea580c"
ZERO_LABEL = "IMU (v0 = 0 m/s)"
FIT_LABEL = "IMU (RGB-D fitted)"
WORLD_LABELS = {
    "imu_initial_v0": ZERO_LABEL,
    "imu_fitted_to_sift_rgbd": FIT_LABEL,
    "sift_rgbd": "RGB-D VO (SIFT)",
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Plot dual-IMU motion and world trajectories")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--prefix", default=None, help="Filename prefix. Default is the recording id."
    )
    add_frame_options(parser)
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    try:
        written = plot_directory(
            args.input,
            args.out,
            prefix=args.prefix,
            ground_world=args.frame == "grassvio-world",
            image_root=args.image_root,
            grass_depth_m=args.grass_depth_m,
            grass_height_m=args.grass_height_m,
            allow_fitted_gravity=args.allow_fitted_gravity,
        )
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    for path in written:
        print(f"wrote {path}")
    return 0


def plot_directory(
    source: Path,
    destination: Path,
    *,
    prefix: str | None = None,
    ground_world: bool = True,
    image_root: Path | None = None,
    grass_depth_m: float | None = None,
    grass_height_m: float = DEFAULT_GRASS_HEIGHT_M,
    allow_fitted_gravity: bool = False,
) -> list[Path]:
    """Write the eight-panel comparison and the world-frame figure."""
    destination.mkdir(parents=True, exist_ok=True)
    pairs = _read_csv(source / "pairs_dual.csv")
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    recording = str(manifest["recording"])
    stem_name = prefix or recording
    world_path = source / "world_trajectory.csv"
    rows = _read_csv(world_path) if world_path.is_file() or ground_world else []
    canonical = bool(rows and rows[0].get("coordinate_frame") == "grassvio-world-frame-v1")
    if canonical:
        from scripts.analysis.trajectory_world import published_kind

        published_kind(source, rows)
    elif ground_world:
        if source.resolve() == destination.resolve():
            raise ValueError("world plots require a destination outside the source directory")
        rows = convert_comparison(
            rows,
            source,
            destination,
            manifest,
            manifest["gravity"],
            dual=True,
            image_root=image_root,
            grass_depth_m=grass_depth_m,
            grass_height_m=grass_height_m,
            allow_fitted_gravity=allow_fitted_gravity,
        )
    written = _plot_pairs(pairs, destination / f"{stem_name}_four_methods_dual_imu", recording)
    if rows:
        stem = destination / f"{stem_name}_world_trajectory"
        written.extend(
            _plot_world(
                rows, stem, anchor_frame=int(manifest["anchor_frame"]), ground_world=ground_world
            )
        )
    return written


def plot_motion_rows(rows: list[dict[str, str]], stem: Path, recording: str) -> list[Path]:
    """Draw the eight-panel RGB-D and dual-IMU comparison from normalized rows."""
    return _plot_pairs(rows, stem, recording)


def _plot_pairs(rows: list[dict[str, str]], stem: Path, recording: str) -> list[Path]:
    methods = [method for method in METHOD_NAMES if any(row["method"] == method for row in rows)]
    figure, axes = plt.subplots(
        len(methods), 2, figsize=(12.4, 3.4 * len(methods) + 0.9), sharex=True, squeeze=False
    )
    for index, method in enumerate(methods):
        kept = [row for row in rows if row["method"] == method]
        source = _column(kept, "source_frame")
        color = METHOD_COLORS.get(method, "#111827")
        label = f"{method.upper()} RGB-D"
        _panel(axes[index, 0], source, kept, color, label, "rotation")
        _panel(axes[index, 1], source, kept, color, label, "translation")
    axes[-1, 0].set_xlabel("Frame pair (i -> i+1)")
    axes[-1, 1].set_xlabel("Frame pair (i -> i+1)")
    figure.suptitle(f"{recording}: frame-to-frame motion comparison", y=0.995)
    figure.tight_layout(rect=(0, 0.0, 1, 0.98), h_pad=3.0, w_pad=3.0)
    return _save(figure, stem)


def _panel(
    axis: Axes,
    source: np.ndarray,
    rows: list[dict[str, str]],
    color: str,
    label: str,
    kind: str,
) -> None:
    rotation = kind == "rotation"
    visual = "visual_rotation_deg" if rotation else "visual_translation_mm"
    fitted = "imu_fit_rotation_deg" if rotation else "imu_fit_translation_mm"
    zero = "imu_zero_rotation_deg" if rotation else "imu_zero_translation_mm"
    chunks = consecutive_chunks(source)
    for column, line_color, style, width, name in (
        (visual, color, "-", 1.2, label),
        (fitted, IMU_FIT_BLUE, "-", 1.5, FIT_LABEL),
        (zero, IMU_ZERO_LIGHT_BLUE, "--", 1.8, ZERO_LABEL),
    ):
        values = _column(rows, column)
        for index, chunk in enumerate(chunks):
            axis.plot(
                source[chunk],
                values[chunk],
                style,
                color=line_color,
                linewidth=width,
                label=name if index == 0 else None,
            )
    axis.set_ylabel("Relative rotation (deg)" if rotation else "Relative displacement (mm)")
    title = "rotation" if rotation else "translation"
    axis.set_title(f"{label.split()[0]} {title}")
    axis.legend(loc="upper left", fontsize=8, framealpha=0.9)


def _plot_world(
    rows: list[dict[str, str]], stem: Path, *, anchor_frame: int, ground_world: bool = False
) -> list[Path]:
    grouped = {name: [row for row in rows if row["source"] == name] for name in WORLD_LABELS}
    figure, axes = plt.subplots(1, 2, figsize=(12.4, 5.8))
    for name, label in WORLD_LABELS.items():
        _trace([axes[0], axes[1]], grouped[name], name, label)
    _decorate(axes[0], "World X (m)", "World Y (m)", "Top view (horizontal plane)")
    _decorate(axes[1], "World X (m)", "Height Z (m)", "Side view")
    frame_label = "GrassVIO world frame" if ground_world else "Gravity-aligned camera-origin frame"
    figure.suptitle(f"Camera trajectories · {frame_label} · anchor f{anchor_frame}", y=0.98)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="lower center",
        ncol=3,
        fontsize=8,
        frameon=False,
        bbox_to_anchor=(0.5, 0.90),
    )
    figure.tight_layout(rect=(0.02, 0.07, 0.99, 0.90))
    written = _save(figure, stem)
    written.extend(_plot_detail(grouped, stem.parent / f"{stem.name}_detail", frame_label))
    return written


def _plot_detail(
    grouped: dict[str, list[dict[str, str]]], stem: Path, frame_label: str
) -> list[Path]:
    raw = _xyz(grouped["imu_initial_v0"])
    close = np.vstack([_xyz(grouped["imu_fitted_to_sift_rgbd"]), _xyz(grouped["sift_rgbd"])])
    raw_span = float(np.max(np.ptp(raw, axis=0)))
    close_span = float(np.max(np.ptp(close, axis=0)))
    if raw_span <= 3.0 * max(close_span, 1e-6):
        return []
    low = close.min(axis=0)
    high = close.max(axis=0)
    pad = 0.15 * np.maximum(high - low, 0.05)
    figure, axes = plt.subplots(1, 2, figsize=(11.2, 5.4))
    for name, label in WORLD_LABELS.items():
        if name == "imu_initial_v0":
            continue
        _trace([axes[0], axes[1]], grouped[name], name, label)
    axes[0].set_xlim(float(low[0] - pad[0]), float(high[0] + pad[0]))
    axes[0].set_ylim(float(low[1] - pad[1]), float(high[1] + pad[1]))
    axes[1].set_xlim(float(low[0] - pad[0]), float(high[0] + pad[0]))
    axes[1].set_ylim(float(low[2] - pad[2]), float(high[2] + pad[2]))
    _decorate(axes[0], "World X (m)", "World Y (m)", "Detail top view (horizontal plane)")
    _decorate(axes[1], "World X (m)", "Height Z (m)", "Detail side view")
    figure.suptitle(f"Trajectory detail · {frame_label}", y=0.98)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="lower center",
        ncol=2,
        fontsize=8,
        frameon=False,
        bbox_to_anchor=(0.5, 0.90),
    )
    figure.tight_layout(rect=(0.02, 0.07, 0.99, 0.90))
    return _save(figure, stem)


def _trace(axes: list[Axes], rows: list[dict[str, str]], name: str, label: str) -> None:
    ordered = sorted(rows, key=lambda row: int(row["frame"]))
    points = _xyz(ordered)
    chunks = consecutive_chunks(np.array([int(row["frame"]) for row in ordered]))
    color, style, hollow = _style(name)
    for axis, east, north in ((axes[0], 0, 1), (axes[1], 0, 2)):
        for index, chunk in enumerate(chunks):
            axis.plot(
                points[chunk, east],
                points[chunk, north],
                style,
                color=color,
                linewidth=1.8 if name == "imu_initial_v0" else 1.5,
                label=label if index == 0 else None,
                zorder=3 if name == "imu_initial_v0" else 2,
            )
        _mark(
            axis,
            float(points[0, east]),
            float(points[0, north]),
            float(points[-1, east]),
            float(points[-1, north]),
            color,
            hollow,
            name,
        )


def _mark(
    axis: Axes,
    start_x: float,
    start_y: float,
    end_x: float,
    end_y: float,
    color: str,
    hollow: bool,
    name: str,
) -> None:
    size = {"imu_initial_v0": 11, "imu_fitted_to_sift_rgbd": 7, "sift_rgbd": 4.5}[name]
    order = {"imu_initial_v0": 4, "imu_fitted_to_sift_rgbd": 5, "sift_rgbd": 6}[name]
    face = "none" if hollow else color
    axis.scatter(
        [start_x],
        [start_y],
        s=size**2,
        marker="o",
        facecolors=face,
        edgecolors=color,
        linewidths=1.4,
        zorder=order,
    )
    axis.scatter(
        [end_x],
        [end_y],
        s=size**2,
        marker="X",
        facecolors=face,
        edgecolors=color,
        linewidths=1.4,
        zorder=order,
    )


def _style(name: str) -> tuple[str, str, bool]:
    if name == "imu_initial_v0":
        return IMU_ZERO_LIGHT_BLUE, "--", True
    if name == "imu_fitted_to_sift_rgbd":
        return IMU_FIT_BLUE, "-", False
    return RGBD_ORANGE, "-", False


def _decorate(axis: Axes, xlabel: str, ylabel: str, title: str) -> None:
    axis.set_xlabel(xlabel)
    axis.set_ylabel(ylabel)
    axis.set_title(title)
    axis.set_aspect("equal", adjustable="box")
    axis.grid(True, linewidth=0.4, alpha=0.4)


def _xyz(rows: list[dict[str, str]]) -> np.ndarray:
    ordered = sorted(rows, key=lambda row: int(row["frame"]))
    columns = ("world_x_m", "world_y_m", "world_z_m")
    return np.array(
        [[float(row[name]) for name in columns] for row in ordered],
        dtype=np.float64,
    )


def _column(rows: list[dict[str, str]], name: str) -> np.ndarray:
    values = []
    for row in rows:
        text = row[name].strip()
        values.append(np.nan if text == "" else float(text))
    return np.asarray(values, dtype=np.float64)


def _save(figure: Figure, stem: Path) -> list[Path]:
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
