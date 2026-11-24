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
from matplotlib.lines import Line2D

from channels.rgbd.method.registry import METHOD_COLORS, METHOD_NAMES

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
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    try:
        written = plot_directory(args.input, args.out)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    for path in written:
        print(f"wrote {path}")
    return 0


def plot_directory(source: Path, destination: Path) -> list[Path]:
    """Write the eight-panel comparison and the world-frame figure."""
    destination.mkdir(parents=True, exist_ok=True)
    pairs = _read_csv(source / "pairs_dual.csv")
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    recording = str(manifest["recording"])
    stem_name = "073137" if recording == "20261119_073137" else recording
    written = _plot_pairs(pairs, destination / f"{stem_name}_four_methods_dual_imu", recording)
    world_path = source / "world_trajectory.csv"
    if world_path.is_file():
        stem = destination / f"{stem_name}_world_trajectory"
        written.extend(_plot_world(_read_csv(world_path), stem))
    return written


def _plot_pairs(rows: list[dict[str, str]], stem: Path, recording: str) -> list[Path]:
    methods = [method for method in METHOD_NAMES if any(row["method"] == method for row in rows)]
    figure, axes = plt.subplots(len(methods), 2, figsize=(11.5, 9.6), sharex=True, squeeze=False)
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
    figure.legend(
        _pair_handles(methods),
        [f"{method.upper()} RGB-D" for method in methods] + [FIT_LABEL, ZERO_LABEL],
        loc="lower center",
        ncol=3,
        fontsize=8,
        frameon=False,
        bbox_to_anchor=(0.5, 0.0),
    )
    figure.text(
        0.5,
        0.075,
        "Fitted IMU uses an offline SIFT RGB-D fit; neither IMU is ground truth.",
        ha="center",
        fontsize=8,
    )
    figure.tight_layout(rect=(0, 0.11, 1, 0.98))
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
    axis.plot(source, _column(rows, visual), "-", color=color, linewidth=1.2, label=label)
    axis.plot(
        source, _column(rows, fitted), "-", color=IMU_FIT_BLUE, linewidth=1.5, label=FIT_LABEL
    )
    axis.plot(
        source,
        _column(rows, zero),
        "--",
        color=IMU_ZERO_LIGHT_BLUE,
        linewidth=1.8,
        label=ZERO_LABEL,
    )
    axis.set_ylabel("Relative rotation (deg)" if rotation else "Relative displacement (mm)")
    title = "rotation" if rotation else "translation"
    axis.set_title(f"{label.split()[0]} {title}")


def _plot_world(rows: list[dict[str, str]], stem: Path) -> list[Path]:
    grouped = {name: [row for row in rows if row["source"] == name] for name in WORLD_LABELS}
    figure, axes = plt.subplots(1, 2, figsize=(12.4, 5.8))
    for name, label in WORLD_LABELS.items():
        _trace([axes[0], axes[1]], _xyz(grouped[name]), name, label)
    _decorate(axes[0], "World X (m)", "World Y (m)", "Top view (horizontal plane)")
    _decorate(axes[1], "World X (m)", "Height Z (m)", "Side view")
    figure.suptitle("Camera trajectory in a gravity-aligned local world frame", y=0.98)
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
    figure.text(
        0.5,
        0.01,
        "Z up; origin at frame 2; yaw set by camera heading. "
        "Fitted IMU uses an offline SIFT RGB-D fit.",
        ha="center",
        fontsize=8,
    )
    figure.tight_layout(rect=(0, 0.05, 1, 0.90))
    written = _save(figure, stem)
    written.extend(_plot_detail(grouped, stem.parent / f"{stem.name}_detail"))
    return written


def _plot_detail(grouped: dict[str, list[dict[str, str]]], stem: Path) -> list[Path]:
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
        _trace([axes[0], axes[1]], _xyz(grouped[name]), name, label)
    axes[0].set_xlim(float(low[0] - pad[0]), float(high[0] + pad[0]))
    axes[0].set_ylim(float(low[1] - pad[1]), float(high[1] + pad[1]))
    axes[1].set_xlim(float(low[0] - pad[0]), float(high[0] + pad[0]))
    axes[1].set_ylim(float(low[2] - pad[2]), float(high[2] + pad[2]))
    _decorate(axes[0], "World X (m)", "World Y (m)", "Detail top view (horizontal plane)")
    _decorate(axes[1], "World X (m)", "Height Z (m)", "Detail side view")
    figure.suptitle("Detail: RGB-D VO and the fitted IMU", y=0.98)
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
    figure.text(
        0.5,
        0.01,
        "This view selects RGB-D VO and the fitted IMU. "
        "See the main figure for the full zero-velocity IMU.",
        ha="center",
        fontsize=8,
    )
    figure.tight_layout(rect=(0, 0.04, 1, 0.95))
    return _save(figure, stem)


def _trace(axes: list[Axes], points: np.ndarray, name: str, label: str) -> None:
    color, style, hollow = _style(name)
    for axis, east, north in ((axes[0], 0, 1), (axes[1], 0, 2)):
        axis.plot(
            points[:, east],
            points[:, north],
            style,
            color=color,
            linewidth=1.8 if name == "imu_initial_v0" else 1.5,
            label=label,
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


def _pair_handles(methods: list[str]) -> list[Line2D]:
    handles = [
        Line2D([0], [0], color=METHOD_COLORS.get(method, "#111827"), linewidth=1.2)
        for method in methods
    ]
    handles.append(Line2D([0], [0], color=IMU_FIT_BLUE, linewidth=1.5))
    handles.append(Line2D([0], [0], color=IMU_ZERO_LIGHT_BLUE, linewidth=1.8, linestyle="--"))
    return handles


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
    figure.savefig(stem.with_suffix(".png"), dpi=160)
    figure.savefig(stem.with_suffix(".pdf"))
    plt.close(figure)
    return [stem.with_suffix(".png"), stem.with_suffix(".pdf")]


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


if __name__ == "__main__":
    raise SystemExit(main())
