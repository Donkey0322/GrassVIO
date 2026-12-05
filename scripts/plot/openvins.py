# Matplotlib and NumPy stubs expose partially unknown members.
# pyright: reportUnknownArgumentType=false, reportUnknownMemberType=false
"""Plot aligned OpenVINS and visual trajectories from saved backend tables."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402

from channels.trajectory.io import read_trajectory, trajectory_coordinate_frame  # noqa: E402
from channels.trajectory.types import TrajectoryPoint  # noqa: E402
from extract.repo import repo_root  # noqa: E402
from scripts.plot.openvins_frames import (  # noqa: E402
    LEGACY_LABEL,
    WORLD_LABEL,
    add_options,
    convert_aligned,
    plot_positions_mm,
)
from scripts.plot.trajectory_frames import require_world_output  # noqa: E402

REPO = repo_root()
VISUAL_COLOR = "#0f766e"
OPENVINS_COLOR = "#c2410c"
START_COLOR = "#15803d"
END_COLOR = "#b91c1c"
GRID_COLOR = "#d1d5db"


@dataclass(frozen=True)
class MatchTable:
    timestamp_ns: np.ndarray
    visual_mm: np.ndarray
    openvins_mm: np.ndarray
    error_mm: np.ndarray


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot visual/OpenVINS trajectory overlays and position diagnostics."
    )
    parser.add_argument(
        "--comparison",
        type=Path,
        required=True,
        help="Directory containing time_matches.csv and alignment_summary.json",
    )
    parser.add_argument(
        "--visual",
        type=Path,
        default=None,
        help="Visual trajectory CSV; defaults to out/analysis/openvins/<recording>/visual",
    )
    parser.add_argument(
        "--aligned-openvins",
        type=Path,
        default=None,
        help="Aligned OpenVINS CSV; defaults to <comparison>/openvins_camera_aligned.csv",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Figure directory; defaults to <comparison>/figures",
    )
    add_options(parser)
    args = parser.parse_args(argv)
    require_world_output(parser, args, argv)
    return args


def plot_comparison(
    comparison: Path,
    visual_path: Path,
    aligned_path: Path,
    output: Path,
    *,
    frame_options: argparse.Namespace | None = None,
) -> list[Path]:
    world_visual = comparison / "visual_grassvio_world.csv"
    world_aligned = comparison / "openvins_grassvio_world.csv"
    world_matches = comparison / "openvins_time_matches_grassvio_world.csv"
    world_ready = (
        world_visual.is_file()
        and world_aligned.is_file()
        and world_matches.is_file()
        and trajectory_coordinate_frame(world_visual) == "grassvio-world-frame-v1"
        and trajectory_coordinate_frame(world_aligned) == "grassvio-world-frame-v1"
    )
    if world_ready:
        visual = read_trajectory(world_visual)
        openvins = read_trajectory(world_aligned)
        frame_label = WORLD_LABEL
        matches_path = world_matches
    else:
        visual = read_trajectory(visual_path)
        openvins = read_trajectory(aligned_path)
        frame_label = LEGACY_LABEL
        matches_path = comparison / "time_matches.csv"
    if (
        not world_ready
        and frame_options is not None
        and frame_options.frame == "grassvio-world"
    ):
        converted = convert_aligned(
            frame_options,
            visual,
            {"openvins": openvins},
            visual_path,
            {"openvins": comparison},
            output,
            aligned_paths={"openvins": aligned_path},
        )
        visual, openvins = converted["visual"], converted["openvins"]
        frame_label = WORLD_LABEL
        matches_path = output / "openvins_time_matches_grassvio_world.csv"
    matches = _read_matches(matches_path)
    summary = _read_summary(comparison / "alignment_summary.json")
    output.mkdir(parents=True, exist_ok=True)
    written = [
        _plot_overlay(
            visual=visual,
            openvins=openvins,
            frame_label=frame_label,
            output=output / "trajectory_overlay.png",
        ),
        _plot_3d(
            visual=visual,
            openvins=openvins,
            frame_label=frame_label,
            output=output / "trajectory_3d.png",
        ),
        _plot_diagnostics(
            matches=matches,
            summary=summary,
            frame_label=frame_label,
            output=output / "position_diagnostics.png",
        ),
    ]
    return written


def _plot_overlay(
    visual: Sequence[TrajectoryPoint],
    openvins: Sequence[TrajectoryPoint],
    output: Path,
    frame_label: str,
) -> Path:
    visual_mm = plot_positions_mm(visual)
    openvins_mm = plot_positions_mm(openvins)
    figure, axes = plt.subplots(1, 2, figsize=(12, 5.4), constrained_layout=True)
    for axis, horizontal, vertical, hlabel, vlabel in (
        (axes[0], 0, 1, "X (mm)", "Y (mm)"),
        (axes[1], 0, 2, "X (mm)", "Z (mm)"),
    ):
        axis.plot(
            visual_mm[:, horizontal],
            visual_mm[:, vertical],
            color=VISUAL_COLOR,
            linewidth=2.0,
            label="Visual RGB-D (full)",
        )
        axis.plot(
            openvins_mm[:, horizontal],
            openvins_mm[:, vertical],
            color=OPENVINS_COLOR,
            linewidth=2.4,
            label="OpenVINS (aligned overlap)",
        )
        axis.scatter(
            visual_mm[0, horizontal],
            visual_mm[0, vertical],
            color=START_COLOR,
            s=55,
            marker="o",
            zorder=5,
            label="Visual start",
        )
        axis.scatter(
            visual_mm[-1, horizontal],
            visual_mm[-1, vertical],
            color=END_COLOR,
            s=55,
            marker="s",
            zorder=5,
            label="Visual end",
        )
        axis.scatter(
            openvins_mm[0, horizontal],
            openvins_mm[0, vertical],
            color=OPENVINS_COLOR,
            edgecolor="white",
            linewidth=0.8,
            s=90,
            marker="*",
            zorder=6,
            label="OpenVINS start",
        )
        axis.set_xlabel(hlabel)
        axis.set_ylabel(vlabel)
        axis.set_aspect("equal", adjustable="datalim")
        axis.grid(color=GRID_COLOR, linewidth=0.6, alpha=0.7)
        _style_axis(axis)
    axes[0].set_title("Top view (XY)" if frame_label == WORLD_LABEL else "Visual-aligned XY")
    axes[1].set_title("Side view (XZ)" if frame_label == WORLD_LABEL else "Visual-aligned XZ")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncol=5)
    figure.suptitle(f"Visual and OpenVINS trajectories · {frame_label}", fontsize=15)
    figure.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return output


def _plot_3d(
    visual: Sequence[TrajectoryPoint],
    openvins: Sequence[TrajectoryPoint],
    output: Path,
    frame_label: str,
) -> Path:
    visual_mm = plot_positions_mm(visual)
    openvins_mm = plot_positions_mm(openvins)
    figure = plt.figure(figsize=(8.4, 6.4), constrained_layout=True)
    axis = figure.add_subplot(111, projection="3d")
    axis.plot(
        visual_mm[:, 0],
        visual_mm[:, 1],
        visual_mm[:, 2],
        color=VISUAL_COLOR,
        linewidth=2.0,
        label="Visual RGB-D (full)",
    )
    axis.plot(
        openvins_mm[:, 0],
        openvins_mm[:, 1],
        openvins_mm[:, 2],
        color=OPENVINS_COLOR,
        linewidth=2.5,
        label="OpenVINS (aligned overlap)",
    )
    axis.scatter(*visual_mm[0], color=START_COLOR, s=50, label="Visual start")
    axis.scatter(*visual_mm[-1], color=END_COLOR, s=50, marker="s", label="Visual end")
    axis.scatter(*openvins_mm[0], color=OPENVINS_COLOR, s=90, marker="*", label="OpenVINS start")
    axis.set_xlabel("X (mm)")
    axis.set_ylabel("Y (mm)")
    axis.set_zlabel("Z (mm)")
    spatial = np.vstack((visual_mm, openvins_mm))
    span = np.nanmax(spatial, axis=0) - np.nanmin(spatial, axis=0)
    axis.set_box_aspect(np.maximum(span, max(float(np.max(span)) * 0.01, 1e-6)))
    axis.set_title(f"Camera trajectories · {frame_label}", fontsize=14)
    axis.legend(loc="best")
    axis.grid(True, alpha=0.45)
    figure.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return output


def _plot_diagnostics(
    matches: MatchTable, summary: dict[str, Any], output: Path, frame_label: str
) -> Path:
    relative_s = (matches.timestamp_ns - matches.timestamp_ns[0]) / 1_000_000_000
    figure, axes = plt.subplots(
        3,
        1,
        figsize=(11, 10),
        sharex=False,
        gridspec_kw={"height_ratios": (2.1, 1.2, 1.0)},
        constrained_layout=True,
    )
    for index, name in enumerate(("X", "Y", "Z")):
        axes[0].plot(
            relative_s,
            matches.visual_mm[:, index],
            color=VISUAL_COLOR,
            linewidth=1.8,
            label="Visual" if index == 0 else None,
        )
        axes[0].plot(
            relative_s,
            matches.openvins_mm[:, index],
            color=OPENVINS_COLOR,
            linewidth=1.5,
            linestyle="--",
            label="OpenVINS aligned" if index == 0 else None,
        )
        axes[0].annotate(
            name,
            (relative_s[-1], matches.openvins_mm[-1, index]),
            xytext=(6, 0),
            textcoords="offset points",
            color=OPENVINS_COLOR,
            va="center",
        )
    axes[0].set_ylabel("Position (mm)")
    axes[0].set_xlabel("Time since first matched pose (s)")
    axes[0].set_title(f"Matched XYZ components · {frame_label}", loc="left", weight="bold")
    axes[0].legend(loc="best")
    axes[1].plot(relative_s, matches.error_mm, color="#7c3aed", linewidth=2.0)
    axes[1].fill_between(relative_s, 0, matches.error_mm, color="#7c3aed", alpha=0.15)
    rmse = float(summary.get("position_rmse_m", 0.0)) * 1000
    axes[1].axhline(
        rmse, color="#4c1d95", linestyle="--", linewidth=1.0, label=f"RMSE {rmse:.3f} mm"
    )
    axes[1].set_ylabel("Error (mm)")
    axes[1].set_xlabel("Time since first matched pose (s)")
    axes[1].set_title("OpenVINS-to-visual position error", loc="left", weight="bold")
    axes[1].legend(loc="best")
    error_range = float(np.ptp(matches.error_mm))
    bin_count = 12 if error_range > 1e-12 else 1
    axes[2].hist(matches.error_mm, bins=bin_count, color="#a78bfa", edgecolor="white")
    median = float(np.median(matches.error_mm))
    axes[2].axvline(
        median, color="#4c1d95", linestyle="--", linewidth=1.2, label=f"Median {median:.3f} mm"
    )
    axes[2].set_xlabel("Error (mm)")
    axes[2].set_ylabel("Count")
    axes[2].set_title("Matched position-error distribution", loc="left", weight="bold")
    axes[2].legend(loc="best")
    for axis in (axes[1], axes[2]):
        _style_axis(axis)
    axes[0].grid(color=GRID_COLOR, linewidth=0.6, alpha=0.7)
    axes[2].set_xlim(left=0)
    figure.suptitle(
        "OpenVINS and visual overlap diagnostics",
        fontsize=15,
        weight="bold",
    )
    figure.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return output


def _read_matches(path: Path) -> MatchTable:
    timestamps: list[int] = []
    visual: list[tuple[float, float, float]] = []
    openvins: list[tuple[float, float, float]] = []
    errors: list[float] = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            timestamps.append(int(row["visual_timestamp_ns"]))
            basis = "_world" if row.get("coordinate_frame") == "grassvio-world-frame-v1" else ""
            visual.append(
                (
                    float(row[f"visual{basis}_x_m"]) * 1000,
                    float(row[f"visual{basis}_y_m"]) * 1000,
                    float(row[f"visual{basis}_z_m"]) * 1000,
                )
            )
            openvins.append(
                (
                    float(row[f"aligned_openvins{basis}_x_m"]) * 1000,
                    float(row[f"aligned_openvins{basis}_y_m"]) * 1000,
                    float(row[f"aligned_openvins{basis}_z_m"]) * 1000,
                )
            )
            errors.append(float(row["position_error_m"]) * 1000)
    if not timestamps:
        raise ValueError(f"no time matches in {path}")
    return MatchTable(
        np.asarray(timestamps, dtype=np.int64),
        np.asarray(visual, dtype=np.float64),
        np.asarray(openvins, dtype=np.float64),
        np.asarray(errors, dtype=np.float64),
    )


def _read_summary(path: Path) -> dict[str, Any]:
    parsed: object = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(parsed, dict):
        raise ValueError(f"alignment summary is not an object: {path}")
    return cast("dict[str, Any]", parsed)


def _style_axis(axis: Axes) -> None:
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.grid(color=GRID_COLOR, linewidth=0.6, alpha=0.7)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    comparison = args.comparison.resolve()
    recording = comparison.parent.name if comparison.name == "comparison" else comparison.name
    visual = (
        args.visual
        or REPO
        / "out"
        / "analysis"
        / "openvins"
        / recording
        / "visual"
        / "visual_camera_trajectory.csv"
    ).resolve()
    aligned = (args.aligned_openvins or comparison / "openvins_camera_aligned.csv").resolve()
    output = (args.out or comparison / "figures").resolve()
    try:
        written = plot_comparison(comparison, visual, aligned, output, frame_options=args)
    except (OSError, ValueError, KeyError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    for path in written:
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
