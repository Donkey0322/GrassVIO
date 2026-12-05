# Matplotlib and NumPy stubs expose partially unknown members.
# pyright: reportUnknownArgumentType=false, reportUnknownMemberType=false
"""Compare baseline OpenVINS with the GrassVIO-filtered OpenVINS run."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, cast

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402

from channels.trajectory.io import read_trajectory  # noqa: E402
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
BASELINE_COLOR = "#c2410c"
FILTERED_COLOR = "#7c3aed"


@dataclass(frozen=True)
class RunData:
    name: str
    color: str
    trajectory: list[TrajectoryPoint]
    timestamps: np.ndarray
    errors_mm: np.ndarray
    summary: dict[str, Any]


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare an unfiltered OpenVINS run with a GrassVIO-filtered run."
    )
    parser.add_argument("--baseline-comparison", type=Path, required=True)
    parser.add_argument("--filtered-comparison", type=Path, required=True)
    parser.add_argument("--visual", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument(
        "--filtered-dataset",
        type=Path,
        default=None,
        help="Derived image dataset used for the mask example",
    )
    parser.add_argument(
        "--extract",
        type=Path,
        default=None,
        help="Original GrassVIO extract used for the before/after mask image",
    )
    parser.add_argument("--example-frame", type=int, default=93)
    add_options(parser)
    args = parser.parse_args(argv)
    require_world_output(parser, args, argv)
    return args


def plot_effect(
    baseline: RunData,
    filtered: RunData,
    visual: list[TrajectoryPoint],
    output: Path,
    *,
    frame_label: str = LEGACY_LABEL,
) -> Path:
    output.parent.mkdir(parents=True, exist_ok=True)
    visual_mm = plot_positions_mm(visual)
    baseline_mm = plot_positions_mm(baseline.trajectory)
    filtered_mm = plot_positions_mm(filtered.trajectory)
    figure, axes = plt.subplots(2, 2, figsize=(13, 10), constrained_layout=True)
    for axis, vertical, title, ylabel in (
        (
            axes[0, 0],
            1,
            "Top view (XY)" if frame_label == WORLD_LABEL else "Visual-aligned XY",
            "Y (mm)",
        ),
        (
            axes[0, 1],
            2,
            "Side view (XZ)" if frame_label == WORLD_LABEL else "Visual-aligned XZ",
            "Z (mm)",
        ),
    ):
        axis.plot(
            visual_mm[:, 0],
            visual_mm[:, vertical],
            color=VISUAL_COLOR,
            linewidth=1.4,
            alpha=0.55,
            label="Visual RGB-D",
        )
        axis.plot(
            baseline_mm[:, 0],
            baseline_mm[:, vertical],
            color=BASELINE_COLOR,
            linewidth=2.1,
            label="OpenVINS baseline",
        )
        axis.plot(
            filtered_mm[:, 0],
            filtered_mm[:, vertical],
            color=FILTERED_COLOR,
            linewidth=2.1,
            label="OpenVINS + GrassVIO",
        )
        axis.set_title(title, loc="left", weight="bold")
        axis.set_xlabel("X (mm)")
        axis.set_ylabel(ylabel)
        axis.set_aspect("equal", adjustable="datalim")
        _style(axis)
    axes[0, 0].legend(loc="best")
    origin = min(
        int(baseline.timestamps[0]),
        int(filtered.timestamps[0]),
    )
    baseline_time = (baseline.timestamps - origin) / 1_000_000_000
    filtered_time = (filtered.timestamps - origin) / 1_000_000_000
    axes[1, 0].plot(
        baseline_time,
        baseline.errors_mm,
        color=BASELINE_COLOR,
        linewidth=2.0,
        label=f"Baseline, RMSE {_metric(baseline, 'position_rmse_m'):.3f} mm",
    )
    axes[1, 0].plot(
        filtered_time,
        filtered.errors_mm,
        color=FILTERED_COLOR,
        linewidth=2.0,
        label=f"GrassVIO, RMSE {_metric(filtered, 'position_rmse_m'):.3f} mm",
    )
    axes[1, 0].set_title("Position error on each run's OpenVINS overlap", loc="left", weight="bold")
    axes[1, 0].set_xlabel("Time since first OpenVINS pose (s)")
    axes[1, 0].set_ylabel("Position error (mm)")
    axes[1, 0].legend(loc="best")
    _style(axes[1, 0])

    metric_names = ("RMSE", "Median", "Maximum")
    metric_keys = ("position_rmse_m", "position_error_median_m", "position_error_max_m")
    x = np.arange(len(metric_names))
    width = 0.34
    baseline_values = [_metric(baseline, key) for key in metric_keys]
    filtered_values = [_metric(filtered, key) for key in metric_keys]
    axes[1, 1].bar(x - width / 2, baseline_values, width, color=BASELINE_COLOR, label="Baseline")
    axes[1, 1].bar(x + width / 2, filtered_values, width, color=FILTERED_COLOR, label="GrassVIO")
    axes[1, 1].set_xticks(x, metric_names)
    axes[1, 1].set_ylabel("Error (mm)")
    axes[1, 1].set_title("Matched-position error summary", loc="left", weight="bold")
    axes[1, 1].legend(loc="best")
    _style(axes[1, 1])
    figure.suptitle(
        f"OpenVINS baseline and filtered · {frame_label}",
        fontsize=15,
        weight="bold",
    )
    figure.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return output


def plot_mask_example(
    original: Path,
    filtered: Path,
    output: Path,
    *,
    frame: int,
) -> Path:
    before = cv2.imread(str(original), cv2.IMREAD_COLOR)
    after = cv2.imread(str(filtered), cv2.IMREAD_COLOR)
    if before is None or after is None:
        raise ValueError("could not read before/after example images")
    if before.shape != after.shape:
        raise ValueError("before/after image sizes differ")
    changed = np.any(before != after, axis=2)
    canvas = np.hstack([before, after])
    cv2.putText(
        canvas,
        f"Original frame {frame}",
        (18, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"GrassVIO-filtered frame {frame}",
        (before.shape[1] + 18, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"{int(np.count_nonzero(changed))} changed pixels",
        (18, before.shape[0] - 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), canvas):
        raise ValueError(f"could not write {output}")
    return output


def _comparison_paths(comparison: Path) -> tuple[Path, Path, bool]:
    world_trajectory = comparison / "openvins_grassvio_world.csv"
    world_matches = comparison / "openvins_time_matches_grassvio_world.csv"
    if world_trajectory.is_file() and world_matches.is_file():
        return world_trajectory, world_matches, True
    return (
        comparison / "openvins_camera_aligned.csv",
        comparison / "time_matches.csv",
        False,
    )


def _load_run(comparison: Path, name: str, color: str) -> RunData:
    trajectory_path, matches_path, _world = _comparison_paths(comparison)
    trajectory = read_trajectory(trajectory_path)
    summary_any = json.loads((comparison / "alignment_summary.json").read_text(encoding="utf-8"))
    if not isinstance(summary_any, dict):
        raise ValueError(f"invalid summary in {comparison}")
    summary = cast("dict[str, Any]", summary_any)
    stamps: list[int] = []
    errors: list[float] = []
    with matches_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            stamps.append(int(row["visual_timestamp_ns"]))
            errors.append(float(row["position_error_m"]) * 1000)
    return RunData(
        name,
        color,
        trajectory,
        np.asarray(stamps, dtype=np.int64),
        np.asarray(errors, dtype=np.float64),
        summary,
    )


def _metric(run: RunData, key: str) -> float:
    return float(run.summary.get(key, 0.0)) * 1000


def _style(axis: Axes) -> None:
    axis.grid(color="#d1d5db", linewidth=0.6, alpha=0.7)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)


def _example_paths(
    extract: Path,
    filtered_dataset: Path,
    frame: int,
) -> tuple[Path, Path]:
    original = extract / "rgb" / f"{frame:06d}.png"
    filtered = filtered_dataset / "rgb" / f"{frame:06d}.png"
    if not original.is_file() or not filtered.is_file():
        raise ValueError(f"missing example image for frame {frame}")
    return original, filtered


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    baseline_comparison = args.baseline_comparison.resolve()
    filtered_comparison = args.filtered_comparison.resolve()
    output = (args.out or filtered_comparison / "effect_figures").resolve()
    try:
        baseline = _load_run(baseline_comparison, "Baseline", BASELINE_COLOR)
        filtered = _load_run(filtered_comparison, "GrassVIO", FILTERED_COLOR)
        visual_path = args.visual.resolve()
        published_visual = baseline_comparison / "visual_grassvio_world.csv"
        frame_label = LEGACY_LABEL
        already_world = _comparison_paths(baseline_comparison)[2] and _comparison_paths(
            filtered_comparison
        )[2]
        if already_world:
            if published_visual.is_file():
                visual_path = published_visual
            elif (filtered_comparison / "visual_grassvio_world.csv").is_file():
                visual_path = filtered_comparison / "visual_grassvio_world.csv"
            visual = read_trajectory(visual_path)
            frame_label = WORLD_LABEL
        else:
            visual = read_trajectory(visual_path)
        if frame_label != WORLD_LABEL and args.frame == "grassvio-world":
            converted = convert_aligned(
                args,
                visual,
                {"baseline": baseline.trajectory, "filtered": filtered.trajectory},
                args.visual,
                {"baseline": baseline_comparison, "filtered": filtered_comparison},
                output,
            )
            visual = converted["visual"]
            baseline = replace(baseline, trajectory=converted["baseline"])
            filtered = replace(filtered, trajectory=converted["filtered"])
            frame_label = WORLD_LABEL
        written = [
            plot_effect(
                baseline,
                filtered,
                visual,
                output / "grassvio_openvins_effect.png",
                frame_label=frame_label,
            )
        ]
        if args.filtered_dataset is not None and args.extract is not None:
            dataset_name = filtered_comparison.parent.name
            dataset = args.filtered_dataset.resolve() or (REPO / "out" / "openvins" / dataset_name)
            original, masked = _example_paths(
                args.extract.resolve(),
                dataset,
                args.example_frame,
            )
            written.append(
                plot_mask_example(
                    original,
                    masked,
                    output / "grassvio_mask_example.png",
                    frame=args.example_frame,
                )
            )
    except (OSError, ValueError, KeyError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    for path in written:
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
