# Matplotlib and NumPy stubs expose partially unknown members.
# pyright: reportUnknownArgumentType=false, reportUnknownMemberType=false
"""Rank individual recordings and aggregate compensation errors across all runs."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402

from extract.repo import repo_root  # noqa: E402
from scripts.analysis.openvins.plot_two_record_comparison import (  # noqa: E402
    RecordSeries,
    load_record,
    write_record_figure,
)

REPO = repo_root()
RAW_COLOR = "#64748b"
OPENVINS_COLOR = "#0f766e"
GRASSVIO_COLOR = "#7c3aed"
VISUAL_COLOR = "#b45309"
GRID_COLOR = "#d1d5db"


@dataclass(frozen=True)
class ErrorSet:
    record: RecordSeries
    common_indices: np.ndarray
    times_s: np.ndarray
    raw_translation_m: np.ndarray
    openvins_translation_m: np.ndarray
    raw_rotation_deg: np.ndarray
    grassvio_rotation_deg: np.ndarray

    @property
    def final_raw_translation_m(self) -> float:
        return float(self.raw_translation_m[-1])

    @property
    def final_openvins_translation_m(self) -> float:
        return float(self.openvins_translation_m[-1])

    @property
    def final_raw_rotation_deg(self) -> float:
        return float(self.raw_rotation_deg[-1])

    @property
    def final_grassvio_rotation_deg(self) -> float:
        return float(self.grassvio_rotation_deg[-1])


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=REPO / "dataset",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO / "out" / "analysis" / "openvins" / "aggregate_all",
    )
    parser.add_argument("--match-gap-ms", type=float, default=5.0)
    parser.add_argument(
        "--openvins-root",
        type=Path,
        default=REPO / "out" / "analysis" / "openvins",
        help="Root containing <recording>/runtime/openvins_camera_trajectory.csv",
    )
    return parser.parse_args(argv)


def load_errors(dataset: Path, max_gap_ns: int, openvins_root: Path) -> ErrorSet:
    record = load_record(dataset, max_gap_ns, openvins_root)
    openvins = record.translations["openvins translation"]
    common = np.flatnonzero(np.isfinite(openvins[:, 0]))
    if len(common) < 3:
        raise ValueError(f"{dataset.name} has fewer than three OpenVINS matches")
    raw_t = np.linalg.norm(
        record.translations["raw translation"][common]
        - record.translations["visual translation"][common],
        axis=1,
    )
    openvins_t = np.linalg.norm(
        openvins[common] - record.translations["visual translation"][common],
        axis=1,
    )
    raw_r = np.linalg.norm(
        record.rotations["raw rotation"][common] - record.rotations["visual rotation"][common],
        axis=1,
    )
    grassvio_r = np.linalg.norm(
        record.rotations["GrassVIO rotation"][common] - record.rotations["visual rotation"][common],
        axis=1,
    )
    times = record.times[common]
    relative = times - times[0]
    return ErrorSet(
        record,
        common,
        relative,
        raw_t,
        openvins_t,
        raw_r,
        grassvio_r,
    )


def plot_individual(
    selected: list[tuple[str, ErrorSet]],
    output: Path,
) -> list[Path]:
    output.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for index, (rank_label, errors) in enumerate(selected):
        path = output / f"{index:02d}_{rank_label}_{errors.record.recording}.png"
        write_record_figure(path, errors.record)
        written.append(path)
    return written


def plot_ranking(errors: list[ErrorSet], selected_names: set[str], output: Path) -> Path:
    ordered = sorted(errors, key=lambda item: item.record.alignment_rmse_m)
    names = [item.record.recording for item in ordered]
    values = [item.record.alignment_rmse_m for item in ordered]
    colors = [GRASSVIO_COLOR if name in selected_names else "#94a3b8" for name in names]
    figure, axis = plt.subplots(figsize=(10, max(4.8, 0.48 * len(names) + 1.8)))
    positions = np.arange(len(names))
    axis.barh(positions, values, color=colors)
    axis.set_yticks(positions, names)
    axis.invert_yaxis()
    axis.set_xscale("log")
    axis.set_xlabel("OpenVINS-to-visual alignment RMSE (m, log scale)")
    axis.set_title(
        f"OpenVINS-to-visual alignment RMSE (n={len(errors)})",
        loc="left",
        weight="bold",
    )
    for position, value in zip(positions, values, strict=True):
        axis.text(value, float(position), f" {value:.4f}", va="center", fontsize=8)
    _style(axis)
    figure.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return output


def plot_normalized_curves(errors: list[ErrorSet], output: Path) -> Path:
    grid = np.linspace(0.0, 1.0, 201)
    raw_translation = _interpolate_curves(errors, grid, "raw_translation_m")
    openvins_translation = _interpolate_curves(errors, grid, "openvins_translation_m")
    raw_rotation = _interpolate_curves(errors, grid, "raw_rotation_deg")
    grassvio_rotation = _interpolate_curves(errors, grid, "grassvio_rotation_deg")
    figure, axes = plt.subplots(1, 2, figsize=(14, 5.2), constrained_layout=True)
    _curve_panel(
        axes[0],
        grid,
        raw_translation,
        openvins_translation,
        "Translation error (m)",
        "Raw IMU",
        "OpenVINS translation",
        RAW_COLOR,
        OPENVINS_COLOR,
        symlog=True,
    )
    _curve_panel(
        axes[1],
        grid,
        raw_rotation,
        grassvio_rotation,
        "Rotation error (deg)",
        "Raw IMU",
        "GrassVIO rotation",
        RAW_COLOR,
        GRASSVIO_COLOR,
    )
    figure.suptitle(
        f"Aggregate error over all current complete recordings (n={len(errors)})",
        fontsize=15,
        weight="bold",
    )
    figure.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return output


def plot_final_summary(errors: list[ErrorSet], output: Path) -> Path:
    raw_t = np.asarray([item.final_raw_translation_m for item in errors])
    openvins_t = np.asarray([item.final_openvins_translation_m for item in errors])
    raw_r = np.asarray([item.final_raw_rotation_deg for item in errors])
    grassvio_r = np.asarray([item.final_grassvio_rotation_deg for item in errors])
    figure, axes = plt.subplots(1, 2, figsize=(12, 5.0), constrained_layout=True)
    _before_after_panel(
        axes[0],
        raw_t,
        openvins_t,
        "Final translation error (m)",
        "Raw IMU",
        "OpenVINS",
        OPENVINS_COLOR,
    )
    _before_after_panel(
        axes[1],
        raw_r,
        grassvio_r,
        "Final rotation error (deg)",
        "Raw IMU",
        "GrassVIO",
        GRASSVIO_COLOR,
    )
    figure.suptitle(
        f"Final matched error across all current recordings (n={len(errors)})",
        fontsize=15,
        weight="bold",
    )
    figure.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return output


def write_summary(
    errors: list[ErrorSet], output: Path, selected: list[tuple[str, ErrorSet]]
) -> Path:
    path = output / "aggregate_summary.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            (
                "recording",
                "alignment_position_rmse_m",
                "openvins_points",
                "duration_s",
                "final_raw_translation_m",
                "final_openvins_translation_m",
                "final_raw_rotation_deg",
                "final_grassvio_rotation_deg",
            )
        )
        for item in sorted(errors, key=lambda value: value.record.alignment_rmse_m):
            writer.writerow(
                (
                    item.record.recording,
                    item.record.alignment_rmse_m,
                    item.record.openvins_points,
                    float(item.record.times[-1]),
                    item.final_raw_translation_m,
                    item.final_openvins_translation_m,
                    item.final_raw_rotation_deg,
                    item.final_grassvio_rotation_deg,
                )
            )
    summary = {
        "recordings": len(errors),
        "selection_metric": "OpenVINS-to-visual alignment position RMSE",
        "translation_compensation": "OpenVINS",
        "rotation_compensation": "GrassVIO visual-inertial fit",
        "individual_recordings": [
            {
                "rank": label,
                "recording": item.record.recording,
                "alignment_position_rmse_m": item.record.alignment_rmse_m,
            }
            for label, item in selected
        ],
        "mean_final_raw_translation_m": float(
            np.mean([item.final_raw_translation_m for item in errors])
        ),
        "mean_final_openvins_translation_m": float(
            np.mean([item.final_openvins_translation_m for item in errors])
        ),
        "median_final_raw_translation_m": float(
            np.median([item.final_raw_translation_m for item in errors])
        ),
        "median_final_openvins_translation_m": float(
            np.median([item.final_openvins_translation_m for item in errors])
        ),
        "mean_final_raw_rotation_deg": float(
            np.mean([item.final_raw_rotation_deg for item in errors])
        ),
        "mean_final_grassvio_rotation_deg": float(
            np.mean([item.final_grassvio_rotation_deg for item in errors])
        ),
        "median_final_raw_rotation_deg": float(
            np.median([item.final_raw_rotation_deg for item in errors])
        ),
        "median_final_grassvio_rotation_deg": float(
            np.median([item.final_grassvio_rotation_deg for item in errors])
        ),
    }
    summary_path = output / "aggregate_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return path


def _interpolate_curves(
    errors: list[ErrorSet],
    grid: np.ndarray,
    attribute: str,
) -> np.ndarray:
    curves: list[np.ndarray] = []
    for item in errors:
        times = item.times_s
        values = np.asarray(getattr(item, attribute), dtype=np.float64)
        normalized = (times - times[0]) / max(times[-1] - times[0], 1e-12)
        curves.append(np.interp(grid, normalized, values))
    return np.asarray(curves, dtype=np.float64)


def _curve_panel(
    axis: Axes,
    grid: np.ndarray,
    raw: np.ndarray,
    corrected: np.ndarray,
    ylabel: str,
    raw_label: str,
    corrected_label: str,
    raw_color: str,
    corrected_color: str,
    *,
    symlog: bool = False,
) -> None:
    for values, label, color in (
        (raw, raw_label, raw_color),
        (corrected, corrected_label, corrected_color),
    ):
        median = np.median(values, axis=0)
        lower = np.percentile(values, 25, axis=0)
        upper = np.percentile(values, 75, axis=0)
        axis.plot(grid, median, color=color, linewidth=2.0, label=f"{label} median")
        axis.fill_between(grid, lower, upper, color=color, alpha=0.16, label=f"{label} IQR")
    axis.set_xlabel("Normalized recording time")
    axis.set_ylabel(ylabel)
    if symlog:
        axis.set_yscale("symlog", linthresh=1e-4)
        axis.set_ylim(bottom=-1e-5)
        axis.set_ylabel(f"{ylabel} (symmetric log scale)")
    axis.legend(loc="best", fontsize=8)
    _style(axis)


def _before_after_panel(
    axis: Axes,
    before: np.ndarray,
    after: np.ndarray,
    ylabel: str,
    before_label: str,
    after_label: str,
    after_color: str,
) -> None:
    positions = np.arange(len(before))
    for _, first, second in zip(positions, before, after, strict=True):
        axis.plot([0, 1], [first, second], color="#94a3b8", linewidth=0.8, alpha=0.65)
    axis.scatter(np.zeros_like(before), before, color=RAW_COLOR, s=24, label=before_label)
    axis.scatter(np.ones_like(after), after, color=after_color, s=24, label=after_label)
    axis.set_xticks([0, 1], [before_label, after_label])
    axis.set_ylabel(ylabel)
    axis.set_xlim(-0.35, 1.35)
    axis.legend(loc="best")
    _style(axis)


def _style(axis: Axes) -> None:
    axis.grid(color=GRID_COLOR, linewidth=0.6, alpha=0.7)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)


def _select(errors: list[ErrorSet]) -> list[tuple[str, ErrorSet]]:
    ordered = sorted(errors, key=lambda item: item.record.alignment_rmse_m)
    indices = np.rint(np.linspace(0, len(ordered) - 1, 5)).astype(int).tolist()
    labels = ("best", "middle_25", "median", "middle_75", "worst")
    return [(label, ordered[index]) for label, index in zip(labels, indices, strict=True)]


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    if not args.dataset_root.is_dir():
        print(
            f"error: dataset root does not exist: {args.dataset_root}",
            file=sys.stderr,
        )
        return 2
    datasets = sorted(
        path
        for path in args.dataset_root.iterdir()
        if path.is_dir() and (path / "drift_axes.csv").is_file()
    )
    if not datasets:
        print(
            f"error: no GrassVIO-world drift_axes.csv under {args.dataset_root}",
            file=sys.stderr,
        )
        return 2
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=True)
    try:
        errors = [
            load_errors(
                dataset,
                round(args.match_gap_ms * 1_000_000),
                args.openvins_root,
            )
            for dataset in datasets
        ]
        selected = _select(errors)
        selected_names = {item.record.recording for _, item in selected}
        written = plot_individual(selected, output / "individual")
        written.extend(
            (
                plot_ranking(errors, selected_names, output / "recording_ranking.png"),
                plot_normalized_curves(errors, output / "aggregate_error_curves.png"),
                plot_final_summary(errors, output / "aggregate_final_errors.png"),
            )
        )
        summary = write_summary(errors, output, selected)
    except (OSError, ValueError, KeyError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    for path in written:
        print(f"wrote {path}")
    print(f"summary: {summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
