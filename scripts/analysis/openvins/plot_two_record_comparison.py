"""Combine two OpenVINS-translation and GrassVIO-rotation comparisons."""

# Matplotlib and NumPy type information is partial.
# pyright: reportMissingTypeStubs=false
# pyright: reportPrivateUsage=false
# pyright: reportUnknownMemberType=false

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation

from channels.trajectory.io import TrajectoryDataError, read_trajectory
from extract.repo import repo_root
from scripts.analysis.imu.drift_axes import remove_image_streams
from scripts.analysis.openvins.plot_compensated_axes import (
    AXIS_NAMES,
    OPENVINS_COLOR,
    RAW_COLOR,
    VISUAL_COLOR,
    _align_openvins,
    _read_drift_rows,
    _rotation_change,
    build_series,
)

GRASSVIO_COLOR = "#0f766e"
RECORDINGS = ("20261119_074200", "20261119_074125")


@dataclass(frozen=True)
class RecordSeries:
    recording: str
    times: np.ndarray
    translations: dict[str, np.ndarray]
    rotations: dict[str, np.ndarray]
    frames: list[int]
    first_frame: int
    last_frame: int
    openvins_points: int
    alignment_rmse_m: float


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=repo_root() / "dataset",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=repo_root() / "dataset" / "1119_openvins_translation_comparison.png",
    )
    parser.add_argument("--match-gap-ms", type=float, default=5.0)
    return parser.parse_args(argv)


def _compensated_rotations(
    rows: list[dict[str, str]],
    anchor_index: int,
) -> np.ndarray:
    required = [f"compensated_rot_{axis}_deg" for axis in AXIS_NAMES]
    if any(name not in rows[0] for name in required):
        raise ValueError("rotation compensation columns are unavailable")

    def matrix(row: dict[str, str]) -> np.ndarray:
        vector = np.radians(
            np.asarray([float(row[name]) for name in required], dtype=np.float64)
        )
        return Rotation.from_rotvec(vector).as_matrix()

    anchor = matrix(rows[anchor_index])
    return np.asarray(
        [_rotation_change(matrix(row), anchor) for row in rows],
        dtype=np.float64,
    )


def load_record(dataset: Path, max_gap_ns: int) -> RecordSeries:
    drift_path = dataset / "drift_axes.csv"
    rows = _read_drift_rows(drift_path)
    openvins_path = (
        repo_root()
        / "out"
        / "analysis"
        / "openvins"
        / dataset.name
        / "runtime"
        / "openvins_camera_trajectory.csv"
    )
    openvins = read_trajectory(openvins_path)
    openvins, alignment_rmse_m, _ = _align_openvins(rows, openvins, max_gap_ns)
    times, translations, rotations, frames = build_series(rows, openvins, max_gap_ns)
    openvins_indices = np.flatnonzero(np.isfinite(translations["openvins translation"][:, 0]))
    if openvins_indices.size == 0:
        raise ValueError(f"no OpenVINS samples matched {dataset.name}")
    anchor_index = int(openvins_indices[0])
    rotations["GrassVIO rotation"] = _compensated_rotations(rows, anchor_index)
    return RecordSeries(
        recording=dataset.name,
        times=times,
        translations=translations,
        rotations=rotations,
        frames=frames,
        first_frame=frames[0],
        last_frame=frames[-1],
        openvins_points=int(openvins_indices.size),
        alignment_rmse_m=alignment_rmse_m,
    )


def _plot_series(
    axis: Any,
    times: np.ndarray,
    lines: tuple[tuple[str, np.ndarray, str, str], ...],
    component: int,
    title: str,
    ylabel: str,
) -> None:
    for label, values, color, style in lines:
        axis.plot(times, values[:, component], style, color=color, lw=1.7, label=label)
    axis.set_title(title)
    axis.set_ylabel(ylabel)
    axis.grid(True, alpha=0.25)
    axis.axhline(0.0, color="#94a3b8", lw=0.8, alpha=0.7)
    axis.legend(fontsize=8, loc="best")


def write_figure(path: Path, records: list[RecordSeries]) -> None:
    figure, axes = plt.subplots(4, 3, figsize=(18, 18))
    for record_row, record in enumerate(records):
        translation_row = record_row * 2
        rotation_row = translation_row + 1
        for component, name in enumerate(AXIS_NAMES):
            _plot_series(
                axes[translation_row, component],
                record.times,
                (
                    ("raw IMU", record.translations["raw translation"], RAW_COLOR, "-"),
                    (
                        "OpenVINS compensated",
                        record.translations["openvins translation"],
                        OPENVINS_COLOR,
                        "--",
                    ),
                    ("visual", record.translations["visual translation"], VISUAL_COLOR, "-"),
                ),
                component,
                f"{record.recording} | Translation {name.upper()}",
                f"camera center {name} change (m)",
            )
            _plot_series(
                axes[rotation_row, component],
                record.times,
                (
                    ("raw IMU", record.rotations["raw rotation"], RAW_COLOR, "-"),
                    (
                        "compensated IMU (GrassVIO)",
                        record.rotations["GrassVIO rotation"],
                        GRASSVIO_COLOR,
                        "--",
                    ),
                    ("visual", record.rotations["visual rotation"], VISUAL_COLOR, "-"),
                ),
                component,
                f"{record.recording} | Rotation {name.upper()}",
                f"rotation change {name} (deg)",
            )
            axes[translation_row, component].set_xlabel("time from visual start (s)")
            axes[rotation_row, component].set_xlabel("time from visual start (s)")
    figure.suptitle(
        "20261119 recordings: OpenVINS translation compensation + GrassVIO rotation compensation",
        fontsize=15,
    )
    figure.text(
        0.5,
        0.005,
        "OpenVINS is used only for translation; rotation uses the existing GrassVIO fit.",
        ha="center",
        fontsize=9,
        color="#475569",
    )
    figure.tight_layout(rect=(0, 0.015, 1, 0.98))
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def write_record_figure(path: Path, record: RecordSeries) -> None:
    figure, axes = plt.subplots(2, 3, figsize=(17, 9.5), sharex=True)
    for component, name in enumerate(AXIS_NAMES):
        _plot_series(
            axes[0, component],
            record.times,
            (
                ("raw IMU", record.translations["raw translation"], RAW_COLOR, "-"),
                (
                    "OpenVINS compensated",
                    record.translations["openvins translation"],
                    OPENVINS_COLOR,
                    "--",
                ),
                ("visual", record.translations["visual translation"], VISUAL_COLOR, "-"),
            ),
            component,
            f"Translation {name.upper()}",
            f"camera center {name} change (m)",
        )
        _plot_series(
            axes[1, component],
            record.times,
            (
                ("raw IMU", record.rotations["raw rotation"], RAW_COLOR, "-"),
                (
                    "compensated IMU (GrassVIO)",
                    record.rotations["GrassVIO rotation"],
                    GRASSVIO_COLOR,
                    "--",
                ),
                ("visual", record.rotations["visual rotation"], VISUAL_COLOR, "-"),
            ),
            component,
            f"Rotation {name.upper()}",
            f"rotation change {name} (deg)",
        )
        axes[1, component].set_xlabel("time from visual start (s)")
    figure.suptitle(
        f"{record.recording}: OpenVINS translation + GrassVIO rotation",
        fontsize=15,
    )
    figure.text(
        0.5,
        0.005,
        "OpenVINS rotation compensation is not used.",
        ha="center",
        fontsize=9,
        color="#475569",
    )
    figure.tight_layout(rect=(0, 0.02, 1, 1))
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def write_record_csv(path: Path, record: RecordSeries) -> None:
    fields = [
        "frame",
        "t_s",
        *(f"raw_translation_{axis}_m" for axis in AXIS_NAMES),
        *(f"openvins_translation_{axis}_m" for axis in AXIS_NAMES),
        *(f"visual_translation_{axis}_m" for axis in AXIS_NAMES),
        *(f"raw_rotation_{axis}_deg" for axis in AXIS_NAMES),
        *(f"grassvio_rotation_{axis}_deg" for axis in AXIS_NAMES),
        *(f"visual_rotation_{axis}_deg" for axis in AXIS_NAMES),
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(fields)
        for index, frame in enumerate(record.frames):
            writer.writerow(
                [
                    frame,
                    f"{record.times[index]:.9f}",
                    *(
                        f"{float(value):.12g}"
                        for value in record.translations["raw translation"][index]
                    ),
                    *(
                        f"{float(value):.12g}"
                        for value in record.translations["openvins translation"][index]
                    ),
                    *(
                        f"{float(value):.12g}"
                        for value in record.translations["visual translation"][index]
                    ),
                    *(f"{float(value):.12g}" for value in record.rotations["raw rotation"][index]),
                    *(
                        f"{float(value):.12g}"
                        for value in record.rotations["GrassVIO rotation"][index]
                    ),
                    *(
                        f"{float(value):.12g}"
                        for value in record.rotations["visual rotation"][index]
                    ),
                ]
            )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    datasets = [args.dataset_root / name for name in RECORDINGS]
    try:
        records = [
            load_record(dataset, round(args.match_gap_ms * 1_000_000))
            for dataset in datasets
        ]
        args.out.parent.mkdir(parents=True, exist_ok=True)
        write_figure(args.out, records)
        for dataset, record in zip(datasets, records, strict=True):
            image_path = dataset / "drift_axes.png"
            alternate_path = dataset / "drift_axes_openvins.png"
            write_record_figure(image_path, record)
            alternate_path.write_bytes(image_path.read_bytes())
            write_record_csv(dataset / "drift_axes_openvins.csv", record)
            record_summary = {
                "recording": record.recording,
                "translation_compensation": "OpenVINS",
                "rotation_compensation": "GrassVIO visual-inertial fit",
                "openvins_rotation_used": False,
                "frames": f"{record.first_frame}..{record.last_frame}",
                "duration_s": float(record.times[-1]),
                "openvins_points": record.openvins_points,
                "alignment_position_rmse_m": record.alignment_rmse_m,
            }
            (dataset / "drift_axes_openvins.json").write_text(
                json.dumps(record_summary, indent=2) + "\n",
                encoding="utf-8",
            )
        summary_path = args.out.with_suffix(".json")
        summary: dict[str, object] = {
            "figure": str(args.out.resolve()),
            "translation_compensation": "OpenVINS",
            "rotation_compensation": "GrassVIO visual-inertial fit",
            "records": [
                {
                    "recording": record.recording,
                    "frames": f"{record.first_frame}..{record.last_frame}",
                    "duration_s": float(record.times[-1]),
                    "openvins_points": record.openvins_points,
                    "alignment_position_rmse_m": record.alignment_rmse_m,
                }
                for record in records
            ],
        }
        removed_images: dict[str, int] = {}
        for dataset in datasets:
            removed, _ = remove_image_streams(dataset)
            removed_images[dataset.name] = removed
        summary["removed_image_files"] = removed_images
        summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    except (FileNotFoundError, OSError, TrajectoryDataError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"figure: {args.out}")
    print(f"summary: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
