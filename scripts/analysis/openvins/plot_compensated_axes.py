"""Plot raw IMU, OpenVINS-compensated motion, and visual on shared X/Y/Z axes."""

# Matplotlib, SciPy, and CSV rows have partial type information.
# pyright: reportMissingTypeStubs=false
# pyright: reportUnknownArgumentType=false
# pyright: reportUnknownMemberType=false

from __future__ import annotations

import argparse
import bisect
import csv
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation

from channels.trajectory.alignment import apply_alignment, match_by_time, rigid_alignment
from channels.trajectory.io import TrajectoryDataError, read_trajectory
from channels.trajectory.types import TrajectoryPoint
from extract.repo import repo_root
from scripts.analysis.imu.drift_axes import remove_image_streams

AXIS_NAMES = ("x", "y", "z")
RAW_COLOR = "#64748b"
OPENVINS_COLOR = "#0f766e"
VISUAL_COLOR = "#b45309"
DEFAULT_MATCH_GAP_NS = 5_000_000


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="GrassVIO extract")
    parser.add_argument(
        "--openvins",
        type=Path,
        default=None,
        help="Aligned OpenVINS camera trajectory CSV",
    )
    parser.add_argument(
        "--raw-csv",
        type=Path,
        default=None,
        help="Per-frame drift table containing unfitted IMU and RGB-D motion",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output directory. Default: the dataset directory.",
    )
    parser.add_argument(
        "--match-gap-ms",
        type=float,
        default=DEFAULT_MATCH_GAP_NS / 1e6,
        help="Maximum timestamp gap when matching the drift table to OpenVINS",
    )
    parser.add_argument(
        "--keep-images",
        action="store_true",
        help="Keep extracted RGB/depth images after the figure is written.",
    )
    return parser.parse_args(argv)


def _read_drift_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"drift table not found: {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    columns = set(rows[0] if rows else {})
    if {"imu_x_m", "rgbd_x_m"} <= columns:
        required = {
            "timestamp_ns",
            "frame",
            *(f"imu_{axis}_m" for axis in AXIS_NAMES),
            *(f"rgbd_{axis}_m" for axis in AXIS_NAMES),
            *(f"imu_rot_{axis}_deg" for axis in AXIS_NAMES),
            *(f"rgbd_rot_{axis}_deg" for axis in AXIS_NAMES),
        }
        normalized = rows
    elif {"imu_translation_x_m", "visual_translation_x_m"} <= columns:
        normalized = [
            {
                "timestamp_ns": row["timestamp_ns"],
                "frame": row["frame"],
                **{
                    f"imu_{axis}_m": row[f"imu_translation_{axis}_m"]
                    for axis in AXIS_NAMES
                },
                **{
                    f"rgbd_{axis}_m": row[f"visual_translation_{axis}_m"]
                    for axis in AXIS_NAMES
                },
                **{
                    f"imu_rot_{axis}_deg": row[f"imu_rotation_{axis}_deg"]
                    for axis in AXIS_NAMES
                },
                **{
                    f"rgbd_rot_{axis}_deg": row[f"visual_rotation_{axis}_deg"]
                    for axis in AXIS_NAMES
                },
                **{
                    f"compensated_translation_{axis}_m": row[
                        f"compensated_translation_{axis}_m"
                    ]
                    for axis in AXIS_NAMES
                },
                **{
                    f"compensated_rot_{axis}_deg": row[f"compensated_rotation_{axis}_deg"]
                    for axis in AXIS_NAMES
                },
            }
            for row in rows
        ]
        required = {
            "timestamp_ns",
            "frame",
            *(f"imu_{axis}_m" for axis in AXIS_NAMES),
            *(f"rgbd_{axis}_m" for axis in AXIS_NAMES),
            *(f"imu_rot_{axis}_deg" for axis in AXIS_NAMES),
            *(f"rgbd_rot_{axis}_deg" for axis in AXIS_NAMES),
        }
    else:
        raise ValueError(f"{path} is not a supported drift or drift-axes table")
    missing = required - set(normalized[0] if normalized else {})
    if missing:
        raise ValueError(f"{path} is missing columns: {', '.join(sorted(missing))}")
    normalized.sort(key=lambda row: int(row["timestamp_ns"]))
    return normalized


def _nearest_row(
    rows: list[dict[str, str]],
    timestamps: list[int],
    timestamp_ns: int,
    max_gap_ns: int,
) -> tuple[int, dict[str, str]]:
    insertion = bisect.bisect_left(timestamps, timestamp_ns)
    candidates = [
        index
        for index in (insertion - 1, insertion)
        if 0 <= index < len(rows)
    ]
    if not candidates:
        raise ValueError(f"no IMU/visual row near timestamp {timestamp_ns}")
    best = min(candidates, key=lambda index: abs(timestamps[index] - timestamp_ns))
    if abs(timestamps[best] - timestamp_ns) > max_gap_ns:
        raise ValueError(f"no IMU/visual row within {max_gap_ns} ns of {timestamp_ns}")
    return best, rows[best]


def _translation(row: dict[str, str], prefix: str) -> np.ndarray:
    return np.asarray(
        [float(row[f"{prefix}_{axis}_m"]) for axis in AXIS_NAMES],
        dtype=np.float64,
    )


def _orientation_from_vector(row: dict[str, str], prefix: str) -> np.ndarray:
    vector = np.radians(
        np.asarray(
            [float(row[f"{prefix}_rot_{axis}_deg"]) for axis in AXIS_NAMES],
            dtype=np.float64,
        )
    )
    return Rotation.from_rotvec(vector).as_matrix()


def _rotation_change(
    rotation: np.ndarray,
    anchor: np.ndarray,
) -> np.ndarray:
    values = Rotation.from_matrix(rotation @ anchor.T).as_rotvec(degrees=True)
    return np.asarray(values, dtype=np.float64).reshape(3)


def _visual_trajectory(rows: list[dict[str, str]]) -> list[TrajectoryPoint]:
    return [
        TrajectoryPoint(
            timestamp_ns=int(row["timestamp_ns"]),
            position_m=_translation(row, "rgbd"),
            rotation_world_from_body=_orientation_from_vector(row, "rgbd"),
            source="visual_rgbd",
            frame=int(row["frame"]),
        )
        for row in rows
    ]


def _align_openvins(
    rows: list[dict[str, str]],
    openvins: Sequence[TrajectoryPoint],
    max_gap_ns: int,
) -> tuple[list[TrajectoryPoint], float, int]:
    visual = _visual_trajectory(rows)
    pairs = match_by_time(visual, openvins, max_gap_ns=max_gap_ns)
    transform = rigid_alignment(pairs)
    return apply_alignment(openvins, transform), transform.position_rmse_m, len(pairs)


def build_series(
    drift_rows: list[dict[str, str]],
    openvins: Sequence[TrajectoryPoint],
    max_gap_ns: int,
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, np.ndarray], list[int]]:
    """Overlay the full IMU/visual tables with OpenVINS where it initialized."""
    timestamps = [int(row["timestamp_ns"]) for row in drift_rows]
    matched: dict[int, Any] = {}
    for point in openvins:
        row_index, _ = _nearest_row(
            drift_rows,
            timestamps,
            int(point.timestamp_ns),
            max_gap_ns,
        )
        matched[row_index] = point
    if len(matched) < 3:
        raise ValueError("fewer than three OpenVINS/IMU/visual matches")

    anchor_index = min(matched)
    anchor_row = drift_rows[anchor_index]
    anchor_point = matched[anchor_index]
    raw_translation_origin = _translation(anchor_row, "imu")
    visual_translation_origin = _translation(anchor_row, "rgbd")
    raw_rotation_anchor = _orientation_from_vector(anchor_row, "imu")
    visual_rotation_anchor = _orientation_from_vector(anchor_row, "rgbd")
    openvins_translation_origin = np.asarray(anchor_point.position_m, dtype=np.float64)
    openvins_rotation_anchor = np.asarray(
        anchor_point.rotation_world_from_body,
        dtype=np.float64,
    )
    start_ns = int(drift_rows[0]["timestamp_ns"])

    times = np.asarray(
        [(int(row["timestamp_ns"]) - start_ns) / 1e9 for row in drift_rows],
        dtype=np.float64,
    )
    raw_translation = np.asarray(
        [_translation(row, "imu") - raw_translation_origin for row in drift_rows],
        dtype=np.float64,
    )
    visual_translation = np.asarray(
        [_translation(row, "rgbd") - visual_translation_origin for row in drift_rows],
        dtype=np.float64,
    )
    openvins_translation = np.full_like(visual_translation, np.nan)
    raw_rotation = np.asarray(
        [
            _rotation_change(
                _orientation_from_vector(row, "imu"),
                raw_rotation_anchor,
            )
            for row in drift_rows
        ],
        dtype=np.float64,
    )
    visual_rotation = np.asarray(
        [
            _rotation_change(
                _orientation_from_vector(row, "rgbd"),
                visual_rotation_anchor,
            )
            for row in drift_rows
        ],
        dtype=np.float64,
    )
    openvins_rotation = np.full_like(visual_rotation, np.nan)
    for row_index, point in matched.items():
        openvins_translation[row_index] = (
            np.asarray(point.position_m, dtype=np.float64) - openvins_translation_origin
        )
        openvins_rotation[row_index] = _rotation_change(
            np.asarray(point.rotation_world_from_body, dtype=np.float64),
            openvins_rotation_anchor,
        )
    frames = [int(row["frame"]) for row in drift_rows]
    return (
        times,
        {
            "raw translation": raw_translation,
            "openvins translation": openvins_translation,
            "visual translation": visual_translation,
        },
        {
            "raw rotation": raw_rotation,
            "openvins rotation": openvins_rotation,
            "visual rotation": visual_rotation,
        },
        frames,
    )


def _plot_component(
    axis: Any,
    times: np.ndarray,
    raw: np.ndarray,
    openvins: np.ndarray,
    visual: np.ndarray,
    component: int,
    title: str,
    ylabel: str,
) -> None:
    axis.plot(times, raw[:, component], color=RAW_COLOR, lw=1.4, label="raw IMU")
    axis.plot(
        times,
        openvins[:, component],
        color=OPENVINS_COLOR,
        lw=1.9,
        ls="--",
        label="OpenVINS compensated",
    )
    axis.plot(times, visual[:, component], color=VISUAL_COLOR, lw=1.7, label="visual")
    axis.set_title(title)
    axis.set_ylabel(ylabel)
    axis.grid(True, alpha=0.25)
    axis.axhline(0.0, color="#94a3b8", lw=0.8, alpha=0.7)
    axis.legend(fontsize=8, loc="best")


def write_figure(
    path: Path,
    dataset: str,
    times: np.ndarray,
    translations: dict[str, np.ndarray],
    rotations: dict[str, np.ndarray],
) -> None:
    figure, axes = plt.subplots(2, 3, figsize=(17, 9.5), sharex=True)
    for component, name in enumerate(AXIS_NAMES):
        _plot_component(
            axes[0, component],
            times,
            translations["raw translation"],
            translations["openvins translation"],
            translations["visual translation"],
            component,
            f"Translation {name.upper()}",
            f"camera center {name} change from first common pose (m)",
        )
        _plot_component(
            axes[1, component],
            times,
            rotations["raw rotation"],
            rotations["openvins rotation"],
            rotations["visual rotation"],
            component,
            f"Rotation {name.upper()}",
            f"rotation change {name} from first common pose (deg)",
        )
    for axis in axes[-1]:
        axis.set_xlabel("time from visual start (s)")
    figure.suptitle(
        f"{dataset}: six-axis motion — raw IMU, OpenVINS compensated, visual",
        fontsize=15,
    )
    figure.text(
        0.5,
        0.005,
        "OpenVINS appears after successful initialization; "
        "raw IMU and visual cover the full recording.",
        ha="center",
        fontsize=9,
        color="#475569",
    )
    figure.tight_layout(rect=(0, 0.02, 1, 1))
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def write_csv(
    path: Path,
    times: np.ndarray,
    frames: list[int],
    translations: dict[str, np.ndarray],
    rotations: dict[str, np.ndarray],
) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "frame",
                "t_s",
                *(
                    f"{source}_{kind}_{axis}{unit}"
                    for source in ("raw", "openvins", "visual")
                    for kind, unit in (("translation", "_m"), ("rotation", "_deg"))
                    for axis in AXIS_NAMES
                ),
            ]
        )
        for index, frame in enumerate(frames):
            writer.writerow(
                [
                    frame,
                    f"{times[index]:.9f}",
                    *(
                        f"{float(value):.12g}"
                        for values in (
                            translations["raw translation"][index],
                            rotations["raw rotation"][index],
                            translations["openvins translation"][index],
                            rotations["openvins rotation"][index],
                            translations["visual translation"][index],
                            rotations["visual rotation"][index],
                        )
                        for value in values
                    ),
                ]
            )


def _final_errors(
    translations: dict[str, np.ndarray],
    rotations: dict[str, np.ndarray],
) -> dict[str, float]:
    openvins_indices = np.flatnonzero(np.isfinite(translations["openvins translation"][:, 0]))
    if openvins_indices.size == 0:
        raise ValueError("OpenVINS trajectory has no matched samples")
    final_index = int(openvins_indices[-1])
    raw_position = float(
        np.linalg.norm(
            translations["raw translation"][final_index]
            - translations["visual translation"][final_index]
        )
    )
    openvins_position = float(
        np.linalg.norm(
            translations["openvins translation"][final_index]
            - translations["visual translation"][final_index]
        )
    )
    raw_rotation = float(
        np.linalg.norm(
            rotations["raw rotation"][final_index] - rotations["visual rotation"][final_index]
        )
    )
    openvins_rotation = float(
        np.linalg.norm(
            rotations["openvins rotation"][final_index]
            - rotations["visual rotation"][final_index]
        )
    )
    return {
        "final_raw_translation_error_m": raw_position,
        "final_openvins_translation_error_m": openvins_position,
        "final_raw_rotation_error_deg": raw_rotation,
        "final_openvins_rotation_error_deg": openvins_rotation,
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    dataset = args.dataset.resolve()
    output = (args.out or dataset).resolve()
    analysis_dir = repo_root() / "out" / "analysis" / "openvins" / dataset.name
    if args.openvins is not None:
        openvins_path = args.openvins.resolve()
    else:
        comparison_path = analysis_dir / "comparison" / "openvins_camera_aligned.csv"
        openvins_path = (
            comparison_path
            if comparison_path.is_file()
            else analysis_dir / "runtime" / "openvins_camera_trajectory.csv"
        ).resolve()
    default_raw = dataset / "drift_detection.csv"
    if not default_raw.is_file():
        default_raw = dataset / "drift_axes.csv"
    raw_path = (args.raw_csv or default_raw).resolve()
    try:
        drift_rows = _read_drift_rows(raw_path)
        openvins = read_trajectory(openvins_path)
        alignment_rmse_m: float | None = None
        alignment_pairs: int | None = None
        if openvins[0].source != "openvins_camera_aligned":
            openvins, alignment_rmse_m, alignment_pairs = _align_openvins(
                drift_rows,
                openvins,
                round(args.match_gap_ms * 1_000_000),
            )
        times, translations, rotations, frames = build_series(
            drift_rows,
            openvins,
            round(args.match_gap_ms * 1_000_000),
        )
        output.mkdir(parents=True, exist_ok=True)
        image_path = output / "drift_axes_openvins.png"
        csv_path = output / "drift_axes_openvins.csv"
        summary_path = output / "drift_axes_openvins.json"
        write_figure(image_path, dataset.name, times, translations, rotations)
        write_csv(csv_path, times, frames, translations, rotations)
        first_openvins_index = int(
            np.flatnonzero(np.isfinite(translations["openvins translation"][:, 0]))[0]
        )
        summary: dict[str, object] = {
            "dataset": str(dataset),
            "raw": str(raw_path),
            "openvins_aligned": str(openvins_path),
            "points": len(times),
            "openvins_points": int(
                np.isfinite(translations["openvins translation"][:, 0]).sum()
            ),
            "start_frame": frames[0],
            "end_frame": frames[-1],
            "duration_s": float(times[-1]),
            "alignment": (
                "precomputed openvins.compare alignment"
                if alignment_rmse_m is None
                else "rigid position alignment computed from drift/visual table"
            ),
            "alignment_pairs": alignment_pairs,
            "alignment_position_rmse_m": alignment_rmse_m,
            "source_at_zero": {
                "common_frame_index": frames[first_openvins_index],
                "raw IMU": f"unfitted IMU columns from {raw_path.name}",
                "OpenVINS compensated": openvins_path.name,
                "visual": f"visual columns from {raw_path.name}",
            },
            **_final_errors(translations, rotations),
            "note": (
                "Raw IMU and visual cover the full drift table. OpenVINS compensated "
                "begins at its first successful initialization pose. Translation is "
                "rigidly aligned to visual. Translation and rotation are compared as "
                "changes from the first common OpenVINS frame because position-only "
                "alignment does not fully constrain world orientation."
            ),
        }
        summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        if not args.keep_images:
            removed_files, removed_bytes = remove_image_streams(dataset)
            summary["removed_image_files"] = removed_files
            summary["removed_image_gib"] = removed_bytes / 1024**3
            summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    except (FileNotFoundError, OSError, TrajectoryDataError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"points: {len(times)} frames {frames[0]}..{frames[-1]}")
    print(f"figure: {image_path}")
    print(f"table: {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
