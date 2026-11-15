# Third-party stubs type OpenCV, NumPy, Matplotlib, or SciPy values as Unknown.
# pyright: reportUnknownMemberType=false
"""Redraw per-pair rotation and translation from a saved pairs table.

This file reads CSV rows and writes a figure. It does not extract, match,
estimate a pose, or integrate the IMU.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

from extract.repo import repo_root

matplotlib.use("Agg")
import matplotlib.pyplot as plt

_SRC = repo_root() / "src"

from channels.rgbd.method.registry import METHOD_COLORS, METHOD_NAMES  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Redraw motion comparison figures from pairs.csv. "
            "Each descriptor is one row: rotation on the left, translation on the right."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="pairs.csv, or a directory that contains pairs.csv.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Directory for the figures. Default: the directory that holds pairs.csv.",
    )
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    table = _table(args.input)
    if not table.is_file():
        print(f"error: no pairs.csv at {table}", file=sys.stderr)
        return 1
    destination = args.out or table.parent
    try:
        written = plot_file(table, destination)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if not written:
        print(f"error: {table} has no pair rows", file=sys.stderr)
        return 1
    for path in written:
        print(f"wrote {path}")
    return 0


def plot_directory(directory: Path) -> list[Path]:
    return plot_file(directory / "pairs.csv", directory)


def plot_file(table: Path, destination: Path) -> list[Path]:
    with table.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    required = {"recording", "start_frame", "end_frame", "method", "visual_rotation_deg"}
    if rows and not required <= rows[0].keys():
        missing = ", ".join(sorted(required - rows[0].keys()))
        raise ValueError(
            f"{table} is not a motion-comparison table. Missing {missing}. "
            "Pass the pairs.csv written by poe compare-motion."
        )
    grouped: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        key = (row["recording"], row["start_frame"], row["end_frame"])
        grouped[key].append(row)
    destination.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for (recording, start, end), clip_rows in grouped.items():
        path = destination / f"{recording}_{start}_{end}.png"
        plot_clip(recording, start, end, clip_rows, path)
        written.append(path)
    return written


def plot_clip(
    recording: str,
    start: str,
    end: str,
    rows: list[dict[str, str]],
    output: Path,
) -> None:
    methods = [method for method in METHOD_NAMES if any(row["method"] == method for row in rows)]
    if not methods:
        methods = sorted({row["method"] for row in rows})
    has_translation = any(row.get("imu_translation_mm") for row in rows)
    fig, axes = plt.subplots(
        len(methods), 2, figsize=(11, 2.3 * max(len(methods), 1)), sharex=True, squeeze=False
    )
    for row_index, method in enumerate(methods):
        kept = [
            row for row in rows if row["method"] == method and row.get("visual_status") == "success"
        ]
        index = [int(row["pair_index"]) for row in kept if row.get("visual_rotation_deg")]
        visual_rotation = [
            float(row["visual_rotation_deg"]) for row in kept if row.get("visual_rotation_deg")
        ]
        visual_translation = [
            float(row["visual_translation_mm"]) for row in kept if row.get("visual_translation_mm")
        ]
        imu_rotation = [
            (int(row["pair_index"]), float(row["imu_rotation_deg"]))
            for row in kept
            if row.get("imu_rotation_deg")
        ]
        color = METHOD_COLORS.get(method, "#111827")
        legend = _imu_translation_legend(kept)
        if imu_rotation:
            axes[row_index, 0].plot(
                [item[0] for item in imu_rotation],
                [item[1] for item in imu_rotation],
                "o-",
                ms=3,
                color="#2563eb",
                label=legend,
            )
        axes[row_index, 0].plot(index, visual_rotation, "s-", ms=3, color=color, label=method)
        axes[row_index, 0].set_ylabel("deg")
        axes[row_index, 0].set_title(f"{method} rotation")
        axes[row_index, 0].legend(fontsize=8)
        imu_translation = [
            (int(row["pair_index"]), float(row["imu_translation_mm"]))
            for row in kept
            if row.get("imu_translation_mm")
        ]
        if imu_translation:
            axes[row_index, 1].plot(
                [item[0] for item in imu_translation],
                [item[1] for item in imu_translation],
                "o-",
                ms=3,
                color="#2563eb",
                label=legend,
            )
        translation_index = [
            int(row["pair_index"]) for row in kept if row.get("visual_translation_mm")
        ]
        axes[row_index, 1].plot(
            translation_index, visual_translation, "s-", ms=3, color=color, label=method
        )
        axes[row_index, 1].set_ylabel("mm")
        title = f"{method} translation"
        if not has_translation:
            title += " (IMU translation unavailable)"
        axes[row_index, 1].set_title(title)
        axes[row_index, 1].legend(fontsize=8)
    axes[-1, 0].set_xlabel("frame pair index")
    axes[-1, 1].set_xlabel("frame pair index")
    series_legend = _imu_translation_legend(rows)
    if series_legend != "IMU":
        note = series_legend
    else:
        note = "IMU translation available" if has_translation else "IMU translation unavailable"
    fig.suptitle(f"{recording} frames {start}-{end}: {note}", y=1.01)
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_initial_velocity_comparison(zero_dir: Path, rgbd_dir: Path, output: Path) -> None:
    """Fig. 6 layout with RGB-D, zero-velocity IMU, and RGB-D-velocity IMU steps."""
    zero_rows = _load_rows(zero_dir)
    rgbd_rows = _load_rows(rgbd_dir)
    recording = rgbd_rows[0]["recording"]
    start = rgbd_rows[0]["start_frame"]
    end = rgbd_rows[0]["end_frame"]
    methods = [
        method for method in METHOD_NAMES if any(row["method"] == method for row in rgbd_rows)
    ]
    if not methods:
        raise ValueError(f"{rgbd_dir} has no descriptor rows")
    fig, axes = plt.subplots(
        len(methods),
        2,
        figsize=(12.5, 2.5 * len(methods)),
        sharex=True,
        squeeze=False,
    )
    zero_legend = _imu_translation_legend(zero_rows)
    rgbd_legend = _imu_translation_legend(rgbd_rows)
    for row_index, method in enumerate(methods):
        rgbd_kept = [
            row
            for row in rgbd_rows
            if row["method"] == method and row.get("visual_status") == "success"
        ]
        zero_kept = [
            row
            for row in zero_rows
            if row["method"] == method and row.get("visual_status") == "success"
        ]
        color = METHOD_COLORS.get(method, "#111827")
        rotation_index, rotation = _numeric_series(rgbd_kept, "visual_rotation_deg")
        imu_rotation_index, imu_rotation = _numeric_series(rgbd_kept, "imu_rotation_deg")
        if imu_rotation:
            axes[row_index, 0].plot(
                imu_rotation_index, imu_rotation, "o-", ms=3, color="#2563eb", label="IMU"
            )
        axes[row_index, 0].plot(rotation_index, rotation, "s-", ms=3, color=color, label=method)
        axes[row_index, 0].set_ylabel("deg")
        axes[row_index, 0].set_title(f"{method} rotation")
        axes[row_index, 0].legend(fontsize=8)
        visual_index, visual = _numeric_series(rgbd_kept, "visual_translation_mm")
        zero_index, zero_mm = _numeric_series(zero_kept, "imu_translation_mm")
        rgbd_index, rgbd_mm = _numeric_series(rgbd_kept, "imu_translation_mm")
        axes[row_index, 1].plot(visual_index, visual, "s-", ms=3, color=color, label=method)
        if zero_mm:
            axes[row_index, 1].plot(
                zero_index, zero_mm, "o-", ms=3, color="#2563eb", label=zero_legend
            )
        if rgbd_mm:
            axes[row_index, 1].plot(
                rgbd_index, rgbd_mm, "^-", ms=3, color="#ea580c", label=rgbd_legend
            )
        axes[row_index, 1].set_ylabel("mm")
        axes[row_index, 1].set_title(f"{method} translation")
        axes[row_index, 1].legend(fontsize=7)
    axes[-1, 0].set_xlabel("frame pair index")
    axes[-1, 1].set_xlabel("frame pair index")
    fig.suptitle(
        f"{recording} frames {start}-{end}: "
        "RGB-D, zero initial velocity, and RGB-D initial velocity",
        y=1.01,
    )
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _load_rows(path: Path) -> list[dict[str, str]]:
    table = _table(path)
    if not table.is_file():
        raise ValueError(f"no pairs.csv at {table}")
    with table.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"{table} has no pair rows")
    return rows


def _numeric_series(rows: list[dict[str, str]], column: str) -> tuple[list[int], list[float]]:
    index: list[int] = []
    values: list[float] = []
    for row in rows:
        text = row.get(column, "")
        if not text:
            continue
        index.append(int(row["pair_index"]))
        values.append(float(text))
    return index, values


def _imu_translation_legend(rows: list[dict[str, str]]) -> str:
    for row in rows:
        legend = row.get("imu_translation_legend", "")
        if legend:
            return legend
    return "IMU"


def _table(path: Path) -> Path:
    if path.is_dir():
        return path / "pairs.csv"
    return path


if __name__ == "__main__":
    raise SystemExit(main())
