# Third-party stubs type Matplotlib values as Unknown.
# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false, reportUnknownVariableType=false
"""Draw reliability trajectory figures from saved tables.

This module reads CSV files only. It does not render a sequence, match
features, score cues, estimate a pose, or change the analysis tables.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

from scripts.plot import simulation_frames as sim
from scripts.plot.display_labels import public_label
from scripts.plot.trajectory_frames import require_world_output

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

SERIES = (
    ("ground_truth", "Ground truth", "black", "--", "o"),
    ("unfiltered", "RGB-D VO — Unfiltered", "#2563eb", "-", "s"),
    ("filtered", "RGB-D VO — Reliability filtered", "#ea580c", "-", "^"),
)
DEFAULT_MOTIONS = ("gentle_arc",)
DEFAULT_WINDS = ("none", "strong", "coherent")
DEFAULT_BIASES = (0.0, 1.0)
DEFAULT_RETENTION = 0.9


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Redraw reliability trajectory figures.")
    parser.add_argument(
        "--input", type=Path, required=True, help="Analysis directory with the tables."
    )
    parser.add_argument("--out", type=Path, help="Figure directory. Defaults beside the run name.")
    parser.add_argument(
        "--list", action="store_true", help="Print the case ids that would be drawn."
    )
    parser.add_argument("--case", help="Draw one case id.")
    parser.add_argument("--all-cases", action="store_true", help="Draw every case in the tables.")
    parser.add_argument("--retain-fraction", type=float, help="Keep cases at this retention.")
    sim.add_options(parser, "trajectory")
    supplied = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(supplied)
    require_world_output(parser, args, supplied)
    try:
        cases = read_table(args.input / "cases.csv")
        chosen = select_case_ids(cases, args)
        if args.list:
            for case_id in chosen:
                print(case_id)
            return 0
        pairs = read_table(args.input / "pairs.csv")
        trajectories = read_table(args.input / "trajectories.csv")
        destination = args.out or _default_out(args.input)
        written = plot_directory(
            args.input,
            destination,
            chosen,
            pairs,
            trajectories,
            simulation_root=args.simulation_root if args.frame == "simulation-world" else None,
        )
    except (OSError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    for path in written:
        print(f"wrote {path}")
    return 0


def plot_directory(
    source: Path,
    destination: Path,
    case_ids: list[str],
    pairs: list[dict[str, str]] | None = None,
    trajectories: list[dict[str, str]] | None = None,
    *,
    simulation_root: Path | None = None,
) -> list[Path]:
    """Draw the requested cases and the retention summary when that table exists."""
    pair_rows = read_table(source / "pairs.csv") if pairs is None else pairs
    frame_rows = read_table(source / "trajectories.csv") if trajectories is None else trajectories
    if simulation_root is not None and source.resolve() == destination.resolve():
        raise ValueError("simulation-world plots require a separate --out")
    destination.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    index = [
        "# Reliability trajectory figures",
        "",
        "Three series are drawn in every comparison:",
        "",
    ]
    index.extend(f"- {label}" for _method, label, *_style in SERIES)
    index.extend(
        ["", "Single-step motion and the accumulated camera center are separate figures.", ""]
    )
    by_id = (
        {row["case_id"]: row for row in read_table(source / "cases.csv")}
        if simulation_root is not None
        else {}
    )
    for case_id in case_ids:
        case_pairs = [row for row in pair_rows if row["case_id"] == case_id]
        case_frames = [row for row in frame_rows if row["case_id"] == case_id]
        if not case_pairs or not case_frames:
            raise ValueError(f"{case_id} is missing pair or trajectory rows")
        folder = destination / case_id
        folder.mkdir(parents=True, exist_ok=True)
        written.extend(_draw_motion(case_pairs, folder / "motion_comparison"))
        label = sim.CAMERA
        if simulation_root is not None:
            case_frames = sim.case_rows(
                case_frames, by_id[case_id], simulation_root, source / "trajectories.csv", folder
            )
            label = sim.WORLD
        written.extend(_draw_trajectory(case_frames, folder / "trajectory_comparison", label))
        index.append(f"- [{case_id}]({case_id}/motion_comparison.png)")
        index.append(f"  [{case_id} trajectory]({case_id}/trajectory_comparison.png)")
    retention = source / "retention_summary.csv"
    if retention.is_file():
        written.extend(_draw_retention(read_table(retention), destination / "retention_comparison"))
        index.extend(["", "- [retention comparison](retention_comparison.png)", ""])
    (destination / "index.md").write_text("\n".join(index) + "\n", encoding="utf-8")
    written.append(destination / "index.md")
    return written


_PRESENTATION_FIELDS = (
    "recording",
    "source_frame",
    "motion",
    "wind",
    "frame_count",
    "simulation_seed",
    "bias_deg",
    "pnp_seed",
)


def select_case_ids(cases: list[dict[str, str]], args: argparse.Namespace) -> list[str]:
    """Choose cases. ``--retain-fraction`` replaces only the presentation retention."""
    if args.retain_fraction is not None and not args.all_cases and not args.case:
        chosen = _presentation_at_retention(cases, args.retain_fraction)
    else:
        chosen = []
        for row in cases:
            if args.case and row["case_id"] != args.case:
                continue
            if args.retain_fraction is not None and not _retention_matches(
                row, args.retain_fraction
            ):
                continue
            if not args.all_cases and not args.case and row.get("presentation") != "yes":
                continue
            chosen.append(row["case_id"])
    if not chosen:
        if args.case:
            raise ValueError(f"case {args.case} is not in cases.csv")
        if args.retain_fraction is not None:
            available = ", ".join(_available_retentions(cases)) or "none"
            raise ValueError(
                f"retain fraction {args.retain_fraction} matches no presentation case. "
                f"Available retentions: {available}."
            )
    return chosen


def _presentation_at_retention(cases: list[dict[str, str]], retention: float) -> list[str]:
    """Keep every presentation condition except the retention, which the flag replaces."""
    templates = {_presentation_key(row) for row in cases if row.get("presentation") == "yes"}
    return [
        row["case_id"]
        for row in cases
        if _retention_matches(row, retention) and _presentation_key(row) in templates
    ]


def _presentation_key(row: dict[str, str]) -> tuple[str, ...]:
    return tuple(row.get(name, "") for name in _PRESENTATION_FIELDS)


def _retention_matches(row: dict[str, str], retention: float) -> bool:
    return abs(_float(row["retention"]) - retention) <= 1e-9


def _available_retentions(cases: list[dict[str, str]]) -> list[str]:
    seen: dict[str, None] = {}
    for row in cases:
        text = row.get("retention", "")
        if text:
            seen.setdefault(f"{_float(text):.2f}", None)
    return list(seen)


def motion_series(
    rows: list[dict[str, str]],
) -> dict[str, tuple[list[float], list[float | None], list[float | None]]]:
    """Pair index, rotation magnitude in degrees, and displacement in millimeters."""
    series: dict[str, tuple[list[float], list[float | None], list[float | None]]] = {}
    for method, _label, *_style in SERIES:
        method_rows = sorted(
            (row for row in rows if row["method"] == method),
            key=lambda row: int(row["pair_index"]),
        )
        indexes: list[float] = []
        rotation: list[float | None] = []
        displacement: list[float | None] = []
        for row in method_rows:
            indexes.append(float(row["pair_index"]))
            if row.get("success") != "yes":
                rotation.append(None)
                displacement.append(None)
                continue
            rotation.append(_optional(row.get("rotation_magnitude_deg", "")))
            displacement.append(_optional(row.get("displacement_mm", "")))
        series[method] = (indexes, rotation, displacement)
    return series


def trajectory_series(
    rows: list[dict[str, str]],
) -> dict[str, tuple[list[float | None], list[float | None], list[float | None]]]:
    """Camera center in the first camera frame. A missing estimate stays missing."""
    series: dict[str, tuple[list[float | None], list[float | None], list[float | None]]] = {}
    for method, _label, *_style in SERIES:
        method_rows = sorted(
            (row for row in rows if row["method"] == method),
            key=lambda row: int(row["frame"]),
        )
        xs: list[float | None] = []
        ys: list[float | None] = []
        zs: list[float | None] = []
        for row in method_rows:
            if row.get("reached") != "yes":
                xs.append(None)
                ys.append(None)
                zs.append(None)
                continue
            xs.append(_optional(row.get("x_m", "")))
            ys.append(_optional(row.get("y_m", "")))
            zs.append(_optional(row.get("z_m", "")))
        series[method] = (xs, ys, zs)
    return series


def read_table(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise ValueError(f"missing table {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _draw_motion(rows: list[dict[str, str]], stem: Path) -> list[Path]:
    figure, axes = plt.subplots(1, 2, figsize=(11.2, 4.4))
    series = motion_series(rows)
    for method, label, color, linestyle, marker in SERIES:
        indexes, rotation, displacement = series[method]
        _plot_breaks(axes[0], indexes, rotation, label, color, linestyle, marker)
        _plot_breaks(axes[1], indexes, displacement, label, color, linestyle, marker)
    axes[0].set_ylabel("rotation magnitude (deg)")
    axes[1].set_ylabel("camera-center displacement (mm)")
    for axis in axes:
        axis.set_xlabel("pair index k (frame k to k+1)")
        axis.grid(True, alpha=0.3)
        axis.legend(fontsize=8)
    figure.suptitle(_title(rows[0]), fontsize=9)
    figure.tight_layout()
    return _save(figure, stem)


def _draw_trajectory(rows: list[dict[str, str]], stem: Path, frame_label: str) -> list[Path]:
    figure, axes = plt.subplots(1, 2, figsize=(11.2, 5.0))
    series = trajectory_series(rows)
    for method, label, color, linestyle, marker in SERIES:
        if frame_label == sim.WORLD and method != "ground_truth":
            label = public_label("unfiltered" if method == "unfiltered" else "searched")
        xs, ys, zs = series[method]
        _plot_breaks(axes[0], xs, ys, label, color, linestyle, marker)
        _plot_breaks(axes[1], xs, zs, label, color, linestyle, marker)
        _mark_ends(axes[0], xs, ys, color)
        _mark_ends(axes[1], xs, zs, color)
    axes[0].set_xlabel("X (m)")
    axes[0].set_ylabel("Y (m)")
    axes[0].set_title(sim.projection(1, frame_label))
    axes[1].set_xlabel("X (m)")
    axes[1].set_ylabel("Z (m)")
    axes[1].set_title(sim.projection(2, frame_label))
    for axis in axes:
        axis.set_aspect("equal", adjustable="box")
        axis.grid(True, alpha=0.3)
        axis.legend(fontsize=8)
        _pad_collapsed(axis)
    figure.suptitle(f"{_title(rows[0])} · {frame_label}", fontsize=9)
    figure.tight_layout()
    return _save(figure, stem)


def retention_panels(
    rows: list[dict[str, str]],
) -> tuple[list[str], list[str], list[str], list[np.ndarray], float]:
    """Position-delta panels in millimeters, with one symmetric limit for every bias."""
    usable = [row for row in rows if row.get("wind") and row.get("bias_deg")]
    biases = list(dict.fromkeys(row["bias_deg"] for row in usable))
    winds = list(dict.fromkeys(row["wind"] for row in usable))
    retentions = list(dict.fromkeys(row["retention"] for row in usable))
    grids = [np.full((len(winds), len(retentions)), np.nan, dtype=np.float64) for _ in biases]
    for row in usable:
        millimeters = _optional(row.get("median_position_delta_m", ""))
        if millimeters is None:
            continue
        grid = grids[biases.index(row["bias_deg"])]
        grid[winds.index(row["wind"]), retentions.index(row["retention"])] = millimeters * 1000.0
    finite = [float(value) for grid in grids for value in grid.reshape(-1) if math.isfinite(value)]
    limit = max((abs(value) for value in finite), default=0.0)
    if limit == 0.0:
        limit = 1.0
    return biases, winds, retentions, grids, limit


def format_position_delta_mm(millimeters: float) -> str:
    """Show a position change in millimeters. Three decimals keep a sub-millimeter gap visible."""
    return f"{millimeters:.3f}"


def _draw_retention(rows: list[dict[str, str]], stem: Path) -> list[Path]:
    biases, winds, retentions, grids, limit = retention_panels(rows)
    if not biases:
        return []
    figure, axes = plt.subplots(1, len(biases), figsize=(4.4 * len(biases), 3.6), squeeze=False)
    norm = Normalize(vmin=-limit, vmax=limit)
    image = None
    for axis, grid, bias in zip(axes[0], grids, biases, strict=True):
        image = axis.imshow(grid, cmap="coolwarm", norm=norm, aspect="auto")
        axis.set_xticks(range(len(retentions)), [f"{float(value):.2f}" for value in retentions])
        axis.set_yticks(range(len(winds)), winds)
        axis.set_xlabel("retention")
        axis.set_title(f"bias {float(bias):.2f} deg")
        for row_index in range(len(winds)):
            for column in range(len(retentions)):
                value = float(grid[row_index, column])
                if math.isfinite(value):
                    axis.text(
                        column,
                        row_index,
                        format_position_delta_mm(value),
                        ha="center",
                        va="center",
                        fontsize=7,
                    )
    figure.suptitle("Position error difference", fontsize=9)
    figure.tight_layout(rect=(0.0, 0.0, 0.92, 0.94))
    if image is not None:
        figure.colorbar(
            image,
            ax=axes.ravel().tolist(),
            fraction=0.03,
            pad=0.02,
            label="filtered minus unfiltered position median (mm)",
        )
    return _save(figure, stem)


def _plot_breaks(
    axis: Any,
    xs: Sequence[float | None],
    ys: Sequence[float | None],
    label: str,
    color: str,
    linestyle: str,
    marker: str,
) -> None:
    plotted_x: list[float] = []
    plotted_y: list[float] = []
    for x_value, y_value in zip(xs, ys, strict=True):
        if x_value is None or y_value is None or not math.isfinite(y_value):
            plotted_x.append(math.nan)
            plotted_y.append(math.nan)
            continue
        plotted_x.append(x_value)
        plotted_y.append(y_value)
    markevery = max(1, len(plotted_x) // 8)
    axis.plot(
        plotted_x,
        plotted_y,
        label=label,
        color=color,
        linestyle=linestyle,
        marker=marker,
        markevery=markevery,
        linewidth=1.8,
        markersize=5,
        alpha=0.9,
    )


def _mark_ends(
    axis: Any,
    xs: Sequence[float | None],
    ys: Sequence[float | None],
    color: str,
) -> None:
    finite = [
        (x_value, y_value)
        for x_value, y_value in zip(xs, ys, strict=True)
        if x_value is not None and y_value is not None
    ]
    if not finite:
        return
    axis.scatter(
        [finite[0][0]],
        [finite[0][1]],
        s=36,
        facecolors="none",
        edgecolors=color,
        linewidths=1.2,
        zorder=4,
    )
    axis.scatter([finite[-1][0]], [finite[-1][1]], marker="x", s=36, c=color, zorder=4)


def _pad_collapsed(axis: Any) -> None:
    xs = [float(value) for value in np.asarray(axis.get_xlim(), dtype=np.float64)]
    ys = [float(value) for value in np.asarray(axis.get_ylim(), dtype=np.float64)]
    if abs(xs[1] - xs[0]) < 1e-6:
        center = xs[0]
        axis.set_xlim(center - 0.05, center + 0.05)
    if abs(ys[1] - ys[0]) < 1e-6:
        center = ys[0]
        axis.set_ylim(center - 0.05, center + 0.05)


def _title(row: dict[str, str]) -> str:
    fingerprint = row.get("weight_hash", "")[:12]
    return (
        f"{row.get('recording', '')} frame {row.get('source_frame', '')} | "
        f"{row.get('motion', '')} | {row.get('wind', '')} | frames {row.get('frame_count', '')}\n"
        f"bias {row.get('bias_deg', '')} deg | PnP seed {row.get('pnp_seed', '')} | "
        f"retention {row.get('retention', '')} | weights {fingerprint}"
    )


def _save(figure: Any, stem: Path) -> list[Path]:
    png = stem.with_suffix(".png")
    svg = stem.with_suffix(".svg")
    figure.savefig(png, dpi=140)
    figure.savefig(svg)
    plt.close(figure)
    return [png, svg]


def _default_out(source: Path) -> Path:
    from extract.repo import repo_root

    return repo_root() / "out" / "plots" / "reliability_trajectory" / source.name


def _float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError(f"non-finite value {value}")
    return parsed


def _optional(value: str | None) -> float | None:
    if value is None or value == "":
        return None
    parsed = float(value)
    if not math.isfinite(parsed):
        return None
    return parsed


if __name__ == "__main__":
    raise SystemExit(main())
