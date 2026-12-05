"""Tables and position-error figures for the balanced-wind retuning."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from statistics import fmean, median
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.analysis.rgbd.reliability.mixed_wind import read_json, write_csv

CONDITIONS = ("clean", "coherent", "local", "scattered", "mixed")
GROUPS = ("coherent", "local", "scattered", "static_correct")
METHODS = ("A", "B", "historical", "unfiltered", "residual-only", "random", "B-spatial-zero")
LABELS = (
    "A · coherent tuning",
    "B · balanced tuning",
    "Historical",
    "Unfiltered",
    "Residual-only",
    "Random · median",
    "B · spatial = 0",
)
COLORS = ("#267698", "#a84052", "#6650a0", "#363e47", "#92722a", "#8c969e", "#397657")
COHORTS = {
    "new_source": "New reliability sources",
    "prior_diagnostic": "Previously seen diagnostics",
}
ERRORS = (
    "position_rmse_mm",
    "orientation_rms_deg",
    "terminal_position_mm",
    "terminal_orientation_deg",
)


def summarize_points(summary: list[dict[str, Any]], pairs: list[dict[str, Any]]) -> None:
    grouped: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    keys = ("recording", "condition", "prior_deg", "method")
    for pair in pairs:
        grouped[tuple(pair[k] for k in keys)].append(pair)
    for row in summary:
        group = grouped[tuple(row[k] for k in keys)]
        for field in (
            "candidate_points",
            "scorable_points",
            "selected_points",
            "selected_scorable_points",
            "pnp_valid_points",
            "pnp_inliers",
        ):
            row[f"mean_{field}"] = fmean(r[field] for r in group)
        for name in GROUPS:
            total = sum(r[f"{name}_points"] for r in group)
            kept = sum(r[f"{name}_kept"] for r in group)
            row[f"{name}_points"] = total
            row[f"{name}_kept"] = kept
            if name == "static_correct":
                row["static_correct_retention_rate"] = kept / total if total else None
            else:
                row[f"{name}_rejection_rate"] = (total - kept) / total if total else None


def aggregate(rows: list[dict[str, Any]], keys: tuple[str, ...]) -> list[dict[str, Any]]:
    grouped: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        group = tuple(
            "random" if key == "method" and row[key].startswith("random-") else row[key]
            for key in keys
        )
        grouped[group].append(row)
    output = []
    for key, group in grouped.items():
        # Random draws are summarized within each paired cell first, giving each cell equal weight.
        cells: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
        for row in group:
            cells[row["recording"], row["condition"], row["prior_deg"]].append(row)
        values: dict[str, list[float]] = {field: [] for field in ERRORS}
        for cell in cells.values():
            for field in ERRORS:
                finite = [row[field] for row in cell if row[field] is not None]
                if finite:
                    values[field].append(median(finite))
        complete = sum(row["status"] == "complete" for row in group)
        output.append(
            {
                **dict(zip(keys, key, strict=True)),
                "cells": len(cells),
                "paths": len(group),
                "complete_paths": complete,
                "path_completion_rate": complete / len(group),
                "mean_frame_completion_rate": fmean(row["frame_completion_rate"] for row in group),
                "position_cells": len(values["position_rmse_mm"]),
                **{
                    f"mean_{field}": fmean(scores) if scores else None
                    for field, scores in values.items()
                },
            }
        )
    return output


def compare(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cells: dict[tuple, dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in rows:
        cells[r["cohort"], r["recording"], r["condition"], r["prior_deg"]][r["method"]] = r
    comparisons = []
    for (cohort, recording, condition, prior), methods in cells.items():
        for left, right in (
            ("B", "A"),
            ("B", "unfiltered"),
            ("B", "residual-only"),
            ("B", "historical"),
            ("B", "random-median"),
            ("B-spatial-zero", "B"),
        ):
            a, b = methods[left], methods.get(right)
            draws = [r for m, r in methods.items() if m.startswith("random-")] if b is None else [b]
            right_complete = sum(r["status"] == "complete" for r in draws)
            differences = {}
            for field in ERRORS:
                usable = [r[field] for r in draws if r[field] is not None]
                value = a[field]
                differences[f"delta_{field}"] = (
                    value - median(usable) if value is not None and usable else None
                )
            comparable = [r["position_rmse_mm"] for r in draws if r["position_rmse_mm"] is not None]
            left_error = a["position_rmse_mm"]
            comparisons.append(
                {
                    "cohort": cohort,
                    "recording": recording,
                    "condition": condition,
                    "prior_deg": prior,
                    "method": left,
                    "reference": right,
                    "method_status": a["status"],
                    "reference_paths": len(draws),
                    "reference_complete_paths": right_complete,
                    "position_reference_wins": (
                        sum(left_error < value - 1e-9 for value in comparable)
                        if left_error is not None
                        else None
                    ),
                    **differences,
                }
            )
    return comparisons


def figures(stage: Path, aggregates: list[dict[str, Any]], decision: dict[str, Any]) -> None:
    cohorts = list(dict.fromkeys(r["cohort"] for r in aggregates))
    priors = list(dict.fromkeys(r["prior_deg"] for r in aggregates))
    lookup = {(r["cohort"], r["prior_deg"], r["condition"], r["method"]): r for r in aggregates}
    fig, axes = plt.subplots(
        len(priors),
        len(cohorts),
        figsize=(6.4 * len(cohorts), 7.6),
        squeeze=False,
        layout="constrained",
    )
    x = np.arange(len(CONDITIONS))
    width = 0.112
    for row_index, prior in enumerate(priors):
        for col_index, cohort in enumerate(cohorts):
            ax = axes[row_index, col_index]
            for i, (method, label, color) in enumerate(zip(METHODS, LABELS, COLORS, strict=True)):
                points = [lookup[cohort, prior, c, method] for c in CONDITIONS]
                heights = [r["mean_position_rmse_mm"] for r in points]
                offset = x + (i - 3) * width
                values = np.asarray(heights, dtype=float)
                ax.bar(offset, values, width, label=label, color=color)
                for pos, item in zip(offset, points, strict=True):
                    if item["complete_paths"] < item["paths"]:
                        ax.plot(pos, item["mean_position_rmse_mm"] or 0, "x", color="#111111", ms=5)
            ax.set_title(f"{COHORTS[cohort]} · {prior:g}° rotation prior", loc="left", fontsize=11)
            ax.set_xticks(x, [c.capitalize() for c in CONDITIONS])
            ax.set_ylabel("Position RMSE (mm)")
            ax.grid(axis="y", alpha=0.22)
            ax.set_axisbelow(True)
    states = ", ".join(
        f"{key} {item['qualification']}" for key, item in decision["selections"].items()
    )
    fig.suptitle(f"Fixed-count wind retuning · {states}", x=0.02, ha="left")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4, frameon=False)
    fig.savefig(stage / "position_by_condition.png", dpi=180)
    plt.close(fig)


def paired_figure(stage: Path, comparisons: list[dict[str, Any]]) -> None:
    cohorts = list(dict.fromkeys(r["cohort"] for r in comparisons))
    contrast = (
        ("B", "A", "Balanced B − coherent A"),
        ("B", "unfiltered", "Balanced B − unfiltered"),
        ("B", "residual-only", "Balanced B − residual-only"),
        ("B", "random-median", "Balanced B − random median"),
        ("B-spatial-zero", "B", "Spatial = 0 − balanced B"),
    )
    fig, axes = plt.subplots(
        len(contrast),
        len(cohorts),
        figsize=(6.1 * len(cohorts), 11.3),
        squeeze=False,
        layout="constrained",
    )
    for j, cohort in enumerate(cohorts):
        for i, (method, reference, title) in enumerate(contrast):
            ax = axes[i, j]
            for k, condition in enumerate(CONDITIONS):
                for prior, offset, marker, color in (
                    (0.0, -0.15, "o", "#267698"),
                    (1.0, 0.15, "s", "#a84052"),
                ):
                    points = [
                        r["delta_position_rmse_mm"]
                        for r in comparisons
                        if (
                            r["cohort"],
                            r["condition"],
                            r["prior_deg"],
                            r["method"],
                            r["reference"],
                        )
                        == (cohort, condition, prior, method, reference)
                    ]
                    available = [p for p in points if p is not None]
                    ax.scatter(
                        [k + offset] * len(available),
                        available,
                        marker=marker,
                        color=color,
                        alpha=0.62,
                        s=23,
                        zorder=3,
                    )
                    if available:
                        x = k + offset
                        ax.plot([x - 0.09, x + 0.09], [fmean(available)] * 2, lw=2, color=color)
            ax.axhline(0, color="#7e858c", lw=0.9)
            ax.set_xlim(-0.5, 4.5)
            ax.set_xticks(range(5), [c.capitalize() for c in CONDITIONS] if i == 4 else [])
            ax.set_ylabel("Δ RMSE (mm)")
            ax.set_title(title if i else f"{COHORTS[cohort]} · {title}", loc="left", fontsize=10)
            ax.grid(axis="y", alpha=0.15)
    fig.suptitle(
        "Paired trajectory differences · circle 0°, square 1° · bars show means", x=0.02, ha="left"
    )
    fig.savefig(stage / "paired_position_deltas.png", dpi=180)
    plt.close(fig)


def write_results(
    stage: Path,
    summary: list[dict[str, Any]],
    pairs: list[dict[str, Any]],
    decision: dict[str, Any],
) -> None:
    summarize_points(summary, pairs)
    for row in summary:
        row["qualification"] = {
            "A": decision["selections"]["A"]["qualification"],
            "B": decision["selections"]["B"]["qualification"],
            "B-spatial-zero": (
                "exploratory"
                if decision["selections"]["B"]["qualification"] == "exploratory"
                else "ablation"
            ),
        }.get(row["method"], "reference")
    write_csv(stage / "summary.csv", summary)
    grouped = aggregate(summary, ("cohort", "prior_deg", "condition", "method"))
    write_csv(stage / "by_condition.csv", grouped)
    wind = aggregate([r for r in summary if r["condition"] != "clean"], ("cohort", "method"))
    write_csv(stage / "wind_summary.csv", wind)
    comparisons = compare(summary)
    write_csv(stage / "paired_deltas.csv", comparisons)
    failed = [r for r in summary if r["status"] != "complete"]
    if failed:
        write_csv(stage / "failures.csv", failed)
    else:
        (stage / "failures.csv").write_text("recording,cohort,condition,prior_deg,method,status\n")
    figures(stage, grouped, decision)
    paired_figure(stage, comparisons)


if __name__ == "__main__":
    import csv
    import sys

    path = Path(sys.argv[1])
    with (path / "by_condition.csv").open(newline="") as stream:
        grouped = list(csv.DictReader(stream))
    for row in grouped:
        for key in ("complete_paths", "paths"):
            row[key] = int(row[key])
        for key in ("prior_deg", "mean_position_rmse_mm"):
            row[key] = float(row[key]) if row[key] else None
    figures(path, grouped, read_json(path / "decision.json"))
    with (path / "paired_deltas.csv").open(newline="") as stream:
        comparisons = list(csv.DictReader(stream))
    for row in comparisons:
        for key in ("prior_deg", "delta_position_rmse_mm"):
            row[key] = float(row[key]) if row[key] else None
    paired_figure(path, comparisons)
