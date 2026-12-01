"""Summarize fixed-budget mixed-wind selection with explicit failures."""

# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false

from __future__ import annotations

import csv
import math
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from statistics import median
from typing import Any

from matplotlib import pyplot as plt

CONDITIONS = ("clean", "mixed")
CONTROL = ("full", "residual-only")
ERRORS = (
    "position_rmse_m",
    "orientation_rms_deg",
    "terminal_position_m",
    "terminal_orientation_deg",
    "prefix_position_rmse_m",
    "prefix_orientation_rms_deg",
)


def write_rank_diagnostics(
    stage: Path,
    summaries: list[dict[str, Any]],
    point_stats: list[dict[str, Any]],
    retentions: tuple[float, ...],
    rank_methods: Callable[[float], tuple[str, str]],
) -> None:
    def case(row: dict[str, Any]) -> tuple[str, str, float, str]:
        return row["recording"], row["condition"], float(row["prior_deg"]), row["method"]

    points = {(*case(row), row["class"]): row for row in point_stats}
    groups: dict[tuple[str, str, float, str], list[dict[str, str]]] = defaultdict(list)
    for path in sorted(stage.glob("*/*/prior_*/pairs.csv")):
        with path.open(newline="") as stream:
            for row in csv.DictReader(stream):
                groups[case(row)].append(row)

    rows: list[dict[str, Any]] = []
    for summary in summaries:
        key = case(summary)
        pairs = groups[key]
        failure = next((p for p in pairs if p["pnp_ok"] == "False"), None)
        last = int(summary["reached_frames"]) - 1
        details: dict[str, Any] = {}
        for name in ("pnp_valid", "pnp_inliers", "valid_source_bins_of_16"):
            values = [int(pair[name]) for pair in pairs]
            details[f"min_{name}"] = min(values)
            details[f"median_{name}"] = median(values)
            details[f"first_failure_{name}"] = failure[name] if failure else "unavailable"
        rows.append(
            {
                **summary,
                **{name: _available(summary[name]) for name in ERRORS},
                "rank_retain": pairs[0]["rank_retain"] or "unavailable",
                "first_failed_source_frame": failure["source_frame"] if failure else "unavailable",
                "first_failed_interval": (
                    f"f{failure['source_frame']}→f{failure['target_frame']}"
                    if failure
                    else "unavailable"
                ),
                "last_contiguous_frame": last,
                "prefix_error_frames": (f"1–{last}" if failure and last else "unavailable"),
                **details,
                **{
                    f"{group}_{metric}": _available(points[(*key, group)][metric])
                    for group, metric in (
                        ("coherent", "rejection_rate"),
                        ("local", "rejection_rate"),
                        ("scattered", "rejection_rate"),
                        ("static_correct", "retention_rate"),
                    )
                },
            }
        )
    with (stage / "rank_diagnostics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    values = {case(row): row["position_rmse_m"] for row in summaries}
    recordings = sorted({key[0] for key in values})
    priors = sorted({key[2] for key in values})
    fig, axes = plt.subplots(
        len(recordings) * len(CONDITIONS),
        len(priors),
        figsize=(10, 2.65 * len(recordings) * len(CONDITIONS)),
        squeeze=False,
        layout="constrained",
        sharey=True,
    )
    methods = (CONTROL, *(rank_methods(retain) for retain in retentions))
    for i, (recording, condition) in enumerate(
        (recording, condition) for recording in recordings for condition in CONDITIONS
    ):
        for j, prior in enumerate(priors):
            ax = axes[i, j]
            prefix = (recording, condition, prior)
            unfiltered = values[(*prefix, "unfiltered")]
            if unfiltered is not None:
                ax.axhline(1000 * unfiltered, color="#64748b", linestyle="--", label="Unfiltered")
            for method_index, name, color, marker, shift in (
                (0, "Full model", "#176db3", "o", -0.11),
                (1, "Residual-only", "#bc521f", "s", 0.11),
            ):
                results = [values[(*prefix, method[method_index])] for method in methods]
                x = [index + shift for index in range(len(results))]
                y = [math.nan if value is None else 1000 * value for value in results]
                ax.plot(x, y, marker=marker, linewidth=1.4, color=color, label=name)
                for xx, value in zip(x, results, strict=True):
                    if value is None:
                        ax.plot(
                            xx, 0.93, marker="x", color=color, transform=ax.get_xaxis_transform()
                        )
            ax.set_title(f"{recording} · {condition} · {prior:g}°", fontsize=10)
            ax.set_xticks(range(len(methods)), ["Threshold", *(f"{r:.0%}" for r in retentions)])
            ax.set_yscale("log")
            ax.grid(axis="y", alpha=0.25)
            if j == 0:
                ax.set_ylabel("Position RMSE (mm)")
            if i == len(axes) - 1:
                ax.set_xlabel("Scorable point retention")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=3, frameon=False)
    fig.supxlabel("×  Full trajectory unavailable")
    fig.savefig(stage / "rank_comparison.svg")
    plt.close(fig)


def _available(value: object) -> object:
    return "unavailable" if value is None else value
