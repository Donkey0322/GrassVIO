"""Draw residual-gate figures from saved tables.

This module does not match, score, or solve poses. Threshold sweeps that use
injection labels are evaluation curves.
"""

# Matplotlib values are typed as Unknown.
# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false
# pyright: reportUnknownVariableType=false

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.lines import Line2D

from channels.rgbd.method.errors import FeatureError
from extract.repo import repo_root


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    try:
        source = args.input if args.input.is_absolute() else repo_root() / args.input
        destination = args.out or _default_plot_dir(source)
        _draw(source, destination)
        print(destination)
        return 0
    except (OSError, FeatureError, ValueError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


def _default_plot_dir(run: Path) -> Path:
    out = repo_root() / "out"
    for parent in (run, *run.parents):
        if parent.name == "out":
            out = parent
            break
    return out / "plots" / "reliability_residual_gate" / run.name


def _draw(source: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    histograms = _rows(source / "histograms.csv")
    tradeoff = _rows(source / "tradeoff.csv")
    shared = json.loads((source / "shared_gate.json").read_text(encoding="utf-8"))
    threshold = float(shared["threshold_px"])
    _distributions(histograms, destination / "residual_distributions.png", threshold)
    _by_recording(histograms, destination / "residual_by_recording.png", threshold)
    _direction(histograms, destination / "residual_direction.png", threshold)
    _correspondence(histograms, destination / "correspondence_distributions.png", threshold)
    _tradeoff(tradeoff, destination / "tradeoff.png", threshold)
    (destination / "index.md").write_text(
        "\n".join(
            (
                "# Residual-gate diagnostic figures",
                "",
                "These figures read saved histogram and tradeoff tables.",
                "Injection labels are used only to draw the evaluation curves.",
                "The shared threshold was chosen from clean residuals.",
                "",
                "- `residual_distributions.png`: clean and injected residuals by prior and offset.",
                "- `residual_by_recording.png`: coherent 6 px residuals by recording, seed 11.",
                "- `residual_direction.png`: coherent 6 px residuals for seeds 11 and 22.",
                "- `correspondence_distributions.png`: correspondence labels kept separate.",
                "- `tradeoff.png`: injected rejection against clean retention.",
                "",
            )
        ),
        encoding="utf-8",
    )


def _distributions(rows: list[dict[str, str]], path: Path, threshold: float) -> None:
    patterns = ("scattered_random", "clustered_random", "clustered_coherent")
    colors = {
        "scattered_random": "#1f77b4",
        "clustered_random": "#ff7f0e",
        "clustered_coherent": "#d62728",
    }
    magnitudes = ("1.0", "3.0", "6.0")
    priors = ("0.0", "1.0")
    figure, axes = plt.subplots(2, 3, figsize=(11, 7.4), sharex=True, sharey="row")
    for row_index, prior in enumerate(priors):
        clean = _curve(rows, prior=prior, pattern="clean", magnitude="0.0", group="clean")
        for column, magnitude in enumerate(magnitudes):
            axis = axes[row_index, column]
            _step(axis, clean, "clean", "black")
            for pattern in patterns:
                injected = _curve(
                    rows,
                    prior=prior,
                    pattern=pattern,
                    magnitude=magnitude,
                    group="injected",
                    seed="11",
                )
                _step(axis, injected, pattern.replace("_", " "), colors[pattern])
            noninjected = _curve(
                rows,
                prior=prior,
                pattern="clustered_coherent",
                magnitude=magnitude,
                group="noninjected",
                seed="11",
            )
            _step(axis, noninjected, "non-injected", "#7f7f7f", dashed=True)
            axis.axvline(threshold, color="black", linewidth=0.8, linestyle=":")
            axis.set_title(f"prior {prior} deg, offset {magnitude} px")
            axis.set_xlim(0, 20)
            axis.grid(True, linewidth=0.3)
    axes[1, 0].set_xlabel("residual magnitude (px)")
    axes[0, 0].set_ylabel("matches")
    axes[1, 0].set_ylabel("matches")
    handles, labels = axes[0, 2].get_legend_handles_labels()
    figure.legend(
        handles, labels, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.0)
    )
    figure.suptitle("Clean and injected residuals, fraction 0.65, seed 11")
    figure.tight_layout(rect=(0, 0.06, 1, 0.96))
    figure.savefig(path, dpi=140)
    plt.close(figure)


def _by_recording(rows: list[dict[str, str]], path: Path, threshold: float) -> None:
    recordings = sorted({row["recording"] for row in rows if row["pattern"] == "clean"})
    figure, axes = plt.subplots(len(recordings), 2, figsize=(8, 2.4 * len(recordings)), sharex=True)
    for row_index, recording in enumerate(recordings):
        for column, prior in enumerate(("0.0", "1.0")):
            axis = axes[row_index, column]
            clean = [
                item
                for item in rows
                if item["recording"] == recording
                and item["pattern"] == "clean"
                and item["prior_deg"] == prior
                and item["group"] == "clean"
            ]
            injected = [
                item
                for item in rows
                if item["recording"] == recording
                and item["pattern"] == "clustered_coherent"
                and item["magnitude_px"] == "6.0"
                and item["prior_deg"] == prior
                and item["injection_seed"] == "11"
                and item["group"] == "injected"
            ]
            other = [
                item
                for item in rows
                if item["recording"] == recording
                and item["pattern"] == "clustered_coherent"
                and item["magnitude_px"] == "6.0"
                and item["prior_deg"] == prior
                and item["injection_seed"] == "11"
                and item["group"] == "noninjected"
            ]
            _step(axis, clean, "clean", "black")
            _step(axis, injected, "injected", "#d62728")
            _step(axis, other, "non-injected", "#7f7f7f", dashed=True)
            axis.axvline(threshold, color="black", linewidth=0.8, linestyle=":")
            axis.set_title(f"{recording}, prior {prior} deg")
            axis.set_xlim(0, 20)
            axis.grid(True, linewidth=0.3)
    axes[-1, 0].set_xlabel("residual magnitude (px)")
    axes[-1, 1].set_xlabel("residual magnitude (px)")
    figure.suptitle("Coherent 6 px offset, seed 11, in each recording")
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)


def _direction(rows: list[dict[str, str]], path: Path, threshold: float) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(8, 6.8), sharex=True, sharey="col")
    for row_index, seed in enumerate(("11", "22")):
        for column, prior in enumerate(("0.0", "1.0")):
            axis = axes[row_index, column]
            clean = _curve(rows, prior=prior, pattern="clean", magnitude="0.0", group="clean")
            injected = _curve(
                rows,
                prior=prior,
                pattern="clustered_coherent",
                magnitude="6.0",
                group="injected",
                seed=seed,
            )
            other = _curve(
                rows,
                prior=prior,
                pattern="clustered_coherent",
                magnitude="6.0",
                group="noninjected",
                seed=seed,
            )
            _step(axis, clean, "clean", "black")
            _step(axis, injected, "injected", "#d62728")
            _step(axis, other, "non-injected", "#7f7f7f", dashed=True)
            axis.axvline(threshold, color="black", linewidth=0.8, linestyle=":")
            axis.set_title(f"seed {seed}, prior {prior} deg")
            axis.set_xlim(0, 20)
            axis.grid(True, linewidth=0.3)
    axes[1, 0].set_xlabel("residual magnitude (px)")
    axes[1, 1].set_xlabel("residual magnitude (px)")
    axes[0, 0].set_ylabel("matches")
    axes[1, 0].set_ylabel("matches")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(
        handles, labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.0)
    )
    figure.suptitle("Coherent 6 px offset, seeds 11 and 22")
    figure.tight_layout(rect=(0, 0.06, 1, 0.96))
    figure.savefig(path, dpi=140)
    plt.close(figure)


def _correspondence(rows: list[dict[str, str]], path: Path, threshold: float) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(9, 4.6), sharey=False)
    groups = (
        ("injected_correct", "#2ca02c", "injected, correct"),
        ("injected_incorrect", "#d62728", "injected, incorrect"),
        ("noninjected_correct", "#7f7f7f", "non-injected, correct"),
    )
    for axis, prior in zip(axes, ("0.0", "1.0"), strict=True):
        for group, color, label in groups:
            sample = [
                item
                for item in rows
                if item["pattern"] == "clustered_coherent"
                and item["magnitude_px"] == "6.0"
                and item["prior_deg"] == prior
                and item["injection_seed"] == "11"
                and item["group"] == group
            ]
            _step(axis, sample, label, color)
        axis.axvline(threshold, color="black", linewidth=0.8, linestyle=":")
        axis.set_title(f"prior {prior} deg")
        axis.set_xlim(0, 20)
        axis.set_xlabel("residual magnitude (px)")
        axis.grid(True, linewidth=0.3)
    axes[0].set_ylabel("matches")
    handles, labels = axes[1].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=8)
    figure.suptitle("Correspondence labels for the coherent 6 px offset, seed 11")
    figure.tight_layout(rect=(0, 0.08, 1, 0.96))
    figure.savefig(path, dpi=140)
    plt.close(figure)


def _tradeoff(rows: list[dict[str, str]], path: Path, threshold: float) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(9, 5.2), sharey=True)
    patterns = ("scattered_random", "clustered_random", "clustered_coherent")
    colors = {
        "scattered_random": "#1f77b4",
        "clustered_random": "#ff7f0e",
        "clustered_coherent": "#d62728",
    }
    for axis, prior in zip(axes, ("0.0", "1.0"), strict=True):
        for pattern in patterns:
            for magnitude, style in (("3.0", "-"), ("6.0", "--")):
                points = _trade_points(rows, prior, pattern, magnitude)
                if not points:
                    continue
                retention, rejection, marked = zip(*points, strict=True)
                axis.plot(
                    retention,
                    rejection,
                    style,
                    color=colors[pattern],
                    label=f"{pattern.replace('_', ' ')} {magnitude} px",
                )
                shared_points = [
                    (x_value, y_value)
                    for x_value, y_value, is_shared in zip(
                        retention, rejection, marked, strict=True
                    )
                    if is_shared
                ]
                if shared_points:
                    axis.scatter(
                        [item[0] for item in shared_points],
                        [item[1] for item in shared_points],
                        s=36,
                        color=colors[pattern],
                        edgecolors="black",
                        zorder=4,
                    )
        axis.axvline(0.90, color="black", linewidth=0.6, linestyle=":")
        axis.set_title(f"prior {prior} deg")
        axis.set_xlabel("minimum clean retention")
        axis.set_xlim(0.5, 1.01)
        axis.set_ylim(0, 1.05)
        axis.grid(True, linewidth=0.3)
    axes[0].set_ylabel("equal-recording injected rejection")
    handles, labels = axes[1].get_legend_handles_labels()
    handles.append(
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor="white",
            markeredgecolor="black",
            markersize=6,
            linestyle="None",
        )
    )
    labels.append(f"Threshold = {threshold:.2f} px")
    figure.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=8)
    figure.suptitle("Seed 11 evaluation curves")
    figure.tight_layout(rect=(0, 0.16, 1, 0.96))
    figure.savefig(path, dpi=140)
    plt.close(figure)


def _trade_points(
    rows: list[dict[str, str]], prior: str, pattern: str, magnitude: str
) -> list[tuple[float, float, bool]]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        if (
            row["prior_deg"] == prior
            and row["pattern"] == pattern
            and row["magnitude_px"] == magnitude
        ):
            grouped[row["threshold_px"]].append(row)
    points: list[tuple[float, float, bool]] = []
    for threshold in sorted(grouped, key=float):
        items = grouped[threshold]
        retentions = [
            int(item["clean_kept"]) / int(item["clean_finite"])
            for item in items
            if int(item["clean_finite"])
        ]
        rejections = [
            int(item["injected_rejected"]) / int(item["injected_finite"])
            for item in items
            if int(item["injected_finite"])
        ]
        if not retentions or not rejections:
            continue
        points.append(
            (
                min(retentions),
                sum(rejections) / len(rejections),
                any(item["shared_threshold"] == "yes" for item in items),
            )
        )
    return points


def _curve(
    rows: list[dict[str, str]],
    *,
    prior: str,
    pattern: str,
    magnitude: str,
    group: str,
    seed: str | None = None,
) -> list[dict[str, str]]:
    return [
        row
        for row in rows
        if row["prior_deg"] == prior
        and row["pattern"] == pattern
        and row["magnitude_px"] == magnitude
        and row["group"] == group
        and (seed is None or row["injection_seed"] == seed)
    ]


def _step(
    axis: Axes,
    rows: list[dict[str, str]],
    label: str,
    color: str,
    dashed: bool = False,
) -> None:
    bins: dict[tuple[str, str], int] = defaultdict(int)
    for row in rows:
        if row["bin_hi"] == "inf":
            continue
        key = (row["bin_lo"], row["bin_hi"])
        bins[key] += int(row["count"])
    if not bins:
        return
    ordered = sorted(bins, key=lambda item: float(item[0]))
    centers = [0.5 * (float(left) + float(right)) for left, right in ordered]
    counts = [bins[item] for item in ordered]
    axis.plot(
        centers, counts, color=color, linewidth=1.2, linestyle="--" if dashed else "-", label=label
    )


def _rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FeatureError(f"missing table {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


if __name__ == "__main__":
    raise SystemExit(main())
