"""Draw point-level reliability diagnostics from saved tables and images.

This module does not regenerate cues, matches, truth, poses, or simulation.
"""

# Third-party stubs type Matplotlib and image arrays as Unknown.
# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false
# pyright: reportUnknownVariableType=false

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import cv2
import matplotlib.pyplot as plt
import numpy as np

from extract.repo import repo_root


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Plot a saved reliability diagnosis.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    try:
        written = plot_directory(args.input, args.out or _default_out(args.input))
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    for path in written:
        print(f"wrote {path}")
    return 0


def plot_directory(source: Path, destination: Path) -> list[Path]:
    """Read diagnostic tables and write distribution, separation, and overlay figures."""
    histograms = json.loads((source / "histograms.json").read_text(encoding="utf-8"))
    separation = _read(source / "separation.csv")
    examples = _read(source / "examples.csv")
    destination.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    written.extend(_distributions(histograms, destination / "score_distributions"))
    written.extend(_separation(separation, destination / "separation"))
    written.extend(_policy(separation, destination / "policy_metrics"))
    written.extend(_overlays(examples, destination / "examples"))
    index = [
        "# Reliability diagnostics",
        "",
        "Plots read the diagnostic tables and the original frames.",
        "",
    ]
    for path in written:
        if path.suffix == ".png":
            index.append(f"- [{path.relative_to(destination)}]({path.relative_to(destination)})")
    (destination / "index.md").write_text("\n".join(index) + "\n", encoding="utf-8")
    written.append(destination / "index.md")
    return written


def _distributions(histograms: dict[str, list[int]], destination: Path) -> list[Path]:
    destination.mkdir(parents=True, exist_ok=True)
    grouped: dict[tuple[str, str], dict[str, list[int]]] = defaultdict(dict)
    for key, counts in histograms.items():
        wind, prior, category, score = key.split("|")
        grouped[(wind, prior)][f"{category}|{score}"] = counts
    written: list[Path] = []
    centers = (np.arange(50) + 0.5) / 50
    for (wind, prior), series in sorted(grouped.items()):
        figure, axes = plt.subplots(1, 2, figsize=(11.0, 4.4), sharey=True)
        for axis, score_name, title in (
            (axes[0], "residual_only", "Residual-only"),
            (axes[1], "fused", "Fused"),
        ):
            for category, color in (("static-correct", "#2563eb"), ("dynamic-correct", "#ea580c")):
                counts = series.get(f"{category}|{score_name}", [0] * 50)
                axis.plot(centers, counts, label=category, color=color, linewidth=1.8)
            axis.set_title(title)
            axis.set_xlabel("reliability score")
            axis.set_xlim(0.0, 1.0)
            axis.grid(True, alpha=0.3)
            axis.legend(fontsize=8)
        axes[0].set_ylabel("paired candidates")
        figure.suptitle(f"{wind}, prior {prior} deg")
        figure.tight_layout()
        safe_prior = prior.replace(".", "p")
        written.extend(_save(figure, destination / f"{wind}_prior_{safe_prior}"))
    return written


def _separation(rows: list[dict[str, str]], destination: Path) -> list[Path]:
    destination.mkdir(parents=True, exist_ok=True)
    grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[(row["wind"], row["prior_deg"])].append(row)
    labels = []
    residual_rates = []
    fused_rates = []
    support = []
    for key in sorted(grouped):
        group = grouped[key]
        labels.append(f"{key[0]}\n{key[1]} deg")
        residual_rates.append(_ratio(group, "residual_dynamic_rejected", "residual_dynamic_total"))
        fused_rates.append(_ratio(group, "fused_dynamic_rejected", "fused_dynamic_total"))
        support.append(sum(int(row.get("residual_dynamic_total") or 0) for row in group))
    figure, axis = plt.subplots(figsize=(max(8.0, len(labels) * 0.55), 4.8))
    positions = np.arange(len(labels))
    axis.bar(
        positions - 0.18,
        [math.nan if value is None else value for value in residual_rates],
        width=0.36,
        label="Residual-only",
        color="#2563eb",
    )
    axis.bar(
        positions + 0.18,
        [math.nan if value is None else value for value in fused_rates],
        width=0.36,
        label="Fused",
        color="#ea580c",
    )
    for position, residual_rate, fused_rate in zip(
        positions, residual_rates, fused_rates, strict=True
    ):
        if residual_rate is None and fused_rate is None:
            axis.text(
                float(position),
                0.04,
                "unavailable",
                ha="center",
                va="bottom",
                fontsize=7,
                rotation=90,
            )
    axis.set_xticks(positions, labels, rotation=45, ha="right")
    axis.set_ylim(0.0, 1.0)
    axis.set_ylabel("dynamic rejection")
    axis.set_title("Dynamic-correct rejection at >=90% static retention")
    axis.legend(fontsize=8)
    axis.grid(True, axis="y", alpha=0.3)
    note = ", ".join(
        f"{label.splitlines()[0]} n={count}" for label, count in zip(labels, support, strict=True)
    )
    figure.text(0.01, 0.01, f"Support counts: {note}", fontsize=7)
    figure.tight_layout(rect=(0, 0.08, 1, 1))
    return _save(figure, destination / "dynamic_rejection")


def _policy(rows: list[dict[str, str]], destination: Path) -> list[Path]:
    destination.mkdir(parents=True, exist_ok=True)
    kept = sum(int(row.get("score-0p70_kept_total") or 0) for row in rows)
    candidates = sum(int(row.get("score-0p70_candidates_total") or 0) for row in rows)
    kept_scorable = sum(int(row.get("score-0p70_kept_scorable") or 0) for row in rows)
    scorable = sum(int(row.get("score-0p70_scorable_total") or 0) for row in rows)
    figure, axis = plt.subplots(figsize=(7.2, 4.2))
    names = ["all candidates", "scorable only"]
    values = [
        0.0 if candidates == 0 else kept / candidates,
        0.0 if scorable == 0 else kept_scorable / scorable,
    ]
    axis.bar(names, values, color=["#334155", "#0f766e"])
    axis.set_ylim(0.0, 1.0)
    axis.set_ylabel("score >= 0.70 retention")
    axis.set_title(f"kept {kept}/{candidates} candidates; {kept_scorable}/{scorable} scorable")
    axis.grid(True, axis="y", alpha=0.3)
    figure.tight_layout()
    return _save(figure, destination / "score_070_retention")


def _overlays(rows: list[dict[str, str]], destination: Path) -> list[Path]:
    destination.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for row in rows:
        if row.get("status") == "absent" or not row.get("image_a"):
            continue
        image_a = Path(row["image_a"])
        image_b = Path(row["image_b"])
        if not image_a.is_file() or not image_b.is_file():
            raise ValueError(f"missing overlay image {image_a}")
        figure, axes = plt.subplots(1, 2, figsize=(10.5, 4.6))
        axes[0].imshow(_rgb(image_a))
        axes[1].imshow(_rgb(image_b))
        axes[0].scatter([float(row["x_a"])], [float(row["y_a"])], c="#2563eb", s=28)
        axes[1].scatter(
            [float(row["x_b"])], [float(row["y_b"])], c="#ea580c", s=28, label="observed"
        )
        if row.get("expected_x") and row.get("expected_y"):
            axes[1].scatter(
                [float(row["expected_x"])],
                [float(row["expected_y"])],
                c="#16a34a",
                marker="x",
                s=36,
                label="expected",
            )
        for axis in axes:
            axis.set_axis_off()
        axes[1].legend(fontsize=8, loc="lower right")
        figure.suptitle(
            f"{row.get('gallery_role', '')} | {row.get('recording', '')} "
            f"frames {row.get('frame_a', '')}-{row.get('frame_b', '')} "
            f"candidate {row.get('candidate_index', '')}\n"
            f"fused {row.get('fused', '')} residual {row.get('residual_only', '')} "
            f"error {row.get('error_px', '')} px shift {row.get('shift_norm', '')} px",
            fontsize=9,
        )
        figure.tight_layout()
        stem = (
            destination
            / f"{row.get('gallery_role', 'example')}_{row.get('sequence_id', 'sequence')}"
        )
        written.extend(_save(figure, stem))
    return written


def _rgb(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"could not read {path}")
    converted = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return np.asarray(converted)


def _ratio(rows: list[dict[str, str]], numerator: str, denominator: str) -> float | None:
    """Rejection rate. An empty dynamic class is unavailable, not zero."""
    total = sum(float(row.get(denominator) or 0) for row in rows)
    if total == 0:
        return None
    return sum(float(row.get(numerator) or 0) for row in rows) / total


def _read(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise ValueError(f"missing table {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _save(figure: Any, stem: Path) -> list[Path]:
    png = stem.with_suffix(".png")
    svg = stem.with_suffix(".svg")
    figure.savefig(png, dpi=140)
    figure.savefig(svg)
    plt.close(figure)
    return [png, svg]


def _default_out(source: Path) -> Path:
    return repo_root() / "out" / "plots" / "reliability_diagnostics" / source.name


if __name__ == "__main__":
    raise SystemExit(main())
