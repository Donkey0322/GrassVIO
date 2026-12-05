# Third-party stubs type Matplotlib values as Unknown.
# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false
"""Redraw a finished reliability-weight search.

Reads the saved tables only. It does not render a sequence, match features,
score cues, or estimate a pose.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from extract.repo import repo_root
from scripts.analysis.simulation_tables import publish
from scripts.analysis.trajectory_world import SIMULATION_FORMAT


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Redraw reliability-weight search figures.")
    parser.add_argument(
        "--input", type=Path, required=True, help="Directory with the search tables."
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    try:
        written = plot_directory(args.input, args.out)
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    for path in written:
        print(f"wrote {path}")
    return 0


def plot_directory(source: Path, destination: Path) -> list[Path]:
    """Draw the four search figures from tables already stored in ``source``."""
    candidates = _read(source / "candidate_weights.csv")
    summary = _read(source / "summary.csv")
    subgroups = _read(source / "subgroup_summary.csv")
    table = source / "trajectories.csv"
    trajectories = _read(table)
    if not candidates:
        raise ValueError(f"{source / 'candidate_weights.csv'} has no rows")
    destination.mkdir(parents=True, exist_ok=True)
    if trajectories and trajectories[0].get("coordinate_frame") != SIMULATION_FORMAT:
        published = destination / "trajectory_simulation_world.csv"
        simulation = repo_root() / "out/simulation/rgbd/reliability_tuning" / source.name
        publish(table, published, "tuning", simulation)
        trajectories = _read(published)
    written = [
        _weight_search(candidates, destination / "weight_search.png"),
        _pose_errors(summary, destination / "pose_errors.png"),
        _subgroup_errors(
            subgroups,
            destination / "subgroup_errors.png",
            _selected_weight(candidates),
        ),
        _trajectories(
            trajectories,
            destination / "trajectories.png",
            _selected_weight(candidates),
        ),
    ]
    return written


def _weight_search(rows: list[dict[str, str]], path: Path) -> Path:
    alphas = [float(row["alpha"]) for row in rows]
    losses = [float(row["train_loss"]) for row in rows if row["train_loss"]]
    figure, axis = plt.subplots(figsize=(7, 4))
    axis.plot(alphas[: len(losses)], losses, marker="o")
    selected = [row for row in rows if row.get("selected") == "yes"]
    if selected:
        axis.scatter(
            [float(selected[0]["alpha"])],
            [float(selected[0]["train_loss"])],
            s=80,
            zorder=3,
        )
    axis.set_xlabel("alpha")
    axis.set_ylabel("train loss")
    axis.set_title("Spatial weight search")
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)
    return path


def _pose_errors(rows: list[dict[str, str]], path: Path) -> Path:
    test_rows = [row for row in rows if row["split"] == "test"]
    labels = [_label(row) for row in test_rows]
    rotation = [_float_or_nan(row["median_rotation_deg"]) for row in test_rows]
    position = [_float_or_nan(row["median_center_m"]) for row in test_rows]
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].bar(range(len(labels)), rotation)
    axes[1].bar(range(len(labels)), position)
    for axis, title, ylabel in (
        (axes[0], "Median rotation", "degrees"),
        (axes[1], "Median position", "meters"),
    ):
        axis.set_xticks(range(len(labels)))
        axis.set_xticklabels(labels, rotation=45, ha="right")
        axis.set_title(title)
        axis.set_ylabel(ylabel)
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)
    return path


def _subgroup_errors(rows: list[dict[str, str]], path: Path, selected_weight: str) -> Path:
    """Heatmap of the selected candidate's test loss by motion, wind, and bias."""
    chosen = [
        row
        for row in rows
        if row["split"] == "test"
        and row["method"] == "candidate"
        and row.get("weight_id", "") == selected_weight
    ]
    if not chosen:
        chosen = [row for row in rows if row["split"] == "test" and row["method"] == "candidate"]
    if not chosen:
        chosen = [row for row in rows if row["split"] == "test"]
    motions = list(dict.fromkeys(row["motion"] for row in chosen))
    winds = list(dict.fromkeys(row["wind"] for row in chosen))
    biases = sorted({row["prediction_bias_deg"] for row in chosen}, key=float)
    figure, axes = plt.subplots(
        1,
        len(biases),
        figsize=(3.4 * len(biases), 3.6),
        squeeze=False,
        constrained_layout=True,
    )
    for axis, bias in zip(axes[0], biases, strict=True):
        grid = np.full((len(motions), len(winds)), np.nan)
        for row in chosen:
            if row["prediction_bias_deg"] != bias or row["loss"] == "":
                continue
            grid[motions.index(row["motion"]), winds.index(row["wind"])] = float(row["loss"])
        image = axis.imshow(grid, aspect="auto")
        axis.set_xticks(range(len(winds)))
        axis.set_xticklabels(winds, rotation=45, ha="right")
        axis.set_yticks(range(len(motions)))
        axis.set_yticklabels(motions)
        axis.set_title(f"bias {bias} deg")
        figure.colorbar(image, ax=axis, fraction=0.046)
    figure.suptitle("Selected test loss")
    figure.savefig(path)
    plt.close(figure)
    return path


def _selected_weight(rows: list[dict[str, str]]) -> str:
    for row in rows:
        if row.get("selected") == "yes":
            return row["alpha"]
    return ""


def _trajectories(rows: list[dict[str, str]], path: Path, selected_weight: str) -> Path:
    """Zero-bias test paths. One panel per motion, with the same axis scale."""
    kept = [row for row in rows if _trajectory_row(row, selected_weight)]
    motions = list(dict.fromkeys(row.get("motion") or "trajectory" for row in kept))
    if not motions:
        motions = ["trajectory"]
    figure, axes = plt.subplots(
        1,
        len(motions),
        figsize=(4.2 * len(motions), 4.2),
        squeeze=False,
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )
    labeled: set[str] = set()
    for axis, motion in zip(axes[0], motions, strict=True):
        for method in ("off", "residual", "spatial_default", "candidate", "random"):
            sequences = [
                row
                for row in kept
                if row["method"] == method and (row.get("motion") or "trajectory") == motion
            ]
            by_sequence: dict[str, list[dict[str, str]]] = {}
            for row in sequences:
                by_sequence.setdefault(row["sequence_id"], []).append(row)
            for members in by_sequence.values():
                members.sort(key=lambda item: int(item["frame"]))
                axis.plot(
                    [float(item["world_x_m"]) for item in members],
                    [float(item["world_y_m"]) for item in members],
                    label=method if method not in labeled else None,
                )
                labeled.add(method)
        axis.set_aspect("equal", adjustable="box")
        axis.set_title(motion)
        axis.set_xlabel("Simulation world X (m)")
        axis.set_ylabel("Simulation world Y (m)")
    if labeled:
        axes[0][0].legend(fontsize=8)
    figure.suptitle("Test trajectories, zero prediction bias")
    figure.savefig(path)
    plt.close(figure)
    return path


def _trajectory_row(row: dict[str, str], selected_weight: str) -> bool:
    if row["split"] != "test" or row["reached"] != "yes" or row["world_x_m"] == "":
        return False
    if row["prediction_bias_deg"] not in ("0", "0.0"):
        return False
    if row.get("pnp_seed") not in (None, "", "11"):
        return False
    if row["method"] == "random" and row.get("selection_seed") not in (None, "", "11"):
        return False
    if row["method"] == "candidate" and row.get("weight_id") not in (None, "", selected_weight):
        return False
    return row["method"] in ("off", "residual", "spatial_default", "candidate", "random")


def _read(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise ValueError(f"missing table: {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _label(row: dict[str, str]) -> str:
    if row["method"] == "random" and row["selection_seed"]:
        return f"random {row['selection_seed']}"
    if row["weight_id"]:
        return f"{row['method']} {row['weight_id']}"
    return row["method"]


def _float_or_nan(value: str) -> float:
    if value == "":
        return float("nan")
    return float(value)


if __name__ == "__main__":
    raise SystemExit(main())
