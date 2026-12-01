"""Figures for the mixed-wind reliability experiment."""

# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from channels.rgbd.reliability.mixed_wind import CLASSES
from channels.rgbd.simulation.files import filename
from extract.repo import repo_root

CLASS_COLORS = ("#50d5d1", "#ffbc61", "#ff7396")
METHODS = ("unfiltered", "full", "residual-only")
METHOD_COLORS = ("#8595a7", "#176db3", "#bc521f")
METRICS = (
    ("position_rmse_m", "Position RMSE (mm)", 1000),
    ("orientation_rms_deg", "Orientation RMS (°)", 1),
    ("terminal_position_m", "Endpoint error (mm)", 1000),
)


def write_figures(
    stage: Path,
    sources: list[dict[str, Any]],
    summaries: list[dict[str, Any]],
    point_stats: list[dict[str, Any]],
    settings: dict[str, Any],
) -> None:
    source = sources[0]
    recording = source["recording"]
    with np.load(stage / recording / "mixed/candidates.npz") as archive:
        pair_index = 7
        mask = archive["pair_index"] == pair_index
        points = archive["target_original_px"][mask]
        delta = archive["delta_px"][mask]
        classes = archive["category"][mask]
        frame = int(archive["target_frame"][mask][0])
    image = plt.imread(repo_root() / source["sequence_path"] / "dataset/rgb" / filename(frame, 6))
    height, width = image.shape[:2]
    figure, axis = plt.subplots(figsize=(10, 7), layout="constrained")
    axis.imshow(image)
    axis.imshow(np.zeros((height, width)), cmap="gray", vmin=0, vmax=1, alpha=0.42)
    for name, style in (("coherent_roi", CLASS_COLORS[0]), ("local_roi", CLASS_COLORS[1])):
        left, top, right, bottom = settings[name]
        axis.add_patch(
            Rectangle(
                (left * width, top * height),
                (right - left) * width,
                (bottom - top) * height,
                fill=False,
                edgecolor=style,
                alpha=0.7,
                linestyle="--",
            )
        )
    for code, (name, color) in enumerate(zip(CLASSES[1:], CLASS_COLORS, strict=True), start=1):
        active = np.flatnonzero(classes == code)
        every = max(1, int(np.ceil(len(active) / 50)))
        shown = active[::every]
        axis.quiver(
            *points[shown].T,
            *delta[shown].T,
            color=color,
            angles="xy",
            scale_units="xy",
            scale=0.25,
            width=0.003,
            headwidth=3.2,
        )
        axis.plot([], [], color=color, label=f"{name.title()} · {len(active):,} active")
    axis.legend(loc="upper right", facecolor="#eff3f8", framealpha=0.96)
    axis.set(
        xlim=(0, width - 1),
        ylim=(height - 1, 0),
        xlabel="Target x (px)",
        ylabel="Target y (px)",
        title=f"{recording} · frames {frame - 1}–{frame} · sampled arrows enlarged 4×",
    )
    figure.savefig(stage / "mixed_pair.svg")
    plt.close(figure)

    _comparison(stage / "comparison.svg", sources, summaries, point_stats)


def _comparison(
    path: Path,
    sources: list[dict[str, Any]],
    summaries: list[dict[str, Any]],
    point_stats: list[dict[str, Any]],
) -> None:
    priors = sorted({row["prior_deg"] for row in summaries})
    figure, axes = plt.subplots(
        len(priors),
        len(sources),
        squeeze=False,
        figsize=(6.6 * len(sources), 3.8 * len(priors)),
        layout="constrained",
    )
    for row_index, prior in enumerate(priors):
        for col_index, source in enumerate(sources):
            recording = source["recording"]
            axis = axes[row_index, col_index]
            selection = {
                (row["method"], row["class"]): row
                for row in point_stats
                if (row["recording"], row["prior_deg"], row["condition"])
                == (recording, prior, "mixed")
            }
            trajectory = {
                row["method"]: row
                for row in summaries
                if (row["recording"], row["prior_deg"], row["condition"])
                == (recording, prior, "mixed")
            }
            x = np.arange(4)
            for offset, (method, color) in enumerate(zip(METHODS, METHOD_COLORS, strict=True)):
                values = [selection[method, name]["rejection_rate"] for name in CLASSES[1:]]
                values.append(selection[method, "static_correct"]["retention_rate"])
                axis.bar(
                    x + (offset - 1) * 0.26,
                    [np.nan if value is None else 100 * value for value in values],
                    width=0.24,
                    color=color,
                    label=method,
                )
            axis.set(title=f"{recording} · {prior:g}° prior", ylabel="Rate (%)", ylim=(0, 119))
            axis.set_xticks(
                x, ("Coherent\nexcluded", "Local\nexcluded", "Scattered\nexcluded", "Static\nkept")
            )
            axis.grid(axis="y", color="#dce4ec", alpha=0.7)
            axis.set_axisbelow(True)
            axis.legend(loc="upper left", ncols=3, frameon=False, fontsize=8)
            notes: list[str] = []
            for method in METHODS:
                outcome = trajectory[method]
                if outcome["status"] == "complete":
                    pos, angle, endpoint = [
                        f"{outcome[key] * factor:.3g}" for key, _, factor in METRICS
                    ]
                    notes.append(f"{method} · {pos} mm / {angle}° / {endpoint} mm")
                else:
                    last = int(outcome["reached_frames"]) - 1
                    notes.append(f"{method} · stopped at frame {last}")
            axis.set_xlabel("Position RMSE / orientation RMS / endpoint\n" + "\n".join(notes))
    figure.suptitle("Mixed wind · same per-pair point count for full and residual-only")
    figure.savefig(path)
    plt.close(figure)
