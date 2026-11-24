"""Draw coordinate-contamination figures from saved tables.

This module does not match, score, or solve poses.
"""

# Third-party stubs type Matplotlib values as Unknown.
# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false
# pyright: reportUnknownVariableType=false

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes

from channels.rgbd.method.errors import FeatureError
from channels.rgbd.simulation.sequence import load_views, read_color
from channels.rgbd.trajectory.evaluation import truth_trajectory
from extract.repo import repo_root


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    try:
        source = args.input
        run = source if (source / "trajectory").is_dir() else source.parent
        if not (run / "trajectory").is_dir() and not (run / "smoke").is_dir():
            run = source
        destination = args.out or _default_plot_dir(run)
        _draw_run(run, destination)
        print(destination)
        return 0
    except (OSError, FeatureError, ValueError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


def _default_plot_dir(run: Path) -> Path:
    out = run.parents[4] if len(run.parents) > 4 else run.parent
    for parent in (run, *run.parents):
        if parent.name == "out":
            out = parent
            break
    return out / "plots" / "reliability_corruption" / run.name


def _draw_run(run: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    for folder in ("pairs", "smoke", "trajectory"):
        points = run / folder / "points"
        if not points.is_dir():
            continue
        for path in sorted(points.glob("*.json")):
            payload = json.loads(path.read_text(encoding="utf-8"))
            _draw_example(payload, destination / "perturbation_examples", f"{folder}_{path.stem}")
    trajectories = run / "trajectory" / "trajectories.csv"
    if trajectories.is_file():
        _draw_trajectories(trajectories, destination / "trajectories")
    (destination / "index.md").write_text(
        "\n".join(
            (
                "# Coordinate contamination",
                "",
                "These figures read saved coordinates and trajectories.",
                "The RGB crop is the original frame. Arrows are injected coordinate offsets.",
                "This is not a physical wind rendering.",
                "",
            )
        ),
        encoding="utf-8",
    )


def _draw_example(payload: dict[str, Any], destination: Path, stem: str) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    image = read_color(Path(str(payload["image"])))
    original = np.array(payload["original_xy"], dtype=np.float64)
    altered = np.array(payload["altered_xy"], dtype=np.float64)
    if len(original) == 0:
        return
    center = np.median(original, axis=0)
    half = 80
    x0 = int(max(0, center[0] - half))
    y0 = int(max(0, center[1] - half))
    crop = image[y0 : y0 + 2 * half, x0 : x0 + 2 * half]
    figure, axis = plt.subplots(figsize=(6, 6))
    axis.imshow(crop[:, :, ::-1])
    axis.scatter(original[:, 0] - x0, original[:, 1] - y0, c="#2563eb", s=18, label="Original")
    axis.scatter(altered[:, 0] - x0, altered[:, 1] - y0, c="#ea580c", s=18, label="Altered")
    for start, stop in zip(original, altered, strict=True):
        axis.annotate(
            "",
            xy=(stop[0] - x0, stop[1] - y0),
            xytext=(start[0] - x0, start[1] - y0),
            arrowprops={"arrowstyle": "->", "color": "#111827", "lw": 0.8},
        )
    axis.set_title(_example_title(payload), fontsize=9)
    axis.legend(loc="upper right")
    axis.set_xlim(0, crop.shape[1])
    axis.set_ylim(crop.shape[0], 0)
    figure.tight_layout()
    figure.savefig(destination / f"{stem}.png", dpi=140)
    plt.close(figure)


def _example_title(payload: dict[str, Any]) -> str:
    identity: list[str] = []
    for key in ("recording", "source_recording"):
        if payload.get(key):
            identity.append(str(payload[key]))
            break
    frame = payload.get("frame", payload.get("source_frame"))
    if frame not in (None, ""):
        identity.append(f"frame {frame}")
    pattern = payload.get("pattern") or payload.get("contamination")
    if pattern:
        identity.append(str(pattern))
    if not identity:
        return "Injected correspondence offsets"
    return "Injected correspondence offsets (" + ", ".join(identity) + ")"


def _draw_trajectories(path: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    keys = {
        (row["recording"], row["pattern"], row["fraction"], row["prior_deg"], row["method"])
        for row in rows
    }
    wanted = [
        key
        for key in sorted(keys)
        if key[1] in {"zero", "clustered_coherent", "scattered_random"} and key[3] == "0.0"
    ]
    for recording, pattern, fraction, prior, _method in wanted:
        if pattern == "zero" and fraction != "0.00":
            continue
        if pattern != "zero" and fraction not in {"0.10", "0.65"}:
            continue
        selected = [
            row
            for row in rows
            if row["recording"] == recording
            and row["pattern"] == pattern
            and row["fraction"] == fraction
            and row["prior_deg"] == prior
        ]
        name = f"{recording}_{pattern}_{fraction}_prior{prior}.png"
        _one_trajectory(selected, destination / name, _truth_centers(recording))


def _truth_centers(recording: str) -> list[tuple[float, float]] | None:
    frame = "000030" if recording == "20261007_075947" else "000020"
    poses = (
        repo_root()
        / "out/simulation/rgbd/reliability_loop"
        / f"{recording}_f{frame}_primary_none_s11_n121"
        / "truth"
        / "poses.csv"
    )
    if not poses.is_file():
        return None
    centers = []
    for frame_pose in truth_trajectory(load_views(poses)):
        if frame_pose.center is None:
            return None
        centers.append((float(frame_pose.center[0]), float(frame_pose.center[2])))
    return centers


def _one_trajectory(
    rows: list[dict[str, str]],
    path: Path,
    truth: list[tuple[float, float]] | None,
) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    path_axis = axes[0]
    error_axis = axes[1]
    assert isinstance(path_axis, Axes)
    assert isinstance(error_axis, Axes)
    if truth:
        path_axis.plot(
            [item[0] for item in truth],
            [item[1] for item in truth],
            color="black",
            linestyle="--",
            label="Ground truth",
        )
    colors = {
        "unfiltered": "#2563eb",
        "existing-ranked-0.90": "#ea580c",
        "rw0.50-ranked-0.90": "#16a34a",
        "random-11-ranked-0.90": "#6b7280",
        "oracle-remove": "#7c3aed",
    }
    for method, color in colors.items():
        series = [row for row in rows if row["method"] == method and row["reached"] == "yes"]
        if not series:
            continue
        xs = [float(row["x_m"]) for row in series]
        zs = [float(row["z_m"]) for row in series]
        path_axis.plot(xs, zs, color=color, label=method)
        errors = [
            float(row["position_error_m"]) * 1000 for row in series if row["position_error_m"]
        ]
        frames = [int(row["frame"]) for row in series[: len(errors)]]
        error_axis.plot(frames, errors, color=color)
    path_axis.set_aspect("equal", adjustable="datalim")
    path_axis.set_xlabel("x (m)")
    path_axis.set_ylabel("z (m)")
    path_axis.legend(fontsize=7)
    error_axis.set_xlabel("frame")
    error_axis.set_ylabel("position error (mm)")
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)


if __name__ == "__main__":
    raise SystemExit(main())
