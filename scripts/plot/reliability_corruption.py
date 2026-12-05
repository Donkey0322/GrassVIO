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

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes

from channels.rgbd.method.errors import FeatureError
from channels.rgbd.simulation.sequence import load_views, read_color
from channels.rgbd.trajectory.evaluation import truth_trajectory
from scripts.plot import simulation_frames as sim
from scripts.plot.display_labels import public_label
from scripts.plot.trajectory_frames import require_world_output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    sim.add_options(parser)
    supplied = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(supplied)
    require_world_output(parser, args, supplied)
    try:
        source = args.input
        run = source if (source / "trajectory").is_dir() else source.parent
        if not (run / "trajectory").is_dir() and not (run / "smoke").is_dir():
            run = source
        destination = args.out or _default_plot_dir(run)
        if args.frame == "simulation-world" and run.resolve() == destination.resolve():
            raise ValueError("simulation-world plots require a separate --out")
        _draw_run(run, destination, args.simulation_root, args.frame == "simulation-world")
        print(destination)
        return 0
    except (OSError, FeatureError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


def _default_plot_dir(run: Path) -> Path:
    out = run.parents[4] if len(run.parents) > 4 else run.parent
    for parent in (run, *run.parents):
        if parent.name == "out":
            out = parent
            break
    return out / "plots" / "reliability_corruption" / run.name


def _draw_run(run: Path, destination: Path, root: Path, world: bool) -> None:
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
        _draw_trajectories(trajectories, destination / "trajectories", root, world)
    elif world:
        raise ValueError(f"{trajectories}: missing saved paths for simulation-world")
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


def _draw_trajectories(path: Path, destination: Path, root: Path, world: bool) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    groups: dict[tuple[str, str, str, str], list[dict[str, str]]] = {}
    for row in rows:
        pattern, fraction, prior = row["pattern"], row["fraction"], row["prior_deg"]
        shown = (pattern == "zero" and fraction == "0.00") or (
            pattern in {"clustered_coherent", "scattered_random"} and fraction in {"0.10", "0.65"}
        )
        if shown and float(prior) == 0.0:
            groups.setdefault((row["recording"], pattern, fraction, prior), []).append(row)
    frame_sources: dict[str, tuple[Path, dict[str, Any], dict[str, object]] | None] = {}
    for (recording, pattern, fraction, prior), selected in sorted(groups.items()):
        if recording not in frame_sources:
            try:
                frame_sources[recording] = sim.stage_sequence(
                    path.parent, root, recording, "corruption"
                )
            except (OSError, ValueError, KeyError):
                if world:
                    raise
                frame_sources[recording] = None
        source = frame_sources[recording]
        name = f"{recording}_{pattern}_{fraction}_prior{prior}"
        truth: list[dict[str, str]] = []
        if source is not None:
            sequence, metadata, evidence = source
            frames = {int(row["frame"]) for row in selected}
            views = load_views(sequence / "truth" / "poses.csv")
            canonical = selected[0].get("coordinate_frame") == sim.SIMULATION_FORMAT
            points = views if canonical else truth_trajectory(views)
            columns = tuple(f"world_{col}" for col in sim.COLUMNS) if canonical else sim.COLUMNS
            for point in points:
                if point.center is not None and point.index in frames:
                    truth.append(
                        {
                            **selected[0],
                            "method": "ground-truth",
                            "frame": str(point.index),
                            "reached": "yes",
                            "position_error_m": "",
                            "timestamp_ns": str(point.index * int(metadata["interval_ns"])),
                            **dict(zip(columns, map(str, point.center.tolist()), strict=True)),
                        }
                    )
            if world:
                drawn = sim.convert_rows(
                    [*truth, *selected],
                    sequence,
                    metadata,
                    path,
                    destination / "world_data" / name,
                    evidence,
                )
                truth, selected = drawn[: len(truth)], drawn[len(truth) :]
        _one_trajectory(
            selected, destination / f"{name}.png", truth, sim.WORLD if world else sim.CAMERA
        )


def _one_trajectory(
    rows: list[dict[str, str]],
    path: Path,
    truth: list[dict[str, str]],
    frame_label: str,
) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    path_axis = axes[0]
    error_axis = axes[1]
    assert isinstance(path_axis, Axes)
    assert isinstance(error_axis, Axes)
    vertical = "y_m" if frame_label == sim.WORLD else "z_m"
    if truth:
        path_axis.plot(
            [float(item["x_m"]) for item in truth],
            [float(item[vertical]) for item in truth],
            color="black",
            linestyle="--",
            label="Ground truth",
        )
    styles = {
        "unfiltered": ("#2563eb", public_label("unfiltered")),
        "existing-ranked-0.90": ("#ea580c", "Reliability filtered (baseline)"),
        "rw0.50-ranked-0.90": ("#16a34a", public_label("searched")),
        "random-11-ranked-0.90": ("#6b7280", "Random selection"),
        "oracle-remove": ("#7c3aed", "Oracle removal"),
    }
    for method, (color, label) in styles.items():
        series = sorted(
            (row for row in rows if row["method"] == method),
            key=lambda row: int(row["frame"]),
        )
        if not series:
            continue
        xs = [float(row["x_m"]) if row["reached"] == "yes" else np.nan for row in series]
        ys = [float(row[vertical]) if row["reached"] == "yes" else np.nan for row in series]
        path_axis.plot(xs, ys, color=color, label=label)
        matched = [row for row in series if row["position_error_m"]]
        error_axis.plot(
            [int(row["frame"]) for row in matched],
            [float(row["position_error_m"]) * 1000 for row in matched],
            color=color,
        )
    path_axis.set_aspect("equal", adjustable="datalim")
    path_axis.set_xlabel("X (m)")
    path_axis.set_ylabel("Y (m)" if vertical == "y_m" else "Z (m)")
    path_axis.set_title(sim.projection(1 if vertical == "y_m" else 2, frame_label))
    figure.suptitle(f"{rows[0]['recording']} · {frame_label}")
    path_axis.legend(fontsize=7)
    error_axis.set_xlabel("frame")
    error_axis.set_ylabel("position error (mm)")
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)


if __name__ == "__main__":
    raise SystemExit(main())
