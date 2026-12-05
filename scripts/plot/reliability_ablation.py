"""Draw residual-fusion ablation figures from saved tables.

This module does not render, match, score, or solve poses.
"""

# Third-party stubs type Matplotlib values as Unknown.
# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false
# pyright: reportUnknownVariableType=false

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib

from scripts.plot import simulation_frames as sim
from scripts.plot.trajectory_frames import require_world_output

matplotlib.use("Agg")
import matplotlib.pyplot as plt

MAIN_SERIES = (
    ("ground_truth", "Ground truth", "black", "--", "o"),
    ("unfiltered", "RGB-D VO (unfiltered)", "#2563eb", "-", "s"),
    ("new", "RGB-D VO (reliability filtered)", "#ea580c", "-", "^"),
)
COMPARISON_COLORS = {
    "ground": ("black", "--", "o"),
    "unfiltered": ("#2563eb", "-", "s"),
    "new": ("#ea580c", "-", "^"),
    "existing": ("#0f766e", "-", "D"),
    "residual": ("#7c3aed", "--", "v"),
    "random": ("#64748b", ":", "x"),
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Redraw residual-fusion ablation figures.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    sim.add_options(parser)
    supplied = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(supplied)
    require_world_output(parser, args, supplied)
    try:
        destination = args.out or (
            args.input.parent.parent.parent / "plots" / "reliability_ablation" / args.input.name
        )
        written = plot_ablation(
            args.input,
            destination,
            simulation_root=args.simulation_root if args.frame == "simulation-world" else None,
        )
    except (OSError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    for path in written:
        print(path)
    return 0


def plot_ablation(
    source: Path, destination: Path, *, simulation_root: Path | None = None
) -> list[Path]:
    """Write the summary and the three-series case figures."""
    if simulation_root is not None and source.resolve() == destination.resolve():
        raise ValueError("simulation-world plots require a separate --out")
    selection = _read_json(source / "trajectory" / "policy_selection.json")
    if selection is None:
        raise ValueError(f"{source} has no frozen trajectory policy")
    policy_id = str(selection["reported_policy_id"])
    existing_id = str(selection.get("existing_policy_id", "score-0.70"))
    destination.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for split in ("trajectory", "evaluation"):
        cases = _read_csv(source / split / "cases.csv")
        if not cases and split == "evaluation":
            continue
        if not cases:
            raise ValueError(f"{source / split} has no cases")
        written.extend(_summary(cases, policy_id, existing_id, destination / split))
        showcases = _showcases(cases, policy_id)
        if not showcases:
            continue
        related = {
            case["case_id"]: _siblings(source, split, case, policy_id, existing_id)
            for case in showcases
        }
        case_ids = {case_id for mapping in related.values() for case_id in mapping.values()}
        frames = _stream_many(source, split, case_ids, "pairs.csv")
        paths = _stream_many(source, split, case_ids, "trajectories.csv")
        for case in showcases:
            folder = destination / split / "cases" / _readable(case["case_id"])
            folder.mkdir(parents=True, exist_ok=True)
            frame_label = sim.CAMERA
            plotted_paths = paths
            if simulation_root is not None:
                controls = {
                    row["case_id"]: row for row in _read_csv(source / "controls" / "cases.csv")
                }
                split_cases = {row["case_id"]: row for row in cases}
                by_id = {**controls, **split_cases}
                ids = {case["case_id"], *related[case["case_id"]].values()}
                plotted_paths = {}
                for item in sorted(ids & paths.keys()):
                    sibling = by_id[item]
                    if sibling["sequence_id"] != case["sequence_id"]:
                        raise ValueError(f"{item}: control does not share {case['sequence_id']}")
                    tables = split if item in split_cases else "controls"
                    plotted_paths[item] = sim.case_rows(
                        paths[item],
                        sibling,
                        simulation_root,
                        source / tables / "trajectories.csv",
                        folder / "world_data" / item,
                    )
                frame_label = sim.WORLD
            written.extend(_draw_main(case, frames, plotted_paths, folder, frame_label))
            written.extend(
                _draw_comparison(
                    case, related[case["case_id"]], frames, plotted_paths, folder, frame_label
                )
            )
    if not written:
        raise ValueError(f"{source} has no trajectory cases to draw")
    return written


def _summary(
    cases: list[dict[str, str]], policy_id: str, existing_id: str, destination: Path
) -> list[Path]:
    destination.mkdir(parents=True, exist_ok=True)
    wanted = ["unfiltered", existing_id, policy_id]
    winds = sorted({row["wind"] for row in cases})
    figure, axis = plt.subplots(figsize=(10.5, 4.8))
    positions = list(range(len(winds)))
    width = 0.25
    for offset, policy in enumerate(wanted):
        values = [_mean_metric(cases, policy, wind, "position_rmse_m") for wind in winds]
        axis.bar(
            [position + (offset - 1) * width for position in positions],
            [math.nan if value is None else value * 1000.0 for value in values],
            width=width,
            label=policy,
        )
    axis.set_xticks(positions, winds, rotation=30, ha="right")
    axis.set_ylabel("position RMSE (mm)")
    axis.set_title("Mean completed-path position RMSE by wind")
    axis.legend(fontsize=8)
    axis.grid(True, axis="y", alpha=0.3)
    figure.tight_layout()
    written = _save(figure, destination / "position_rmse_by_wind")
    lines = [
        "# Ablation trajectory summary",
        "",
        "Position RMSE is the root mean square of per-frame camera-center error",
        "after frame 0 on a completed path. It is not the endpoint error.",
        "Recordings are averaged with equal weight.",
        "",
        (
            "| policy | wind | cases | complete | position RMSE m | "
            "orientation RMS deg | endpoint m | kept fraction |"
        ),
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for policy in sorted({row["policy_id"] for row in cases}):
        for wind in winds:
            group = [row for row in cases if row["policy_id"] == policy and row["wind"] == wind]
            if not group:
                continue
            complete = sum(row["complete"] == "yes" for row in group)
            lines.append(
                "| "
                + " | ".join(
                    (
                        policy,
                        wind,
                        str(len(group)),
                        f"{complete}/{len(group)}",
                        _fmt(_mean_metric(cases, policy, wind, "position_rmse_m")),
                        _fmt(_mean_metric(cases, policy, wind, "orientation_rms_deg")),
                        _fmt(_mean_metric(cases, policy, wind, "terminal_position_m")),
                        _fmt(_mean_metric(cases, policy, wind, "kept_fraction")),
                    )
                )
                + " |"
            )
    (destination / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    written.append(destination / "summary.md")
    return written


def _draw_main(
    case: dict[str, str],
    frames: dict[str, list[dict[str, str]]],
    paths: dict[str, list[dict[str, str]]],
    folder: Path,
    frame_label: str,
) -> list[Path]:
    case_id = case["case_id"]
    motion = frames.get(case_id, [])
    trajectory = paths.get(case_id, [])
    if not motion or not trajectory:
        raise ValueError(f"{case_id} is missing pair or trajectory rows")
    written = _draw_motion(motion, case, folder / "motion_comparison", MAIN_SERIES, "new")
    written.extend(
        _draw_trajectory(
            trajectory, case, folder / "trajectory_comparison", MAIN_SERIES, "new", frame_label
        )
    )
    return written


def _draw_comparison(
    case: dict[str, str],
    siblings: dict[str, str],
    frames: dict[str, list[dict[str, str]]],
    paths: dict[str, list[dict[str, str]]],
    folder: Path,
    frame_label: str,
) -> list[Path]:
    order = (
        ("ground", "Ground truth", case["case_id"], "ground_truth"),
        ("unfiltered", "RGB-D VO (unfiltered)", case["case_id"], "unfiltered"),
        ("new", "RGB-D VO (reliability filtered)", siblings.get("new", ""), "filtered"),
        ("existing", "Existing fusion", siblings.get("existing", ""), "filtered"),
        ("residual", "Residual-only", siblings.get("residual", ""), "filtered"),
        ("random", "Random", siblings.get("random", ""), "filtered"),
    )
    usable: list[tuple[str, str, str, str, str, str]] = []
    for key, label, case_id, method in order:
        if not case_id or case_id not in frames:
            continue
        color, linestyle, _marker = COMPARISON_COLORS[key]
        usable.append((key, label, case_id, method, color, linestyle))
    if len(usable) < 2:
        return []
    return _draw_overlay(usable, frames, paths, case, folder, frame_label)


def _draw_overlay(
    usable: list[tuple[str, str, str, str, str, str]],
    frames: dict[str, list[dict[str, str]]],
    paths: dict[str, list[dict[str, str]]],
    case: dict[str, str],
    folder: Path,
    frame_label: str,
) -> list[Path]:
    figure, axes = plt.subplots(1, 2, figsize=(11.4, 4.8))
    path_figure, path_axes = plt.subplots(1, 2, figsize=(11.4, 5.2))
    for _key, label, case_id, method, color, linestyle in usable:
        motion = [row for row in frames[case_id] if row["method"] == method]
        motion.sort(key=lambda row: int(row["pair_index"]))
        _plot(
            axes[0],
            [float(row["time_s"]) for row in motion],
            [_optional(row.get("rotation_magnitude_deg")) for row in motion],
            label,
            color,
            linestyle,
            "o",
        )
        _plot(
            axes[1],
            [float(row["time_s"]) for row in motion],
            [_optional(row.get("displacement_mm")) for row in motion],
            label,
            color,
            linestyle,
            "o",
        )
        trajectory = [row for row in paths[case_id] if row["method"] == method]
        trajectory.sort(key=lambda row: int(row["frame"]))
        _plot(
            path_axes[0],
            [_optional(row.get("x_m")) for row in trajectory],
            [_optional(row.get("y_m")) for row in trajectory],
            label,
            color,
            linestyle,
            "o",
        )
        _plot(
            path_axes[1],
            [_optional(row.get("x_m")) for row in trajectory],
            [_optional(row.get("z_m")) for row in trajectory],
            label,
            color,
            linestyle,
            "o",
        )
    for axis in axes:
        axis.set_xlabel("time (s)")
        axis.grid(True, alpha=0.3)
        axis.legend(fontsize=7)
    axes[0].set_ylabel("rotation magnitude (deg)")
    axes[1].set_ylabel("camera-center displacement (mm)")
    figure.suptitle(_title(case) + " | controls", fontsize=10)
    figure.tight_layout()
    written = _save(figure, folder / "motion_controls")
    for axis in path_axes:
        axis.set_aspect("equal", adjustable="box")
        axis.grid(True, alpha=0.3)
    path_axes[0].set_xlabel("X (m)")
    path_axes[0].set_ylabel("Y (m)")
    path_axes[1].set_xlabel("X (m)")
    path_axes[1].set_ylabel("Z (m)")
    path_axes[0].set_title(sim.projection(1, frame_label))
    path_axes[1].set_title(sim.projection(2, frame_label))
    path_axes[1].legend(fontsize=7, loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    path_figure.suptitle(f"{case['recording']} controls · {frame_label}", fontsize=10)
    path_figure.tight_layout(rect=(0.0, 0.02, 0.78, 0.94))
    written.extend(_save(path_figure, folder / "trajectory_controls"))
    return written


def _draw_motion(
    rows: list[dict[str, str]],
    case: dict[str, str],
    stem: Path,
    series: tuple[tuple[str, str, str, str, str], ...],
    filtered_name: str,
) -> list[Path]:
    figure, axes = plt.subplots(1, 2, figsize=(11.4, 4.8))
    for method, label, color, linestyle, marker in series:
        stored = "filtered" if method == filtered_name else method
        method_rows = sorted(
            (row for row in rows if row["method"] == stored),
            key=lambda row: int(row["pair_index"]),
        )
        times = [float(row["time_s"]) for row in method_rows]
        rotation = [_optional(row.get("rotation_magnitude_deg")) for row in method_rows]
        displacement = [_optional(row.get("displacement_mm")) for row in method_rows]
        _plot(axes[0], times, rotation, label, color, linestyle, marker)
        _plot(axes[1], times, displacement, label, color, linestyle, marker)
    axes[0].set_ylabel("rotation magnitude (deg)")
    axes[1].set_ylabel("camera-center displacement (mm)")
    for axis in axes:
        axis.set_xlabel("time (s)")
        axis.grid(True, alpha=0.3)
        axis.legend(fontsize=8)
    figure.suptitle(_title(case), fontsize=10)
    figure.tight_layout()
    return _save(figure, stem)


def _draw_trajectory(
    rows: list[dict[str, str]],
    case: dict[str, str],
    stem: Path,
    series: tuple[tuple[str, str, str, str, str], ...],
    filtered_name: str,
    frame_label: str,
) -> list[Path]:
    figure, axes = plt.subplots(1, 2, figsize=(11.4, 5.2))
    for method, label, color, linestyle, marker in series:
        stored = "filtered" if method == filtered_name else method
        method_rows = sorted(
            (row for row in rows if row["method"] == stored),
            key=lambda row: int(row["frame"]),
        )
        xs = [_optional(row.get("x_m")) for row in method_rows]
        ys = [_optional(row.get("y_m")) for row in method_rows]
        zs = [_optional(row.get("z_m")) for row in method_rows]
        _plot(axes[0], xs, ys, label, color, linestyle, marker)
        _plot(axes[1], xs, zs, label, color, linestyle, marker)
    axes[0].set_xlabel("X (m)")
    axes[0].set_ylabel("Y (m)")
    axes[1].set_xlabel("X (m)")
    axes[1].set_ylabel("Z (m)")
    axes[0].set_title(sim.projection(1, frame_label))
    axes[1].set_title(sim.projection(2, frame_label))
    for axis in axes:
        axis.set_aspect("equal", adjustable="box")
        axis.grid(True, alpha=0.3)
    axes[1].legend(fontsize=8, loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    figure.suptitle(f"{case['recording']} · {frame_label}", fontsize=10)
    figure.tight_layout(rect=(0.0, 0.0, 0.78, 0.96))
    return _save(figure, stem)


def _showcases(cases: list[dict[str, str]], policy_id: str) -> list[dict[str, str]]:
    targets = (("none", 0.0), ("local_high_area", 1.0), ("coherent_high_area", 0.0))
    chosen: list[dict[str, str]] = []
    for wind, prior in targets:
        matches = [
            row
            for row in cases
            if row["policy_id"] == policy_id
            and row["wind"] == wind
            and abs(float(row["bias_deg"]) - prior) < 1e-9
            and row["field_seed"] == "11"
            and row["pnp_seed"] == "11"
        ]
        if matches:
            chosen.append(sorted(matches, key=lambda row: row["recording"])[0])
    return chosen


def _siblings(
    source: Path,
    split: str,
    case: dict[str, str],
    policy_id: str,
    existing_id: str,
) -> dict[str, str]:
    folders = [split]
    if split == "trajectory":
        folders.append("controls")
    rows: list[dict[str, str]] = []
    for folder in folders:
        rows.extend(_read_csv(source / folder / "cases.csv"))
    mapping = {"new": case["case_id"]}
    for row in rows:
        if not _same_condition(row, case):
            continue
        if row["policy_id"] == existing_id:
            mapping["existing"] = row["case_id"]
        elif row["policy_id"].startswith("residual-"):
            mapping["residual"] = row["case_id"]
        elif row["policy_id"].startswith("random-"):
            mapping["random"] = row["case_id"]
        elif row["policy_id"] == policy_id:
            mapping["new"] = row["case_id"]
    return mapping


def _stream_many(
    source: Path, split: str, case_ids: set[str], name: str
) -> dict[str, list[dict[str, str]]]:
    grouped: dict[str, list[dict[str, str]]] = {case_id: [] for case_id in case_ids}
    folders = [split]
    if split == "trajectory":
        folders.append("controls")
    for folder in folders:
        found = _stream(source / folder / name, case_ids)
        for case_id, rows in found.items():
            if not grouped[case_id]:
                grouped[case_id] = rows
    return grouped


def _same_condition(row: dict[str, str], case: dict[str, str]) -> bool:
    return (
        row["recording"] == case["recording"]
        and row["wind"] == case["wind"]
        and row["field_seed"] == case["field_seed"]
        and row["pnp_seed"] == case["pnp_seed"]
        and abs(float(row["bias_deg"]) - float(case["bias_deg"])) < 1e-9
    )


def _mean_metric(cases: list[dict[str, str]], policy: str, wind: str, column: str) -> float | None:
    grouped: dict[str, list[float]] = {}
    for row in cases:
        if row["policy_id"] != policy or row["wind"] != wind or row["complete"] != "yes":
            continue
        value = _optional(row.get(column))
        if value is None:
            continue
        grouped.setdefault(row["recording"], []).append(value)
    if not grouped:
        return None
    recording_means = [sum(values) / len(values) for values in grouped.values()]
    return sum(recording_means) / len(recording_means)


def _stream(path: Path, case_ids: set[str]) -> dict[str, list[dict[str, str]]]:
    grouped: dict[str, list[dict[str, str]]] = {case_id: [] for case_id in case_ids}
    if not path.is_file():
        return grouped
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            bucket = grouped.get(row["case_id"])
            if bucket is not None:
                bucket.append(row)
    return grouped


def _plot(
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
        if x_value is None or y_value is None:
            plotted_x.append(math.nan)
            plotted_y.append(math.nan)
            continue
        plotted_x.append(x_value)
        plotted_y.append(y_value)
    axis.plot(
        plotted_x,
        plotted_y,
        label=label,
        color=color,
        linestyle=linestyle,
        marker=marker,
        markevery=max(1, len(plotted_x) // 8),
        linewidth=1.6,
        markersize=4.5,
    )


def _title(case: dict[str, str]) -> str:
    return (
        f"{case.get('recording', '')} frame {case.get('source_frame', '')} | "
        f"{case.get('wind', '')} | field {case.get('field_seed', '')} | "
        f"PnP {case.get('pnp_seed', '')} | prior {float(case.get('bias_deg', '0')):.1f} deg"
    )


def _save(figure: Any, stem: Path) -> list[Path]:
    written = []
    for suffix in (".png", ".svg"):
        path = stem.with_suffix(suffix)
        figure.savefig(path, dpi=140, bbox_inches="tight")
        written.append(path)
    plt.close(figure)
    return written


def _fmt(value: float | None) -> str:
    return "unavailable" if value is None else f"{value:.6g}"


def _optional(value: str | None) -> float | None:
    if value is None or value == "":
        return None
    number = float(value)
    if number != number:
        return None
    return number


def _readable(case_id: str) -> str:
    safe = "".join(
        character if character.isalnum() or character in "-_." else "_" for character in case_id
    )
    return safe[:180]


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    loaded: object = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        return None
    return loaded


if __name__ == "__main__":
    raise SystemExit(main())
