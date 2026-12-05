"""Draw the joint weight search from saved tables.

The figure uses one coordinate frame and one scale for the ground-truth path,
the unfiltered path, and the searched path. It does not align or rescale each
trajectory on its own.
"""

# Matplotlib values are typed as Unknown.
# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false
# pyright: reportUnknownVariableType=false, reportUnknownLambdaType=false
# pyright: reportPrivateImportUsage=false

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from channels.rgbd.method.errors import FeatureError
from scripts.plot import simulation_frames as sim
from scripts.plot.display_labels import public_label, require_public
from scripts.plot.trajectory_frames import require_world_output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Plot a saved joint weight search.")
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--recording", help="Demo recording already present in the stage table.")
    parser.add_argument("--condition", help="Demo condition already present in the stage table.")
    parser.add_argument("--prior-deg", type=float, help="Demo prior in degrees.")
    parser.add_argument(
        "--recordings",
        nargs="+",
        help="Optional subset of recordings for the summary grids.",
    )
    sim.add_options(parser)
    supplied = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(supplied)
    require_world_output(parser, args, supplied)
    try:
        stage = args.stage if args.stage.is_absolute() else Path.cwd() / args.stage
        destination = args.out or _default_output(stage)
        written = plot_stage(
            stage,
            destination,
            recording=args.recording,
            condition=args.condition,
            prior_deg=args.prior_deg,
            recordings=args.recordings,
            simulation_root=args.simulation_root if args.frame == "simulation-world" else None,
        )
    except (OSError, FeatureError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"wrote {len(written)} files to {destination}", flush=True)
    return 0


def plot_stage(
    stage: Path,
    destination: Path,
    *,
    recording: str | None = None,
    condition: str | None = None,
    prior_deg: float | None = None,
    recordings: list[str] | None = None,
    simulation_root: Path | None = sim.DEFAULT_LOOP_ROOT,
) -> list[Path]:
    """Read ``stage`` and write figures plus an H.264 demo."""
    decision = json.loads((stage / "decision.json").read_text(encoding="utf-8"))
    frames = _rows(stage / "frames.csv")
    view_count = str(decision["view_count"])
    frames = [row for row in frames if row["view_count"] == view_count]
    selection = _selection(decision, frames, recording, condition, prior_deg, recordings)
    destination.mkdir(parents=True, exist_ok=True)
    demo = _select(
        frames,
        str(selection["recording"]),
        str(selection["condition"]),
        str(selection["prior"]),
        [str(decision["searched_policy_id"]), "unfiltered"],
    )
    if not demo:
        raise FeatureError(_available_message(frames, selection))
    truth = [
        row
        for row in frames
        if row["recording"] == selection["recording"] and row["method"] == "ground-truth"
    ]
    heading = _heading(selection)
    label = sim.CAMERA
    grid = selection["grid"]
    draw_frames = frames
    if simulation_root is not None:
        if stage.resolve() == destination.resolve():
            raise ValueError("simulation-world plots require a separate --out")
        label = sim.WORLD
        draw_frames = []
        if not isinstance(grid, list):
            raise ValueError("grid recordings must be a list")
        requested = list(
            dict.fromkeys([str(selection["recording"]), *[str(item) for item in grid]])
        )
        for item in requested:
            sequence, metadata, evidence = sim.stage_sequence(
                stage, simulation_root, str(item), "joint_search"
            )
            # The same converted rows feed the demo, recording grids, and MP4.
            bank = [
                row
                for row in frames
                if row["recording"] == item
                and row["method"] in {"ground-truth", "unfiltered", decision["searched_policy_id"]}
            ]
            draw_frames.extend(
                sim.convert_rows(
                    bank,
                    sequence,
                    metadata,
                    stage / "frames.csv",
                    destination / "world_data" / str(item),
                    evidence,
                )
            )
    draw_demo = [
        row
        for row in draw_frames
        if row["recording"] == selection["recording"] and row["method"] == "ground-truth"
    ] + _select(
        draw_frames,
        str(selection["recording"]),
        str(selection["condition"]),
        str(selection["prior"]),
        [str(decision["searched_policy_id"]), "unfiltered"],
    )
    written = [
        _trajectory(destination / "simulation_trajectory.png", draw_demo, decision, heading, label),
        _errors(destination / "simulation_error.png", [*truth, *demo], decision, heading),
        _retention(destination / "simulation_retention.png", demo, decision, heading),
        _recording_grid(
            destination / "primary_recordings.png",
            draw_frames,
            decision,
            "primary",
            "0.0",
            selection,
            label,
        ),
        _recording_grid(
            destination / "clean_recordings.png",
            draw_frames,
            decision,
            "clean",
            "0.0",
            selection,
            label,
        ),
    ]
    video = _video(destination / "simulation_demo.mp4", draw_demo, decision, heading, label)
    written.append(video)
    _index(destination / "index.md", selection, written)
    _manifest(destination / "plot_manifest.json", stage, decision, selection, label)
    return written


def _trajectory(
    path: Path,
    rows: list[dict[str, str]],
    decision: dict[str, object],
    heading: str,
    frame_label: str,
) -> Path:
    figure, axes = plt.subplots(1, 2, figsize=(12.0, 7.2))
    series = _series(rows, decision)
    limits = _limits(series)
    for label, color, style, points in series:
        xs = [point[0] for point in points]
        ys = [point[1] for point in points]
        zs = [point[2] for point in points]
        axes[0].plot(xs, ys, color=color, linestyle=style, linewidth=1.5, label=label)
        axes[1].plot(xs, zs, color=color, linestyle=style, linewidth=1.5, label=label)
    _style_path(axes[0], limits[0], limits[1], "X (m)", "Y (m)")
    _style_path(axes[1], limits[0], limits[2], "X (m)", "Z (m)")
    axes[0].set_title(sim.projection(1, frame_label))
    axes[1].set_title(sim.projection(2, frame_label))
    span = max(high - low for low, high in limits)
    x_center = sum(limits[0]) / 2
    for axis, y_limits in zip(axes, limits[1:], strict=True):
        y_center = sum(y_limits) / 2
        axis.set_xlim(x_center - span / 2, x_center + span / 2)
        axis.set_ylim(y_center - span / 2, y_center + span / 2)
        axis.legend(loc="upper right", fontsize=8)
    figure.suptitle(f"{heading} · {frame_label}", fontsize=10)
    figure.tight_layout()
    require_public(figure)
    figure.savefig(path, dpi=100)
    plt.close(figure)
    return path


def _errors(
    path: Path, rows: list[dict[str, str]], decision: dict[str, object], heading: str
) -> Path:
    figure, axes = plt.subplots(2, 1, figsize=(8.0, 4.8), sharex=True)
    for label, color, style, points in _series(rows, decision):
        frames = [point[3] for point in points]
        position = [point[4] * 1000.0 for point in points if point[4] == point[4]]
        orientation = [point[5] for point in points if point[5] == point[5]]
        frame_position = [
            frame for frame, point in zip(frames, points, strict=True) if point[4] == point[4]
        ]
        frame_orientation = [
            frame for frame, point in zip(frames, points, strict=True) if point[5] == point[5]
        ]
        axes[0].plot(
            frame_position, position, color=color, linestyle=style, linewidth=1.4, label=label
        )
        axes[1].plot(
            frame_orientation, orientation, color=color, linestyle=style, linewidth=1.4, label=label
        )
    axes[0].set_ylabel("position error (mm)")
    axes[1].set_ylabel("orientation error (deg)")
    axes[1].set_xlabel("frame")
    axes[0].set_title(heading)
    for axis in axes:
        axis.grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)
    figure.tight_layout()
    require_public(figure)
    figure.savefig(path, dpi=100)
    plt.close(figure)
    return path


def _retention(
    path: Path, rows: list[dict[str, str]], decision: dict[str, object], heading: str
) -> Path:
    figure, axis = plt.subplots(figsize=(8.0, 4.2))
    for label, color, style, points in _series(rows, decision):
        frames = [point[3] for point in points if point[6] == point[6]]
        values = [point[6] for point in points if point[6] == point[6]]
        axis.plot(frames, values, color=color, linestyle=style, linewidth=1.4, label=label)
    axis.set_ylim(0.0, 1.0)
    axis.set_xlabel("frame")
    axis.set_ylabel("kept fraction")
    axis.set_title(heading)
    axis.grid(True, alpha=0.3)
    axis.legend(fontsize=8)
    figure.tight_layout()
    require_public(figure)
    figure.savefig(path, dpi=100)
    plt.close(figure)
    return path


def _recording_grid(
    path: Path,
    frames: list[dict[str, str]],
    decision: dict[str, object],
    condition: str,
    prior: str,
    selection: dict[str, object],
    frame_label: str,
) -> Path:
    raw_recordings = selection["grid"]
    if not isinstance(raw_recordings, list):
        raise FeatureError("decision recordings must be a list")
    recordings = [str(item) for item in raw_recordings]
    figure, axes = plt.subplots(
        1, len(recordings), figsize=(4.0 * len(recordings), 4.2), squeeze=False
    )
    vertical = 1 if frame_label == sim.WORLD else 2
    for axis, recording in zip(axes[0], recordings, strict=True):
        rows = _select(
            frames, recording, condition, prior, [str(decision["searched_policy_id"]), "unfiltered"]
        )
        truth = [
            row
            for row in frames
            if row["recording"] == recording and row["method"] == "ground-truth"
        ]
        series = _series([*truth, *rows], decision)
        limits = _limits(series)
        for label, color, style, points in series:
            axis.plot(
                [point[0] for point in points],
                [point[vertical] for point in points],
                color=color,
                linestyle=style,
                linewidth=1.3,
                label=label,
            )
        _apply_limits(axis, (limits[0], limits[vertical]))
        axis.set_aspect("equal", adjustable="box")
        axis.set_title(recording, fontsize=8)
        axis.set_xlabel("X (m)")
        axis.set_ylabel("Y (m)" if vertical == 1 else "Z (m)")
        axis.grid(True, alpha=0.3)
    axes[0][-1].legend(fontsize=7, loc="center left", bbox_to_anchor=(1.02, 0.5))
    figure.suptitle(
        f"{condition} prior {prior} deg · {frame_label} · {sim.projection(vertical, frame_label)}",
        fontsize=10,
    )
    figure.tight_layout()
    require_public(figure)
    figure.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(figure)
    return path


def _video(
    path: Path,
    rows: list[dict[str, str]],
    decision: dict[str, object],
    heading: str,
    frame_label: str,
) -> Path:
    series = _series(rows, decision)
    limits = _limits(series)
    frames = sorted(
        {int(point[3]) for _label, _color, _style, points in series for point in points}
    )
    if not frames:
        raise FeatureError("the demo has no frames")
    folder = path.parent / "demo_frames"
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    for image_index, frame in enumerate(frames):
        figure, axes = plt.subplots(1, 2, figsize=(8.0, 4.8))
        for label, color, style, points in series:
            visible = [point for point in points if point[3] <= frame]
            axes[0].plot(
                [point[0] for point in visible],
                [point[1] for point in visible],
                color=color,
                linestyle=style,
                linewidth=1.5,
                label=label,
            )
            axes[1].plot(
                [point[3] for point in visible if point[4] == point[4]],
                [point[4] * 1000.0 for point in visible if point[4] == point[4]],
                color=color,
                linestyle=style,
                linewidth=1.4,
                label=label,
            )
        _style_path(axes[0], limits[0], limits[1], "X (m)", "Y (m)")
        axes[0].set_title(sim.projection(1, frame_label))
        path_legend = axes[0].get_legend()
        if path_legend is not None:
            path_legend.remove()
        error_values = [
            point[4] * 1000.0
            for _label, _color, _style, points in series
            for point in points
            if point[4] == point[4]
        ]
        if error_values:
            axes[1].set_ylim(0.0, max(error_values) * 1.05)
        axes[1].set_xlim(frames[0], frames[-1])
        axes[1].set_xlabel("frame")
        axes[1].set_ylabel("position error (mm)")
        axes[1].grid(True, alpha=0.3)
        axes[1].legend(loc="upper left", fontsize=7)
        figure.suptitle(f"{heading} · {frame_label} · f{frame}", fontsize=10)
        figure.tight_layout()
        require_public(figure)
        figure.savefig(folder / f"frame_{image_index:04d}.png", dpi=100)
        plt.close(figure)
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise FeatureError("ffmpeg is required for the H.264 demo")
    result = subprocess.run(
        [
            ffmpeg,
            "-y",
            "-framerate",
            "10",
            "-i",
            str(folder / "frame_%04d.png"),
            "-c:v",
            "libx264",
            "-vf",
            "scale=trunc(iw/2)*2:trunc(ih/2)*2",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(path),
        ],
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        message = result.stderr.decode(errors="replace")[-400:]
        raise FeatureError(f"ffmpeg failed: {message}")
    return path


def _series(
    rows: list[dict[str, str]],
    decision: dict[str, object],
) -> list[tuple[str, str, str, list[tuple[float, float, float, int, float, float, float]]]]:
    palette = {
        "ground-truth": (public_label("ground-truth"), "#111111", "--"),
        "unfiltered": (public_label("unfiltered"), "#b45309", "-"),
        str(decision["searched_policy_id"]): (public_label("searched"), "#1d4ed8", "-"),
    }
    ordered = []
    for method, (label, color, style) in palette.items():
        points = []
        for row in rows:
            if row["method"] != method or row["reached"] != "yes":
                continue
            xyz = [row.get(f"world_{column}", row.get(column, "")) for column in sim.COLUMNS]
            if not all(xyz):
                continue
            points.append(
                (
                    float(xyz[0]),
                    float(xyz[1]),
                    float(xyz[2]),
                    int(row["frame"]),
                    _float(row["position_error_m"]),
                    _float(row["orientation_error_deg"]),
                    _float(row["kept_fraction"]),
                )
            )
        points.sort(key=lambda point: point[3])
        if points:
            ordered.append((label, color, style, points))
    return ordered


def _limits(
    series: list[tuple[str, str, str, list[tuple[float, float, float, int, float, float, float]]]],
) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]]:
    xs = [point[0] for _label, _color, _style, points in series for point in points]
    ys = [point[1] for _label, _color, _style, points in series for point in points]
    zs = [point[2] for _label, _color, _style, points in series for point in points]
    return _pad(xs), _pad(ys), _pad(zs)


def _pad(values: list[float]) -> tuple[float, float]:
    if not values:
        return (-1.0, 1.0)
    low = min(values)
    high = max(values)
    if high == low:
        return low - 0.01, high + 0.01
    margin = 0.05 * (high - low)
    return low - margin, high + margin


def _style_path(
    axis: plt.Axes,
    x_limits: tuple[float, float],
    y_limits: tuple[float, float],
    xlabel: str,
    ylabel: str,
) -> None:
    axis.set_xlim(x_limits)
    axis.set_ylim(y_limits)
    axis.set_xlabel(xlabel)
    axis.set_ylabel(ylabel)
    axis.set_aspect("equal", adjustable="box")
    axis.grid(True, alpha=0.3)
    axis.legend(fontsize=8)


def _apply_limits(axis: plt.Axes, limits: tuple[tuple[float, float], tuple[float, float]]) -> None:
    axis.set_xlim(limits[0])
    axis.set_ylim(limits[1])


def _select(
    frames: list[dict[str, str]],
    recording: str,
    condition: str,
    prior: str,
    methods: list[str],
) -> list[dict[str, str]]:
    prior_text = f"{float(prior):.1f}"
    return [
        row
        for row in frames
        if row["recording"] == recording
        and row["condition"] == condition
        and f"{float(row['prior_deg']):.1f}" == prior_text
        and row["method"] in methods
    ]


def _heading(selection: dict[str, object]) -> str:
    return (
        f"{selection['recording']} {selection['condition']} "
        f"prior {float(str(selection['prior'])):g} deg"
    )


def _selection(
    decision: dict[str, object],
    frames: list[dict[str, str]],
    recording: str | None,
    condition: str | None,
    prior_deg: float | None,
    recordings: list[str] | None,
) -> dict[str, object]:
    chosen_recording = recording or str(decision["demo_recording"])
    chosen_condition = condition or str(decision["demo_condition"])
    chosen_prior = float(str(decision["demo_prior_deg"])) if prior_deg is None else prior_deg
    if not _has_rows(frames, chosen_recording, chosen_condition, chosen_prior):
        raise FeatureError(
            _available_message(
                frames,
                {
                    "recording": chosen_recording,
                    "condition": chosen_condition,
                    "prior": chosen_prior,
                },
            )
        )
    known = _known_recordings(decision, frames)
    grid = list(recordings) if recordings else known
    missing = [item for item in grid if item not in known]
    if missing:
        raise FeatureError(f"recordings {missing} are not in this stage. Available: {known}")
    explicit = recording is not None or condition is not None or prior_deg is not None
    return {
        "recording": chosen_recording,
        "condition": chosen_condition,
        "prior": chosen_prior,
        "grid": grid,
        "predeclared": not explicit,
    }


def _index(path: Path, selection: dict[str, object], written: list[Path]) -> None:
    if selection["predeclared"]:
        origin = "The demo uses the recording, condition, and prior declared in the source table."
    else:
        origin = "The demo recording, condition, and prior were selected on the command line."
    lines = [
        "# Simulation figures",
        "",
        f"{origin} Paths share one origin, one coordinate frame, and one scale.",
        "",
        f"Recording: `{selection['recording']}`.",
        f"Condition: `{selection['condition']}`.",
        f"Prior: `{float(str(selection['prior'])):g}` deg.",
        "",
        "Curves: Ground truth, RGB-D VO (unfiltered), and RGB-D VO (reliability filtered).",
        "",
    ]
    lines.extend(f"- `{item.name}`" for item in written)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _manifest(
    path: Path,
    stage: Path,
    decision: dict[str, object],
    selection: dict[str, object],
    frame_label: str,
) -> None:
    payload = {
        "stage": str(stage),
        "frame": frame_label,
        "stage_sha256": {
            "decision.json": _sha256(stage / "decision.json"),
            "frames.csv": _sha256(stage / "frames.csv"),
        },
        "recording": selection["recording"],
        "condition": selection["condition"],
        "prior_deg": selection["prior"],
        "predeclared": selection["predeclared"],
        "grid_recordings": selection["grid"],
        "internal_operating_policy_id": decision.get("operating_policy_id"),
        "internal_searched_policy_id": decision.get("searched_policy_id"),
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _has_rows(frames: list[dict[str, str]], recording: str, condition: str, prior: float) -> bool:
    return any(
        row["recording"] == recording
        and row["condition"] == condition
        and abs(float(row["prior_deg"]) - prior) <= 1e-6
        and row["method"] == "unfiltered"
        for row in frames
    )


def _known_recordings(decision: dict[str, object], frames: list[dict[str, str]]) -> list[str]:
    raw = decision.get("recordings")
    if isinstance(raw, list) and raw:
        return [str(item) for item in raw]
    return sorted({row["recording"] for row in frames})


def _available_message(frames: list[dict[str, str]], selection: dict[str, object]) -> str:
    available = sorted(
        {(row["recording"], row["condition"], f"{float(row['prior_deg']):g}") for row in frames}
    )
    shown = ", ".join(f"{item[0]} {item[1]} prior {item[2]}" for item in available[:12])
    return (
        f"no saved rows for {selection['recording']} {selection['condition']} "
        f"prior {selection['prior']}. Available: {shown}"
    )


def _sha256(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _float(value: str) -> float:
    if value == "":
        return float("nan")
    return float(value)


def _default_output(stage: Path) -> Path:
    return stage.parents[2] / "plots" / "reliability_joint_search" / stage.parent.name


if __name__ == "__main__":
    raise SystemExit(main())
