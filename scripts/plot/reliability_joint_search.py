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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Plot a saved joint weight search.")
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    try:
        stage = args.stage if args.stage.is_absolute() else Path.cwd() / args.stage
        destination = args.out or _default_output(stage)
        written = plot_stage(stage, destination)
    except (OSError, FeatureError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"wrote {len(written)} files to {destination}", flush=True)
    return 0


def plot_stage(stage: Path, destination: Path) -> list[Path]:
    """Read ``stage`` and write figures plus an H.264 demo."""
    decision = json.loads((stage / "decision.json").read_text(encoding="utf-8"))
    frames = _rows(stage / "frames.csv")
    view_count = str(decision["view_count"])
    frames = [row for row in frames if row["view_count"] == view_count]
    destination.mkdir(parents=True, exist_ok=True)
    demo = _select(
        frames,
        str(decision["demo_recording"]),
        str(decision["demo_condition"]),
        str(decision["demo_prior_deg"]),
        [str(decision["searched_policy_id"]), "unfiltered"],
    )
    truth = [
        row
        for row in frames
        if row["recording"] == decision["demo_recording"] and row["method"] == "ground-truth"
    ]
    written = [
        _trajectory(destination / "demo_trajectory.png", [*truth, *demo], decision),
        _errors(destination / "demo_error.png", [*truth, *demo], decision),
        _retention(destination / "demo_retention.png", demo, decision),
        _recording_grid(destination / "primary_recordings.png", frames, decision, "primary", "0.0"),
        _recording_grid(destination / "clean_recordings.png", frames, decision, "clean", "0.0"),
    ]
    video = _video(destination / "demo.mp4", [*truth, *demo], decision)
    written.append(video)
    _index(destination / "index.md", decision, written)
    return written


def _trajectory(path: Path, rows: list[dict[str, str]], decision: dict[str, object]) -> Path:
    figure, axes = plt.subplots(1, 2, figsize=(8.0, 4.8))
    series = _series(rows, decision)
    limits = _limits(series)
    for label, color, style, points in series:
        xs = [point[0] for point in points]
        ys = [point[1] for point in points]
        zs = [point[2] for point in points]
        axes[0].plot(xs, ys, color=color, linestyle=style, linewidth=1.5, label=label)
        axes[1].plot(xs, zs, color=color, linestyle=style, linewidth=1.5, label=label)
    _style_path(axes[0], limits[0], limits[1], "camera x (m)", "camera y (m)")
    _style_path(axes[1], limits[0], limits[2], "camera x (m)", "camera z (m)")
    figure.suptitle(_heading(decision), fontsize=10)
    figure.tight_layout()
    figure.savefig(path, dpi=100)
    plt.close(figure)
    return path


def _errors(path: Path, rows: list[dict[str, str]], decision: dict[str, object]) -> Path:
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
    axes[0].set_title(_heading(decision))
    for axis in axes:
        axis.grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=100)
    plt.close(figure)
    return path


def _retention(path: Path, rows: list[dict[str, str]], decision: dict[str, object]) -> Path:
    figure, axis = plt.subplots(figsize=(8.0, 4.2))
    for label, color, style, points in _series(rows, decision):
        frames = [point[3] for point in points if point[6] == point[6]]
        values = [point[6] for point in points if point[6] == point[6]]
        axis.plot(frames, values, color=color, linestyle=style, linewidth=1.4, label=label)
    axis.set_ylim(0.0, 1.0)
    axis.set_xlabel("frame")
    axis.set_ylabel("kept fraction")
    axis.set_title(_heading(decision))
    axis.grid(True, alpha=0.3)
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=100)
    plt.close(figure)
    return path


def _recording_grid(
    path: Path,
    frames: list[dict[str, str]],
    decision: dict[str, object],
    condition: str,
    prior: str,
) -> Path:
    raw_recordings = decision["recordings"]
    if not isinstance(raw_recordings, list):
        raise FeatureError("decision recordings must be a list")
    recordings = [str(item) for item in raw_recordings]
    figure, axes = plt.subplots(
        1, len(recordings), figsize=(4.0 * len(recordings), 4.2), squeeze=False
    )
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
                [point[2] for point in points],
                color=color,
                linestyle=style,
                linewidth=1.3,
                label=label,
            )
        _apply_limits(axis, (limits[0], limits[2]))
        axis.set_aspect("equal", adjustable="box")
        axis.set_title(recording, fontsize=8)
        axis.set_xlabel("camera x (m)")
        axis.set_ylabel("camera z (m)")
        axis.grid(True, alpha=0.3)
    axes[0][-1].legend(fontsize=7, loc="center left", bbox_to_anchor=(1.02, 0.5))
    figure.suptitle(
        f"{condition} prior {prior} deg, shared scale inside each recording", fontsize=10
    )
    figure.tight_layout()
    figure.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(figure)
    return path


def _video(path: Path, rows: list[dict[str, str]], decision: dict[str, object]) -> Path:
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
        _style_path(axes[0], limits[0], limits[1], "camera x (m)", "camera y (m)")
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
        axes[1].legend(fontsize=7)
        figure.suptitle(f"{_heading(decision)} frame {frame}", fontsize=10)
        figure.tight_layout()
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
        "ground-truth": ("ground truth", "#111111", "--"),
        "unfiltered": ("unfiltered", "#b45309", "-"),
        str(decision["searched_policy_id"]): ("searched", "#1d4ed8", "-"),
    }
    ordered = []
    for method, (label, color, style) in palette.items():
        points = []
        for row in rows:
            if row["method"] != method or row["reached"] != "yes":
                continue
            if not row["x_m"] or not row["y_m"] or not row["z_m"]:
                continue
            points.append(
                (
                    float(row["x_m"]),
                    float(row["y_m"]),
                    float(row["z_m"]),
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


def _heading(decision: dict[str, object]) -> str:
    return (
        f"{decision['demo_recording']} {decision['demo_condition']} "
        f"prior {decision['demo_prior_deg']} deg; operating {decision['operating_policy_id']}"
    )


def _index(path: Path, decision: dict[str, object], written: list[Path]) -> None:
    lines = [
        "# Joint weight search figures",
        "",
        "The demo uses the predeclared primary condition and recording. "
        "Paths share one origin, one coordinate frame, and one scale.",
        "",
        f"Operating policy: `{decision['operating_policy_id']}`.",
        f"Searched policy: `{decision['searched_policy_id']}`.",
        "",
        "Controls drawn or tabulated with the run: unfiltered, published score "
        "0.70, the searched policy, temporal weight removed, residual-only with "
        "the same kept count, three random seeds with the same kept count, and "
        "the diagnostic oracle remove and restore paths.",
        "",
    ]
    lines.extend(f"- `{item.name}`" for item in written)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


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
