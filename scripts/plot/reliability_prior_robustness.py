"""Draw prior-robustness paths from saved tables.

Paths share one origin and one coordinate frame. A completed fallback is drawn
as its own series so a finished path is not treated as a recovered trajectory.
"""

# Matplotlib artists are typed as partially unknown.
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
import numpy as np

from channels.rgbd.method.errors import FeatureError
from scripts.plot import simulation_frames as sim
from scripts.plot.display_labels import public_label, require_public
from scripts.plot.trajectory_frames import require_world_output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Plot a prior-robustness stage")
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--recording", help="Recording already present in the stage table.")
    parser.add_argument("--condition", default=None)
    parser.add_argument("--prior-deg", type=float, default=None)
    sim.add_options(parser)
    supplied = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(supplied)
    require_world_output(parser, args, supplied)
    try:
        destination = args.out or _default_out(args.stage)
        plot_stage(
            args.stage,
            destination,
            recording=args.recording,
            condition=args.condition,
            prior_deg=args.prior_deg,
            simulation_root=args.simulation_root if args.frame == "simulation-world" else None,
        )
    except (OSError, FeatureError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


def plot_stage(
    stage: Path,
    destination: Path,
    *,
    recording: str | None = None,
    condition: str | None = None,
    prior_deg: float | None = None,
    simulation_root: Path | None = sim.DEFAULT_LOOP_ROOT,
) -> Path:
    decision = json.loads((stage / "decision.json").read_text(encoding="utf-8"))
    frames = list(csv.DictReader((stage / "frames.csv").open(newline="", encoding="utf-8")))
    view_count = str(decision["view_count"])
    frames = [row for row in frames if row["view_count"] == view_count]
    destination.mkdir(parents=True, exist_ok=True)
    recording_argument = recording
    recording = _resolve_recording(frames, decision, recording)
    label = sim.CAMERA
    if simulation_root is not None:
        if stage.resolve() == destination.resolve():
            raise ValueError("simulation-world plots require a separate --out")
        sequence, metadata, evidence = sim.stage_sequence(
            stage, simulation_root, recording, "prior_robustness"
        )
        frames = sim.convert_rows(
            [row for row in frames if row["recording"] == recording],
            sequence,
            metadata,
            stage / "frames.csv",
            destination / "world_data",
            evidence,
            embedded_truth=True,
        )
        label = sim.WORLD
    operating = str(decision["operating_method"])
    demo_condition = condition or "primary"
    demo_prior = 0.5 if prior_deg is None else prior_deg
    _prior_panels(
        frames,
        destination / "primary_priors.png",
        recording,
        "primary",
        ("0.0", "0.5", "1.0"),
        operating,
        "primary 65 percent at 3 px",
        label,
    )
    _prior_panels(
        frames,
        destination / "clean_priors.png",
        recording,
        "clean",
        ("0.0", "0.5", "1.0"),
        operating,
        "clean",
        label,
    )
    _prior_panels(
        frames,
        destination / "scattered_priors.png",
        recording,
        "scattered",
        ("0.0",),
        operating,
        "scattered 65 percent at 3 px",
        label,
    )
    video = _video(frames, destination, recording, demo_condition, demo_prior, operating, label)
    lines = [
        "# Prior robustness figures",
        "",
        f"Recording: `{recording}`.",
        f"Demo condition: `{demo_condition}`.",
        f"Demo prior: `{demo_prior:g}` deg.",
        "",
        "Curves: Ground truth, RGB-D VO (unfiltered), Reliability filtered (baseline),",
        "Reliability filtered (with fallback), and Reliability filtered (current).",
        "The panels share the ground-truth coordinate frame.",
        "Fallback completion is not drawn as a corrected path.",
        "",
        "- `primary_priors.png`",
        "- `clean_priors.png`",
        "- `scattered_priors.png`",
        f"- `{video.name}`",
        "",
    ]
    (destination / "index.md").write_text("\n".join(lines), encoding="utf-8")
    (destination / "plot_manifest.json").write_text(
        json.dumps(
            {
                "stage": str(stage),
                "recording": recording,
                "condition": demo_condition,
                "frame": label,
                "prior_deg": demo_prior,
                "internal_operating_method": operating,
                "predeclared": (
                    recording_argument is None and condition is None and prior_deg is None
                ),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return video


def _prior_panels(
    frames: list[dict[str, str]],
    path: Path,
    recording: str,
    condition: str,
    priors: tuple[str, ...],
    operating: str,
    title: str,
    frame_label: str,
) -> None:
    figure, axes = plt.subplots(1, len(priors), figsize=(4.2 * len(priors), 4.2), squeeze=False)
    collected: list[np.ndarray] = []
    for axis, prior in zip(axes[0], priors, strict=True):
        truth = _path(frames, recording, condition, prior, "unfiltered")
        if len(truth):
            collected.append(truth[:, 3:6])
        for method, color, label in (
            ("unfiltered", "#b45309", public_label("unfiltered")),
            ("sobol-0218", "#6b7280", public_label("frozen")),
            ("sobol-0218-guard", "#1d4ed8", public_label("guard")),
            (operating, "#15803d", public_label("operating")),
        ):
            path_xyz = _path(frames, recording, condition, prior, method)
            if len(path_xyz) == 0:
                continue
            collected.append(path_xyz[:, :3])
            reached = path_xyz[:, 6] > 0.5
            axis.plot(
                np.where(reached, path_xyz[:, 0], np.nan),
                np.where(reached, path_xyz[:, 1], np.nan),
                color=color,
                label=label,
                linewidth=1.4,
            )
        if len(truth):
            axis.plot(
                truth[:, 3],
                truth[:, 4],
                color="black",
                linestyle="--",
                label=public_label("ground-truth"),
                linewidth=1.2,
            )
        axis.set_title(f"{prior} deg")
        axis.set_xlabel("X (m)")
        axis.set_ylabel("Y (m)")
        axis.set_aspect("equal", adjustable="box")
        axis.grid(True, linewidth=0.4)
        axis.legend(fontsize=7)
    _share_limits(axes[0], collected)
    figure.suptitle(f"{recording} {title} · {frame_label} · {sim.projection(1, frame_label)}")
    figure.tight_layout()
    require_public(figure)
    figure.savefig(path, dpi=140)
    plt.close(figure)


def _video(
    frames: list[dict[str, str]],
    destination: Path,
    recording: str,
    condition: str,
    prior: str | float,
    operating: str,
    frame_label: str,
) -> Path:
    folder = destination / "demo_frames"
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    series = {
        "ground truth": _path(frames, recording, condition, str(prior), "unfiltered"),
        "unfiltered": _path(frames, recording, condition, str(prior), "unfiltered"),
        "guard": _path(frames, recording, condition, str(prior), "sobol-0218-guard"),
        "operating": _path(frames, recording, condition, str(prior), operating),
    }
    truth = series["ground truth"]
    count = len(truth)
    limits = _limits(
        [item[:, :3] for item in series.values() if len(item)] + ([truth[:, 3:6]] if count else [])
    )
    for index in range(count):
        frame = int(truth[index, 7])
        figure, axis = plt.subplots(figsize=(6.4, 4.8))
        axis.plot(
            truth[: index + 1, 3],
            truth[: index + 1, 4],
            color="black",
            linestyle="--",
            label=public_label("ground-truth"),
        )
        for label, color, column in (
            (public_label("unfiltered"), "#b45309", "unfiltered"),
            (public_label("guard"), "#1d4ed8", "guard"),
            (public_label("operating"), "#15803d", "operating"),
        ):
            path = series[column]
            if len(path) == 0:
                continue
            visible = path[path[:, 7] <= frame]
            reached = visible[:, 6] > 0.5
            axis.plot(
                np.where(reached, visible[:, 0], np.nan),
                np.where(reached, visible[:, 1], np.nan),
                color=color,
                label=label,
            )
        axis.set_xlim(limits[0], limits[1])
        axis.set_ylim(limits[2], limits[3])
        axis.set_aspect("equal", adjustable="box")
        axis.set_xlabel("X (m)")
        axis.set_ylabel("Y (m)")
        figure.suptitle(f"{recording} · {frame_label}", fontsize=11)
        axis.set_title(f"{condition} · prior {float(prior):g}° · f{frame}", fontsize=10)
        axis.legend(fontsize=8)
        axis.grid(True, linewidth=0.4)
        figure.tight_layout(rect=(0, 0.02, 1, 0.95))
        require_public(figure)
        figure.savefig(folder / f"frame_{index:04d}.png", dpi=100)
        plt.close(figure)
    video = destination / "simulation_demo.mp4"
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
            str(video),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise FeatureError(f"ffmpeg failed: {result.stderr[-400:]}")
    return video


def _path(
    frames: list[dict[str, str]], recording: str, condition: str, prior: str, method: str
) -> np.ndarray:
    rows = [
        row
        for row in frames
        if row["recording"] == recording
        and row["condition"] == condition
        and _same_prior(row["prior_deg"], prior)
        and row["method"] == method
    ]
    rows.sort(key=lambda row: int(row["frame"]))
    if not rows:
        return np.zeros((0, 8))
    values = []
    for row in rows:
        values.append(
            [
                *(
                    _float(row.get(f"{prefix}world_{column}", row.get(f"{prefix}{column}", "")))
                    for prefix in ("", "truth_")
                    for column in sim.COLUMNS
                ),
                1.0 if row["reached"] == "yes" else 0.0,
                float(row["frame"]),
            ]
        )
    return np.asarray(values, dtype=np.float64)


def _same_prior(left: str, right: str) -> bool:
    return abs(float(left) - float(right)) < 1e-9


def _float(value: str) -> float:
    if value in ("", "None"):
        return math_nan()
    return float(value)


def math_nan() -> float:
    return float("nan")


def _limits(chunks: list[np.ndarray]) -> tuple[float, float, float, float]:
    points = [chunk[:, :2] for chunk in chunks if len(chunk)]
    if not points:
        return (-0.1, 0.1, -0.1, 0.1)
    stacked = np.vstack(points)
    finite = stacked[np.isfinite(stacked).all(axis=1)]
    if len(finite) == 0:
        return (-0.1, 0.1, -0.1, 0.1)
    low = finite.min(axis=0)
    high = finite.max(axis=0)
    pad = np.maximum((high - low) * 0.08, 0.01)
    return (
        float(low[0] - pad[0]),
        float(high[0] + pad[0]),
        float(low[1] - pad[1]),
        float(high[1] + pad[1]),
    )


def _share_limits(axes: np.ndarray, chunks: list[np.ndarray]) -> None:
    limits = _limits([chunk[:, :2] if chunk.shape[1] >= 2 else chunk for chunk in chunks])
    for axis in axes:
        axis.set_xlim(limits[0], limits[1])
        axis.set_ylim(limits[2], limits[3])


def _resolve_recording(
    frames: list[dict[str, str]], decision: dict[str, object], recording: str | None
) -> str:
    known = sorted({row["recording"] for row in frames})
    if recording is not None:
        if recording not in known:
            raise FeatureError(f"recording {recording} is not in this stage. Available: {known}")
        return recording
    declared = decision.get("demo_recording")
    if isinstance(declared, str) and declared in known:
        return declared
    if len(known) == 1:
        return known[0]
    raise FeatureError(
        "this stage contains more than one recording. Pass --recording. "
        f"Available: {', '.join(known)}"
    )


def _default_out(stage: Path) -> Path:
    return Path("out/plots/reliability_prior_robustness") / stage.parent.name


if __name__ == "__main__":
    raise SystemExit(main())
