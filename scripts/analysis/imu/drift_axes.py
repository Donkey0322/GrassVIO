"""Compare per-axis IMU and RGB-D motion and show visual-inertial drift compensation.

The requested six views are drawn in one figure:

* translation x, y, and z in the top row;
* rotation x, y, and z in the bottom row.

Every panel overlays raw IMU, compensated IMU, and visual SIFT RGB-D motion.
The raw IMU is not fitted to the visual sequence. Compensation then estimates
gravity, accelerometer bias, gyroscope bias, and initial velocity against the
SIFT RGB-D relative poses and re-integrates the strapdown.

The world-frame export uses the saved RGB-D position basis and a common
physical camera anchor for all three tracks.

Compensation uses the existing whole-sequence visual-inertial fit. Gravity,
accelerometer bias, gyroscope bias, and initial velocity are estimated against
the SIFT RGB-D relative poses, then the strapdown solution is re-integrated.
This removes IMU-specific systematic drift; drift shared with the visual
trajectory remains and is not claimed to be corrected.
"""

# Numpy, Matplotlib, SciPy, and CSV rows have partial stubs.
# pyright: reportUnknownArgumentType=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportMissingTypeStubs=false

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation

from scripts.analysis.imu.drift import DriftChains, prepare_chains
from scripts.analysis.trajectory_world import RECORDED_FORMAT, source_frame
from scripts.analysis.visual_inertial.align import (
    AlignmentTable,
    ChainedPose,
    ensure_alignment,
    imu_chain,
)

AXIS_NAMES = ("x", "y", "z")
AXIS_COLORS = {
    "x": "#2563eb",
    "y": "#16a34a",
    "z": "#dc2626",
}
RAW_COLOR = "#64748b"
COMPENSATED_COLOR = "#0f766e"
VISUAL_COLOR = "#b45309"


@dataclass(frozen=True)
class MotionTrack:
    """Translation and orientation sampled on the same RGB frames."""

    frames: np.ndarray
    timestamps_ns: np.ndarray
    times_s: np.ndarray
    translation_m: np.ndarray
    rotation_deg: np.ndarray
    rotation_matrix: np.ndarray


@dataclass(frozen=True)
class MotionTracks:
    """Unfitted IMU, visual reference, and compensated IMU on common frames."""

    unfitted: MotionTrack
    visual: MotionTrack
    compensated: MotionTrack


def _euler_deg(relative_rotation: np.ndarray) -> np.ndarray:
    """Euler x/y/z angles in degrees from one relative rotation matrix."""
    values = Rotation.from_matrix(relative_rotation).as_euler("xyz", degrees=True)  # pyright: ignore[reportUnknownMemberType]
    return np.asarray(values, dtype=np.float64).reshape(3)


def _track(
    poses: Sequence[ChainedPose],
    frames: Sequence[int],
    origin_ns: int,
    world_from_anchor: np.ndarray,
) -> MotionTrack:
    """Build a motion track for the requested common frames."""
    by_frame = {pose.frame: pose for pose in poses}
    ordered = [by_frame[frame] for frame in frames]
    first = ordered[0]
    rotation = world_from_anchor @ first.rotation
    translations = np.asarray(
        [rotation @ (pose.center_m - first.center_m) for pose in ordered], dtype=np.float64
    ).reshape(-1, 3)
    rotations = np.asarray([rotation @ pose.rotation.T for pose in ordered], dtype=np.float64)
    euler = np.asarray(
        [_euler_deg(attitude @ rotations[0].T) for attitude in rotations], dtype=np.float64
    ).reshape(-1, 3)
    # Euler values can wrap at +/-180 degrees even though the orientation is continuous.
    euler = np.rad2deg(np.unwrap(np.deg2rad(euler), axis=0))
    timestamps = np.asarray([pose.timestamp_ns for pose in ordered], dtype=np.int64)
    return MotionTrack(
        np.asarray(frames, dtype=np.int64),
        timestamps,
        (timestamps - origin_ns).astype(np.float64) / 1e9,
        translations,
        euler,
        rotations,
    )


def load_tracks(
    dataset: Path,
) -> tuple[MotionTracks, DriftChains, AlignmentTable, int, dict[str, Any]]:
    """Load unfitted and compensated IMU chains plus the visual reference."""
    unfitted_chains = prepare_chains(dataset)
    alignment = ensure_alignment(dataset)
    aligned_start, aligned_poses = imu_chain(alignment)
    raw_by_frame = {pose.frame for pose in unfitted_chains.imu_chain}
    visual_by_frame = {pose.frame for pose in unfitted_chains.visual_chain}
    aligned_by_frame = {pose.frame for pose in aligned_poses}
    common = sorted(raw_by_frame & visual_by_frame & aligned_by_frame)
    if len(common) < 3:
        raise RuntimeError(f"{dataset.name} has too few common IMU/visual/aligned frames")

    first_stamps = [
        next(pose.timestamp_ns for pose in poses if pose.frame == common[0])
        for poses in (
            unfitted_chains.imu_chain,
            unfitted_chains.visual_chain,
            aligned_poses,
        )
    ]
    if len(set(first_stamps)) != 1:
        raise ValueError(f"{dataset}: physical reference frame timestamp differs across tracks")
    origin_ns = first_stamps[0]
    reference = {
        pose.frame: (pose.timestamp_ns, pose.center_m, pose.rotation.T)
        for pose in unfitted_chains.visual_chain
    }
    transform, metadata = source_frame(dataset, reference)
    world_from_anchor = transform.rotation @ reference[common[0]][2]
    metadata["display_start_camera_to_world"] = world_from_anchor.tolist()
    metadata["display_start"] = {"frame": common[0], "timestamp_ns": origin_ns}
    metadata["rotation_components"] = "Euler xyz in world axes, relative to display start"
    metadata["position_components"] = "world-axis displacement from each track's display start"
    tracks = MotionTracks(
        _track(unfitted_chains.imu_chain, common, origin_ns, world_from_anchor),
        _track(unfitted_chains.visual_chain, common, origin_ns, world_from_anchor),
        _track(aligned_poses, common, origin_ns, world_from_anchor),
    )
    return tracks, unfitted_chains, alignment, aligned_start, metadata


def _rotation_error_deg(reference: MotionTrack, estimate: MotionTrack) -> np.ndarray:
    """Relative rotation x/y/z angles and magnitude for every common frame."""
    relative = np.asarray(
        [
            estimate.rotation_matrix[index] @ reference.rotation_matrix[index].T
            for index in range(len(reference.frames))
        ],
        dtype=np.float64,
    ).reshape(-1, 3, 3)
    per_axis = np.asarray([_euler_deg(rotation) for rotation in relative], dtype=np.float64)
    rotvec = Rotation.from_matrix(relative).as_rotvec()
    magnitude = np.rad2deg(np.linalg.norm(np.asarray(rotvec, dtype=np.float64), axis=1))
    return np.column_stack((per_axis, magnitude))


def _position_error(reference: MotionTrack, estimate: MotionTrack) -> np.ndarray:
    """Translation x/y/z errors and magnitude for every common frame."""
    per_axis = estimate.translation_m - reference.translation_m
    magnitude = np.linalg.norm(per_axis, axis=1)
    return np.column_stack((per_axis, magnitude))


def remove_image_streams(dataset: Path) -> tuple[int, int]:
    """Delete files under ``rgb/`` and ``depth/`` while keeping their timestamps.

    The stream directories stay in place. Only files inside a recording's own
    ``rgb`` or ``depth`` directory are eligible; any resolved path that escapes
    the dataset root is rejected before deletion.
    """
    root = dataset.resolve()
    removed_files = 0
    removed_bytes = 0
    for name in ("rgb", "depth"):
        stream_dir = (root / name).resolve()
        if stream_dir.name != name or stream_dir.parent != root:
            raise RuntimeError(f"Refusing unexpected image directory: {stream_dir}")
        if not stream_dir.is_dir():
            continue
        for path in stream_dir.rglob("*"):
            if not path.is_file():
                continue
            resolved = path.resolve()
            if not resolved.is_relative_to(stream_dir):
                raise RuntimeError(f"Refusing image path outside {stream_dir}: {resolved}")
            removed_bytes += path.stat().st_size
            path.unlink()
            removed_files += 1
    return removed_files, removed_bytes


def _alignment_parameters(alignment: AlignmentTable) -> dict[str, list[float]]:
    """Read the fitted gravity, biases, and initial velocity from ``alignment.txt``."""
    wanted = {
        "gravity_imu_m_s2",
        "accel_bias_m_s2",
        "gyro_bias_rad_s",
        "initial_velocity_imu_m_s",
    }
    found: dict[str, list[float]] = {}
    path = alignment.directory / "alignment.txt"
    if not path.is_file():
        return found
    for line in path.read_text(encoding="utf-8").splitlines():
        key, separator, value = line.partition(":")
        if separator and key.strip() in wanted:
            try:
                found[key.strip()] = [float(item) for item in value.split(",")]
            except ValueError:
                continue
    return found


def _summary(
    tracks: MotionTracks,
    parameters: dict[str, list[float]],
) -> dict[str, object]:
    raw_position = _position_error(tracks.visual, tracks.unfitted)
    corrected_position = _position_error(tracks.visual, tracks.compensated)
    raw_rotation = _rotation_error_deg(tracks.visual, tracks.unfitted)
    corrected_rotation = _rotation_error_deg(tracks.visual, tracks.compensated)
    return {
        "frames": int(len(tracks.visual.frames)),
        "duration_s": float(tracks.visual.times_s[-1]),
        "unfitted_vs_visual": {
            "final_translation_error_m": raw_position[-1, :3].tolist(),
            "final_translation_error_norm_m": float(raw_position[-1, 3]),
            "peak_translation_error_norm_m": float(np.max(raw_position[:, 3])),
            "final_rotation_error_deg": raw_rotation[-1, :3].tolist(),
            "final_rotation_error_norm_deg": float(raw_rotation[-1, 3]),
            "peak_rotation_error_norm_deg": float(np.max(raw_rotation[:, 3])),
        },
        "compensated_vs_visual": {
            "final_translation_error_m": corrected_position[-1, :3].tolist(),
            "final_translation_error_norm_m": float(corrected_position[-1, 3]),
            "peak_translation_error_norm_m": float(np.max(corrected_position[:, 3])),
            "final_rotation_error_deg": corrected_rotation[-1, :3].tolist(),
            "final_rotation_error_norm_deg": float(corrected_rotation[-1, 3]),
            "peak_rotation_error_norm_deg": float(np.max(corrected_rotation[:, 3])),
        },
        "compensation": {
            "method": (
                "batch fit gravity, accelerometer bias, gyroscope bias, and initial "
                "velocity to SIFT RGB-D relative poses; re-integrate strapdown"
            ),
            "fitted_parameters": parameters,
            "caveat": (
                "The fit uses the full visual sequence. Agreement is a compensation "
                "diagnostic, not an independent held-out accuracy test. Drift shared "
                "by the visual reference remains."
            ),
        },
    }


def _write_csv(path: Path, tracks: MotionTracks) -> None:
    raw_position = _position_error(tracks.visual, tracks.unfitted)
    corrected_position = _position_error(tracks.visual, tracks.compensated)
    raw_rotation = _rotation_error_deg(tracks.visual, tracks.unfitted)
    corrected_rotation = _rotation_error_deg(tracks.visual, tracks.compensated)
    fields = [
        "frame",
        "timestamp_ns",
        "t_s",
        "coordinate_frame",
        *(
            f"{source}_{kind}_{axis}{unit}"
            for source in ("imu", "visual", "compensated")
            for kind, unit in (("translation", "_m"), ("rotation", "_deg"))
            for axis in AXIS_NAMES
        ),
        *(f"raw_position_error_{axis}_m" for axis in AXIS_NAMES),
        "raw_position_error_m",
        *(f"compensated_position_error_{axis}_m" for axis in AXIS_NAMES),
        "compensated_position_error_m",
        *(f"raw_rotation_error_{axis}_deg" for axis in AXIS_NAMES),
        "raw_rotation_error_deg",
        *(f"compensated_rotation_error_{axis}_deg" for axis in AXIS_NAMES),
        "compensated_rotation_error_deg",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(fields)
        for index, frame in enumerate(tracks.visual.frames):
            sources = (
                tracks.unfitted.translation_m[index],
                tracks.unfitted.rotation_deg[index],
                tracks.visual.translation_m[index],
                tracks.visual.rotation_deg[index],
                tracks.compensated.translation_m[index],
                tracks.compensated.rotation_deg[index],
            )
            writer.writerow(
                [
                    int(frame),
                    int(tracks.visual.timestamps_ns[index]),
                    f"{tracks.visual.times_s[index]:.9f}",
                    RECORDED_FORMAT,
                    *(f"{float(value):.12g}" for values in sources for value in values),
                    *(f"{float(value):.12g}" for value in raw_position[index]),
                    *(f"{float(value):.12g}" for value in corrected_position[index]),
                    *(f"{float(value):.12g}" for value in raw_rotation[index]),
                    *(f"{float(value):.12g}" for value in corrected_rotation[index]),
                ]
            )


def _plot_axis_comparison(
    axis: Any,
    times: np.ndarray,
    raw: np.ndarray,
    compensated: np.ndarray,
    visual: np.ndarray,
    axis_index: int,
    title: str,
    ylabel: str,
) -> None:
    """Overlay raw IMU, compensated IMU, and visual for one component."""
    axis.plot(
        times,
        raw[:, axis_index],
        color=RAW_COLOR,
        lw=1.4,
        label="raw IMU",
    )
    axis.plot(
        times,
        compensated[:, axis_index],
        color=COMPENSATED_COLOR,
        lw=1.8,
        ls="--",
        label="compensated IMU",
    )
    axis.plot(
        times,
        visual[:, axis_index],
        color=VISUAL_COLOR,
        lw=1.7,
        label="visual",
    )
    axis.set_title(title)
    axis.set_ylabel(ylabel)
    axis.grid(True, alpha=0.25)
    axis.axhline(0.0, color="#94a3b8", lw=0.8, alpha=0.7)
    axis.legend(fontsize=8, loc="best")


def _plot_axes_figure(path: Path, dataset: str, tracks: MotionTracks) -> None:
    """Draw three translation and three rotation panels, each with all three sources."""
    figure, axes = plt.subplots(2, 3, figsize=(17, 9.5), sharex=True)
    times = tracks.visual.times_s
    for axis_index, name in enumerate(AXIS_NAMES):
        _plot_axis_comparison(
            axes[0, axis_index],
            times,
            tracks.unfitted.translation_m,
            tracks.compensated.translation_m,
            tracks.visual.translation_m,
            axis_index,
            f"Translation {name.upper()}",
            f"World Δ{name.upper()} (m)",
        )
        _plot_axis_comparison(
            axes[1, axis_index],
            times,
            tracks.unfitted.rotation_deg,
            tracks.compensated.rotation_deg,
            tracks.visual.rotation_deg,
            axis_index,
            f"Rotation {name.upper()}",
            f"World Euler {name.upper()} (deg)",
        )
    for axis in axes[-1]:
        axis.set_xlabel("time from common start (s)")

    figure.suptitle(
        f"{dataset}: X/Y/Z translation and rotation — raw IMU, compensated IMU, visual",
        fontsize=15,
    )
    figure.tight_layout()
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def _plot_compensation_figure(path: Path, dataset: str, tracks: MotionTracks) -> None:
    raw_position = _position_error(tracks.visual, tracks.unfitted)
    corrected_position = _position_error(tracks.visual, tracks.compensated)
    raw_rotation = _rotation_error_deg(tracks.visual, tracks.unfitted)
    corrected_rotation = _rotation_error_deg(tracks.visual, tracks.compensated)
    figure, axes = plt.subplots(1, 3, figsize=(17, 5.4))

    path_axis = axes[0]
    path_axis.plot(
        tracks.visual.translation_m[:, 0],
        tracks.visual.translation_m[:, 2],
        color=VISUAL_COLOR,
        lw=2.0,
        label="visual",
    )
    path_axis.plot(
        tracks.unfitted.translation_m[:, 0],
        tracks.unfitted.translation_m[:, 2],
        color=RAW_COLOR,
        lw=1.4,
        label="IMU unfitted",
    )
    path_axis.plot(
        tracks.compensated.translation_m[:, 0],
        tracks.compensated.translation_m[:, 2],
        color=COMPENSATED_COLOR,
        lw=1.8,
        ls="--",
        label="IMU compensated",
    )
    path_axis.set_aspect("equal", adjustable="datalim")
    path_axis.set_xlabel("World ΔX (m)")
    path_axis.set_ylabel("World ΔZ (m)")
    path_axis.set_title("GrassVIO world displacement · XZ")
    path_axis.grid(True, alpha=0.25)
    path_axis.legend(fontsize=8)

    position_axis = axes[1]
    position_axis.plot(
        tracks.visual.times_s,
        raw_position[:, 3],
        color=RAW_COLOR,
        lw=1.8,
        label="unfitted",
    )
    position_axis.plot(
        tracks.visual.times_s,
        corrected_position[:, 3],
        color=COMPENSATED_COLOR,
        lw=2.0,
        ls="--",
        label="compensated",
    )
    position_axis.set_title("Translation drift |IMU - visual|")
    position_axis.set_ylabel("position error (m)")
    position_axis.legend(fontsize=8)

    rotation_axis = axes[2]
    rotation_axis.plot(
        tracks.visual.times_s,
        raw_rotation[:, 3],
        color=RAW_COLOR,
        lw=1.8,
        label="unfitted",
    )
    rotation_axis.plot(
        tracks.visual.times_s,
        corrected_rotation[:, 3],
        color=COMPENSATED_COLOR,
        lw=2.0,
        ls="--",
        label="compensated",
    )
    rotation_axis.set_title("Rotation drift relative to visual")
    rotation_axis.set_ylabel("rotation error (deg)")
    rotation_axis.legend(fontsize=8)
    for axis in axes[1:]:
        axis.set_xlabel("time from common start (s)")
        axis.grid(True, alpha=0.25)
        axis.set_ylim(bottom=0.0)
    figure.suptitle(f"{dataset}: drift before and after visual-inertial compensation")
    figure.tight_layout()
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def _report_text(
    dataset: str,
    summary: dict[str, object],
    cleanup_images: bool,
) -> str:
    raw = summary["unfitted_vs_visual"]
    corrected = summary["compensated_vs_visual"]
    compensation = summary["compensation"]
    assert isinstance(raw, dict)
    assert isinstance(corrected, dict)
    assert isinstance(compensation, dict)
    parameters = compensation["fitted_parameters"]
    assert isinstance(parameters, dict)

    def vector(key: str, values: dict[str, object]) -> str:
        item = values[key]
        assert isinstance(item, list)
        return ", ".join(f"{float(value):.6g}" for value in item)

    cleanup_note = (
        "RGB and depth image files are removed after this report is written. "
        "Their timestamps and all IMU data remain. Rerun with `--keep-images` "
        "to retain the images."
        if cleanup_images
        else "RGB and depth image files were retained by `--keep-images`."
    )
    return (
        f"# IMU and visual motion: {dataset}\n\n"
        "## Views\n\n"
        "The figure has six panels: translation X/Y/Z in the top row and rotation "
        "X/Y/Z in the bottom row. Every panel overlays raw IMU, compensated IMU, "
        "and visual SIFT RGB-D motion.\n\n"
        "## Drift compensation\n\n"
        "The unfitted IMU uses static calibration and a visual initial velocity, "
        "but it is not fitted to the visual sequence. The compensated solution "
        "batch-fits gravity, accelerometer bias, gyroscope bias, and initial velocity "
        "to all SIFT RGB-D relative poses, then re-integrates the strapdown equations. "
        "The corrections therefore act at the sensor/state level; they are not a "
        "post-hoc subtraction of the plotted error.\n\n"
        "```text\n"
        "minimize sum_pairs  ||log(R_imu^T R_visual)||^2\n"
        "                 + ||t_imu - t_visual||^2\n"
        "over: gravity, accelerometer bias, gyroscope bias, initial velocity\n"
        "then re-integrate using the fitted values\n"
        "```\n\n"
        "This removes IMU-specific systematic drift. It cannot remove drift shared "
        "with the visual reference. Because the fit uses the full visual sequence, "
        "the agreement is a compensation diagnostic, not an independent held-out "
        "accuracy measurement.\n\n"
        f"{cleanup_note}\n\n"
        "## Results\n\n"
        "| quantity | unfitted | compensated |\n"
        "| --- | ---: | ---: |\n"
        "| final translation error x/y/z (m) | "
        f"{vector('final_translation_error_m', raw)} | "
        f"{vector('final_translation_error_m', corrected)} |\n"
        "| final translation error norm (m) | "
        f"{float(raw['final_translation_error_norm_m']):.6g} | "
        f"{float(corrected['final_translation_error_norm_m']):.6g} |\n"
        "| peak translation error norm (m) | "
        f"{float(raw['peak_translation_error_norm_m']):.6g} | "
        f"{float(corrected['peak_translation_error_norm_m']):.6g} |\n"
        "| final rotation error x/y/z (deg) | "
        f"{vector('final_rotation_error_deg', raw)} | "
        f"{vector('final_rotation_error_deg', corrected)} |\n"
        "| final rotation error norm (deg) | "
        f"{float(raw['final_rotation_error_norm_deg']):.6g} | "
        f"{float(corrected['final_rotation_error_norm_deg']):.6g} |\n"
        "| peak rotation error norm (deg) | "
        f"{float(raw['peak_rotation_error_norm_deg']):.6g} | "
        f"{float(corrected['peak_rotation_error_norm_deg']):.6g} |\n\n"
        "## Fitted parameters\n\n"
        f"- gravity_imu_m_s2: {vector('gravity_imu_m_s2', parameters)}\n"
        f"- accel_bias_m_s2: {vector('accel_bias_m_s2', parameters)}\n"
        f"- gyro_bias_rad_s: {vector('gyro_bias_rad_s', parameters)}\n"
        f"- initial_velocity_imu_m_s: "
        f"{vector('initial_velocity_imu_m_s', parameters)}\n"
    )


def plot_axes(
    dataset: Path,
    output: Path | None = None,
    cleanup_images: bool = False,
) -> None:
    """Write the six-panel comparison, compensated drift figure, table, and report."""
    tracks, chains, alignment, aligned_start, metadata = load_tracks(dataset)
    parameters = _alignment_parameters(alignment)
    summary = _summary(tracks, parameters)
    summary["start_frame"] = int(tracks.visual.frames[0])
    summary["aligned_start_frame"] = aligned_start
    summary["unfitted_static_state"] = {
        "gravity_imu_m_s2": chains.state.gravity.tolist(),
        "accel_offset_m_s2": chains.state.accel_bias.tolist(),
        "gyro_bias_rad_s": chains.state.gyro_bias.tolist(),
        "initial_velocity_color_m_s": chains.state.velocity_color.tolist(),
    }
    summary["image_retention"] = {
        "remove_rgb_and_depth_after_report": cleanup_images,
        "keep_timestamps": True,
    }
    destination = dataset if output is None else output
    destination.mkdir(parents=True, exist_ok=True)
    axes_path = destination / "drift_axes.png"
    compensation_path = destination / "drift_compensation.png"
    _plot_axes_figure(axes_path, dataset.name, tracks)
    _plot_compensation_figure(compensation_path, dataset.name, tracks)
    _write_csv(destination / "drift_axes.csv", tracks)
    (destination / "drift_axes_world_frame.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (destination / "drift_axes.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    (destination / "drift_axes.md").write_text(
        _report_text(dataset.name, summary, cleanup_images), encoding="utf-8"
    )
    print(f"wrote {axes_path}")
    print(f"wrote {compensation_path}")
    print(f"wrote {destination / 'drift_axes.csv'}")
    print(f"wrote {destination / 'drift_axes.md'}")
    if cleanup_images:
        removed_files, removed_bytes = remove_image_streams(dataset)
        print(
            f"removed {removed_files} RGB/depth image files "
            f"({removed_bytes / 1024**3:.3f} GiB); timestamps and IMU retained"
        )
    raw = summary["unfitted_vs_visual"]
    corrected = summary["compensated_vs_visual"]
    assert isinstance(raw, dict)
    assert isinstance(corrected, dict)
    print(
        "final drift: "
        f"translation {float(raw['final_translation_error_norm_m']):.4f} m -> "
        f"{float(corrected['final_translation_error_norm_m']):.4f} m, "
        f"rotation {float(raw['final_rotation_error_norm_deg']):.3f} deg -> "
        f"{float(corrected['final_rotation_error_norm_deg']):.3f} deg"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output directory. Default: the dataset directory.",
    )
    parser.add_argument(
        "--keep-images",
        action="store_true",
        help="Keep extracted RGB and depth images after the report succeeds.",
    )
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    if not (args.dataset / "rgb_timestamps.csv").is_file():
        print(f"error: no RGB timestamps in {args.dataset}", file=sys.stderr)
        return 2
    try:
        plot_axes(args.dataset, args.out)
    except (FileNotFoundError, OSError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
