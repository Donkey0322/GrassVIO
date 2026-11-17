"""Locate the timestamp where IMU dead-reckoning starts to drift.

The visual reference is the existing SIFT RGB-D trajectory from
``scripts.analysis.visual_inertial.align``. The IMU trajectory is a raw,
unfitted strapdown integration started from the first interval where both a
visual pose and IMU coverage exist. Its biases and gravity come from the
quietest one-second window and its initial velocity comes from the first
visual pair only, so the IMU-vs-visual divergence is preserved instead of
being optimized away.

Drift onset is the first RGB frame whose position error exceeds a threshold
and stays above it for ``--min-confirm-frames`` frames. The output is a
per-frame ``drift_detection.csv`` plus ``drift_summary.json``. When the
existing chain-vs-direct tool has written ``drift_check.csv``, its visual
error is merged into the per-frame table and its log-log slope is copied into
the summary.

``--mode raw`` instead watches the raw gyro and accelerometer streams. It
flags bias shifts in each axis and individual spikes, writing
``raw_anomalies.csv`` and ``raw_anomaly_summary.json``.
"""

# Numpy, Matplotlib, and CSV row overloads are only partially known.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false, reportArgumentType=false
# pyright: reportMissingImports=false

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from channels.calibration import COLOR_TO_IMU, motion_imu_to_color
from channels.geometry import rotation_angle_deg
from channels.imu.alignment.fit import initial_guess, reintegrate
from channels.imu.io import load_imu_csv
from channels.rgbd.method.errors import FeatureError
from channels.rgbd.trajectory.odometry import read_frames
from extract.frames import Frame
from extract.recording import REPO, ensure_extract, extract_ids
from scripts.analysis.visual_inertial.align import (
    AlignmentTable,
    RelativeStep,
    chain_poses,
    ensure_alignment,
)

CSV_FIELDS = (
    "timestamp_ns",
    "t_s",
    "frame",
    "imu_x_m",
    "imu_y_m",
    "imu_z_m",
    "rgbd_x_m",
    "rgbd_y_m",
    "rgbd_z_m",
    "position_error_m",
    "rotation_error_deg",
    "drift_status",
    "chain_direct_step",
    "chain_direct_error_px",
)

RAW_CSV_FIELDS = (
    "timestamp_ns",
    "t_s",
    "stream",
    "axis",
    "anomaly_type",
    "value",
    "baseline_median",
    "residual",
    "jump_threshold",
    "spike_sigma",
    "duration_s",
    "n_samples",
    "max_abs_residual",
)

LEGEND = (
    "IMU raw strapdown vs SIFT RGB-D. IMU biases/gravity from the quietest "
    "one-second window and initial velocity from the first visual pair; "
    "the IMU trajectory is not fitted to the whole visual sequence."
)

STATIC_GYRO_RAD_S = 0.05
STATIC_ACCEL_TOL_M_S2 = 0.3
GRAVITY_MAGNITUDE = 9.80665


@dataclass(frozen=True)
class DriftArgs:
    dataset: Path
    out: Path
    threshold_m: float
    min_confirm_frames: int
    noise_window_frames: int


@dataclass(frozen=True)
class RawArgs:
    dataset: Path
    out: Path
    window_s: float
    baseline_s: float
    spike_sigma: float
    gyro_jump_rad_s: float
    accel_jump_m_s2: float
    min_confirm_samples: int


def _coverage(
    gyro_stamps: np.ndarray,
    accel_stamps: np.ndarray,
    t0_ns: int,
    t1_ns: int,
) -> bool:
    return (
        gyro_stamps.size >= 2
        and accel_stamps.size >= 2
        and float(gyro_stamps[0]) <= t0_ns
        and float(gyro_stamps[-1]) >= t1_ns
        and float(accel_stamps[0]) <= t0_ns
        and float(accel_stamps[-1]) >= t1_ns
    )


def _first_common_start(
    table: AlignmentTable,
    frames: list[Frame],
    gyro_stamps: np.ndarray,
    accel_stamps: np.ndarray,
) -> int | None:
    for index, pair in enumerate(table.pairs):
        left = frames[index]
        right = frames[index + 1]
        visual_ok = (
            pair.visual_rotation is not None
            and pair.visual_translation is not None
        )
        if visual_ok and _coverage(
            gyro_stamps,
            accel_stamps,
            left.global_timestamp_ns,
            right.global_timestamp_ns,
        ):
            return index
    return None


def _relative_chain(
    table: AlignmentTable,
    dataset: Path,
    frames: list[Frame],
    gyro_stamps: np.ndarray,
    accel_stamps: np.ndarray,
    start_index: int,
) -> tuple[list[RelativeStep], list[RelativeStep]]:
    """Return (raw IMU steps, visual steps) from ``start_index`` onward."""
    gyro = load_imu_csv(dataset / "gyro.csv", "gyro")
    accel = load_imu_csv(dataset / "accel.csv", "accel")
    gyro_ts = np.asarray([row["timestamp_ns"] for row in gyro], dtype=float)
    gyro_omega = np.asarray([row["angular_velocity"] for row in gyro], dtype=float)
    accel_ts = np.asarray([row["timestamp_ns"] for row in accel], dtype=float)
    accel_force = np.asarray([row["linear_acceleration"] for row in accel], dtype=float)
    stamps = np.asarray(
        [frame.global_timestamp_ns for frame in frames[start_index:]],
        dtype=float,
    )

    first_pair = table.pairs[start_index]
    duration = (first_pair.t1_ns - first_pair.t0_ns) / 1e9
    if duration <= 0:
        raise FeatureError("the first common interval has a non-positive duration")
    visual_v0_color = np.asarray(first_pair.visual_translation, dtype=float).reshape(3) / duration
    visual_v0_imu = COLOR_TO_IMU[:3, :3] @ visual_v0_color
    params = initial_guess(
        gyro_ts,
        gyro_omega,
        accel_ts,
        accel_force,
        visual_v0_imu,
    )
    integrated = reintegrate(
        gyro_ts,
        gyro_omega,
        accel_ts,
        accel_force,
        stamps,
        params.gravity,
        params.accel_bias,
        params.gyro_bias,
        params.initial_velocity,
    )

    raw_steps: list[RelativeStep] = []
    visual_steps: list[RelativeStep] = []
    for offset, pair in enumerate(table.pairs[start_index:]):
        left = frames[start_index + offset]
        right = frames[start_index + offset + 1]
        covered = _coverage(
            gyro_ts,
            accel_ts,
            left.global_timestamp_ns,
            right.global_timestamp_ns,
        )
        if covered:
            rotation, translation = motion_imu_to_color(*integrated[offset])
            raw_steps.append(
                RelativeStep(
                    pair.frame_a,
                    pair.frame_b,
                    pair.t0_ns,
                    pair.t1_ns,
                    rotation,
                    translation,
                )
            )
        else:
            raw_steps.append(
                RelativeStep(
                    pair.frame_a,
                    pair.frame_b,
                    pair.t0_ns,
                    pair.t1_ns,
                    None,
                    None,
                )
            )
        if pair.visual_rotation is not None and pair.visual_translation is not None:
            visual_steps.append(
                RelativeStep(
                    pair.frame_a,
                    pair.frame_b,
                    pair.t0_ns,
                    pair.t1_ns,
                    pair.visual_rotation,
                    pair.visual_translation,
                )
            )
        else:
            visual_steps.append(
                RelativeStep(
                    pair.frame_a,
                    pair.frame_b,
                    pair.t0_ns,
                    pair.t1_ns,
                    None,
                    None,
                )
            )
    return raw_steps, visual_steps


def _record(
    frame: int,
    timestamp_ns: int,
    origin_ns: int,
    imu_center: np.ndarray,
    visual_center: np.ndarray,
    imu_rotation: np.ndarray,
    visual_rotation: np.ndarray,
) -> dict[str, object]:
    error = float(np.linalg.norm(imu_center - visual_center))
    relative_rotation = visual_rotation.T @ imu_rotation
    rotation_error = rotation_angle_deg(relative_rotation)
    return {
        "timestamp_ns": timestamp_ns,
        "t_s": (timestamp_ns - origin_ns) / 1e9,
        "frame": frame,
        "imu_x_m": float(imu_center[0]),
        "imu_y_m": float(imu_center[1]),
        "imu_z_m": float(imu_center[2]),
        "rgbd_x_m": float(visual_center[0]),
        "rgbd_y_m": float(visual_center[1]),
        "rgbd_z_m": float(visual_center[2]),
        "position_error_m": error,
        "rotation_error_deg": rotation_error,
        "drift_status": "stable",
        "chain_direct_step": "",
        "chain_direct_error_px": "",
    }


def _detect_onset(
    errors: np.ndarray,
    threshold_m: float,
    min_confirm_frames: int,
    noise_window_frames: int,
) -> tuple[int | None, float, float]:
    """Return (onset index or None, baseline MAD in m, effective threshold in m).

    The effective threshold is the fixed ``threshold_m``. The MAD is computed
    only as context so a very noisy take can be inspected and the threshold
    raised with ``--threshold-m`` when needed.
    """
    if len(errors) < 2:
        return None, 0.0, threshold_m
    window = min(noise_window_frames, len(errors))
    head = errors[:window]
    baseline = float(np.median(np.abs(head - np.median(head))) * 1.4826)
    effective = threshold_m
    if min_confirm_frames < 1:
        min_confirm_frames = 1
    for index in range(0, len(errors) - min_confirm_frames + 1):
        if errors[index] <= effective:
            continue
        if np.all(errors[index : index + min_confirm_frames] > effective):
            return index, baseline, effective
    return None, baseline, effective


def _rolling_median(values: np.ndarray, window: int) -> np.ndarray:
    """Causal rolling median. The first ``window - 1`` points use the prefix."""
    out = np.empty(values.shape, dtype=np.float64)
    for index in range(len(values)):
        start = max(0, index - window + 1)
        out[index] = float(np.median(values[start : index + 1]))
    return out


def _rolling_mad(values: np.ndarray, window: int, centers: np.ndarray) -> np.ndarray:
    """Causal rolling median absolute deviation around ``centers``."""
    out = np.empty(values.shape, dtype=np.float64)
    for index in range(len(values)):
        start = max(0, index - window + 1)
        chunk = values[start : index + 1]
        out[index] = float(np.median(np.abs(chunk - centers[index])))
    return out


def _event_rows(
    stream: str,
    axis: str,
    stamps_ns: np.ndarray,
    values: np.ndarray,
    window_s: float,
    baseline_s: float,
    spike_sigma: float,
    jump_threshold: float,
    min_confirm_samples: int,
    static_mask: np.ndarray,
) -> list[dict[str, object]]:
    """Find bias shifts and spikes in one IMU axis."""
    if len(values) < 4:
        return []
    timestamps = np.asarray(stamps_ns, dtype=np.int64)
    signal = np.asarray(values, dtype=np.float64)
    times_s = (timestamps - timestamps[0]) / 1e9
    deltas = np.diff(timestamps).astype(np.float64)
    deltas = deltas[deltas > 0]
    if deltas.size == 0:
        return []
    sample_period = float(np.median(deltas)) / 1e9
    if sample_period <= 0:
        return []
    window = max(3, int(round(window_s / sample_period)))
    baseline_window = max(window, int(round(baseline_s / sample_period)))
    rolling = _rolling_median(signal, window)
    mad = _rolling_mad(signal, window, rolling)

    events: list[dict[str, object]] = []
    runs = _contiguous_runs(static_mask)
    if runs:
        baseline_run = next(
            (run for run in runs if run[1] - run[0] >= min_confirm_samples),
            runs[0],
        )
        baseline_start, baseline_end = baseline_run
        if baseline_end - baseline_start < min_confirm_samples:
            static_indices = np.flatnonzero(static_mask)
            baseline_start = int(static_indices[0])
            baseline_end = int(static_indices[min(baseline_window, len(static_indices)) - 1]) + 1
        baseline_median = float(np.median(signal[baseline_start:baseline_end]))
        for start, end in runs:
            if (start, end) == baseline_run or end - start < min_confirm_samples:
                continue
            segment = signal[start:end]
            segment_median = float(np.median(segment))
            residual = segment_median - baseline_median
            if abs(residual) <= jump_threshold:
                continue
            max_abs = float(np.max(np.abs(segment - baseline_median)))
            duration = float(times_s[end - 1] - times_s[start])
            events.append(
                {
                    "timestamp_ns": int(timestamps[start]),
                    "t_s": float(times_s[start]),
                    "stream": stream,
                    "axis": axis,
                    "anomaly_type": "bias_shift",
                    "value": segment_median,
                    "baseline_median": baseline_median,
                    "residual": residual,
                    "jump_threshold": jump_threshold,
                    "spike_sigma": "",
                    "duration_s": duration,
                    "n_samples": end - start,
                    "max_abs_residual": max_abs,
                }
            )

    scale = mad * 1.4826
    scale[scale < 1e-12] = 1e-12
    z_score = np.abs(signal - rolling) / scale
    floor = 0.1 if stream == "gyro" else 0.2
    spike_mask = (z_score > spike_sigma) & (np.abs(signal - rolling) > floor)
    for index in np.flatnonzero(spike_mask):
        events.append(
            {
                "timestamp_ns": int(timestamps[index]),
                "t_s": float(times_s[index]),
                "stream": stream,
                "axis": axis,
                "anomaly_type": "spike",
                "value": float(signal[index]),
                "baseline_median": float(rolling[index]),
                "residual": float(signal[index] - rolling[index]),
                "jump_threshold": "",
                "spike_sigma": spike_sigma,
                "duration_s": 0.0,
                "n_samples": 1,
                "max_abs_residual": float(np.abs(signal[index] - rolling[index])),
            }
        )
    return events


def _contiguous_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Start/end pairs for each contiguous True block in ``mask``."""
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for index, present in enumerate(mask):
        if present and start is None:
            start = index
        elif not present and start is not None:
            runs.append((start, index))
            start = None
    if start is not None:
        runs.append((start, len(mask)))
    return runs


def _nearest_gyro_norm(
    gyro_timestamps: np.ndarray,
    gyro_values: np.ndarray,
    accel_timestamps: np.ndarray,
) -> np.ndarray:
    """Gyro magnitude at each accelerometer timestamp, nearest-sample hold."""
    if gyro_timestamps.size == 0:
        return np.full(accel_timestamps.shape, np.inf, dtype=np.float64)
    indices = np.searchsorted(gyro_timestamps, accel_timestamps)
    indices = np.clip(indices, 1, len(gyro_timestamps) - 1)
    left = np.abs(gyro_timestamps[indices - 1] - accel_timestamps)
    right = np.abs(gyro_timestamps[indices] - accel_timestamps)
    chosen = np.where(left <= right, indices - 1, indices)
    norms = np.linalg.norm(gyro_values, axis=1)
    return norms[chosen]


def _chain_direct_map(dataset: Path) -> dict[int, tuple[int, float]]:
    """Map the existing drift-check frame number to (step, error_px)."""
    path = dataset / "drift_check.csv"
    if not path.is_file():
        return {}
    mapped: dict[int, tuple[int, float]] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("direct_ok") != "1":
                continue
            text = row.get("error_median_px") or ""
            if not text:
                continue
            mapped[int(row["frame"])] = (int(row["step"]), float(text))
    return mapped


def _chain_direct_slope(dataset: Path) -> float | None:
    path = dataset / "drift_check.csv"
    if not path.is_file():
        return None
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    steps = np.asarray([float(row["step"]) for row in rows if row["direct_ok"] == "1"])
    errors = np.asarray(
        [float(row["error_median_px"]) for row in rows if row["direct_ok"] == "1"]
    )
    positive = errors > 0
    if positive.sum() < 3:
        return None
    slope = np.polyfit(np.log(steps[positive]), np.log(errors[positive]), 1)[0]
    return float(slope)


def _plot(path: Path, rows: list[dict[str, object]], threshold_m: float) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("PNG skipped: matplotlib is not installed in this Python")
        return
    times = [float(row["t_s"]) for row in rows]
    position = [float(row["position_error_m"]) for row in rows]
    rotation = [float(row["rotation_error_deg"]) for row in rows]
    fig, axes = plt.subplots(2, 1, figsize=(10, 6))
    axes[0].plot(times, position, ".-", ms=3)
    axes[0].axhline(threshold_m, color="#c44e52", ls="--", lw=1, label="threshold")
    axes[0].set_ylabel("position error (m)")
    axes[0].set_title("IMU-vs-visual drift")
    axes[0].legend()
    axes[1].plot(times, rotation, ".-", ms=3, color="#4c72b0")
    axes[1].set_xlabel("time from common start (s)")
    axes[1].set_ylabel("rotation error (deg)")
    plt.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")


def _plot_raw(
    path: Path,
    recording: str,
    streams: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    events: list[dict[str, object]],
) -> None:
    """Plot raw IMU values and overlay the detected events."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("PNG skipped: matplotlib is not installed in this Python")
        return
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    axes = np.asarray(axes).reshape(2, 3)
    for row, stream in enumerate(("gyro", "accel")):
        times, values, _ = streams[stream]
        for column, axis in enumerate("xyz"):
            ax = axes[row, column]
            ax.plot(times, values[:, column], "-", lw=0.6)
            ax.set_title(f"{stream} {axis}")
            for event in events:
                if event["stream"] != stream or event["axis"] != axis:
                    continue
                event_time = float(event["t_s"])
                if event["anomaly_type"] == "bias_shift":
                    ax.axvline(event_time, color="#c44e52", ls="--", lw=1)
                else:
                    ax.plot(
                        event_time,
                        float(event["value"]),
                        "o",
                        ms=3,
                        color="#e69f00",
                    )
    axes[1, 0].set_xlabel("time from first IMU sample (s)")
    axes[1, 1].set_xlabel("time from first IMU sample (s)")
    axes[1, 2].set_xlabel("time from first IMU sample (s)")
    fig.suptitle(f"{recording}: raw IMU anomalies")
    plt.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")


def analyze_raw(dataset: Path, args: RawArgs) -> None:
    if args.window_s <= 0 or args.baseline_s <= 0:
        raise ValueError("--raw-window-s and --raw-baseline-s must be > 0")
    if args.spike_sigma <= 0:
        raise ValueError("--raw-spike-sigma must be > 0")
    if args.gyro_jump_rad_s < 0 or args.accel_jump_m_s2 < 0:
        raise ValueError("jump thresholds must be >= 0")
    if args.min_confirm_samples < 1:
        raise ValueError("--raw-min-confirm-samples must be >= 1")
    gyro = load_imu_csv(dataset / "gyro.csv", "gyro")
    accel = load_imu_csv(dataset / "accel.csv", "accel")
    gyro_ts = np.asarray([row["timestamp_ns"] for row in gyro], dtype=np.int64)
    gyro_values = np.asarray([row["angular_velocity"] for row in gyro], dtype=np.float64)
    accel_ts = np.asarray([row["timestamp_ns"] for row in accel], dtype=np.int64)
    accel_values = np.asarray(
        [row["linear_acceleration"] for row in accel],
        dtype=np.float64,
    )
    if gyro_ts.size == 0 or accel_ts.size == 0:
        raise FeatureError(f"{dataset.name} has an empty gyro or accelerometer stream")

    gyro_static = np.linalg.norm(gyro_values, axis=1) < STATIC_GYRO_RAD_S
    accel_static = (
        np.abs(np.linalg.norm(accel_values, axis=1) - GRAVITY_MAGNITUDE)
        < STATIC_ACCEL_TOL_M_S2
    ) & (
        _nearest_gyro_norm(gyro_ts, gyro_values, accel_ts)
        < STATIC_GYRO_RAD_S
    )
    events: list[dict[str, object]] = []
    for axis_index, axis in enumerate("xyz"):
        events.extend(
            _event_rows(
                "gyro",
                axis,
                gyro_ts,
                gyro_values[:, axis_index],
                args.window_s,
                args.baseline_s,
                args.spike_sigma,
                args.gyro_jump_rad_s,
                args.min_confirm_samples,
                gyro_static,
            )
        )
        events.extend(
            _event_rows(
                "accel",
                axis,
                accel_ts,
                accel_values[:, axis_index],
                args.window_s,
                args.baseline_s,
                args.spike_sigma,
                args.accel_jump_m_s2,
                args.min_confirm_samples,
                accel_static,
            )
        )

    events.sort(
        key=lambda event: (
            int(event["timestamp_ns"]),
            str(event["stream"]),
            str(event["axis"]),
        )
    )
    counts = {
        "gyro_bias_shifts": sum(
            event["stream"] == "gyro" and event["anomaly_type"] == "bias_shift"
            for event in events
        ),
        "accel_bias_shifts": sum(
            event["stream"] == "accel" and event["anomaly_type"] == "bias_shift"
            for event in events
        ),
        "gyro_spikes": sum(
            event["stream"] == "gyro" and event["anomaly_type"] == "spike"
            for event in events
        ),
        "accel_spikes": sum(
            event["stream"] == "accel" and event["anomaly_type"] == "spike"
            for event in events
        ),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    csv_path = args.out / "raw_anomalies.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=RAW_CSV_FIELDS)
        writer.writeheader()
        writer.writerows(events)
    summary: dict[str, object] = {
        "recording": dataset.name,
        "method": "raw-gyro-accelerometer-anomaly",
        "window_s": args.window_s,
        "baseline_s": args.baseline_s,
        "spike_sigma": args.spike_sigma,
        "gyro_jump_rad_s": args.gyro_jump_rad_s,
        "accel_jump_m_s2": args.accel_jump_m_s2,
        "min_confirm_samples": args.min_confirm_samples,
        "counts": counts,
        "events": events,
    }
    summary_path = args.out / "raw_anomaly_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    streams = {
        "gyro": (
            (gyro_ts - gyro_ts[0]) / 1e9,
            gyro_values,
            gyro_ts,
        ),
        "accel": (
            (accel_ts - accel_ts[0]) / 1e9,
            accel_values,
            accel_ts,
        ),
    }
    _plot_raw(args.out / "raw_anomaly_plot.png", dataset.name, streams, events)
    print(f"wrote {csv_path}")
    print(f"wrote {summary_path}")
    print(
        "raw anomalies: "
        f"gyro_bias_shifts={counts['gyro_bias_shifts']}, "
        f"accel_bias_shifts={counts['accel_bias_shifts']}, "
        f"gyro_spikes={counts['gyro_spikes']}, "
        f"accel_spikes={counts['accel_spikes']}"
    )


def analyze(dataset: Path, args: DriftArgs) -> None:
    if args.threshold_m < 0:
        raise ValueError("--threshold-m must be >= 0")
    if args.min_confirm_frames < 1:
        raise ValueError("--min-confirm-frames must be >= 1")
    if args.noise_window_frames < 2:
        raise ValueError("--noise-window-frames must be >= 2")
    table = ensure_alignment(dataset)
    frames = read_frames(dataset / "rgb_timestamps.csv")
    gyro = load_imu_csv(dataset / "gyro.csv", "gyro")
    accel = load_imu_csv(dataset / "accel.csv", "accel")
    gyro_ts = np.asarray([row["timestamp_ns"] for row in gyro], dtype=float)
    accel_ts = np.asarray([row["timestamp_ns"] for row in accel], dtype=float)
    start_index = _first_common_start(table, frames, gyro_ts, accel_ts)
    if start_index is None:
        raise FeatureError(
            f"{dataset.name} has no interval with both a SIFT RGB-D pose and IMU coverage."
        )
    raw_steps, visual_steps = _relative_chain(
        table,
        dataset,
        frames,
        gyro_ts,
        accel_ts,
        start_index,
    )
    raw_chain = chain_poses(raw_steps)
    visual_chain = chain_poses(visual_steps)
    raw_by_frame = {pose.frame: pose for pose in raw_chain}
    visual_by_frame = {pose.frame: pose for pose in visual_chain}
    common = sorted(set(raw_by_frame) & set(visual_by_frame))
    if len(common) < 2:
        raise FeatureError(f"{dataset.name} has too few common IMU/visual frames to compare.")

    origin_ns = raw_by_frame[common[0]].timestamp_ns
    rows: list[dict[str, object]] = []
    for frame in common:
        imu_pose = raw_by_frame[frame]
        visual_pose = visual_by_frame[frame]
        rows.append(
            _record(
                frame,
                imu_pose.timestamp_ns,
                origin_ns,
                imu_pose.center_m,
                visual_pose.center_m,
                imu_pose.rotation,
                visual_pose.rotation,
            )
        )

    errors = np.asarray([float(row["position_error_m"]) for row in rows])
    onset_index, baseline, effective = _detect_onset(
        errors,
        args.threshold_m,
        args.min_confirm_frames,
        args.noise_window_frames,
    )
    for index in range(onset_index or len(rows)):
        rows[index]["drift_status"] = "drifting" if index >= (onset_index or 0) else "stable"
    if onset_index is not None:
        for index in range(onset_index, len(rows)):
            rows[index]["drift_status"] = "drifting"

    drift_map = _chain_direct_map(dataset)
    for row in rows:
        mapped = drift_map.get(int(row["frame"]))
        if mapped is not None:
            row["chain_direct_step"] = mapped[0]
            row["chain_direct_error_px"] = mapped[1]

    args.out.mkdir(parents=True, exist_ok=True)
    csv_path = args.out / "drift_detection.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    onset_row = rows[onset_index] if onset_index is not None else None
    summary: dict[str, object] = {
        "recording": dataset.name,
        "method": "raw-imu-strapdown-vs-sift-rgbd",
        "legend": LEGEND,
        "coordinate_frame": f"color camera of frame {common[0]}",
        "common_frames": len(common),
        "baseline_mad_m": baseline,
        "effective_threshold_m": effective,
        "threshold_m": args.threshold_m,
        "min_confirm_frames": args.min_confirm_frames,
        "noise_window_frames": args.noise_window_frames,
        "onset_timestamp_ns": onset_row["timestamp_ns"] if onset_row else None,
        "onset_t_s": onset_row["t_s"] if onset_row else None,
        "onset_frame": onset_row["frame"] if onset_row else None,
        "onset_position_error_m": (
            onset_row["position_error_m"] if onset_row else None
        ),
        "max_position_error_m": float(errors.max()) if len(errors) else 0.0,
        "max_rotation_error_deg": float(
            max(float(row["rotation_error_deg"]) for row in rows)
        ),
        "chain_direct_slope": _chain_direct_slope(dataset),
    }
    summary_path = args.out / "drift_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    _plot(args.out / "drift_detection.png", rows, effective)
    print(f"wrote {csv_path}")
    print(f"wrote {summary_path}")
    if onset_row is not None:
        print(
            f"drift onset: frame {onset_row['frame']} at "
            f"{onset_row['t_s']:.3f} s "
            f"(timestamp_ns {onset_row['timestamp_ns']})"
        )
    else:
        print("drift onset: none detected")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Locate the timestamp where raw IMU dead-reckoning starts to drift "
            "from the SIFT RGB-D trajectory."
        )
    )
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--bag", action="append", default=None)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--input", type=Path, default=None)
    parser.add_argument("dataset", nargs="?", type=Path)
    parser.add_argument("--source", type=Path, default=REPO / "dataset")
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO / "out" / "analysis" / "imu" / "drift",
    )
    parser.add_argument(
        "--mode",
        choices=("trajectory", "raw"),
        default="trajectory",
        help="trajectory compares raw IMU dead-reckoning to RGB-D; raw watches IMU samples.",
    )
    parser.add_argument("--threshold-m", type=float, default=0.03)
    parser.add_argument("--min-confirm-frames", type=int, default=5)
    parser.add_argument("--noise-window-frames", type=int, default=20)
    parser.add_argument("--raw-window-s", type=float, default=1.0)
    parser.add_argument("--raw-baseline-s", type=float, default=2.0)
    parser.add_argument("--raw-spike-sigma", type=float, default=6.0)
    parser.add_argument("--gyro-jump-rad-s", type=float, default=0.02)
    parser.add_argument("--accel-jump-m-s2", type=float, default=0.05)
    parser.add_argument("--raw-min-confirm-samples", type=int, default=50)
    return parser.parse_args(sys.argv[1:] if argv is None else argv)


def _datasets(
    given: Path | None,
    bags: list[str] | None,
    run_all: bool,
    source: Path,
) -> list[Path]:
    if run_all and (bags or given is not None):
        raise ValueError("Use either --all or one recording.")
    if given is not None:
        if not (given / "rgb_timestamps.csv").is_file():
            raise FileNotFoundError(f"No RGB timestamps in {given}")
        return [given]
    if run_all:
        names = extract_ids(source)
        if not names:
            raise FileNotFoundError(f"No extracts in {source}")
        return [source / name for name in names]
    if not bags:
        return []
    return [ensure_extract(bag, source, REPO / "data") for bag in bags]


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.list:
        for name in extract_ids(args.source):
            print(name)
        return 0
    try:
        datasets = _datasets(args.dataset or args.input, args.bag, args.all, args.source)
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if not datasets:
        print(
            "No recording selected. Use --list, --bag ID, --all, or --input DIR.",
            file=sys.stderr,
        )
        return 2
    for dataset in datasets:
        default_out = REPO / "out" / "analysis" / "imu" / "drift"
        output = (
            args.out / dataset.name
            if len(datasets) > 1 or args.out == default_out
            else args.out
        )
        try:
            if args.mode == "raw":
                raw_args = RawArgs(
                    dataset,
                    output,
                    args.raw_window_s,
                    args.raw_baseline_s,
                    args.raw_spike_sigma,
                    args.gyro_jump_rad_s,
                    args.accel_jump_m_s2,
                    args.raw_min_confirm_samples,
                )
                analyze_raw(dataset, raw_args)
            else:
                drift_args = DriftArgs(
                    dataset,
                    output,
                    args.threshold_m,
                    args.min_confirm_frames,
                    args.noise_window_frames,
                )
                analyze(dataset, drift_args)
        except FeatureError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
