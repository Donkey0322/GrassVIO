"""Align the IMU strapdown to SIFT per-pair poses and compare translations.

Solves gravity direction, accelerometer/gyroscope bias, and initial velocity
against the visual per-pair motion (VINS-style initialization), re-integrates,
and writes:

* ``dataset/<stem>/imu_motion_aligned.csv`` -- aligned per-pair IMU motion
* ``docs/align_<stem>.png``                    -- aligned IMU vs SIFT translation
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

REPO = Path(__file__).resolve().parents[1]
DOCS = REPO / "docs"
SRC = REPO / "src"
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(REPO / "scripts"))

from imu.align import _forward, align, initial_guess
from imu.calibration import COLOR_TO_IMU, motion_imu_to_color
from imu.io import load_frame_timestamps, load_imu_csv
from make_report_figs import _frame_rows, _visual_motion

FIELD_NAMES = [
    "pair_index",
    "t0_ns",
    "t1_ns",
    *[f"r10_{row}{col}" for row in range(3) for col in range(3)],
    "t10_x",
    "t10_y",
    "t10_z",
    "duration_s",
    "gyro_samples",
    "accel_samples",
]


def _streams(dataset: Path):
    gyro = load_imu_csv(dataset / "gyro.csv", "gyro")
    accel = load_imu_csv(dataset / "accel.csv", "accel")
    g_ts = np.asarray([r["timestamp_ns"] for r in gyro], dtype=float)
    g_w = np.asarray([r["angular_velocity"] for r in gyro], dtype=float)
    a_ts = np.asarray([r["timestamp_ns"] for r in accel], dtype=float)
    a_f = np.asarray([r["linear_acceleration"] for r in accel], dtype=float)
    frames = np.asarray(load_frame_timestamps(dataset / "rgb_timestamps.csv"), dtype=float)
    return g_ts, g_w, a_ts, a_f, frames


def _visual_pairs(dataset: Path) -> list[tuple[int, np.ndarray, np.ndarray]]:
    pairs: list[tuple[int, np.ndarray, np.ndarray]] = []
    frames = _frame_rows(dataset)
    for pair_index in range(len(frames) - 1):
        visual = _visual_motion(dataset, pair_index, pair_index + 1, "sift")
        if visual is None:
            continue
        pairs.append((pair_index, visual[0], np.asarray(visual[1])))
    return pairs


def _median_residual(pred: list[tuple[np.ndarray, np.ndarray]], visual: list) -> np.ndarray:
    gaps = []
    for pair_index, r_vo, t_vo in visual:
        _, t_pred = motion_imu_to_color(*pred[pair_index])
        gaps.append(np.abs(t_pred - t_vo))
    return np.median(np.asarray(gaps), axis=0) if gaps else np.zeros(3)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    dataset = args.dataset
    g_ts, g_w, a_ts, a_f, frames = _streams(dataset)
    visual = _visual_pairs(dataset)
    if not visual:
        print("no visual poses", file=sys.stderr)
        return 1
    first = visual[0]
    duration = (frames[first[0] + 1] - frames[first[0]]) / 1e9
    v0_color = first[2] / duration
    v0_imu = COLOR_TO_IMU[:3, :3] @ v0_color

    guess = initial_guess(g_ts, g_w, a_ts, a_f, v0_imu)
    params = align(g_ts, g_w, a_ts, a_f, frames, visual, guess)
    print(f"gravity (IMU): {np.round(params.gravity, 3)} |g| {np.linalg.norm(params.gravity):.4f}")
    print(f"accel bias:   {np.round(params.accel_bias, 4)}")
    print(f"gyro bias:    {np.round(params.gyro_bias * 57.2958, 4)} deg/s")
    print(f"v0 (color):   {np.round(COLOR_TO_IMU[:3, :3].T @ params.initial_velocity, 4)} m/s")

    aligned = _forward(g_ts, g_w, a_ts, a_f, frames, params.gravity,
                       params.accel_bias, params.gyro_bias, params.initial_velocity)
    csv_path = dataset / "imu_motion_aligned.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELD_NAMES)
        writer.writeheader()
        for index, (r10, t10) in enumerate(aligned):
            row: dict[str, object] = {
                "pair_index": index,
                "t0_ns": int(frames[index]),
                "t1_ns": int(frames[index + 1]),
            }
            for r in range(3):
                for c in range(3):
                    row[f"r10_{r}{c}"] = r10[r, c]
            row["t10_x"], row["t10_y"], row["t10_z"] = t10[0], t10[1], t10[2]
            row["duration_s"] = (frames[index + 1] - frames[index]) / 1e9
            row["gyro_samples"] = 0
            row["accel_samples"] = 0
            writer.writerow(row)

    aligned_t = [motion_imu_to_color(*pair)[1] for pair in aligned]
    visual_t = [t for _, _, t in visual]
    visual_index = [pair_index for pair_index, _, _ in visual]
    gap_after = _median_residual(aligned, visual)
    print(
        f"aligned vs SIFT residual: x {gap_after[0]:.4f} y {gap_after[1]:.4f} "
        f"z {gap_after[2]:.4f} m"
    )

    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True)
    for axis, name in enumerate(("x", "y", "z")):
        axes[0, axis].plot(visual_index, [t[axis] for t in visual_t], "s-", ms=3, label="SIFT")
        axes[0, axis].plot(range(len(aligned_t)), [t[axis] for t in aligned_t], "o-", ms=3, label="aligned IMU")
        axes[0, axis].set_title(f"t_{name}")
        axes[0, axis].set_ylabel("m")
    axes[1, 0].plot(visual_index, [np.linalg.norm(t) for t in visual_t], "s-", ms=3, label="SIFT")
    axes[1, 0].plot(range(len(aligned_t)), [np.linalg.norm(t) for t in aligned_t], "o-", ms=3, label="aligned IMU")
    axes[1, 0].set_title("|t|")
    axes[1, 0].set_xlabel("frame pair index")
    axes[1, 0].legend(fontsize=8)
    axes[1, 1].axis("off")
    axes[1, 2].axis("off")
    fig.suptitle(f"Visual-inertial alignment ({dataset.name}, {len(visual)} SIFT pairs)", y=1.0)
    fig.tight_layout()
    output = args.out or (DOCS / f"align_{dataset.name}.png")
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {output}")
    print(f"wrote {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
