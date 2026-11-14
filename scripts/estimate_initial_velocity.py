"""Estimate the initial camera velocity from the first SIFT RGB-D pair(s).

The first visual pair's translation is dominated by the carried velocity:
``t10 ~= v0 * T + 0.5 * a * T^2``. Dropping the tiny acceleration term gives
``v0 = sum(t10) / sum(T)`` in the color frame. Feed the printed value to
``python -m imu --v0 VX VY VZ`` so the IMU integration starts from that
velocity instead of zero.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(REPO / "scripts"))

from make_report_figs import _frame_rows, _visual_motion


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--pairs", type=int, default=3, help="first N pairs to average")
    args = parser.parse_args()
    frames = _frame_rows(args.dataset)
    with (args.dataset / "depth_timestamps.csv").open(newline="") as handle:
        depth_rows = list(csv.DictReader(handle))
    stamps = [int(frame["global_timestamp_ns"]) for frame in frames]
    total_translation = np.zeros(3)
    total_duration = 0.0
    used = 0
    for pair_index in range(min(args.pairs, len(frames) - 1)):
        visual = _visual_motion(
            args.dataset, frames[pair_index], frames[pair_index + 1], depth_rows, "sift"
        )
        if visual is None:
            continue
        duration = (stamps[pair_index + 1] - stamps[pair_index]) / 1e9
        total_translation += np.asarray(visual[1], dtype=float)
        total_duration += duration
        used += 1
    if used == 0:
        print("no SIFT pose for the first pairs", file=sys.stderr)
        return 1
    velocity = total_translation / total_duration
    print(f"used {used} pair(s), total duration {total_duration:.3f} s")
    print(f"v0 (color frame, m/s): {np.round(velocity, 4)}")
    print(f"python -m imu <dataset> --v0 {velocity[0]:.4f} {velocity[1]:.4f} {velocity[2]:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
