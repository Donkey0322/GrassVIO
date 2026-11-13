"""Chain the per-pair IMU motion into a trajectory and report endpoint drift.

The chained transform starts at identity; a loop recording should return to
identity. The reported rotation angle and translation norm are the drift.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"
sys.path.insert(0, str(SRC))

from imu.calibration import motion_imu_to_color


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    args = parser.parse_args()
    rows = list(csv.DictReader(open(args.dataset / "imu_motion.csv")))
    r_w = np.eye(3)
    p_w = np.zeros(3)
    for row in rows:
        if int(row["gyro_samples"]) == 0:
            continue
        r10 = np.array([[float(row[f"r10_{i}{j}"]) for j in range(3)] for i in range(3)])
        t10 = np.array([float(row[f"t10_{x}"]) for x in "xyz"])
        r_cam, t_cam = motion_imu_to_color(r10, t10)
        p_w = p_w + r_w @ t_cam
        r_w = r_w @ r_cam
    cosine = max(-1.0, min(1.0, (np.trace(r_w) - 1.0) / 2.0))
    angle = math.degrees(math.acos(cosine))
    print(
        f"{args.dataset.name}: endpoint rotation {angle:.2f} deg, "
        f"endpoint translation {np.linalg.norm(p_w):.3f} m "
        f"(position {np.round(p_w, 3)})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
