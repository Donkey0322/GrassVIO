"""Regenerate ``fig_imu_translation_proper.png`` from the actual ``src/imu`` package.

The IMU side is the fixed ``Basic`` method (carried velocity and attitude across
frame pairs, gyro/accelerometer bias and gravity estimated once per sequence
from the quietest static window), converted into the color frame with
``motion_imu_to_color``. The visual side is the SIFT RGB-D two-frame pose.

Run with the system Python: ``python scripts\\imu_translation_fix_demo.py``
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

from imu.calibration import motion_imu_to_color
from imu.main import estimate_pairs
from make_report_figs import _frame_rows, _visual_motion


def _collect(
    recording: Path,
    limit: int = 0,
    v0: list[float] | None = None,
) -> dict[str, np.ndarray]:
    index: list[float] = []
    imu_t: list[np.ndarray] = []
    vo_t: list[np.ndarray] = []
    frames = _frame_rows(recording)
    with (recording / "depth_timestamps.csv").open(newline="") as handle:
        depth_rows = list(csv.DictReader(handle))
    estimates = estimate_pairs(recording, "basic", v0)
    for pair_index, (_, result) in enumerate(estimates):
        if limit and len(index) >= limit:
            break
        if result["gyro_samples"] == 0 or result["accel_samples"] == 0:
            continue
        rotation = np.asarray(result["r10"], dtype=float)
        translation = np.asarray(result["t10"], dtype=float)
        _, t_color = motion_imu_to_color(rotation, translation)
        visual = _visual_motion(
            recording, frames[pair_index], frames[pair_index + 1], depth_rows, "sift"
        )
        if visual is None:
            continue
        index.append(float(pair_index))
        imu_t.append(np.asarray(t_color, dtype=float))
        vo_t.append(np.asarray(visual[1], dtype=float))
    return {
        "index": np.asarray(index),
        "imu": np.asarray(imu_t),
        "visual": np.asarray(vo_t),
    }


def _plot(compared: dict[str, np.ndarray], recording_name: str, output: Path) -> None:
    index = compared["index"]
    names = ("x", "y", "z")
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True)
    for axis, name in enumerate(names):
        axes[0, axis].plot(index, compared["imu"][:, axis], "o-", ms=3, label="IMU (basic)")
        axes[0, axis].plot(index, compared["visual"][:, axis], "s-", ms=3, label="visual (SIFT)")
        axes[0, axis].set_title(f"Translation {name}")
        axes[0, axis].set_ylabel("m")
        axes[0, axis].set_xlabel("frame pair index")
    magnitude_imu = np.linalg.norm(compared["imu"], axis=1)
    magnitude_vo = np.linalg.norm(compared["visual"], axis=1)
    axes[1, 0].plot(index, magnitude_imu, "o-", ms=3, label="IMU (basic)")
    axes[1, 0].plot(index, magnitude_vo, "s-", ms=3, label="visual (SIFT)")
    axes[1, 0].set_title("Translation magnitude")
    axes[1, 0].set_ylabel("m")
    axes[1, 0].set_xlabel("frame pair index")
    axes[1, 0].legend(fontsize=8)
    axes[1, 1].axis("off")
    axes[1, 2].axis("off")
    fig.suptitle(
        f"Proper fix vs SIFT visual translation ({recording_name}, "
        f"{len(index)} pairs)",
        y=1.0,
    )
    fig.tight_layout()
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {output}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        type=Path,
        default=REPO / "dataset" / "20261106_084852",
    )
    parser.add_argument("--limit", type=int, default=0, help="cap on frame pairs (0 = all)")
    parser.add_argument("--v0", type=float, nargs=3, default=None, metavar=("VX", "VY", "VZ"))
    parser.add_argument(
        "--out",
        type=Path,
        default=DOCS / "fig_imu_translation_proper.png",
    )
    args = parser.parse_args()
    compared = _collect(args.dataset, args.limit, args.v0)
    gap = np.median(np.abs(compared["imu"] - compared["visual"]), axis=0)
    imu_mag = np.median(np.linalg.norm(compared["imu"], axis=1))
    vo_mag = np.median(np.linalg.norm(compared["visual"], axis=1))
    print(
        f"IMU |t| median {imu_mag:.5f} m; visual |t| median {vo_mag:.5f} m; "
        f"per-axis |residual| x {gap[0]:.5f} y {gap[1]:.5f} z {gap[2]:.5f} m"
    )
    _plot(compared, args.dataset.name, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
