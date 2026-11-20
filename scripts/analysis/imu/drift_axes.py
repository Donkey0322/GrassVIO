"""Plot IMU-vs-RGB-D drift separated by x, y, and z axes.

The top row shows the camera-center position error for each axis; the bottom
row shows the relative rotation error decomposed into Euler x/y/z angles.
"""

# Pyright and scipy stubs are partial.
# pyright: reportUnknownMemberType=false, reportMissingTypeStubs=false

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation

from scripts.analysis.imu.drift import prepare_chains


def _euler_deg(relative_rotation: np.ndarray) -> tuple[float, float, float]:
    values = Rotation.from_matrix(relative_rotation).as_euler("xyz", degrees=True)
    return float(values[0]), float(values[1]), float(values[2])


def plot_axes(dataset: Path) -> None:
    chains = prepare_chains(dataset)
    raw_chain = chains.imu_chain
    visual_chain = chains.visual_chain
    raw_by_frame = {pose.frame: pose for pose in raw_chain}
    visual_by_frame = {pose.frame: pose for pose in visual_chain}
    common = sorted(set(raw_by_frame) & set(visual_by_frame))
    if len(common) < 2:
        raise RuntimeError(f"{dataset.name} has too few common frames")

    origin_ns = raw_by_frame[common[0]].timestamp_ns
    times: list[float] = []
    position = np.zeros((len(common), 3), dtype=float)
    rotation = np.zeros((len(common), 3), dtype=float)
    for index, frame in enumerate(common):
        imu_pose = raw_by_frame[frame]
        visual_pose = visual_by_frame[frame]
        times.append((imu_pose.timestamp_ns - origin_ns) / 1e9)
        position[index] = imu_pose.center_m - visual_pose.center_m
        rotation[index] = _euler_deg(visual_pose.rotation.T @ imu_pose.rotation)

    times_array = np.asarray(times)
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    axes = np.asarray(axes).reshape(2, 3)
    labels = ("x", "y", "z")
    for column, axis in enumerate(labels):
        axes[0, column].plot(times_array, position[:, column], ".-", ms=2)
        axes[0, column].axhline(0.03, color="#c44e52", ls="--", lw=1)
        axes[0, column].set_title(f"position error {axis} (m)")
        axes[1, column].plot(times_array, rotation[:, column], ".-", ms=2)
        axes[1, column].set_title(f"rotation error {axis} (deg)")
    axes[1, 0].set_xlabel("time from common start (s)")
    axes[1, 1].set_xlabel("time from common start (s)")
    axes[1, 2].set_xlabel("time from common start (s)")
    fig.suptitle(f"{dataset.name}: per-axis drift")
    plt.tight_layout()
    out = dataset / "drift_axes.png"
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")
    print(
        "peak |position|: "
        + ", ".join(
            f"{axis}={np.max(np.abs(position[:, index])):.4f}" for index, axis in enumerate(labels)
        )
    )
    print(
        "peak |rotation|: "
        + ", ".join(
            f"{axis}={np.max(np.abs(rotation[:, index])):.3f}" for index, axis in enumerate(labels)
        )
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    if not (args.dataset / "rgb_timestamps.csv").is_file():
        print(f"error: no RGB timestamps in {args.dataset}", file=sys.stderr)
        return 2
    plot_axes(args.dataset)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
