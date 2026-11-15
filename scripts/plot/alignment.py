# Third-party stubs type OpenCV, NumPy, Matplotlib, or SciPy values as Unknown.
# pyright: reportUnknownMemberType=false
"""Redraw a visual-inertial alignment from ``aligned_pairs.csv``.

Importing this module does not read a bag, fit a velocity, or estimate a pose.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from channels.geometry import rotation_angle_deg  # noqa: E402


def _rotation(row: dict[str, str], prefix: str) -> float | None:
    if not row.get(f"{prefix}00"):
        return None
    matrix = np.array(
        [[float(row[f"{prefix}{r}{c}"]) for c in range(3)] for r in range(3)],
        dtype=float,
    )
    return rotation_angle_deg(matrix)


def plot_file(path: Path, output: Path) -> Path:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    indexes = [int(row["pair_index"]) for row in rows]
    visual = [_rotation(row, "vo_r") for row in rows]
    inertial = [_rotation(row, "imu_r") for row in rows]
    figure, axis = plt.subplots(figsize=(8, 4))
    axis.plot(indexes, visual, label="SIFT RGB-D")
    axis.plot(indexes, inertial, label="IMU aligned to SIFT RGB-D")
    axis.set_xlabel("pair index")
    axis.set_ylabel("relative rotation (degrees)")
    axis.legend()
    output.mkdir(parents=True, exist_ok=True)
    destination = output / "aligned_rotation.png"
    figure.savefig(destination)
    plt.close(figure)
    return destination


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Plot a saved visual-inertial alignment table.")
    parser.add_argument("--input", type=Path, required=True, help="aligned_pairs.csv")
    parser.add_argument("--out", type=Path, help="Figure directory (default: beside the table)")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    table = args.input
    if not isinstance(table, Path):
        print("error: invalid arguments", file=sys.stderr)
        return 1
    output = args.out if isinstance(args.out, Path) else table.parent
    written = plot_file(table, output)
    print(f"wrote {written}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
