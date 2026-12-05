"""Stage a world-frame export from saved odometry or f1-aligned comparison poses."""

# NumPy's norm declaration is partially typed.
# pyright: reportUnknownMemberType=false

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from extract.frames import read_frames
from scripts.analysis.trajectory_world import (
    REFERENCE_POSES,
    export_odometry,
    export_table,
    read_reference_poses,
    source_frame,
)
from scripts.plot.trajectory import aligned_overview

ALIGNED_REFERENCE = Path("internal/aligned_centers_reference_camera.csv")


def stage_odometry(folder: Path, dataset: Path, output: Path) -> None:
    old = folder / REFERENCE_POSES
    if not old.is_file():
        old = folder / "trajectory.csv"
    nodes = read_reference_poses(folder)
    internal = output / REFERENCE_POSES
    internal.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(old, internal)
    bridges = tuple(b.index != a.index + 1 for a, b in zip(nodes, nodes[1:], strict=False))
    export_odometry(dataset, output, nodes, bridges, f"{dataset.name} · RGB-D odometry")


def stage_aligned(folder: Path, dataset: Path, output: Path) -> None:
    import csv

    legacy = folder / ALIGNED_REFERENCE
    if not legacy.is_file():
        legacy = folder / "aligned_centers.csv"
    with legacy.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    origins = {int(row["coordinate_frame"]) for row in rows}
    if len(origins) != 1:
        raise ValueError(f"{legacy}: expected one shared physical camera")
    frame = origins.pop()
    stamps = {
        item.index: item.global_timestamp_ns for item in read_frames(dataset / "rgb_timestamps.csv")
    }
    for row in rows:
        if stamps.get(int(row["frame"])) != int(row["timestamp_ns"]):
            raise ValueError(f"{legacy}: camera timestamps differ from the recording")
    anchor_rows = [row for row in rows if int(row["frame"]) == frame]
    if {r["source"] for r in anchor_rows} != {"rgbd", "imu"} or any(
        np.linalg.norm([float(row[f"{axis}_m"]) for axis in "xyz"]) > 1e-8 for row in anchor_rows
    ):
        raise ValueError(f"{legacy}: paths lack the same physical origin f{frame}")
    transform, meta = source_frame(dataset, {frame: (stamps[frame], np.zeros(3), np.eye(3))})
    internal = output / ALIGNED_REFERENCE
    internal.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(legacy, internal)
    meta["validation"] = export_table(internal, output / "aligned_centers.csv", transform, meta)
    meta["source_trajectory"] = ALIGNED_REFERENCE.as_posix()
    (output / "world_frame.json").write_text(json.dumps(meta, indent=2) + "\n")
    aligned_overview(output, output, require_world=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("odometry", "aligned"))
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.resolve() == args.input.resolve():
        parser.error("--out must be separate for verification before promotion")
    method = stage_odometry if args.kind == "odometry" else stage_aligned
    method(args.input, args.dataset, args.out)


if __name__ == "__main__":
    main()
