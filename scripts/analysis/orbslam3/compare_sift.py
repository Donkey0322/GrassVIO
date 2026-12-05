"""Reproduce the saved SIFT RGB-D and final ORB-SLAM3 GrassVIO world overlays."""

# NumPy and SciPy expose partially typed linear-algebra members.
# pyright: reportUnknownMemberType=false

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from bisect import bisect_left
from decimal import Decimal
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation

from extract.repo import repo_root
from scripts.analysis.orbslam3.report import load_samples
from scripts.plot.trajectory_frames import (
    WORLD_COLUMNS,
    RigidTransform,
    consecutive_chunks,
    invariants,
)

RECORDINGS = {
    "20261119_073137": ("sift_rgbd", None),
    "20261106_085224": ("unfiltered", (95, 209)),
}


def compare(
    root: Path,
    recording: str,
    output: Path,
    *,
    sift_dir: Path | None = None,
    run_dir: Path | None = None,
    export_dir: Path | None = None,
) -> dict[str, Any]:
    method, wind = RECORDINGS[recording]
    sift_dir = sift_dir or root / "out/presentation/world_frame" / recording
    run_dir = run_dir or root / "out/analysis/orbslam3" / recording / "rgbd-v1"
    export_dir = export_dir or root / "out/orbslam3/inputs/rectified" / recording
    frame_path = sift_dir / "world_frame.json"
    sift_path = sift_dir / "trajectory_grassvio_world.csv"
    run_manifest = run_dir / "run_manifest.json"
    export_manifest = export_dir / "export_manifest.json"
    mapping = export_dir / "frame_mapping.csv"
    tracker = run_dir / "tracker.csv"
    final = run_dir / "CameraTrajectory.txt"
    info = json.loads(frame_path.read_text())
    if info["format"] != "grassvio-world-frame-v1" or info["recording"] != recording:
        raise ValueError(f"{frame_path}: expected GrassVIO world metadata for {recording}")
    ref = info["reference"]
    anchor = (int(ref["frame"]), int(ref["timestamp_ns"]))
    ground = RigidTransform(
        np.array(info["rotation_world_from_camera"]),
        np.array(info["translation_world_from_camera_m"]),
    )
    sift: dict[tuple[int, int], np.ndarray] = {}
    with sift_path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["source"] != method:
                continue
            key = int(row["frame"]), int(row["timestamp_ns"])
            if key in sift:
                raise ValueError(f"{sift_path}: duplicate SIFT frame/timestamp {key}")
            sift[key] = np.array([float(row[k]) for k in WORLD_COLUMNS])
    if anchor not in sift or not np.allclose(sift[anchor], ground.translation, atol=1e-8, rtol=0):
        raise ValueError(f"{sift_path}: missing or inconsistent SIFT anchor {anchor}")

    if json.loads(run_manifest.read_text())["status"] != "complete":
        raise ValueError(f"{run_manifest}: ORB-SLAM3 run did not complete")
    origin = int(json.loads(export_manifest.read_text())["time_origin_ns"])
    samples = {s.stamp: s for s in load_samples(mapping, tracker) if s.index is not None}
    stamps = sorted(samples)
    poses: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
    for line in final.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        seconds, *values = line.split()
        stamp = int(Decimal(seconds) * 10**9) + origin
        i = bisect_left(stamps, stamp)
        near = min(stamps[max(0, i - 1) : i + 1], key=lambda s: abs(s - stamp))
        sample = samples[near]
        key = sample.frame, near
        pose = np.array([float(x) for x in values])
        if (
            abs(near - stamp) > 1000
            or key in poses
            or sample.position is None
            or pose.shape != (7,)
            or not np.isfinite(pose).all()
            or abs(np.linalg.norm(pose[3:]) - 1) > 1e-6
        ):
            raise ValueError(f"{final}: invalid or unsupported timestamp/pose {seconds}")
        poses[key] = (pose[:3], Rotation.from_quat(pose[3:]).as_matrix())
    keys = sorted(sift.keys() & poses.keys())
    if len(keys) < 2 or keys[0] != anchor:
        raise ValueError("the shared support must start at the saved physical anchor")
    if len({samples[stamp].map_key for _, stamp in keys}) != 1:
        raise ValueError("the shared support spans multiple ORB-SLAM3 map generations")
    center, attitude = poses[anchor]
    rotation = ground.rotation @ attitude.T
    map_to_world = RigidTransform(rotation, ground.translation - rotation @ center)
    orb_native = {key: poses[key][0] for key in keys}
    orb = {key: map_to_world.apply(point) for key, point in orb_native.items()}
    sift_common = {key: sift[key] for key in keys}
    validate = invariants({"orbslam3": orb_native}, {"orbslam3": orb})
    sift_points, orb_points = (np.vstack(list(series.values())) for series in (sift_common, orb))
    distance = np.linalg.norm(sift_points - orb_points, axis=1)
    frames = np.array([frame for frame, _ in keys])
    output.mkdir(parents=True, exist_ok=True)
    write_points(output / "sift_world.csv", "sift_rgbd", sift_common)
    write_points(output / "orbslam3_world.csv", "orbslam3_rgbd_final", orb)
    with (output / "trajectory.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("source", "frame", "timestamp_ns", *WORLD_COLUMNS))
        for source, points in (("sift_rgbd", sift_common), ("orbslam3_rgbd_final", orb)):
            writer.writerows((source, *key, *point) for key, point in points.items())
    info.update(
        source_sift_method=method,
        source_sift_frame_range=[min(sift)[0], max(sift)[0]],
        common_frames=len(keys),
        frame_range=[int(frames[0]), int(frames[-1])],
        world_from_orb_map=map_to_world.metadata(),
        match_timestamp_tolerance_ns=1000,
        scale=1.0,
        common_support=invariants(
            {"sift": sift_common, "orbslam3": orb}, {"sift": sift_common, "orbslam3": orb}
        ),
        orb_rigid_validation=validate,
        median_method_separation_m=float(np.median(distance)),
        final_method_separation_m=float(distance[-1]),
        method_rmse_m=float(np.sqrt(np.mean(distance**2))),
        inputs={
            str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (frame_path, sift_path, final, tracker, mapping, run_manifest, export_manifest)
        },
    )
    if wind is not None:
        mask = (frames >= wind[0]) & (frames <= wind[1])
        info["wind"] = {
            "frame_range": list(wind),
            "common_frames": int(mask.sum()),
            "median_method_separation_m": float(np.median(distance[mask])),
        }
    (output / "world_frame.json").write_text(json.dumps(info, indent=2) + "\n")
    draw(output / "sift_vs_orbslam3.png", recording, frames, sift_points, orb_points, wind)
    return info


def write_points(path: Path, source: str, points: dict[tuple[int, int], np.ndarray]) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("source", "frame", "timestamp_ns", *WORLD_COLUMNS))
        writer.writerows((source, *key, *point) for key, point in points.items())


def draw(
    output: Path,
    recording: str,
    frames: np.ndarray,
    sift: np.ndarray,
    orb: np.ndarray,
    wind: tuple[int, int] | None,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 5.15), layout="constrained")
    for axis, vertical, title in zip(
        axes, (1, 2), ("Top view (XY)", "Side view (XZ)"), strict=True
    ):
        for points, label, color, style in (
            (sift, "SIFT RGB-D VO", "#2353a0", "-"),
            (orb, "ORB-SLAM3 RGB-D (final)", "#d36a11", "--"),
        ):
            for i, indices in enumerate(consecutive_chunks(frames)):
                axis.plot(
                    points[indices, 0],
                    points[indices, vertical],
                    color=color,
                    ls=style,
                    lw=1.9,
                    label=label if i == 0 else None,
                )
            if wind:
                for indices in consecutive_chunks(
                    frames, (frames >= wind[0]) & (frames <= wind[1])
                ):
                    axis.plot(
                        points[indices, 0],
                        points[indices, vertical],
                        color=color,
                        ls=style,
                        lw=3.6,
                        alpha=0.45,
                    )
            axis.scatter(points[-1, 0], points[-1, vertical], marker="x", color=color, zorder=5)
        axis.scatter(
            sift[0, 0],
            sift[0, vertical],
            color="#17212b",
            s=25,
            zorder=6,
            label=f"Shared start (f{frames[0]})",
        )
        axis.set(title=title, xlabel="World X (m)", ylabel=f"World {'XYZ'[vertical]} (m)")
        axis.set_aspect("equal", adjustable="box")
        axis.grid(color="#e4e8ed", linewidth=0.65)
    axes[0].legend(loc="best", fontsize=8.5)
    detail = f" · wind f{wind[0]}–{wind[1]}" if wind else ""
    fig.suptitle(
        f"{recording} · GrassVIO world frame\nShared frames f{frames[0]}–{frames[-1]}{detail}"
    )
    fig.savefig(output, dpi=160, facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recording", choices=RECORDINGS, action="append")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    root = repo_root()
    output = args.out or root / "out/presentation/orbslam3_sift_overlap"
    for recording in args.recording or RECORDINGS:
        info = compare(root, recording, output / recording)
        print(recording, info["frame_range"], info["method_rmse_m"], info.get("wind"))


if __name__ == "__main__":
    main()
