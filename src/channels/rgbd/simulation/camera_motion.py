"""Generate camera motions from real frames, in the simulation batch layout.

The imported batches apply one combined motion (rotation about all three camera axes
plus translation). That cannot say which axis is hardest. This tool applies one
axis at a time, at three sizes, to evenly spaced real frames. Each output folder
is a simulation batch that ``python -m channels.rgbd.method.evaluate`` scores unchanged.

Rotations use the camera axes of ``simulator.md``: roll is about camera x, pitch
about camera y, and yaw about camera z, the optical axis. The camera starts
looking straight down, so yaw spins the picture in its own plane. Translations are
world X and Y (parallel to the ground) and world Z (height).
"""

# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false

from __future__ import annotations

import argparse
import csv
import json
import shlex
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from channels.calibration import COLOR, DEPTH, DEPTH_SCALE
from channels.geometry import camera_pose_world, relative_transform
from channels.rgbd.simulation.files import filename, write_image, write_timestamps
from channels.rgbd.simulation.photometric import PhotometricPerturbation
from channels.rgbd.simulation.photometric import add_arguments as add_photometric_arguments
from channels.rgbd.simulation.photometric import apply as apply_photometric
from channels.rgbd.simulation.render import depth_planar, warp_planar
from channels.rgbd.simulation.sequences import perturbed_pose, scale_intrinsics

ROTATION_LEVELS_DEG = (5.0, 10.0, 20.0)
TRANSLATION_LEVELS_M = (0.05, 0.1, 0.2)


@dataclass(frozen=True)
class AxisMotion:
    """One commanded motion on a single axis."""

    axis: str
    level: float
    xyz: tuple[float, float, float]
    rpy: tuple[float, float, float]

    @property
    def name(self) -> str:
        if self.axis == "combined":
            return "combined"
        unit = "deg" if self.axis in ("roll", "pitch", "yaw") else "m"
        return f"{self.axis}_{self.level:g}{unit}"


def axis_motions() -> list[AxisMotion]:
    """Roll, pitch, yaw, then X, Y, Z translation, each at three sizes."""
    motions: list[AxisMotion] = []
    for axis, index in (("roll", 0), ("pitch", 1), ("yaw", 2)):
        for level in ROTATION_LEVELS_DEG:
            rpy = [0.0, 0.0, 0.0]
            rpy[index] = level
            motions.append(AxisMotion(axis, level, (0.0, 0.0, 0.0), (rpy[0], rpy[1], rpy[2])))
    for axis, index in (("x", 0), ("y", 1), ("z", 2)):
        for level in TRANSLATION_LEVELS_M:
            xyz = [0.0, 0.0, 0.0]
            xyz[index] = level
            motions.append(AxisMotion(axis, level, (xyz[0], xyz[1], xyz[2]), (0.0, 0.0, 0.0)))
    return motions


def combined_motion() -> AxisMotion:
    """The combined motion shared by every imported batch (the ``python -m scripts.analysis.rgbd.simulate_motion`` defaults)."""  # noqa: E501
    return AxisMotion("combined", 0.0, (0.05, 0.03, 0.10), (5.0, 10.0, 20.0))


def pick_frames(count: int, available: int) -> list[int]:
    """``count`` evenly spaced indices from ``available`` frames, no repeats."""
    if count <= 0:
        raise ValueError("count must be > 0")
    if available <= 0:
        raise ValueError("no frames to pick from")
    if count >= available:
        return list(range(available))
    positions = np.linspace(0, available - 1, count)
    return sorted({int(round(float(value))) for value in positions})


def _read_rows(dataset: Path) -> list[dict[str, str]]:
    table = dataset / "rgb_timestamps.csv"
    if not table.is_file():
        raise FileNotFoundError(f"missing RGB table: {table}")
    with table.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_batch(
    dataset: Path,
    out: Path,
    frames: list[int],
    motion: AxisMotion,
    height_m: float,
    source_name: str,
    photometric: PhotometricPerturbation | None = None,
) -> int:
    """Write one simulation batch: interleaved source and simulated frames."""
    settings = photometric or PhotometricPerturbation()
    rows = _read_rows(dataset)
    rgb_dir = out / "rgb"
    depth_dir = out / "depth"
    geometry_dir = out / "geometry_depth"
    mask_dir = out / "valid_mask"
    for folder in (rgb_dir, depth_dir, geometry_dir, mask_dir):
        folder.mkdir(parents=True, exist_ok=True)
    total = 2 * len(frames)
    digits = max(6, len(str(total - 1)))
    c0, r_wc0 = camera_pose_world((0.0, 0.0, height_m), (0.0, 0.0, 0.0))
    c1, r_wc1 = perturbed_pose(c0, r_wc0, motion.xyz, motion.rpy)
    r10, t10 = relative_transform(c0, r_wc0, c1, r_wc1)
    ground_truth: list[dict[str, object]] = []
    for order, frame in enumerate(frames):
        by_index = {int(row["index"]): row for row in rows}
        if frame not in by_index:
            raise ValueError(f"frame {frame} is not in {dataset / 'rgb_timestamps.csv'}")
        source = cv2.imread(str(dataset / "rgb" / by_index[frame]["filename"]), cv2.IMREAD_COLOR)
        if source is None:
            raise FileNotFoundError(f"could not read frame {frame} under {dataset / 'rgb'}")
        color_k = scale_intrinsics(COLOR, source.shape[:2])
        depth_k = scale_intrinsics(DEPTH, source.shape[:2])
        source_index = 2 * order
        sim_index = source_index + 1
        warped, homography = warp_planar(source, color_k, c0, r_wc0, c1, r_wc1)
        shape = source.shape[:2]
        full = np.full(shape, 255, dtype=np.uint8)
        # 255 where the warp has source pixels, 0 in the holes the rotation opens.
        warped_mask = cv2.warpPerspective(
            full, homography, (shape[1], shape[0]), flags=cv2.INTER_NEAREST, borderValue=0
        )
        warped = apply_photometric(warped, settings, warped_mask > 0)
        write_image(rgb_dir / filename(source_index, digits), source)
        write_image(rgb_dir / filename(sim_index, digits), warped)
        for index, mask, c_w, r_wc in (
            (source_index, full, c0, r_wc0),
            (sim_index, warped_mask, c1, r_wc1),
        ):
            geometry = depth_planar(depth_k, c_w, r_wc, shape, DEPTH_SCALE)
            write_image(mask_dir / filename(index, digits), mask)
            write_image(geometry_dir / filename(index, digits), geometry)
            write_image(
                depth_dir / filename(index, digits),
                np.where(mask > 0, geometry, 0).astype(np.uint16),
            )
        ground_truth.append(
            {
                "index": source_index,
                "source": True,
                "motion_xyz": [0.0, 0.0, 0.0],
                "motion_rpy": [0.0, 0.0, 0.0],
                "c_w": c0.ravel().tolist(),
                "r_wc": r_wc0.ravel().tolist(),
                "r10": np.eye(3).ravel().tolist(),
                "t10": [0.0, 0.0, 0.0],
                "homography": np.eye(3).ravel().tolist(),
                "source_dataset": source_name,
                "source_frame": frame,
                "photometric": None,
            }
        )
        ground_truth.append(
            {
                "index": sim_index,
                "source": False,
                "motion_xyz": list(motion.xyz),
                "motion_rpy": list(motion.rpy),
                "c_w": c1.ravel().tolist(),
                "r_wc": r_wc1.ravel().tolist(),
                "r10": r10.ravel().tolist(),
                "t10": t10.ravel().tolist(),
                "homography": homography.ravel().tolist(),
                "source_dataset": source_name,
                "source_frame": frame,
                "photometric": settings.as_dict(),
            }
        )
    write_timestamps(out / "rgb_timestamps.csv", total, digits)
    write_timestamps(out / "depth_timestamps.csv", total, digits)
    (out / "simulation_ground_truth.json").write_text(json.dumps(ground_truth, indent=2) + "\n")
    return len(frames)


def main(argv: list[str] | None = None) -> int:
    arguments = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(
        description="Generate one-axis planar motion batches from real frames."
    )
    parser.add_argument(
        "dataset", type=Path, help="Extracted recording directory, e.g. out/extract/<bag>"
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Folder for one batch per motion, e.g. out/simulation/<name>",
    )
    parser.add_argument("--count", type=int, default=20, help="Evenly spaced source frames")
    parser.add_argument("--height", type=float, default=1.0, help="Camera height in meters")
    add_photometric_arguments(parser)
    parser.add_argument(
        "--combined",
        action="store_true",
        help="Write the single combined motion instead of the one-axis sweep. "
        "A large --count uses every real frame.",
    )
    namespace = parser.parse_args(arguments)
    dataset = namespace.dataset
    out = namespace.out
    count = namespace.count
    height = namespace.height
    combined = namespace.combined
    if not isinstance(dataset, Path) or not isinstance(out, Path):
        raise ValueError("invalid arguments")
    if not isinstance(count, int) or not isinstance(height, float):
        raise ValueError("invalid arguments")
    if not isinstance(combined, bool):
        raise ValueError("invalid arguments")
    photometric = PhotometricPerturbation(
        gain=float(namespace.intensity_gain),
        offset=float(namespace.intensity_offset),
        gamma=float(namespace.gamma),
        shadow_gain=float(namespace.shadow_gain),
        shadow_center=(float(namespace.shadow_center[0]), float(namespace.shadow_center[1])),
        shadow_radius=(float(namespace.shadow_radius[0]), float(namespace.shadow_radius[1])),
        shadow_softness=float(namespace.shadow_softness),
        shadow_drift=(float(namespace.shadow_drift[0]), float(namespace.shadow_drift[1])),
    )
    rows = _read_rows(dataset)
    frames = pick_frames(count, len(rows))
    motions = [combined_motion()] if combined else axis_motions()
    for motion in motions:
        write_batch(
            dataset,
            out / motion.name,
            frames,
            motion,
            height,
            dataset.name,
            photometric=photometric,
        )
        print(f"wrote {motion.name}: {len(frames)} source frames", file=sys.stderr)
    record = {
        "command": shlex.join(
            ["python3", "-m", "channels.rgbd.simulation.camera_motion", *arguments]
        ),
        "dataset": str(dataset),
        "source_frames": frames,
        "height_m": height,
        "photometric": photometric.as_dict(),
        "motions": [
            {"name": m.name, "axis": m.axis, "level": m.level, "xyz": m.xyz, "rpy": m.rpy}
            for m in motions
        ],
    }
    (out / "sweep.json").write_text(json.dumps(record, indent=2) + "\n")
    print(f"{len(motions)} batches under {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
