"""Registered-depth samples posed by the metric SfM cameras.

Depth measurements are lifted in the color camera and placed with the
image-only poses. Pixels without depth stay empty. The map is not a filled
surface.
"""

# Matplotlib's image helpers are only partly covered by the stubs.
# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from channels.sfm.camera import color_rays

_STEP = 8
_RESOLUTION_M = 0.02


def lift_depth(
    depth_m: np.ndarray,
    camera_to_world_pose: np.ndarray,
    step: int = _STEP,
) -> np.ndarray:
    """Back-project a subsampled depth image into the pose frame."""
    rows, columns = np.mgrid[0 : depth_m.shape[0] : step, 0 : depth_m.shape[1] : step]
    depth = depth_m[rows, columns]
    keep = np.isfinite(depth) & (depth > 0.05) & (depth < 6.0)
    if not np.any(keep):
        return np.empty((0, 3))
    pixels = np.column_stack((columns[keep], rows[keep])).astype(float)
    camera_points = color_rays(pixels) * depth[keep][:, None]
    rotation = camera_to_world_pose[:3, :3]
    center = camera_to_world_pose[:3, 3]
    return camera_points @ rotation.T + center


def coverage(depth_m: np.ndarray, step: int = _STEP) -> dict[str, float | int]:
    """Fraction of subsampled color pixels that have a finite depth."""
    sampled = depth_m[::step, ::step]
    valid = np.isfinite(sampled) & (sampled > 0.05) & (sampled < 6.0)
    return {"sampled_pixels": int(sampled.size), "valid_pixels": int(valid.sum())}


def write_depth_map(
    points: np.ndarray,
    directory: Path,
    *,
    frame_name: str,
    note: str,
    resolution_m: float = _RESOLUTION_M,
) -> dict[str, Any]:
    """Rasterize XY bins. Bins with no sample stay empty and are counted."""
    directory.mkdir(parents=True, exist_ok=True)
    finite = points[np.isfinite(points).all(axis=1)] if len(points) else points
    if len(finite) == 0:
        raise ValueError("depth map has no finite points")
    origin = finite[:, :2].min(axis=0)
    span = np.maximum(finite[:, :2].max(axis=0) - origin, resolution_m)
    shape = np.maximum(np.ceil(span / resolution_m).astype(int) + 1, 1)
    bins = np.floor((finite[:, :2] - origin) / resolution_m).astype(int)
    bins[:, 0] = np.clip(bins[:, 0], 0, shape[0] - 1)
    bins[:, 1] = np.clip(bins[:, 1], 0, shape[1] - 1)
    height = np.full((int(shape[1]), int(shape[0])), np.nan)
    counts = np.zeros(height.shape, dtype=np.int32)
    for point, column, row in zip(finite, bins[:, 0], bins[:, 1], strict=True):
        previous = counts[row, column]
        counts[row, column] = previous + 1
        if previous == 0 or point[2] < height[row, column]:
            height[row, column] = point[2]
    occupied = int(np.count_nonzero(counts))
    payload: dict[str, Any] = {
        "frame": frame_name,
        "note": note,
        "resolution_m": resolution_m,
        "origin_xy_m": origin.tolist(),
        "points": int(len(finite)),
        "occupied_bins": occupied,
        "empty_bins": int(counts.size - occupied),
        "holes_retained": True,
        "filled_surface": False,
    }
    (directory / "registered_map.json").write_text(json.dumps(payload, indent=2) + "\n")
    figure, axis = plt.subplots(figsize=(6.4, 4.8))
    image = axis.imshow(
        height,
        origin="lower",
        cmap="viridis",
        extent=(
            float(origin[0]),
            float(origin[0] + shape[0] * resolution_m),
            float(origin[1]),
            float(origin[1] + shape[1] * resolution_m),
        ),
    )
    axis.set_title("Registered depth")
    axis.set_xlabel("x (m)")
    axis.set_ylabel("y (m)")
    axis.set_aspect("equal")
    figure.colorbar(image, ax=axis, label="z (m)")
    figure.tight_layout()
    figure.savefig(directory / "registered_map.png", dpi=140)
    figure.savefig(directory / "registered_map.pdf")
    plt.close(figure)
    return payload
