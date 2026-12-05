"""One metric scale from registered depth at the first camera.

The pose fit stays in visual units. This scale is applied afterwards, once,
to camera-to-world translations and landmarks together. A missing or
dispersed depth sample is recorded and not treated as metres.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from channels.sfm.solver import Feature, Track

SCALE_SOURCE = "first_frame_registered_depth_only"


def sample_depth(depth_m: np.ndarray, pixels: np.ndarray) -> np.ndarray:
    """Sample aligned depth, accepting one measured neighbour and no large fill."""
    result = np.full(len(pixels), np.nan)
    height, width = depth_m.shape
    for index, (column, row) in enumerate(np.rint(np.asarray(pixels)).astype(int)):
        for d_row, d_column in ((0, 0), (-1, 0), (0, -1), (0, 1), (1, 0)):
            x, y = int(column + d_column), int(row + d_row)
            if 0 <= x < width and 0 <= y < height and np.isfinite(depth_m[y, x]):
                result[index] = float(depth_m[y, x])
                break
    return result


def estimate_scale(
    points: dict[int, np.ndarray],
    tracks: list[Track],
    features: list[Feature],
    depth_m: np.ndarray | None,
) -> tuple[float | None, dict[str, Any]]:
    """Median of measured Z over triangulated Z at camera 0.

    The returned coefficient is applied by the caller only when ``usable`` is
    true. Camera 0 is the identity gauge, so its world Z is the camera Z.
    """
    empty: dict[str, Any] = {
        "status": "insufficient_initial_depth",
        "points": 0,
        "source": SCALE_SOURCE,
        "usable": False,
    }
    if depth_m is None or not points:
        return None, empty
    ids = [track_id for track_id in points if 0 in tracks[track_id]]
    if not ids:
        return None, empty
    pixels = np.array([features[0]["pixels"][tracks[track_id][0]] for track_id in ids])
    measured = sample_depth(depth_m, pixels)
    triangulated = np.array([points[track_id] for track_id in ids])
    good = np.isfinite(measured) & (triangulated[:, 2] > 0.01)
    ratios = measured[good] / triangulated[good, 2]
    info: dict[str, Any] = {
        "status": "insufficient_initial_depth",
        "points": int(len(ratios)),
        "source": SCALE_SOURCE,
        "usable": False,
    }
    if len(ratios) < 30:
        return None, info
    scale = float(np.median(ratios))
    if not np.isfinite(scale) or scale <= 0:
        info["status"] = "invalid_scale"
        return None, info
    deviation = float(np.median(np.abs(ratios - scale)) / scale)
    usable = deviation < 0.15
    info.update(
        status="estimated" if usable else "dispersion_too_high",
        scale_m_per_unit=scale,
        relative_median_absolute_deviation=deviation,
        usable=usable,
    )
    return (scale if usable else None), info


def camera_to_world(
    poses: dict[int, np.ndarray], scale: float | None
) -> tuple[list[int], list[np.ndarray]]:
    """Invert world-to-camera poses and apply one scale to the translations."""
    ordered = sorted(poses)
    converted: list[np.ndarray] = []
    for camera in ordered:
        pose = np.linalg.inv(poses[camera])
        if scale is not None:
            pose[:3, 3] *= scale
        converted.append(pose)
    return ordered, converted


def scale_points(
    points: dict[int, np.ndarray], scale: float | None
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(track_ids, xyz)`` in the same order, scaled once when requested."""
    ids = np.array(sorted(points), dtype=np.int64)
    if len(ids) == 0:
        return ids, np.empty((0, 3))
    cloud = np.array([points[int(track_id)] for track_id in ids])
    if scale is not None:
        cloud = cloud * scale
    return ids, cloud
