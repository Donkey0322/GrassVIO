"""Color-camera rays and temporally supported SIFT sites.

Ray undistortion follows ``recording_camera.rays`` in ``hvsr-uw/grassvio-tools``
at ``060ba9e56c0a0b40c3110431a84036e1846895eb``, using the GrassVIO D455f color
intrinsics. Feature support follows ``relocalization.filtered_sequence_features``.
"""

# SIFT and matcher results are only partly covered by the OpenCV stubs.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false, reportArgumentType=false
# pyright: reportCallIssue=false, reportAttributeAccessIssue=false

from __future__ import annotations

import cv2
import numpy as np

from channels.calibration import COLOR
from channels.rgbd.pose.depth_alignment import COLOR_DISTORTION
from channels.sfm.flow import temporal_filter, track_window


def color_rays(pixels: np.ndarray) -> np.ndarray:
    """Undistort color pixels to rays ``(x, y, 1)`` in the color camera."""
    points = np.asarray(pixels, dtype=float).reshape(-1, 2)
    original = (points - np.array([COLOR.cx, COLOR.cy])) / np.array([COLOR.fx, COLOR.fy])
    xy = original.copy()
    k1, k2, p1, p2, k3 = (float(value) for value in COLOR_DISTORTION)
    if COLOR_DISTORTION.any():
        for _iteration in range(10):
            x, y = xy.T
            radius2 = x * x + y * y
            radial = 1 + ((k3 * radius2 + k2) * radius2 + k1) * radius2
            distorted_x, distorted_y = x * radial, y * radial
            tangent = np.column_stack(
                (
                    2 * p1 * distorted_x * distorted_y
                    + p2 * (radius2 + 2 * distorted_x * distorted_x),
                    2 * p2 * distorted_x * distorted_y
                    + p1 * (radius2 + 2 * distorted_y * distorted_y),
                )
            )
            xy = (original - tangent) / radial[:, None]
    return np.column_stack((xy, np.ones(len(xy))))


def normalized_xy(pixels: np.ndarray) -> np.ndarray:
    """Return the undistorted ``x, y`` of each pixel, with the ray z dropped."""
    if len(pixels) == 0:
        return np.empty((0, 2))
    return color_rays(pixels)[:, :2]


def filtered_sequence_features(grays: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Keep SIFT sites that survive tracking across ``grays``.

    The returned pixels and descriptors correspond. An empty window returns
    empty arrays.
    """
    if not grays:
        raise ValueError("feature support needs at least one gray image")
    keys, descriptors = cv2.SIFT_create(nfeatures=3000).detectAndCompute(grays[0], None)
    if descriptors is None or not keys:
        return np.empty((0, 2)), np.empty((0, 128), np.float32)
    points = np.float32([key.pt for key in keys])
    _history, _detected, identities = track_window(grays, initial_points=points, return_ids=True)
    history = _history
    keep, _scores = temporal_filter(history, residual_threshold_px=1.5)
    chosen = identities[keep]
    pixels = points[chosen].reshape(-1, 2)
    described = descriptors[chosen] if len(chosen) else np.empty((0, 128), np.float32)
    return pixels, described


def reciprocal_indices(left: np.ndarray | None, right: np.ndarray | None) -> list[tuple[int, int]]:
    """Lowe-ratio matches that also agree in the reverse direction."""
    if left is None or right is None or min(len(left), len(right)) < 2:
        return []
    matcher = cv2.BFMatcher()
    reverse = {match.queryIdx: match.trainIdx for match in matcher.match(right, left)}
    return [
        (pair[0].queryIdx, pair[0].trainIdx)
        for pair in matcher.knnMatch(left, right, k=2)
        if len(pair) == 2
        and pair[0].distance < 0.75 * pair[1].distance
        and reverse.get(pair[0].trainIdx) == pair[0].queryIdx
    ]
