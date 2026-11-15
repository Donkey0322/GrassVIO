# Third-party stubs type OpenCV, NumPy, Matplotlib, or SciPy values as Unknown.
# pyright: reportUnknownMemberType=false
"""Sample depth and lift pixels to the color camera frame."""

from __future__ import annotations

import numpy as np

DEPTH_UNIT_M = 0.001
MIN_DEPTH_M = 0.05


def bilinear_depth(depth_m: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Depth at sub-pixel points. NaN unless all four neighbours have depth."""
    height, width = depth_m.shape
    x, y = points[:, 0], points[:, 1]
    ix, iy = np.floor(x).astype(int), np.floor(y).astype(int)
    z = np.full(len(points), np.nan)
    inside = np.flatnonzero((ix >= 0) & (iy >= 0) & (ix + 1 < width) & (iy + 1 < height))
    xx, yy = ix[inside], iy[inside]
    a, b = x[inside] - xx, y[inside] - yy
    z00, z10 = depth_m[yy, xx], depth_m[yy, xx + 1]
    z01, z11 = depth_m[yy + 1, xx], depth_m[yy + 1, xx + 1]
    valid = (z00 > 0) & (z10 > 0) & (z01 > 0) & (z11 > 0)
    blended = (1 - a) * (1 - b) * z00 + a * (1 - b) * z10 + (1 - a) * b * z01 + a * b * z11
    z[inside[valid]] = blended[valid]
    return z


def backproject(points: np.ndarray, z: np.ndarray, camera_matrix: np.ndarray) -> np.ndarray:
    rays = np.linalg.solve(camera_matrix, np.column_stack([points, np.ones(len(points))]).T).T
    return rays * z[:, None]
