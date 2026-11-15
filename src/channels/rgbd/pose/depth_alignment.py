"""Reproject D455f depth onto the color camera.

The recording stores ``Depth_0``. Those pixels are not color-camera pixels.
Each valid depth is lifted with the depth intrinsics, moved by
``DEPTH_TO_COLOR``, and written as color-camera Z in millimeters. Closer
points overwrite farther ones. Pixels with no depth stay 0.

``scripts/make_report_figs.py`` calls this same function.
"""

# Numpy indexing of the projected cloud is only partly covered by the stubs.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false

from __future__ import annotations

import numpy as np

from channels.calibration import COLOR, DEPTH, DEPTH_SCALE, DEPTH_TO_COLOR

# Inverse Brown–Conrady coefficients of the color camera, in RealSense order.
COLOR_DISTORTION = np.array(
    [
        -0.05659976601600647,
        0.062003184109926224,
        -0.00023453561880160123,
        0.0005962998257018626,
        -0.019542405381798744,
    ],
    dtype=np.float64,
)


def align_depth_to_color(depth_mm: np.ndarray) -> np.ndarray:
    """Color-camera Z in millimeters, on the color image grid."""
    depth_m = np.asarray(depth_mm, dtype=np.float64) * DEPTH_SCALE
    vs, us = np.nonzero(depth_m > 0.05)
    aligned = np.zeros((COLOR.height, COLOR.width), dtype=np.float64)
    if len(us) == 0:
        return aligned
    z = depth_m[vs, us]
    points = np.column_stack(((us - DEPTH.cx) / DEPTH.fx * z, (vs - DEPTH.cy) / DEPTH.fy * z, z))
    color_points = points @ DEPTH_TO_COLOR[:3, :3].T + DEPTH_TO_COLOR[:3, 3]
    zc = color_points[:, 2]
    keep = zc > 0.05
    color_points = color_points[keep]
    zc = zc[keep]
    x = color_points[:, 0] / zc
    y = color_points[:, 1] / zc
    r2 = x * x + y * y
    k1, k2, p1, p2, k3 = COLOR_DISTORTION
    radial = 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
    x = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    y = y * radial + 2 * p2 * x * y + p1 * (r2 + 2 * y * y)
    ui = np.rint(COLOR.fx * x + COLOR.cx).astype(np.int32)
    vi = np.rint(COLOR.fy * y + COLOR.cy).astype(np.int32)
    inside = (ui >= 0) & (ui < COLOR.width) & (vi >= 0) & (vi < COLOR.height)
    ui, vi, zc = ui[inside], vi[inside], zc[inside]
    order = np.argsort(-zc)
    aligned[vi[order], ui[order]] = zc[order] / DEPTH_SCALE
    return aligned


def depth_meters_on_color(raw_depth: np.ndarray, depth_units: float) -> np.ndarray:
    """Align one unaligned depth image onto the color camera and return meters.

    ``raw_depth`` is the saved mono16 image. ``depth_units`` is meters per
    count. ``align_depth_to_color`` expects millimeters and returns
    millimeters, so the counts are scaled once on the way in and the aligned
    image is scaled once on the way out. The input array is left unchanged.
    """
    units = float(depth_units)
    if not np.isfinite(units) or units <= 0.0:
        raise ValueError("depth_units must be a positive finite number")
    counts = np.asarray(raw_depth, dtype=np.float64)
    millimeters = counts * (units / DEPTH_SCALE)
    return align_depth_to_color(millimeters) * DEPTH_SCALE
