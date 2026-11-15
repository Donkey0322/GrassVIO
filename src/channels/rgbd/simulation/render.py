"""Warp RGB frames and synthesize planar depth images."""

# pyright: reportUnknownMemberType=false

from __future__ import annotations

import cv2
import numpy as np

from channels.geometry import plane_homography, plane_in_camera, relative_transform


def warp_planar(
    image: np.ndarray,
    k: np.ndarray,
    c0: np.ndarray,
    r_wc0: np.ndarray,
    c1: np.ndarray,
    r_wc1: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Warp ``image`` from pose 0 to pose 1 and return (warped, H)."""
    n0, d0 = plane_in_camera(c0, r_wc0)
    r10, t10 = relative_transform(c0, r_wc0, c1, r_wc1)
    homography = plane_homography(k, k, r10, t10, n0, d0)
    height, width = image.shape[:2]
    warped = cv2.warpPerspective(
        image,
        homography,
        (width, height),
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    return warped, homography


def warp_coverage_mask(shape: tuple[int, int], homography: np.ndarray) -> np.ndarray:
    """Return a bool mask of output pixels that sample inside the source image.

    The mask is obtained by warping an all-ones image with nearest-neighbor
    interpolation, so it marks exactly which output pixels draw from valid
    source RGB rather than the constant border.
    """
    height, width = shape
    mask = cv2.warpPerspective(
        np.ones((height, width), dtype=np.uint8),
        homography,
        (width, height),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return mask > 0


def plane_depth_m(
    k: np.ndarray,
    c_w: np.ndarray,
    r_wc: np.ndarray,
    shape: tuple[int, int],
) -> np.ndarray:
    """Render optical-axis ground depth in meters; NaN where invalid.

    For each pixel the ray is ``K^-1 [u, v, 1]^T`` and the depth follows from
    the plane equation: ``Z = -d_c / (n_c^T K^-1 [u, v, 1]^T)``. Pixels whose
    ray is parallel to the plane or points away from it are NaN.
    """
    n_c, d_c = plane_in_camera(c_w, r_wc)
    height, width = shape
    columns, rows = np.meshgrid(np.arange(width), np.arange(height))
    pixels = np.stack([columns, rows, np.ones_like(columns)], axis=0).reshape(3, -1)
    bearings = np.linalg.inv(k) @ pixels.astype(float)
    denominator = n_c @ bearings
    depth = np.full(denominator.shape, np.nan, dtype=np.float32)
    valid = np.abs(denominator) > 1e-12
    with np.errstate(divide="ignore", invalid="ignore"):
        values = -d_c / denominator
    valid &= np.isfinite(values) & (values > 0.0)
    depth[valid] = values[valid].astype(np.float32)
    return depth.reshape(height, width)


def depth_planar(
    k: np.ndarray,
    c_w: np.ndarray,
    r_wc: np.ndarray,
    shape: tuple[int, int],
    depth_scale: float,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Render a mono16 ground depth image in millimeters; zero means invalid.

    With ``valid_mask``, only pixels inside the mask are kept (RGB-supported
    depth). Without it, every pixel whose ray hits the plane is kept
    (geometry-only depth).
    """
    depth_m = plane_depth_m(k, c_w, r_wc, shape)
    if valid_mask is not None:
        depth_m = np.where(valid_mask, depth_m, np.nan)
    raw = np.zeros(shape, dtype=np.float64)
    valid = np.isfinite(depth_m) & (depth_m > 0.0)
    raw[valid] = np.clip(np.round(depth_m[valid] / depth_scale), 0.0, 65535.0)
    return raw.astype(np.uint16)
