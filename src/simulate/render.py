"""Warp RGB frames and synthesize planar depth images."""

# pyright: reportUnknownMemberType=false

from __future__ import annotations

import cv2
import numpy as np

from .transform import plane_homography, plane_in_camera, relative_transform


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


def depth_planar(
    k: np.ndarray,
    c_w: np.ndarray,
    r_wc: np.ndarray,
    shape: tuple[int, int],
    depth_scale: float,
) -> np.ndarray:
    """Render a mono16 depth image of the ground plane seen from a camera pose."""
    n_c, d_c = plane_in_camera(c_w, r_wc)
    height, width = shape
    columns, rows = np.meshgrid(np.arange(width), np.arange(height))
    pixels = np.stack([columns, rows, np.ones_like(columns)], axis=0).reshape(3, -1)
    bearings = np.linalg.inv(k) @ pixels.astype(float)
    denominator = n_c @ bearings
    depths = np.zeros(denominator.shape, dtype=float)
    valid = np.abs(denominator) > 1e-12
    depths[valid] = -d_c / denominator[valid]
    depths[depths <= 0.0] = 0.0
    raw = np.clip(np.round(depths / depth_scale), 0.0, 65535.0)
    return raw.reshape(height, width).astype(np.uint16)
