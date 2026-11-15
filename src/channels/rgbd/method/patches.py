"""Shi-Tomasi corners with a patch that fits inside the image."""

from __future__ import annotations

from typing import cast

import cv2
import numpy as np

from channels.rgbd.method.types import Keypoint

PATCH = 32
HALF = PATCH // 2
MAX_CORNERS = 500


def corners(gray: np.ndarray, patch: int = PATCH, max_corners: int = MAX_CORNERS) -> list[Keypoint]:
    """Corners kept only where a full ``patch``-sized window fits around them."""
    half = patch // 2
    found = cast(
        np.ndarray | None,
        cv2.goodFeaturesToTrack(gray, max_corners, 0.01, 10),
    )
    points: list[Keypoint] = []
    if found is None:
        return points
    height, width = gray.shape[:2]
    for x, y in found.reshape(-1, 2):
        x, y = float(x), float(y)
        if half <= x < width - half and half <= y < height - half:
            points.append({"x": x, "y": y})
    return points


def window(gray: np.ndarray, x: float, y: float, half: int = HALF) -> np.ndarray:
    """Integer patch centered on ``(x, y)``."""
    col = int(round(x))
    row = int(round(y))
    return gray[row - half : row + half, col - half : col + half]
