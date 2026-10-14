"""HOG: a description of which way the edges point inside a small patch."""

from __future__ import annotations

from typing import cast

import cv2
import numpy as np

from ..descriptor_pair import pair_descriptors
from ..interface import FeatureMethod
from ..types import Keypoint, MatchResult

# HOG describes a patch but does not find points: corners come from
# Shi-Tomasi, each described by the gradient-orientation histogram of the
# patch around it, and paired by mutual nearest neighbor like the other
# methods. Needs opencv-python-headless<5: HOGDescriptor was removed in 5.x.
_PATCH = 32
_HALF = _PATCH // 2
_MAX_CORNERS = 500


class Hog(FeatureMethod):
    @property
    def name(self) -> str:
        return "hog"

    def match(self, gray_a: np.ndarray, gray_b: np.ndarray) -> MatchResult:
        points_a, desc_a = _describe(gray_a)
        points_b, desc_b = _describe(gray_b)
        matches = pair_descriptors(points_a, desc_a, points_b, desc_b, cv2.NORM_L2)
        return {"points_a": points_a, "points_b": points_b, "matches": matches}


def _corners(gray: np.ndarray) -> list[Keypoint]:
    """Shi-Tomasi corners, kept only where a full patch fits around them."""
    found = cast(
        np.ndarray | None,
        cv2.goodFeaturesToTrack(gray, _MAX_CORNERS, 0.01, 10),
    )
    points: list[Keypoint] = []
    if found is None:
        return points
    height, width = gray.shape[:2]
    for x, y in found.reshape(-1, 2):
        x, y = float(x), float(y)
        if _HALF <= x < width - _HALF and _HALF <= y < height - _HALF:
            points.append({"x": x, "y": y})
    return points


def _describe(gray: np.ndarray) -> tuple[list[Keypoint], np.ndarray | None]:
    """Return the kept corners and one HOG vector per corner."""
    points = _corners(gray)
    if not points:
        return points, None
    hog = cv2.HOGDescriptor((_PATCH, _PATCH), (16, 16), (8, 8), (8, 8), 9)
    rows: list[np.ndarray[tuple[int], np.dtype[np.float32]]] = []
    for point in points:
        x, y = int(round(point["x"])), int(round(point["y"]))
        patch = gray[y - _HALF : y + _HALF, x - _HALF : x + _HALF]
        descriptor = cast(np.ndarray, hog.compute(patch))
        rows.append(descriptor.ravel().astype(np.float32))
    described = np.empty((len(rows), rows[0].shape[0]), dtype=np.float32)
    for index, row in enumerate(rows):
        described[index] = row
    return points, described
