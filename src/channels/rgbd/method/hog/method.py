"""HOG: a description of which way the edges point inside a small patch."""

from __future__ import annotations

from typing import cast

import cv2
import numpy as np

from channels.rgbd.method.descriptor_pair import pair_descriptors
from channels.rgbd.method.interface import FeatureMethod
from channels.rgbd.method.patches import HALF, PATCH, corners, window
from channels.rgbd.method.types import Keypoint, MatchResult

# HOG describes a patch but does not find points: corners come from
# Shi-Tomasi, each described by the gradient-orientation histogram of the
# patch around it, and paired by mutual nearest neighbor like the other
# methods. Needs opencv-python-headless<5: HOGDescriptor was removed in 5.x.


class Hog(FeatureMethod):
    @property
    def name(self) -> str:
        return "hog"

    def match(self, gray_a: np.ndarray, gray_b: np.ndarray) -> MatchResult:
        points_a, desc_a = _describe(gray_a)
        points_b, desc_b = _describe(gray_b)
        matches = pair_descriptors(points_a, desc_a, points_b, desc_b, cv2.NORM_L2)
        return {"points_a": points_a, "points_b": points_b, "matches": matches}


def _describe(gray: np.ndarray) -> tuple[list[Keypoint], np.ndarray | None]:
    """Return the kept corners and one HOG vector per corner."""
    points = corners(gray)
    if not points:
        return points, None
    hog = cv2.HOGDescriptor((PATCH, PATCH), (16, 16), (8, 8), (8, 8), 9)
    rows: list[np.ndarray[tuple[int], np.dtype[np.float32]]] = []
    for point in points:
        patch = window(gray, point["x"], point["y"], HALF)
        descriptor = cast(np.ndarray, hog.compute(patch))
        rows.append(descriptor.ravel().astype(np.float32))
    described = np.empty((len(rows), rows[0].shape[0]), dtype=np.float32)
    for index, row in enumerate(rows):
        described[index] = row
    return points, described
