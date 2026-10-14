"""BFM: Bessel–Fourier moment magnitudes of the patch around each corner.

The magnitude stays the same when that patch rotates in the image plane.
The phase, which would say how far it turned, is not used for pairing.
"""

from __future__ import annotations

from typing import cast

import cv2
import numpy as np

from ..descriptor_pair import pair_descriptors
from ..interface import FeatureMethod
from ..types import Keypoint, MatchResult
from .moments import magnitudes

# BFM describes a patch but does not find points. Corners come from Shi-Tomasi,
# same neighborhood size as HOG, and pairs are mutual nearest neighbors under L2.
_PATCH = 32
_HALF = _PATCH // 2
_MAX_CORNERS = 500


class Bfm(FeatureMethod):
    """Match corners by |B_nm| up to ``order``.

    ``order`` is the truncation: how many Bessel zeros and how many angular
    frequencies are kept. A small order ignores fine detail inside the patch.
    A large order keeps it, and tells similar patches apart more easily.
    """

    def __init__(self, order: int = 5) -> None:
        if order < 1:
            raise ValueError("order must be a positive integer")
        self.order = order

    @property
    def name(self) -> str:
        return "bfm"

    def match(self, gray_a: np.ndarray, gray_b: np.ndarray) -> MatchResult:
        points_a, desc_a = _describe(gray_a, self.order)
        points_b, desc_b = _describe(gray_b, self.order)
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


def _describe(gray: np.ndarray, order: int) -> tuple[list[Keypoint], np.ndarray | None]:
    """Return the kept corners and one magnitude vector per corner."""
    points: list[Keypoint] = []
    rows: list[np.ndarray[tuple[int], np.dtype[np.float32]]] = []
    for point in _corners(gray):
        x, y = int(round(point["x"])), int(round(point["y"]))
        patch = gray[y - _HALF : y + _HALF, x - _HALF : x + _HALF]
        descriptor = magnitudes(patch, order)
        if _flat(descriptor):
            continue
        points.append(point)
        rows.append(descriptor)
    if not rows:
        return points, None
    described = np.empty((len(rows), rows[0].shape[0]), dtype=np.float32)
    for index, row in enumerate(rows):
        described[index] = row
    return points, described


def _flat(descriptor: np.ndarray[tuple[int], np.dtype[np.float32]]) -> bool:
    total = 0.0
    for value in descriptor:
        sample = float(value)
        total += sample * sample
    return total == 0.0
