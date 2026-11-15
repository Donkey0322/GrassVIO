"""Shared detect-and-match path for OpenCV feature methods."""

# OpenCV's stubs do not cover ORB_create, SIFT_create, or detectAndCompute.
# Callers receive MatchResult, not OpenCV objects.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false, reportAttributeAccessIssue=false

from __future__ import annotations

from typing import Protocol, cast

import cv2
import numpy as np

from channels.rgbd.method.descriptor_pair import pair_descriptors
from channels.rgbd.method.types import Keypoint, MatchResult

_NORMS = {"hamming": cv2.NORM_HAMMING, "l2": cv2.NORM_L2}


class _HasPt(Protocol):
    @property
    def pt(self) -> tuple[float, float]: ...


def match_with(create_name: str, norm: str, gray_a: np.ndarray, gray_b: np.ndarray) -> MatchResult:
    """Detect points with an OpenCV creator and pair them by brute force.

    ``create_name`` is an OpenCV function such as ``ORB_create``. ``norm`` is
    ``hamming`` for binary descriptors and ``l2`` for floating-point ones.
    A pair is kept only when each point is the other's nearest neighbor.
    """
    if norm not in _NORMS:
        raise ValueError(f"unknown match norm {norm!r}")
    create = getattr(cv2, create_name)
    detector = create()
    raw_a, desc_a = detector.detectAndCompute(gray_a, None)
    raw_b, desc_b = detector.detectAndCompute(gray_b, None)
    points_a = _keypoints(raw_a)
    points_b = _keypoints(raw_b)
    if desc_a is None or desc_b is None or not points_a or not points_b:
        return {"points_a": points_a, "points_b": points_b, "matches": []}
    return {
        "points_a": points_a,
        "points_b": points_b,
        "matches": pair_descriptors(points_a, desc_a, points_b, desc_b, _NORMS[norm]),
    }


def _keypoints(raw: object) -> list[Keypoint]:
    if raw is None:
        return []
    points: list[Keypoint] = []
    for item in cast(tuple[object, ...], raw):
        located = cast(_HasPt, item)
        x, y = located.pt
        points.append({"x": float(x), "y": float(y)})
    return points
