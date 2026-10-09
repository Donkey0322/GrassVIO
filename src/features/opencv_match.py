"""Shared detect-and-match path for OpenCV feature methods."""

# OpenCV's stubs do not cover ORB_create, SIFT_create, or detectAndCompute.
# Callers receive MatchResult, not OpenCV objects.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false, reportAttributeAccessIssue=false

from __future__ import annotations

from typing import Protocol, cast

import cv2
import numpy as np

from .types import Keypoint, MatchPair, MatchResult

_NORMS = {"hamming": cv2.NORM_HAMMING, "l2": cv2.NORM_L2}


class _HasPt(Protocol):
    @property
    def pt(self) -> tuple[float, float]: ...


class _HasMatch(Protocol):
    @property
    def queryIdx(self) -> int: ...

    @property
    def trainIdx(self) -> int: ...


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
    matcher = cv2.BFMatcher(_NORMS[norm], crossCheck=True)
    raw_matches = matcher.match(desc_a, desc_b)
    return {
        "points_a": points_a,
        "points_b": points_b,
        "matches": _pairs(raw_matches, points_a, points_b),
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


def _pairs(
    raw_matches: object,
    points_a: list[Keypoint],
    points_b: list[Keypoint],
) -> list[MatchPair]:
    pairs: list[MatchPair] = []
    for item in cast(tuple[object, ...], raw_matches):
        found = cast(_HasMatch, item)
        index_a = int(found.queryIdx)
        index_b = int(found.trainIdx)
        point_a = points_a[index_a]
        point_b = points_b[index_b]
        pairs.append(
            {
                "index_a": index_a,
                "index_b": index_b,
                "x_a": point_a["x"],
                "y_a": point_a["y"],
                "x_b": point_b["x"],
                "y_b": point_b["y"],
            }
        )
    return pairs
