"""Pair descriptor rows and retain the confidence values used for selection."""

# OpenCV's stubs do not fully describe BFMatcher or DMatch.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false

from __future__ import annotations

from typing import Protocol, cast

import cv2
import numpy as np

from channels.rgbd.method.types import Keypoint, MatchPair


class _HasMatch(Protocol):
    @property
    def queryIdx(self) -> int: ...

    @property
    def trainIdx(self) -> int: ...

    @property
    def distance(self) -> float: ...


def pair_descriptors(
    points_a: list[Keypoint],
    desc_a: np.ndarray | None,
    points_b: list[Keypoint],
    desc_b: np.ndarray | None,
    norm: int,
) -> list[MatchPair]:
    """Return mutual nearest pairs with best and second-best distances.

    ``ratio`` is best distance divided by second-best distance, so smaller is
    more distinctive. ``margin`` is second-best minus best, so larger is more
    distinctive. Distances are descriptor-specific; ratios are more comparable
    across ORB, SIFT, HOG, and BFM.
    """
    if (
        desc_a is None
        or desc_b is None
        or not points_a
        or not points_b
        or len(desc_a) == 0
        or len(desc_b) == 0
    ):
        return []
    matcher = cv2.BFMatcher(norm)
    forward = matcher.knnMatch(desc_a, desc_b, k=min(2, len(points_b)))
    backward = matcher.match(desc_b, desc_a)
    backward_best: dict[int, int] = {}
    for item in cast(tuple[object, ...], backward):
        found = cast(_HasMatch, item)
        backward_best[int(found.queryIdx)] = int(found.trainIdx)

    pairs: list[MatchPair] = []
    for group_object in cast(tuple[object, ...], forward):
        group = cast(tuple[object, ...], group_object)
        if not group:
            continue
        best = cast(_HasMatch, group[0])
        index_a = int(best.queryIdx)
        index_b = int(best.trainIdx)
        if backward_best.get(index_b) != index_a:
            continue
        distance = float(best.distance)
        second_distance: float | None = None
        ratio: float | None = None
        margin: float | None = None
        if len(group) > 1:
            second = cast(_HasMatch, group[1])
            second_distance = float(second.distance)
            ratio = distance / second_distance if second_distance > 0.0 else 1.0
            margin = second_distance - distance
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
                "distance": distance,
                "second_distance": second_distance,
                "ratio": ratio,
                "margin": margin,
            }
        )
    return pairs
