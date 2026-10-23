"""Records shared by every feature method."""

from __future__ import annotations

from typing import NotRequired, TypedDict


class Keypoint(TypedDict):
    x: float
    y: float


class MatchPair(TypedDict):
    index_a: int
    index_b: int
    x_a: float
    y_a: float
    x_b: float
    y_b: float
    distance: NotRequired[float]
    second_distance: NotRequired[float | None]
    ratio: NotRequired[float | None]
    margin: NotRequired[float | None]


class MatchResult(TypedDict):
    points_a: list[Keypoint]
    points_b: list[Keypoint]
    matches: list[MatchPair]
