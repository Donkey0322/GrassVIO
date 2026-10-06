"""Records shared by every feature method."""

from __future__ import annotations

from typing import TypedDict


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


class MatchResult(TypedDict):
    points_a: list[Keypoint]
    points_b: list[Keypoint]
    matches: list[MatchPair]
