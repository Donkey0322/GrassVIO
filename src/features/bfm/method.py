"""BFM: pair points by comparing every description on the left with every one on the right."""

from __future__ import annotations

import numpy as np

from ..interface import FeatureMethod
from ..types import MatchResult


class Bfm(FeatureMethod):
    @property
    def name(self) -> str:
        return "bfm"

    def match(self, gray_a: np.ndarray, gray_b: np.ndarray) -> MatchResult:
        # TODO: find points on gray_a and gray_b, compare every pair of descriptions,
        # and return points_a, points_b, and matches.
        raise NotImplementedError("TODO: implement Bfm.match")
