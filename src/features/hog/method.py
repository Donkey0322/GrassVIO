"""HOG: a description of which way the edges point inside a small patch."""

from __future__ import annotations

import numpy as np

from ..interface import FeatureMethod
from ..types import MatchResult


class Hog(FeatureMethod):
    @property
    def name(self) -> str:
        return "hog"

    def match(self, gray_a: np.ndarray, gray_b: np.ndarray) -> MatchResult:
        # TODO: find points on gray_a and gray_b, describe each patch with HOG,
        # and return points_a, points_b, and matches.
        raise NotImplementedError("TODO: implement Hog.match")
