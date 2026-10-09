"""SIFT: point descriptions that stay recognizable when the camera moves closer or turns a bit."""

from __future__ import annotations

import numpy as np

from ..interface import FeatureMethod
from ..types import MatchResult


class Sift(FeatureMethod):
    @property
    def name(self) -> str:
        return "sift"

    def match(self, gray_a: np.ndarray, gray_b: np.ndarray) -> MatchResult:
        # TODO: return match_with("SIFT_create", "l2", gray_a, gray_b)
        # from ..opencv_match import match_with
        raise NotImplementedError("TODO: implement Sift.match")
