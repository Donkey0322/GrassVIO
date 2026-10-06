"""ORB: binary point descriptions, compared by how many bits differ."""

from __future__ import annotations

import numpy as np

from ..interface import FeatureMethod
from ..opencv_match import match_with
from ..types import MatchResult


class Orb(FeatureMethod):
    @property
    def name(self) -> str:
        return "orb"

    def match(self, gray_a: np.ndarray, gray_b: np.ndarray) -> MatchResult:
        return match_with("ORB_create", "hamming", gray_a, gray_b)
