"""ORB: binary point descriptions, compared by how many bits differ."""

from __future__ import annotations

import numpy as np

from channels.rgbd.method.interface import FeatureMethod
from channels.rgbd.method.matching import match_with
from channels.rgbd.method.types import MatchResult


class Orb(FeatureMethod):
    @property
    def name(self) -> str:
        return "orb"

    def match(self, gray_a: np.ndarray, gray_b: np.ndarray) -> MatchResult:
        return match_with("ORB_create", "hamming", gray_a, gray_b)
