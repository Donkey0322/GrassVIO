"""SIFT: point descriptions that stay recognizable when the camera moves closer or turns a bit."""

from __future__ import annotations

import numpy as np

from channels.rgbd.method.interface import FeatureMethod
from channels.rgbd.method.matching import match_with
from channels.rgbd.method.types import MatchResult


class Sift(FeatureMethod):
    @property
    def name(self) -> str:
        return "sift"

    def match(self, gray_a: np.ndarray, gray_b: np.ndarray) -> MatchResult:
        return match_with("SIFT_create", "l2", gray_a, gray_b)
