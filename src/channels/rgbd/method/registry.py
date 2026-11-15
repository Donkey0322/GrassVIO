"""Registered feature methods.

Add a method by subclassing FeatureMethod in ``src/features/<name>/`` and
putting an instance in MATCHERS. The preview command picks it up from there.
"""

from __future__ import annotations

import numpy as np

from channels.rgbd.method.bfm import Bfm
from channels.rgbd.method.errors import FeatureError
from channels.rgbd.method.hog import Hog
from channels.rgbd.method.interface import FeatureMethod
from channels.rgbd.method.orb import Orb
from channels.rgbd.method.sift import Sift
from channels.rgbd.method.types import MatchResult

MATCHERS: dict[str, FeatureMethod] = {
    method.name: method for method in (Orb(), Sift(), Hog(), Bfm())
}
METHOD_NAMES: tuple[str, ...] = tuple(MATCHERS)
METHOD_COLORS = {
    "orb": "#2563eb",
    "sift": "#dc2626",
    "hog": "#16a34a",
    "bfm": "#9333ea",
}


def match_method(name: str, gray_a: np.ndarray, gray_b: np.ndarray) -> MatchResult:
    matcher = MATCHERS.get(name)
    if matcher is None:
        known = ", ".join(sorted(MATCHERS))
        raise FeatureError(f"unknown method {name!r}. Available: {known}")
    return matcher.match(gray_a, gray_b)
