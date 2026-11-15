"""The contract every feature method implements."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from channels.rgbd.method.types import MatchResult


class FeatureMethod(ABC):
    """Find points on two grayscale frames and pair the same point.

    Add a new method by subclassing this, putting the class in
    ``src/features/<name>/``, and registering an instance in ``registry.py``.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Short name used by ``--method``, for example ``orb``."""

    @abstractmethod
    def match(self, gray_a: np.ndarray, gray_b: np.ndarray) -> MatchResult:
        """Return points on each frame and the pairs between them."""
