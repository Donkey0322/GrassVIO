"""Frame-neutral trajectory records."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TrajectoryPoint:
    """One body pose in a local world frame.

    ``position_m`` is the body origin in world coordinates.
    ``rotation_world_from_body`` maps body-frame vectors into the world frame.
    """

    timestamp_ns: int
    position_m: np.ndarray
    rotation_world_from_body: np.ndarray
    source: str
    frame: int | None = None
    source_frame: int | None = None
