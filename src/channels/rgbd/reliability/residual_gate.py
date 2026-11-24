"""Projection-residual gate. This does not change the reliability formula.

The corrupted residual is the original residual plus the injected offset.
A magnitude comparison between a clean residual and an offset is a different
quantity. Missing residuals stay unscorable and are not given a neutral value.
"""

# NumPy reductions are typed as partially unknown.
# pyright: reportUnknownMemberType=false

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from channels.rgbd.pose.pnp import MIN_DEPTH_M
from channels.rgbd.reliability.scoring import predict_pixels

MINIMUM_RETENTION = 0.90


@dataclass(frozen=True)
class GateCalibration:
    """Smallest observed residual that keeps the requested clean fraction."""

    threshold_px: float
    kept: int
    total: int
    retention: float
    minimum_keep: int


def projection_residual(
    source_xy: np.ndarray,
    target_xy: np.ndarray,
    depth_m: np.ndarray,
    rotation: np.ndarray,
    translation: np.ndarray,
    camera_matrix: np.ndarray,
) -> np.ndarray:
    """``target - predicted`` in pixels. Invalid rows are NaN, not zero."""
    predicted = predict_pixels(source_xy, depth_m, rotation, translation, camera_matrix)
    residual = np.asarray(target_xy, dtype=np.float64) - np.asarray(predicted, dtype=np.float64)
    valid = (
        np.isfinite(depth_m)
        & (np.asarray(depth_m, dtype=np.float64) > MIN_DEPTH_M)
        & np.isfinite(predicted).all(axis=1)
    )
    residual[~valid] = np.nan
    return residual


def add_offsets(
    residual: np.ndarray,
    indexes: tuple[int, ...] | np.ndarray,
    offsets_xy: np.ndarray,
) -> np.ndarray:
    """Add offsets to a copy. ``residual_corrupt = residual_original + offset``."""
    updated = np.array(residual, dtype=np.float64, copy=True)
    if len(indexes) == 0:
        return updated
    slots = np.asarray(indexes, dtype=np.intp)
    delta = np.asarray(offsets_xy, dtype=np.float64).reshape(len(slots), 2)
    updated[slots] = updated[slots] + delta
    return updated


def magnitudes(residual: np.ndarray) -> np.ndarray:
    """Euclidean length. A non-finite component stays non-finite."""
    return np.linalg.norm(np.asarray(residual, dtype=np.float64), axis=1)


def retention_threshold(
    magnitude: np.ndarray,
    minimum_retention: float = MINIMUM_RETENTION,
) -> GateCalibration:
    """Smallest attainable threshold whose kept set retains ``minimum_retention``.

    The threshold is an observed magnitude, so tied values stay together and
    the achieved retention can exceed the request.
    """
    if not 0 < minimum_retention <= 1:
        raise ValueError("minimum retention must be in (0, 1]")
    finite = np.asarray(magnitude, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    total = int(finite.size)
    if total == 0:
        raise ValueError("clean calibration needs at least one finite residual")
    minimum_keep = math.ceil(minimum_retention * total - 1e-12)
    ordered = np.sort(finite)
    threshold = float(ordered[minimum_keep - 1])
    kept = int(np.sum(finite <= threshold))
    return GateCalibration(threshold, kept, total, kept / total, minimum_keep)


def shared_threshold(calibrations: tuple[GateCalibration, ...] | list[GateCalibration]) -> float:
    """One threshold that meets every clean recording and prior constraint."""
    if not calibrations:
        raise ValueError("shared threshold needs at least one calibration")
    return max(item.threshold_px for item in calibrations)


def gate_decision(magnitude: np.ndarray, threshold: float) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(kept, finite)``. A kept point has a finite residual at or below the gate.

    Non-finite residuals are not kept and are not finite. Callers count them
    as unscorable instead of filling in a residual.
    """
    values = np.asarray(magnitude, dtype=np.float64)
    finite = np.isfinite(values)
    kept = finite & (values <= threshold)
    return kept, finite
