"""Temporal pairing and rigid alignment for backend trajectories."""

# Third-party stubs type NumPy linear algebra and reductions as partially unknown.
# pyright: reportUnknownArgumentType=false, reportUnknownMemberType=false

from __future__ import annotations

import bisect
import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from channels.trajectory.types import TrajectoryPoint


class TrajectoryAlignmentError(ValueError):
    """Two trajectories cannot be paired or aligned."""


@dataclass(frozen=True)
class TimedPair:
    visual: TrajectoryPoint
    openvins: TrajectoryPoint
    delta_ns: int


@dataclass(frozen=True)
class RigidTransform:
    """``position_visual = rotation @ position_openvins + translation``."""

    rotation: np.ndarray
    translation: np.ndarray
    pair_count: int
    position_rmse_m: float


def match_by_time(
    visual: Sequence[TrajectoryPoint],
    openvins: Sequence[TrajectoryPoint],
    *,
    max_gap_ns: int,
) -> list[TimedPair]:
    """Pair nearest samples one-to-one within a timestamp tolerance."""
    if max_gap_ns < 0:
        raise ValueError("max_gap_ns must be >= 0")
    if not visual or not openvins:
        raise TrajectoryAlignmentError("both trajectories must be non-empty")
    stamps = [point.timestamp_ns for point in openvins]
    candidates: list[tuple[int, int, int]] = []
    for visual_index, point in enumerate(visual):
        insertion = bisect.bisect_left(stamps, point.timestamp_ns)
        for target_index in (insertion - 1, insertion):
            if 0 <= target_index < len(openvins):
                delta = abs(stamps[target_index] - point.timestamp_ns)
                if delta <= max_gap_ns:
                    candidates.append((delta, visual_index, target_index))
    candidates.sort()
    used_visual: set[int] = set()
    used_openvins: set[int] = set()
    pairs: list[TimedPair] = []
    for _, visual_index, openvins_index in candidates:
        if visual_index in used_visual or openvins_index in used_openvins:
            continue
        used_visual.add(visual_index)
        used_openvins.add(openvins_index)
        visual_point = visual[visual_index]
        openvins_point = openvins[openvins_index]
        pairs.append(
            TimedPair(
                visual_point,
                openvins_point,
                openvins_point.timestamp_ns - visual_point.timestamp_ns,
            )
        )
    pairs.sort(key=lambda pair: pair.visual.timestamp_ns)
    return pairs


def rigid_alignment(pairs: Sequence[TimedPair]) -> RigidTransform:
    """Least-squares rotation and translation without scale."""
    if len(pairs) < 3:
        raise TrajectoryAlignmentError("rigid alignment needs at least three time pairs")
    source = np.array([pair.openvins.position_m for pair in pairs], dtype=np.float64)
    target = np.array([pair.visual.position_m for pair in pairs], dtype=np.float64)
    source_center = source.mean(axis=0)
    target_center = target.mean(axis=0)
    covariance = (source - source_center).T @ (target - target_center)
    left, singular_values, right_t = np.linalg.svd(covariance)
    if len(singular_values) < 2:
        raise TrajectoryAlignmentError("trajectory positions are degenerate")
    rotation = right_t.T @ np.diag([1.0, 1.0, np.sign(np.linalg.det(right_t.T @ left.T))]) @ left.T
    translation = target_center - rotation @ source_center
    residual = source @ rotation.T + translation - target
    rmse = float(np.sqrt(np.mean(np.sum(residual * residual, axis=1))))
    if not math.isfinite(rmse):
        raise TrajectoryAlignmentError("alignment produced a non-finite residual")
    return RigidTransform(rotation, translation, len(pairs), rmse)


def apply_alignment(
    points: Sequence[TrajectoryPoint],
    transform: RigidTransform,
) -> list[TrajectoryPoint]:
    """Move OpenVINS poses into the visual trajectory world frame."""
    aligned: list[TrajectoryPoint] = []
    for point in points:
        position = transform.rotation @ point.position_m + transform.translation
        rotation = transform.rotation @ point.rotation_world_from_body
        aligned.append(
            TrajectoryPoint(
                timestamp_ns=point.timestamp_ns,
                position_m=position,
                rotation_world_from_body=rotation,
                source="openvins_camera_aligned",
                frame=point.frame,
                source_frame=point.source_frame,
            )
        )
    return aligned
