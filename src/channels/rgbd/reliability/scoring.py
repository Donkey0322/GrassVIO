"""Reliability of a tracked point as a static landmark.

The residual is where the point was seen minus where the predicted camera
motion places it. That gap is also reported on its own. A wrong ego-motion
makes it large for an entire static scene, so the fused score does not treat
the raw gap as proof that the point is moving. It asks whether the point
disagrees with the residuals beside it, whether those neighbors disagree with
each other, and whether that disagreement keeps changing along the track.

A smooth, steady residual field stays reliable. A neighborhood that scatters
does not. A patch that moves rigidly and is larger than the neighborhood looks
smooth from the inside, so this score does not separate that patch from a bad
ego-motion prediction.

Missing depth lowers the score and does not remove the point. Appearance is an
optional consistency in ``[0, 1]``; omitting it leaves that term neutral.
"""

# Numpy's linalg and reduction overloads are typed as partially unknown.
# pyright: reportUnknownMemberType=false

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from statistics import pstdev

import numpy as np

from channels.rgbd.pose.pnp import MIN_DEPTH_M, backproject

# A gap of this many pixels cuts the corresponding cue to 1/e.
RESIDUAL_SCALE_PX = 4.0
SPATIAL_SCALE_PX = 4.0
DEFORMATION_SCALE_PX = 4.0
TEMPORAL_SCALE_PX = 4.0
NEIGHBORHOOD_PX = 80.0
MIN_NEIGHBORS = 4

# Logit cost when a cue is fully against the point. Cues of 1 leave the logit
# at the target below, a reliability near 0.90. These weights are an initial
# operating point, not a fit.
_TARGET_LOGIT = 2.2
W_SPATIAL = 2.5
W_DEFORMATION = 2.0
W_TEMPORAL = 1.5
W_PERSISTENCE = 2.5
W_DEPTH = 0.6
W_APPEARANCE = 1.5


@dataclass(frozen=True)
class ReliabilityWeights:
    """Cue weights for one fused score. Omitted callers keep :data:`DEFAULT_WEIGHTS`."""

    spatial: float = W_SPATIAL
    deformation: float = W_DEFORMATION
    temporal: float = W_TEMPORAL
    persistence: float = W_PERSISTENCE
    depth: float = W_DEPTH
    appearance: float = W_APPEARANCE
    baseline: float = _TARGET_LOGIT

    def __post_init__(self) -> None:
        for name in (
            "spatial",
            "deformation",
            "temporal",
            "persistence",
            "depth",
            "appearance",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"weight {name} must be finite and >= 0")
        if not math.isfinite(self.baseline):
            raise ValueError("baseline must be finite")


DEFAULT_WEIGHTS = ReliabilityWeights()

_Vector = np.ndarray[tuple[int], np.dtype[np.float64]]
_Points = np.ndarray[tuple[int, int], np.dtype[np.float64]]


@dataclass(frozen=True)
class Sighting:
    """One observation of one track. Depth is meters; ``None`` means missing."""

    track_id: int
    frame: int
    x: float
    y: float
    depth_m: float | None = None
    appearance: float | None = None


@dataclass(frozen=True)
class PredictedMotion:
    """``P1 = rotation @ P0 + translation`` in the camera frame, in meters."""

    rotation: np.ndarray
    translation: np.ndarray


@dataclass(frozen=True)
class LandmarkReliability:
    """Cues and the fused score for one track at one frame.

    ``residual_only`` is the raw-gap score. ``reliability`` is the fused score.
    Both are in ``[0, 1]``, and higher means a more plausible static landmark.
    ``neighborhood_px`` is the spread of residuals around this point.
    ``innovation_px`` is how far this residual sits from that local center.
    """

    track_id: int
    frame: int
    residual_px: float | None
    neighborhood_px: float | None
    innovation_px: float | None
    spatial: float
    deformation: float
    temporal: float
    persistence: float
    depth: float
    appearance: float
    residual_only: float | None
    reliability: float


def score_landmarks(
    sightings: Sequence[Sighting],
    motions: Mapping[int, PredictedMotion],
    camera_matrix: np.ndarray,
    radius_px: float = NEIGHBORHOOD_PX,
    *,
    weights: ReliabilityWeights | None = None,
) -> tuple[LandmarkReliability, ...]:
    """Score each track on every frame after the one where it was first seen.

    ``motions`` is keyed by the source frame. The batch needs an entry for
    every frame that is followed by a later frame.
    """
    if radius_px <= 0:
        raise ValueError("radius_px must be positive")
    calibrated = np.asarray(camera_matrix, dtype=np.float64)
    if calibrated.shape != (3, 3):
        raise ValueError("camera_matrix must be 3x3")
    by_frame = _index(sightings)
    if not by_frame:
        return ()
    frames = sorted(by_frame)
    seen_count: dict[int, int] = {track_id: 1 for track_id in by_frame[frames[0]]}
    history: dict[int, list[float]] = {}
    rows: list[LandmarkReliability] = []
    for pair_index in range(len(frames) - 1):
        source = frames[pair_index]
        destination = frames[pair_index + 1]
        if source not in motions:
            raise ValueError(f"no predicted motion from frame {source} to {destination}")
        for track_id in by_frame[destination]:
            seen_count[track_id] = seen_count.get(track_id, 0) + 1
        geometry = _pair_geometry(
            by_frame[source],
            by_frame[destination],
            motions[source],
            calibrated,
            radius_px,
        )
        frames_so_far = pair_index + 2
        for track_id, measured in geometry.items():
            if measured[2] is not None:
                history.setdefault(track_id, []).append(measured[2])
            source_sighting = by_frame[source][track_id]
            destination_sighting = by_frame[destination][track_id]
            rows.append(
                _row(
                    track_id,
                    destination,
                    measured,
                    history.get(track_id, []),
                    seen_count[track_id] / frames_so_far,
                    source_sighting.depth_m,
                    destination_sighting.appearance,
                    weights,
                )
            )
    rows.sort(key=lambda row: (row.frame, row.track_id))
    return tuple(rows)


def _index(sightings: Sequence[Sighting]) -> dict[int, dict[int, Sighting]]:
    by_frame: dict[int, dict[int, Sighting]] = {}
    for sighting in sightings:
        _check_appearance(sighting.appearance)
        tracks = by_frame.setdefault(sighting.frame, {})
        if sighting.track_id in tracks:
            raise ValueError(
                f"duplicate sighting for track {sighting.track_id} at frame {sighting.frame}"
            )
        tracks[sighting.track_id] = sighting
    return by_frame


def _check_appearance(appearance: float | None) -> None:
    if appearance is not None and not 0.0 <= appearance <= 1.0:
        raise ValueError("appearance must be in [0, 1]")


def _usable_depth(depth_m: float | None) -> float | None:
    if depth_m is None or not math.isfinite(depth_m) or depth_m <= MIN_DEPTH_M:
        return None
    return depth_m


def _motion_arrays(motion: PredictedMotion) -> tuple[_Points, _Vector]:
    rotation = np.asarray(motion.rotation, dtype=np.float64)
    translation = np.asarray(motion.translation, dtype=np.float64).reshape(-1)
    if rotation.shape != (3, 3) or translation.shape != (3,):
        raise ValueError("predicted motion must be a 3x3 rotation and a length-3 translation")
    return rotation, translation


def _pair_geometry(
    source: Mapping[int, Sighting],
    destination: Mapping[int, Sighting],
    motion: PredictedMotion,
    camera_matrix: _Points,
    radius_px: float,
) -> dict[int, tuple[float | None, float | None, float | None]]:
    """Return ``track_id -> (residual_px, neighborhood_px, innovation_px)``."""
    common = [track_id for track_id in sorted(destination) if track_id in source]
    rotation, translation = _motion_arrays(motion)
    valid_ids: list[int] = []
    source_xy: list[tuple[float, float]] = []
    source_z: list[float] = []
    destination_xy: list[tuple[float, float]] = []
    for track_id in common:
        depth = _usable_depth(source[track_id].depth_m)
        if depth is None:
            continue
        valid_ids.append(track_id)
        origin = source[track_id]
        observed = destination[track_id]
        source_xy.append((origin.x, origin.y))
        source_z.append(depth)
        destination_xy.append((observed.x, observed.y))

    measured: dict[int, tuple[float | None, float | None, float | None]] = {
        track_id: (None, None, None) for track_id in common
    }
    if not valid_ids:
        return measured

    origin_points = np.asarray(source_xy, dtype=np.float64)
    observed_points = np.asarray(destination_xy, dtype=np.float64)
    depth_values = np.asarray(source_z, dtype=np.float64)
    predicted = _predict(origin_points, depth_values, rotation, translation, camera_matrix)
    residual_vectors = observed_points - predicted
    residual_px = np.linalg.norm(residual_vectors, axis=1)
    finite = np.isfinite(residual_px)
    innovation, spread = _local_structure(
        origin_points[finite],
        residual_vectors[finite],
        radius_px,
    )
    finite_ids = [track_id for track_id, keep in zip(valid_ids, finite, strict=True) if keep]
    for index, track_id in enumerate(finite_ids):
        gap = float(residual_px[finite][index])
        local = _finite(spread[index])
        delta = _finite(innovation[index])
        measured[track_id] = (gap, local, delta)
    return measured


def predict_pixels(
    points: np.ndarray,
    depth_m: np.ndarray,
    rotation: np.ndarray,
    translation: np.ndarray,
    camera_matrix: np.ndarray,
) -> np.ndarray:
    """Project source pixels after ``P1 = rotation @ P0 + translation``."""
    return _predict(points, depth_m, rotation, translation, camera_matrix)


def _predict(
    points: _Points,
    depth_m: _Vector,
    rotation: _Points,
    translation: _Vector,
    camera_matrix: _Points,
) -> _Points:
    object_points = np.asarray(backproject(points, depth_m, camera_matrix), dtype=np.float64)
    moved = (rotation @ object_points.T).T + translation
    predicted = np.full((len(points), 2), np.nan, dtype=np.float64)
    visible = moved[:, 2] > MIN_DEPTH_M
    if not np.any(visible):
        return predicted
    projected = (camera_matrix @ moved[visible].T).T
    predicted[visible] = projected[:, :2] / projected[:, 2:3]
    return predicted


def _local_structure(
    positions: _Points,
    residuals: _Points,
    radius_px: float,
) -> tuple[_Vector, _Vector]:
    """Return ``(innovation_px, neighborhood_px)`` for each position."""
    count = len(positions)
    innovation = np.full(count, np.nan, dtype=np.float64)
    spread = np.full(count, np.nan, dtype=np.float64)
    if count == 0:
        return innovation, spread
    delta = positions[:, None, :] - positions[None, :, :]
    near = np.linalg.norm(delta, axis=2) <= radius_px
    neighbors = np.count_nonzero(near, axis=1) - 1
    covered = neighbors >= MIN_NEIGHBORS
    masked = np.where(near[:, :, None], residuals[None, :, :], np.nan)
    median = np.asarray(np.nanmedian(masked, axis=1), dtype=np.float64)
    deviation = np.linalg.norm(masked - median[:, None, :], axis=2)
    mad = np.asarray(np.nanmedian(deviation, axis=1), dtype=np.float64)
    gap = np.linalg.norm(residuals - median, axis=1)
    innovation[covered] = gap[covered]
    spread[covered] = mad[covered]
    return innovation, spread


def _finite(value: float) -> float | None:
    number = float(value)
    return None if not math.isfinite(number) else number


def _decay(distance_px: float | None, scale_px: float) -> float:
    """Map a pixel gap to ``(0, 1]``. An unmeasured gap stays neutral."""
    if distance_px is None:
        return 1.0
    return math.exp(-max(0.0, distance_px) / scale_px)


def _temporal(innovations: Sequence[float]) -> float:
    if len(innovations) < 2:
        return 1.0
    return _decay(pstdev(innovations), TEMPORAL_SCALE_PX)


def fused_score(
    spatial: float,
    deformation: float,
    temporal: float,
    persistence: float,
    depth: float,
    appearance: float,
    weights: ReliabilityWeights | None = None,
) -> float:
    """Fused reliability. ``temporal=1`` leaves the time term with nothing to deduct."""
    return _fuse(spatial, deformation, temporal, persistence, depth, appearance, weights)


def _fuse(
    spatial: float,
    deformation: float,
    temporal: float,
    persistence: float,
    depth: float,
    appearance: float,
    weights: ReliabilityWeights | None = None,
) -> float:
    chosen = DEFAULT_WEIGHTS if weights is None else weights
    logit = chosen.baseline
    logit -= chosen.spatial * (1.0 - spatial)
    logit -= chosen.deformation * (1.0 - deformation)
    logit -= chosen.temporal * (1.0 - temporal)
    logit -= chosen.persistence * (1.0 - persistence)
    logit -= chosen.depth * (1.0 - depth)
    logit -= chosen.appearance * (1.0 - appearance)
    return 1.0 / (1.0 + math.exp(-logit))


def _row(
    track_id: int,
    frame: int,
    measured: tuple[float | None, float | None, float | None],
    innovations: Sequence[float],
    persistence: float,
    depth_m: float | None,
    appearance: float | None,
    weights: ReliabilityWeights | None = None,
) -> LandmarkReliability:
    residual_px, neighborhood_px, innovation_px = measured
    spatial = _decay(innovation_px, SPATIAL_SCALE_PX)
    deformation = _decay(neighborhood_px, DEFORMATION_SCALE_PX)
    temporal = _temporal(innovations)
    depth = 0.0 if _usable_depth(depth_m) is None else 1.0
    appearance_cue = 1.0 if appearance is None else appearance
    return LandmarkReliability(
        track_id,
        frame,
        residual_px,
        neighborhood_px,
        innovation_px,
        spatial,
        deformation,
        temporal,
        persistence,
        depth,
        appearance_cue,
        None if residual_px is None else _decay(residual_px, RESIDUAL_SCALE_PX),
        _fuse(spatial, deformation, temporal, persistence, depth, appearance_cue, weights),
    )
