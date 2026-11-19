"""Score one SIFT pair with the IMU prediction, then keep a fixed fraction.

The pixels are the matched pair itself. Depth is the source frame's
color-aligned depth, in the same millimeters ``estimate_pose`` consumes.
The motion is ``P_target = R @ P_source + t`` in the color camera.

``residual`` ranks ``residual_only``. ``spatial`` ranks the fused score with
the time term held at 1, the two-frame form of the wind-trial control.
``random`` draws the same number of scorable pairs, without replacement.
The draw for one frame pair is fixed by the seed and the two frame indexes.
Pairs that cannot be scored stay in the original order and are not ranked.
Ties in the ranked modes break toward the earlier candidate.
"""

# Scipy's tree and NumPy reductions are typed as partially unknown.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import cast

import numpy as np
from scipy.spatial import cKDTree

from channels.rgbd.method.types import MatchPair
from channels.rgbd.pose.pnp import DEPTH_UNIT_M, MIN_DEPTH_M, bilinear_depth
from channels.rgbd.reliability.scoring import (
    DEFORMATION_SCALE_PX,
    MIN_NEIGHBORS,
    NEIGHBORHOOD_PX,
    RESIDUAL_SCALE_PX,
    SPATIAL_SCALE_PX,
    PredictedMotion,
    ReliabilityWeights,
    fused_score,
    predict_pixels,
)

KEEP_FRACTION = 0.9
RELIABILITY_MODES = ("off", "residual", "spatial", "random")
SELECTION_LABEL = "IMU-aided selection, RGB-D PnP pose"


@dataclass(frozen=True)
class MatchCues:
    """Raw pair cues. Scorability does not depend on the fusion weights."""

    index: int
    residual_px: float | None
    innovation_px: float | None
    neighborhood_px: float | None
    residual_only: float | None
    spatial_cue: float | None
    deformation_cue: float | None
    scorable: bool


@dataclass(frozen=True)
class PairScore:
    """One candidate. ``scorable`` means both the residual and the neighborhood exist."""

    index: int
    residual_only: float | None
    spatial: float | None
    scorable: bool


@dataclass(frozen=True)
class FilterDecision:
    kept: tuple[MatchPair, ...]
    candidates: int
    scorable: int
    kept_scored: int
    unscorable: int

    @property
    def excluded(self) -> int:
        return self.scorable - self.kept_scored


def kept_scorable_count(count: int, fraction: float = KEEP_FRACTION) -> int:
    """How many scored pairs a ``fraction`` prefix keeps. Ties are already broken."""
    if count < 0:
        raise ValueError("count must be >= 0")
    if not 0.0 <= fraction <= 1.0:
        raise ValueError("fraction must be in [0, 1]")
    if count == 0:
        return 0
    return math.ceil(fraction * count - 1e-9)


def match_cues(
    matches: tuple[MatchPair, ...] | list[MatchPair],
    depth_mm: np.ndarray,
    motion: PredictedMotion | None,
    camera_matrix: np.ndarray,
    radius_px: float = NEIGHBORHOOD_PX,
) -> tuple[MatchCues, ...]:
    """Residual, innovation, and neighborhood spread for one pair.

    ``None`` motion leaves every candidate unscorable. The result does not
    depend on fusion weights.
    """
    if radius_px <= 0:
        raise ValueError("radius_px must be positive")
    if motion is None:
        return tuple(
            MatchCues(index, None, None, None, None, None, None, False)
            for index in range(len(matches))
        )
    if not matches:
        return ()
    source = np.array([(pair["x_a"], pair["y_a"]) for pair in matches], dtype=np.float64)
    observed = np.array([(pair["x_b"], pair["y_b"]) for pair in matches], dtype=np.float64)
    depth_m = bilinear_depth(np.asarray(depth_mm, dtype=np.float64) * DEPTH_UNIT_M, source)
    usable = np.isfinite(depth_m) & (depth_m > MIN_DEPTH_M)
    residual_px = np.full(len(matches), np.nan, dtype=np.float64)
    residual_only = np.full(len(matches), np.nan, dtype=np.float64)
    innovation_px = np.full(len(matches), np.nan, dtype=np.float64)
    spread_px = np.full(len(matches), np.nan, dtype=np.float64)
    chosen = np.flatnonzero(usable)
    if len(chosen):
        rotation = np.asarray(motion.rotation, dtype=np.float64)
        translation = np.asarray(motion.translation, dtype=np.float64).reshape(3)
        predicted = predict_pixels(
            source[chosen],
            depth_m[chosen],
            rotation,
            translation,
            np.asarray(camera_matrix, dtype=np.float64),
        )
        residual_vectors = observed[chosen] - predicted
        gaps = np.linalg.norm(residual_vectors, axis=1)
        finite = np.isfinite(gaps)
        finite_ids = np.flatnonzero(finite)
        innovation, spread = _neighborhood(
            source[chosen][finite],
            residual_vectors[finite],
            radius_px,
        )
        for local, track in enumerate(finite_ids):
            slot = int(chosen[track])
            residual_px[slot] = float(gaps[track])
            residual_only[slot] = _cue(float(gaps[track]), RESIDUAL_SCALE_PX)
            innovation_px[slot] = float(innovation[local])
            spread_px[slot] = float(spread[local])
    rows: list[MatchCues] = []
    for index in range(len(matches)):
        gap = _finite_score(float(residual_px[index]))
        local_gap = _finite_score(float(innovation_px[index]))
        local_spread = _finite_score(float(spread_px[index]))
        residual_score = _finite_score(float(residual_only[index]))
        spatial_cue = None if local_gap is None else _cue(local_gap, SPATIAL_SCALE_PX)
        deformation_cue = None if local_spread is None else _cue(local_spread, DEFORMATION_SCALE_PX)
        scorable = spatial_cue is not None and deformation_cue is not None and gap is not None
        rows.append(
            MatchCues(
                index,
                gap,
                local_gap,
                local_spread,
                residual_score,
                spatial_cue,
                deformation_cue,
                scorable,
            )
        )
    return tuple(rows)


def fuse_match_cues(
    cues: tuple[MatchCues, ...] | list[MatchCues],
    weights: ReliabilityWeights | None = None,
) -> tuple[PairScore, ...]:
    """Fuse stored cues. Unscorable rows stay unscorable for every weight."""
    rows: list[PairScore] = []
    for cue in cues:
        spatial = None
        if cue.scorable and cue.spatial_cue is not None and cue.deformation_cue is not None:
            spatial = fused_score(
                cue.spatial_cue,
                cue.deformation_cue,
                1.0,
                1.0,
                1.0,
                1.0,
                weights,
            )
        rows.append(PairScore(cue.index, cue.residual_only, spatial, cue.scorable))
    return tuple(rows)


def score_match_pairs(
    matches: tuple[MatchPair, ...] | list[MatchPair],
    depth_mm: np.ndarray,
    motion: PredictedMotion | None,
    camera_matrix: np.ndarray,
    radius_px: float = NEIGHBORHOOD_PX,
    *,
    weights: ReliabilityWeights | None = None,
) -> tuple[PairScore, ...]:
    """Score ``matches`` from source to target. ``None`` motion scores nothing."""
    return fuse_match_cues(
        match_cues(matches, depth_mm, motion, camera_matrix, radius_px),
        weights,
    )


def filter_scored_matches(
    matches: tuple[MatchPair, ...] | list[MatchPair],
    scores: tuple[PairScore, ...] | list[PairScore],
    mode: str,
    keep_fraction: float = KEEP_FRACTION,
    seed: int | None = None,
    source_index: int | None = None,
    target_index: int | None = None,
) -> FilterDecision:
    """Keep every unscored pair and ``keep_fraction`` of the scored ones.

    ``random`` draws that count from the scorable indexes. The same seed and
    frame numbers reproduce the draw. The kept pairs stay in their original
    order for PnP.
    """
    if mode not in ("residual", "spatial", "random"):
        raise ValueError(f"unknown reliability mode {mode!r}")
    if len(matches) != len(scores):
        raise ValueError("each match needs one score")
    scorable = [score for score in scores if score.scorable]
    keep = kept_scorable_count(len(scorable), keep_fraction)
    if mode == "random":
        chosen = _random_indexes(scorable, keep, seed, source_index, target_index)
    else:
        ranked = sorted(scorable, key=lambda score: (-_mode_value(score, mode), score.index))
        chosen = {score.index for score in ranked[:keep]}
    kept = tuple(
        pair
        for pair, score in zip(matches, scores, strict=True)
        if not score.scorable or score.index in chosen
    )
    return FilterDecision(
        kept,
        len(matches),
        len(scorable),
        keep,
        len(matches) - len(scorable),
    )


def _random_indexes(
    scorable: list[PairScore],
    keep: int,
    seed: int | None,
    source_index: int | None,
    target_index: int | None,
) -> set[int]:
    if seed is None or source_index is None or target_index is None:
        raise ValueError("random selection needs a seed and the source and target frames")
    if keep == 0:
        return set()
    population = np.array(sorted(score.index for score in scorable), dtype=np.int64)
    entropy = np.random.SeedSequence([seed, source_index, target_index])
    drawn = np.random.default_rng(entropy).choice(population, size=keep, replace=False)
    return {int(item) for item in np.asarray(drawn, dtype=np.int64)}


def _mode_value(score: PairScore, mode: str) -> float:
    value = score.residual_only if mode == "residual" else score.spatial
    if value is None:
        raise ValueError("a scorable pair is missing the score used to rank it")
    return value


def _finite_score(value: float) -> float | None:
    if not math.isfinite(value):
        return None
    return value


def _cue(distance_px: float, scale_px: float) -> float:
    return math.exp(-max(0.0, distance_px) / scale_px)


def _neighborhood(
    positions: np.ndarray,
    residuals: np.ndarray,
    radius_px: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Same neighborhood median as ``reliability._local_structure``, queried by a tree.

    The tree is asked slightly past ``radius_px`` and then filtered with the
    exact distance, so a point on the radius stays in the same set.
    """
    count = int(len(positions))
    innovation = np.full(count, np.nan, dtype=np.float64)
    spread = np.full(count, np.nan, dtype=np.float64)
    if count == 0:
        return innovation, spread
    tree = cKDTree(np.asarray(positions, dtype=np.float64))
    groups = cast(
        "list[list[int]]",
        tree.query_ball_point(positions, float(radius_px) + 1e-6),
    )
    for index, group in enumerate(groups):
        chosen = np.asarray(group, dtype=np.intp)
        if len(chosen) == 0:
            continue
        distance = np.asarray(
            np.linalg.norm(positions[chosen] - positions[index], axis=1),
            dtype=np.float64,
        )
        chosen = chosen[distance <= radius_px]
        if len(chosen) - 1 < MIN_NEIGHBORS:
            continue
        nearby = np.asarray(residuals[chosen], dtype=np.float64)
        center = np.asarray(np.median(nearby, axis=0), dtype=np.float64)
        deviation = np.asarray(np.linalg.norm(nearby - center, axis=1), dtype=np.float64)
        spread[index] = float(np.asarray(np.median(deviation), dtype=np.float64))
        gap = np.asarray(np.linalg.norm(residuals[index] - center), dtype=np.float64)
        innovation[index] = float(gap)
    return innovation, spread
