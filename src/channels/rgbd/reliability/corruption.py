"""Controlled coordinate contamination for already matched no-wind pairs.

The target pixel of a selected candidate moves by a prescribed offset.
Source coordinates, depth, RGB, and candidate order stay unchanged. An
injected flag is a bookkeeping label. Scoring and selection never receive it.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import cast

import numpy as np

from channels.rgbd.method.types import MatchPair
from channels.rgbd.pose.pnp import DEPTH_UNIT_M, MIN_DEPTH_M, bilinear_depth
from channels.rgbd.reliability.matches import MatchCues, PairScore, kept_scorable_count
from channels.rgbd.reliability.selection import residual_indexes, score_indexes

PATTERNS = ("scattered_random", "clustered_random", "clustered_coherent")
RANKED_METHODS = ("existing", "residual_fusion", "residual_only")


@dataclass(frozen=True)
class Offset:
    index: int
    dx_px: float
    dy_px: float


def eligible_indexes(
    matches: tuple[MatchPair, ...] | list[MatchPair],
    depth_mm: np.ndarray,
    width: int,
    height: int,
    margin_px: float,
) -> tuple[int, ...]:
    """Valid source depth and enough target margin for the largest offset."""
    if margin_px < 0:
        raise ValueError("margin must be >= 0")
    if not matches:
        return ()
    source = np.array([(float(pair["x_a"]), float(pair["y_a"])) for pair in matches])
    depth_m = bilinear_depth(np.asarray(depth_mm, dtype=np.float64) * DEPTH_UNIT_M, source)
    chosen: list[int] = []
    limit_x = float(width - 1) - margin_px
    limit_y = float(height - 1) - margin_px
    for index, pair in enumerate(matches):
        depth = float(depth_m[index])
        x = float(pair["x_b"])
        y = float(pair["y_b"])
        if (
            math.isfinite(depth)
            and depth > MIN_DEPTH_M
            and margin_px <= x <= limit_x
            and margin_px <= y <= limit_y
        ):
            chosen.append(index)
    return tuple(chosen)


def nested_indexes(
    eligible: tuple[int, ...],
    points: tuple[tuple[float, float], ...],
    pattern: str,
    fraction: float,
    seed: int,
    width: int,
    height: int,
) -> tuple[int, ...]:
    """A larger fraction keeps every candidate a smaller fraction already chose."""
    if pattern not in PATTERNS:
        raise ValueError(f"unknown corruption pattern {pattern}")
    if not 0.0 <= fraction <= 1.0:
        raise ValueError("fraction must be in [0, 1]")
    if len(points) < (max(eligible) + 1 if eligible else 0):
        raise ValueError("point table is shorter than the eligible indexes")
    count = kept_scorable_count(len(eligible), fraction)
    if pattern == "scattered_random":
        ordered = sorted(eligible, key=lambda index: (_digest_int(seed, index), index))
    else:
        center = cluster_center(seed, width, height)
        ordered = sorted(
            eligible,
            key=lambda index: (
                math.hypot(points[index][0] - center[0], points[index][1] - center[1]),
                index,
            ),
        )
    return tuple(ordered[:count])


def cluster_center(seed: int, width: int, height: int) -> tuple[float, float]:
    """One center shared by the clustered direction controls."""
    digest = hashlib.sha256(f"center:{int(seed)}".encode()).digest()
    x_unit = int.from_bytes(digest[:8], "big") / float(2**64)
    y_unit = int.from_bytes(digest[8:16], "big") / float(2**64)
    return x_unit * float(width), y_unit * float(height)


def offsets_for(
    indexes: tuple[int, ...],
    pattern: str,
    magnitude_px: float,
    seed: int,
) -> tuple[Offset, ...]:
    """Directions depend on the seed and candidate, not on the amplitude."""
    if pattern not in PATTERNS:
        raise ValueError(f"unknown corruption pattern {pattern}")
    if magnitude_px < 0:
        raise ValueError("offset magnitude must be >= 0")
    coherent = pattern == "clustered_coherent"
    shared = _angle(seed, None) if coherent else None
    rows: list[Offset] = []
    for index in indexes:
        angle = shared if shared is not None else _angle(seed, index)
        rows.append(
            Offset(
                index,
                magnitude_px * math.cos(angle),
                magnitude_px * math.sin(angle),
            )
        )
    return tuple(rows)


def apply_target_offsets(
    matches: tuple[MatchPair, ...] | list[MatchPair],
    offsets: tuple[Offset, ...],
    width: int,
    height: int,
    identity: str,
) -> tuple[MatchPair, ...]:
    """Copy every match. Out-of-bounds offsets fail instead of being clipped."""
    by_index = {offset.index: offset for offset in offsets}
    if len(by_index) != len(offsets):
        raise ValueError(f"{identity}: duplicate injected candidate")
    copied: list[MatchPair] = []
    for index, pair in enumerate(matches):
        row = dict(pair)
        offset = by_index.get(index)
        if offset is not None:
            x = float(pair["x_b"]) + offset.dx_px
            y = float(pair["y_b"]) + offset.dy_px
            if not (0.0 <= x < float(width) and 0.0 <= y < float(height)):
                raise ValueError(f"{identity}: offset leaves the image at candidate {index}")
            row["x_b"] = x
            row["y_b"] = y
        copied.append(cast(MatchPair, row))
    return tuple(copied)


def restore_targets(
    altered: tuple[MatchPair, ...],
    original: tuple[MatchPair, ...],
    indexes: tuple[int, ...],
) -> tuple[MatchPair, ...]:
    """Put the original target coordinates back. This is a data-path control."""
    if len(altered) != len(original):
        raise ValueError("restored matches must keep the original candidate count")
    chosen = set(indexes)
    restored: list[MatchPair] = []
    for index, (current, source) in enumerate(zip(altered, original, strict=True)):
        row = dict(current)
        if index in chosen:
            row["x_b"] = float(source["x_b"])
            row["y_b"] = float(source["y_b"])
        restored.append(cast(MatchPair, row))
    return tuple(restored)


def remove_indexes(
    matches: tuple[MatchPair, ...],
    indexes: tuple[int, ...],
) -> tuple[MatchPair, ...]:
    chosen = set(indexes)
    return tuple(pair for index, pair in enumerate(matches) if index not in chosen)


def common_keep(scores: tuple[PairScore, ...] | list[PairScore], fraction: float) -> int:
    """Top-fraction budget on the common finite-score population."""
    population = sum(1 for score in scores if score.scorable and score.spatial is not None)
    return kept_scorable_count(population, fraction)


def ranking_indexes(
    method: str,
    existing: tuple[PairScore, ...],
    fused: tuple[PairScore, ...],
    cues: tuple[MatchCues, ...],
    fraction: float,
) -> tuple[int, ...]:
    """Rank inside the population that has both a fused score and a residual."""
    if method not in RANKED_METHODS:
        raise ValueError(f"unknown ranking method {method}")
    keep = common_keep(existing, fraction)
    if method == "existing":
        return _budget_from_rank(existing, keep, fused_key=True)
    if method == "residual_fusion":
        return _budget_from_rank(fused, keep, fused_key=True)
    return residual_indexes(cues, existing, keep)


def cutoff_indexes(scores: tuple[PairScore, ...], threshold: float) -> tuple[int, ...]:
    return score_indexes(scores, threshold)


def occupied_bins(
    points: tuple[tuple[float, float], ...],
    indexes: tuple[int, ...],
    width: int,
    height: int,
    columns: int = 8,
    rows: int = 6,
) -> int:
    occupied: set[tuple[int, int]] = set()
    for index in indexes:
        x, y = points[index]
        column = min(columns - 1, max(0, int(x / float(width) * columns)))
        row = min(rows - 1, max(0, int(y / float(height) * rows)))
        occupied.add((column, row))
    return len(occupied)


def decision_status(flags: dict[str, bool]) -> str:
    """Map predeclared measurements to one supported conclusion.

    The flags are computed by the experiment. This function does not retune
    a score or choose a favorable case.
    """
    if not flags["restoration_exact"]:
        return "fix_data_path"
    if not flags["zero_unfiltered_accurate"]:
        return "fix_geometry"
    if flags["unfiltered_and_filtered_accurate"]:
        return "ransac_handles_severity"
    if flags["coherent_inliers_and_removal_recovers"] and flags["residual_prior_sensitive"]:
        return "residual_gate_candidate"
    if flags["coherent_inliers_and_removal_recovers"]:
        return "neighborhood_blind_spot"
    if flags["removal_matches_random"]:
        return "support_or_severity"
    if flags["removal_sparse"]:
        return "insufficient_support"
    if flags["threshold_deletes_few"]:
        return "calibrate_one_threshold"
    return "ambiguous_cues"


def _budget_from_rank(
    scores: tuple[PairScore, ...],
    keep: int,
    *,
    fused_key: bool,
) -> tuple[int, ...]:
    if not fused_key:
        raise ValueError("ranking requires the fused score")
    population = [score for score in scores if score.scorable and score.spatial is not None]
    if keep > len(population):
        raise ValueError("ranking budget exceeds the common population")
    ordered = sorted(population, key=lambda score: (-(score.spatial or 0.0), score.index))
    chosen = {score.index for score in ordered[:keep]}
    return tuple(
        score.index
        for score in scores
        if not score.scorable or score.spatial is None or score.index in chosen
    )


def _digest_int(seed: int, index: int) -> int:
    digest = hashlib.sha256(f"mask:{int(seed)}:{int(index)}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def _angle(seed: int, index: int | None) -> float:
    label = f"direction:{int(seed)}" if index is None else f"direction:{int(seed)}:{int(index)}"
    digest = hashlib.sha256(label.encode()).digest()
    return (int.from_bytes(digest[:8], "big") / float(2**64)) * math.tau
