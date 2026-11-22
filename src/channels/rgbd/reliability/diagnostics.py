"""Point-level separation of static and moving correspondences.

Higher scores mean more reliable. Residual-only is ``exp(-residual_px / scale)``,
the same monotonic map the scorer already uses. Thresholds chosen from labeled
static points are diagnostic. They are not a deployable policy.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

STATIC = "static-correct"
DYNAMIC = "dynamic-correct"
MISMATCHED = "mismatched"
INVISIBLE = "invisible"
UNAVAILABLE = "unavailable"
SEPARABLE = (STATIC, DYNAMIC)


@dataclass(frozen=True)
class OperatingPoint:
    """A static-retention threshold and the retention ties actually produce."""

    threshold: float
    static_retention: float
    static_kept: int
    static_total: int
    exact_target: bool


@dataclass(frozen=True)
class ClassCounts:
    static_correct: int = 0
    dynamic_correct: int = 0
    mismatched: int = 0
    invisible: int = 0
    unavailable: int = 0

    @property
    def labeled(self) -> int:
        return self.static_correct + self.dynamic_correct + self.mismatched


def diagnostic_category(
    *,
    unavailable: bool,
    invisible: bool,
    correspondence_correct: bool,
    dynamic: bool,
) -> str:
    """Map truth flags onto the diagnostic categories.

    An incorrect match stays mismatched even when the material also moved.
    """
    if unavailable:
        return UNAVAILABLE
    if invisible:
        return INVISIBLE
    if correspondence_correct and not dynamic:
        return STATIC
    if correspondence_correct and dynamic:
        return DYNAMIC
    return MISMATCHED


def static_operating_point(
    static_scores: list[float], minimum_retention: float = 0.90
) -> OperatingPoint:
    """Most restrictive threshold that keeps at least ``minimum_retention``.

    Ties are kept together. The reported retention can therefore exceed the target.
    """
    if not 0 < minimum_retention <= 1:
        raise ValueError("minimum retention must be in (0, 1]")
    if not static_scores:
        raise ValueError("static operating point needs static-correct scores")
    total = len(static_scores)
    minimum_keep = math.ceil(minimum_retention * total - 1e-12)
    for threshold in sorted(set(static_scores), reverse=True):
        kept = sum(score >= threshold for score in static_scores)
        if kept >= minimum_keep:
            return OperatingPoint(
                threshold,
                kept / total,
                kept,
                total,
                abs(kept / total - minimum_retention) <= 1e-12,
            )
    raise ValueError("no threshold retains the requested static points")


def rejection_rate(scores: list[float], threshold: float) -> tuple[int, int, float | None]:
    """Fraction of scores strictly below ``threshold``. Empty input is unavailable."""
    if not scores:
        return 0, 0, None
    rejected = sum(score < threshold for score in scores)
    return rejected, len(scores), rejected / len(scores)


def intersection_mask(
    residual: list[float | None],
    fused: list[float | None],
    categories: list[str],
) -> list[bool]:
    """Candidates where both scores and a separable truth label exist."""
    if not len(residual) == len(fused) == len(categories):
        raise ValueError("score and category lengths differ")
    return [
        residual_score is not None and fused_score is not None and category in SEPARABLE
        for residual_score, fused_score, category in zip(residual, fused, categories, strict=True)
    ]


def rank_auc(scores: list[float], positive: list[bool]) -> float | None:
    """Tie-aware AUC. The positive class is the unreliable one.

    ``scores`` are reliability scores, so a lower score ranks as more unreliable.
    Pairs with equal scores contribute one half. One missing class returns None.
    """
    if len(scores) != len(positive):
        raise ValueError("score and label lengths differ")
    positives = [score for score, flag in zip(scores, positive, strict=True) if flag]
    negatives = [score for score, flag in zip(scores, positive, strict=True) if not flag]
    if not positives or not negatives:
        return None
    favorable = 0.0
    for positive_score in positives:
        for negative_score in negatives:
            if positive_score < negative_score:
                favorable += 1.0
            elif positive_score == negative_score:
                favorable += 0.5
    return favorable / (len(positives) * len(negatives))


def pair_separation(
    residual: list[float | None],
    fused: list[float | None],
    categories: list[str],
    *,
    minimum_retention: float = 0.90,
) -> dict[str, object]:
    """Per-pair class separation on the paired valid population."""
    mask = intersection_mask(residual, fused, categories)
    rows: dict[str, object] = {
        "candidates": len(categories),
        "paired": sum(mask),
        "excluded": len(categories) - sum(mask),
    }
    for name, values in (("residual_only", residual), ("fused", fused)):
        static_scores = [
            float(score)
            for score, category, keep in zip(values, categories, mask, strict=True)
            if keep and category == STATIC and score is not None
        ]
        dynamic_scores = [
            float(score)
            for score, category, keep in zip(values, categories, mask, strict=True)
            if keep and category == DYNAMIC and score is not None
        ]
        if not static_scores or not dynamic_scores:
            rows[name] = None
            continue
        point = static_operating_point(static_scores, minimum_retention)
        rejected, total, fraction = rejection_rate(dynamic_scores, point.threshold)
        positive = [
            category == DYNAMIC for category, keep in zip(categories, mask, strict=True) if keep
        ]
        used = [
            float(score)
            for score, keep in zip(values, mask, strict=True)
            if keep and score is not None
        ]
        rows[name] = {
            "threshold": point.threshold,
            "static_retention": point.static_retention,
            "static_kept": point.static_kept,
            "static_total": point.static_total,
            "exact_target": point.exact_target,
            "dynamic_rejected": rejected,
            "dynamic_total": total,
            "dynamic_rejection": fraction,
            "auc": rank_auc(used, positive),
        }
    return rows
