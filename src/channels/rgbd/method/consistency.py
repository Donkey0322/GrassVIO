"""Which matched pairs share one image shift.

Two frames a few tens of milliseconds apart should move the same scene by
about the same amount. Pairs near that shared shift are kept. Pairs that
jump to a different place are counted separately. This check uses only the
pixel positions, so it does not depend on which descriptor made the pairs.
"""

from __future__ import annotations

from dataclasses import dataclass

from channels.rgbd.method.types import MatchPair

_TOLERANCE_PX = 8.0


@dataclass(frozen=True)
class ShiftAgreement:
    dx: float
    dy: float
    tolerance_px: float
    followed: tuple[MatchPair, ...]
    jumped: tuple[MatchPair, ...]


def agree_on_shift(
    matches: list[MatchPair],
    tolerance_px: float = _TOLERANCE_PX,
) -> ShiftAgreement:
    """Split pairs by how close their motion is to the median motion.

    ``tolerance_px`` is how far a pair may sit from that median, in pixels,
    and still count as following the shift.
    """
    if tolerance_px < 0:
        raise ValueError("tolerance_px must be >= 0")
    if not matches:
        return ShiftAgreement(0.0, 0.0, tolerance_px, (), ())
    dx = median([pair["x_b"] - pair["x_a"] for pair in matches])
    dy = median([pair["y_b"] - pair["y_a"] for pair in matches])
    followed: list[MatchPair] = []
    jumped: list[MatchPair] = []
    for pair in matches:
        if (
            abs((pair["x_b"] - pair["x_a"]) - dx) <= tolerance_px
            and abs((pair["y_b"] - pair["y_a"]) - dy) <= tolerance_px
        ):
            followed.append(pair)
        else:
            jumped.append(pair)
    return ShiftAgreement(dx, dy, tolerance_px, tuple(followed), tuple(jumped))


def median(values: list[float]) -> float:
    """Middle value. Empty input has no middle value."""
    if not values:
        raise ValueError("median of an empty list")
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2 == 1:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def median_or_none(values: list[float]) -> float | None:
    return None if not values else median(values)
