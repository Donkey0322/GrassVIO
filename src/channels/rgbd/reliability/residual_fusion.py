"""Optional residual penalty on the existing two-frame reliability score.

``weight == 0`` returns the existing score unchanged. A positive weight subtracts
``weight * (1 - residual_only)`` from that score's logit and applies the sigmoid
again. Labels, wind names, and the prior angle are not inputs.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence

from channels.rgbd.reliability.matches import MatchCues, PairScore

LOCAL_WINDS = ("local_low_area", "local_high_area")
COHERENT_WINDS = ("coherent_low_area", "coherent_high_area")
LOCAL_PRIORS = (0.0, 0.5, 1.0)
COHERENT_PRIORS = (0.0,)


def reliability_with_residual(existing: float, residual_only: float, weight: float) -> float:
    """Return ``sigmoid(logit(existing) - weight * (1 - residual_only))``.

    A zero weight returns ``existing`` itself, including values of 0 or 1.
    """
    if not math.isfinite(weight) or weight < 0.0:
        raise ValueError("residual weight must be finite and >= 0")
    if weight == 0.0:
        return existing
    if not math.isfinite(existing) or not 0.0 < existing < 1.0:
        raise ValueError("existing reliability must be finite and inside (0, 1)")
    if not math.isfinite(residual_only) or not 0.0 <= residual_only <= 1.0:
        raise ValueError("residual-only score must be finite and inside [0, 1]")
    logit = math.log(existing / (1.0 - existing))
    adjusted = logit - weight * (1.0 - residual_only)
    return 1.0 / (1.0 + math.exp(-adjusted))


def adjust_pair_scores(
    scores: Sequence[PairScore],
    cues: Sequence[MatchCues],
    weight: float,
) -> tuple[PairScore, ...]:
    """Apply one residual weight. Zero keeps the original score objects' values."""
    if weight == 0.0:
        return tuple(scores)
    if len(scores) != len(cues):
        raise ValueError("scores and cues must describe the same candidates")
    adjusted: list[PairScore] = []
    for score, cue in zip(scores, cues, strict=True):
        spatial = score.spatial
        residual_only = cue.residual_only
        if spatial is None or residual_only is None or not score.scorable:
            adjusted.append(score)
            continue
        adjusted.append(
            PairScore(
                score.index,
                score.residual_only,
                reliability_with_residual(spatial, residual_only, weight),
                score.scorable,
            )
        )
    return tuple(adjusted)


def _number(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ValueError("expected a number")
    return float(value)


def _whole(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise ValueError("expected an integer")
    return int(value)


def recording_rate(
    rows: Sequence[dict[str, object]],
    model: str,
    wind: str,
    prior: float,
) -> float | None:
    """Dynamic rejection averaged across recordings. An empty class stays unavailable."""
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        if str(row["model"]) != model or str(row["wind"]) != wind:
            continue
        if abs(_number(row["prior"]) - prior) > 1e-9:
            continue
        grouped[str(row["recording"])].append(dict(row))
    rates: list[float] = []
    for group in grouped.values():
        total = sum(_whole(row["dynamic_total"]) for row in group)
        if total == 0:
            continue
        rejected = sum(_whole(row["dynamic_rejected"]) for row in group)
        rates.append(rejected / total)
    if not rates:
        return None
    return sum(rates) / len(rates)


def select_residual_weight(
    rows: Sequence[dict[str, object]],
    weights: Sequence[float],
    allowance: float,
) -> dict[str, object]:
    """Pick one positive weight from development separation rows.

    A weight is eligible when every local-wind cell stays within ``allowance``
    of the zero-weight model and every coherent cell at zero prior improves.
    Ties keep the smaller weight. Labels are already reduced to counts.
    """
    if allowance < 0.0 or not math.isfinite(allowance):
        raise ValueError("local drop allowance must be finite and >= 0")
    baseline = "0.00"
    positive = [float(weight) for weight in weights if float(weight) > 0.0]
    eligible: list[tuple[float, float]] = []
    details: list[dict[str, object]] = []
    for weight in positive:
        model = f"{weight:.2f}"
        local_ok = True
        coherent_gain = 0.0
        coherent_cells = 0
        for wind in LOCAL_WINDS:
            for prior in LOCAL_PRIORS:
                current = recording_rate(rows, model, wind, prior)
                reference = recording_rate(rows, baseline, wind, prior)
                if current is None or reference is None:
                    local_ok = False
                    continue
                if current < reference - allowance:
                    local_ok = False
        for wind in COHERENT_WINDS:
            for prior in COHERENT_PRIORS:
                current = recording_rate(rows, model, wind, prior)
                reference = recording_rate(rows, baseline, wind, prior)
                if current is None or reference is None or current <= reference:
                    local_ok = False
                    continue
                coherent_gain += current - reference
                coherent_cells += 1
        if coherent_cells != len(COHERENT_WINDS) * len(COHERENT_PRIORS):
            local_ok = False
        details.append(
            {
                "weight": weight,
                "eligible": local_ok,
                "coherent_gain": coherent_gain,
            }
        )
        if local_ok:
            eligible.append((coherent_gain, -weight))
    if not eligible:
        return {
            "status": "no_eligible_weight",
            "weight": None,
            "model": None,
            "candidates": details,
        }
    _gain, negative_weight = max(eligible)
    chosen = -negative_weight
    return {
        "status": "selected",
        "weight": chosen,
        "model": f"{chosen:.2f}",
        "candidates": details,
    }
