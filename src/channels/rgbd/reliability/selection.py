"""Ranked, score, residual, random, and oracle selection for one matched pair.

Ordinary policies never read correspondence truth. The oracle is a separate
function and is not a deployable filter. Weights stay outside this module.
"""

# NumPy's Generator.choice overloads are only partly known.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from channels.rgbd.reliability.matches import (
    MatchCues,
    PairScore,
    kept_scorable_count,
)
from channels.rgbd.reliability.settings import (
    DEFAULT_GUARDRAILS,
    DEFAULT_OBJECTIVE,
    GuardrailSettings,
    ObjectiveSettings,
)

POLICY_VERSION = "reliability-loop-policy-1"
FAILURE_PENALTY = 20.0


@dataclass(frozen=True)
class SelectionPolicy:
    """One named rule. ``parameter`` is a fraction or a score, depending on kind."""

    kind: str
    parameter: float
    seed: int = 0
    budget_of: str = ""
    residual_weight: float = 0.0

    @property
    def policy_id(self) -> str:
        if self.kind == "unfiltered":
            base = "unfiltered"
        elif self.kind == "ranked":
            base = f"ranked-{self.parameter:.2f}"
        elif self.kind == "score":
            base = f"score-{self.parameter:.2f}"
        elif self.kind == "residual":
            base = f"residual-{self.budget_of}"
        elif self.kind == "random":
            base = f"random-{self.seed}-{self.budget_of}"
        elif self.kind == "oracle":
            base = "oracle-static-correct"
        else:
            raise ValueError(f"unknown policy kind {self.kind!r}")
        if self.residual_weight == 0.0:
            return base
        return f"rw{self.residual_weight:.2f}-{base}"


def ranked_indexes(scores: Sequence[PairScore], fraction: float) -> tuple[int, ...]:
    """Keep every unscorable match and the top fused-score fraction."""
    return _prefix_indexes(scores, fraction, _fused_rank)


def score_indexes(scores: Sequence[PairScore], threshold: float) -> tuple[int, ...]:
    """Keep unscorable matches and scorable matches at or above ``threshold``.

    A threshold of 0.80 is not an 80% retention rule.
    """
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("score threshold must be in [0, 1]")
    chosen: list[int] = []
    for score in scores:
        if not score.scorable or (score.spatial is not None and score.spatial >= threshold):
            chosen.append(score.index)
    return tuple(chosen)


def residual_indexes(
    cues: Sequence[MatchCues],
    scores: Sequence[PairScore],
    keep: int,
) -> tuple[int, ...]:
    """Keep ``keep`` scorable matches with the smallest raw residual, plus unscorable."""
    return _budget_indexes(scores, keep, _residual_rank(cues))


def random_indexes(
    scores: Sequence[PairScore],
    keep: int,
    seed: int,
    source_index: int,
    target_index: int,
) -> tuple[int, ...]:
    """Reproducible subset of the scorable indexes, plus every unscorable match."""
    scorable = [score.index for score in scores if score.scorable]
    if keep < 0 or keep > len(scorable):
        raise ValueError("random budget is outside the scorable count")
    if keep == 0:
        drawn: set[int] = set()
    else:
        population = np.array(sorted(scorable), dtype=np.int64)
        entropy = np.random.SeedSequence([int(seed), int(source_index), int(target_index)])
        picked = np.random.default_rng(entropy).choice(population, size=keep, replace=False)
        drawn = {int(item) for item in np.asarray(picked, dtype=np.int64)}
    return tuple(score.index for score in scores if not score.scorable or score.index in drawn)


def oracle_indexes(
    static_correct: Sequence[bool],
    depth_valid: Sequence[bool],
    *,
    minimum: int = 6,
) -> tuple[int, ...] | None:
    """Clean static correspondences only. ``None`` means fewer than ``minimum``."""
    if len(static_correct) != len(depth_valid):
        raise ValueError("oracle labels and depth flags must have the same length")
    chosen = [
        index
        for index, (correct, valid) in enumerate(zip(static_correct, depth_valid, strict=True))
        if correct and valid
    ]
    if len(chosen) < minimum:
        return None
    return tuple(chosen)


def scorable_kept(indexes: Sequence[int], scores: Sequence[PairScore]) -> int:
    kept = set(indexes)
    return sum(1 for score in scores if score.scorable and score.index in kept)


@dataclass(frozen=True)
class PolicyObservation:
    """One completed or failed development case. Confirmation rows are rejected."""

    recording: str
    wind: str
    prior_deg: float
    identity: str
    policy_id: str
    policy_kind: str
    parameter: float
    complete: bool
    position_rmse_m: float | None
    orientation_rms_deg: float | None
    terminal_position_m: float | None
    kept_fraction: float


def choose_policy(
    cases: Sequence[PolicyObservation],
    development_recordings: Sequence[str],
    objective: ObjectiveSettings = DEFAULT_OBJECTIVE,
    guardrails: GuardrailSettings = DEFAULT_GUARDRAILS,
) -> dict[str, object]:
    """Pick an operating policy from development cases only.

    A filtering policy is supported only when it is eligible and its objective
    is lower than unfiltered. Otherwise the status is
    ``no_supported_filtering_policy``.
    """
    objective.validate()
    guardrails.validate()
    allowed = set(development_recordings)
    if not allowed:
        raise ValueError("development recordings are required")
    foreign = sorted({case.recording for case in cases if case.recording not in allowed})
    if foreign:
        names = ", ".join(foreign)
        raise ValueError(f"policy selection cannot read recordings outside development: {names}")
    if not any(case.policy_id == "unfiltered" for case in cases):
        raise ValueError("policy selection requires the unfiltered control")
    grouped: dict[str, list[PolicyObservation]] = {}
    for case in cases:
        grouped.setdefault(case.policy_id, []).append(case)
    unfiltered = grouped["unfiltered"]
    unfiltered_objective = _mean_objective(unfiltered, objective)
    unfiltered_completion = _completion(unfiltered)
    candidates: list[dict[str, object]] = []
    for policy_id, rows in sorted(grouped.items()):
        objective_value_for_rows = _mean_objective(rows, objective)
        completion = _completion(rows)
        reasons: list[str] = []
        if completion + 1e-12 < unfiltered_completion:
            reasons.append("completion is worse than unfiltered")
        if not _guardrails(rows, unfiltered, guardrails):
            reasons.append("no-wind guardrail failed")
        eligible = not reasons
        improves = (
            eligible
            and policy_id != "unfiltered"
            and objective_value_for_rows < unfiltered_objective - 1e-12
        )
        if policy_id == "unfiltered":
            improves = False
        candidates.append(
            {
                "policy_id": policy_id,
                "policy_kind": rows[0].policy_kind,
                "parameter": rows[0].parameter,
                "objective": objective_value_for_rows,
                "completion": completion,
                "kept_fraction": sum(row.kept_fraction for row in rows) / len(rows),
                "eligible": eligible,
                "improves": improves,
                "reasons": reasons,
            }
        )
    supported = [row for row in candidates if row["improves"] is True]
    if not supported:
        choice = "unfiltered"
        status = "no_supported_filtering_policy"
    else:
        choice = str(
            sorted(
                supported,
                key=lambda row: (
                    _as_float(row["objective"]),
                    -_as_float(row["kept_fraction"]),
                    str(row["policy_id"]),
                ),
            )[0]["policy_id"]
        )
        status = "selected"
    return {
        "selection_status": status,
        "selected_policy_id": choice,
        "unfiltered_objective": unfiltered_objective,
        "candidates": candidates,
    }


def objective_value(
    position_rmse_m: float | None,
    orientation_rms_deg: float | None,
    terminal_position_m: float | None,
    complete: bool,
    *,
    failure_penalty: float = FAILURE_PENALTY,
    objective: ObjectiveSettings = DEFAULT_OBJECTIVE,
) -> float:
    """Preregistered development objective. An incomplete path scores the penalty."""
    settings = objective
    if failure_penalty != FAILURE_PENALTY or objective is not DEFAULT_OBJECTIVE:
        settings = ObjectiveSettings(
            position_weight=objective.position_weight,
            orientation_weight=objective.orientation_weight,
            terminal_weight=objective.terminal_weight,
            position_scale_m=objective.position_scale_m,
            orientation_scale_deg=objective.orientation_scale_deg,
            terminal_scale_m=objective.terminal_scale_m,
            failure_penalty=failure_penalty,
        )
    return settings.value(
        position_rmse_m,
        orientation_rms_deg,
        terminal_position_m,
        complete,
    )


def _prefix_indexes(
    scores: Sequence[PairScore],
    fraction: float,
    rank: Callable[[PairScore], tuple[float, int]],
) -> tuple[int, ...]:
    scorable = [score for score in scores if score.scorable]
    keep = kept_scorable_count(len(scorable), fraction)
    ordered = sorted(scorable, key=rank)
    chosen = {score.index for score in ordered[:keep]}
    return tuple(score.index for score in scores if not score.scorable or score.index in chosen)


def _budget_indexes(
    scores: Sequence[PairScore], keep: int, ordered: list[PairScore]
) -> tuple[int, ...]:
    scorable = [score for score in scores if score.scorable]
    if keep < 0 or keep > len(scorable):
        raise ValueError("matched budget is outside the scorable count")
    chosen = {score.index for score in ordered[:keep]}
    return tuple(score.index for score in scores if not score.scorable or score.index in chosen)


def _mean_objective(
    rows: Sequence[PolicyObservation], objective: ObjectiveSettings = DEFAULT_OBJECTIVE
) -> float:
    if not rows:
        return objective.failure_penalty
    cells: dict[tuple[str, str, float], list[float]] = {}
    for row in rows:
        key = (row.recording, row.wind, row.prior_deg)
        cells.setdefault(key, []).append(
            objective.value(
                row.position_rmse_m,
                row.orientation_rms_deg,
                row.terminal_position_m,
                row.complete,
            )
        )
    return sum(sum(values) / len(values) for values in cells.values()) / len(cells)


def _completion(rows: Sequence[PolicyObservation]) -> float:
    if not rows:
        return 0.0
    return sum(1 for row in rows if row.complete) / len(rows)


def _guardrails(
    rows: Sequence[PolicyObservation],
    unfiltered: Sequence[PolicyObservation],
    guardrails: GuardrailSettings = DEFAULT_GUARDRAILS,
) -> bool:
    """No-wind error may not exceed the paired unfiltered case by the configured margin."""
    paired = {row.identity: row for row in unfiltered if row.wind == "none"}
    for row in rows:
        if row.wind != "none":
            continue
        reference = paired.get(row.identity)
        if reference is None or not row.complete or not reference.complete:
            return False
        if (
            row.position_rmse_m is None
            or row.orientation_rms_deg is None
            or reference.position_rmse_m is None
            or reference.orientation_rms_deg is None
        ):
            return False
        if row.position_rmse_m > reference.position_rmse_m + guardrails.position_extra_m:
            return False
        if (
            row.orientation_rms_deg
            > reference.orientation_rms_deg + guardrails.orientation_extra_deg
        ):
            return False
    return True


def _as_float(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("policy metric must be numeric")
    return float(value)


def _fused_rank(score: PairScore) -> tuple[float, int]:
    value = score.spatial if score.spatial is not None else -math.inf
    return (-value, score.index)


def _residual_rank(cues: Sequence[MatchCues]) -> list[PairScore]:
    by_index = {cue.index: cue for cue in cues}
    scorable_scores: list[tuple[float, int, MatchCues]] = []
    for cue in cues:
        if cue.scorable and cue.residual_px is not None:
            scorable_scores.append((cue.residual_px, cue.index, by_index[cue.index]))
    scorable_scores.sort()
    return [PairScore(index, None, None, True) for _residual, index, _cue in scorable_scores]
