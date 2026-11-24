"""Fixed-weight policies for contaminated matches.

Scoring uses the stored cues and the weights below. It does not read the
ground-truth pose, the pre-injection coordinate, an injection flag, or a
later frame. Those labels can rank a policy after the kept indexes exist.
A cue that stays at one is not a searched dimension.
"""

# NumPy reductions and SciPy trees are typed as partially unknown.
# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false
# pyright: reportUnknownVariableType=false

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import qmc

from channels.rgbd.reliability.matches import kept_scorable_count
from channels.rgbd.reliability.scoring import TEMPORAL_SCALE_PX, ReliabilityWeights, fused_score
from channels.rgbd.reliability.settings import DEFAULT_OBJECTIVE, ObjectiveSettings

LINK_PX = 2.0
BASELINE = 2.2
THRESHOLDS = (0.50, 0.60, 0.70, 0.80, 0.85)
RETAINS = (0.35, 0.50, 0.70, 0.90)
TEMPORAL_ACTIVE_FRACTION = 0.10
PERSISTENCE_WITHIN_FRAME_STD = 0.05
CLEAN_RETENTION_FLOOR = 0.90
RETENTION_PENALTY = 2.0
REDUCTION_TARGET = 0.80
SPATIAL_MAX = 8.0
DEFORMATION_MAX = 8.0
TEMPORAL_MAX = 8.0
RESIDUAL_MAX = 8.0
PERSISTENCE_MAX = 4.0
PUBLISHED_SPATIAL = 2.25
PUBLISHED_DEFORMATION = 2.25
PUBLISHED_TEMPORAL = 1.5
PUBLISHED_PERSISTENCE = 2.5


@dataclass(frozen=True)
class Policy:
    """One weight vector and the joint keep rule.

    A scorable point is kept only when it is inside the ranked prefix and its
    score is at least ``threshold``. Unscorable points are always kept.
    """

    policy_id: str
    spatial: float
    deformation: float
    temporal: float
    persistence: float
    residual: float
    threshold: float
    retain: float
    origin: str

    def as_dict(self) -> dict[str, float | str]:
        return {
            "policy_id": self.policy_id,
            "spatial": self.spatial,
            "deformation": self.deformation,
            "temporal": self.temporal,
            "persistence": self.persistence,
            "residual": self.residual,
            "threshold": self.threshold,
            "retain": self.retain,
            "origin": self.origin,
        }


def link_predecessors(
    previous_targets: np.ndarray,
    current_sources: np.ndarray,
    radius_px: float = LINK_PX,
) -> np.ndarray:
    """Mutual nearest neighbor from the previous target to the current source.

    The result is the previous candidate index for each current candidate, or
    -1. Identity follows the coordinates. Array position is not an identity.
    Mutual nearest neighbors are one-to-one: a source keeps only the previous
    target that also names it as nearest, and only inside ``radius_px``.
    """
    if radius_px <= 0.0 or not math.isfinite(radius_px):
        raise ValueError("link radius must be positive and finite")
    current = np.asarray(current_sources, dtype=np.float64)
    previous = np.asarray(previous_targets, dtype=np.float64)
    if current.ndim != 2 or current.shape[1] != 2 or previous.ndim != 2 or previous.shape[1] != 2:
        raise ValueError("link coordinates must have shape (n, 2)")
    predecessors = np.full(len(current), -1, dtype=np.int64)
    if len(current) == 0 or len(previous) == 0:
        return predecessors
    to_current_distance, to_current = cKDTree(current).query(previous, k=1)
    to_previous_distance, to_previous = cKDTree(previous).query(current, k=1)
    current_index = np.atleast_1d(np.asarray(to_current, dtype=np.int64))
    current_distance = np.atleast_1d(np.asarray(to_current_distance, dtype=np.float64))
    previous_index = np.atleast_1d(np.asarray(to_previous, dtype=np.int64))
    previous_distance = np.atleast_1d(np.asarray(to_previous_distance, dtype=np.float64))
    for previous_point, distance in enumerate(current_distance):
        slot = int(current_index[previous_point])
        within = float(distance) <= radius_px and float(previous_distance[slot]) <= radius_px
        if within and int(previous_index[slot]) == previous_point:
            predecessors[slot] = previous_point
    return predecessors


def causal_tracks(
    innovations: Sequence[np.ndarray],
    predecessors: Sequence[np.ndarray],
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """Temporal cue, persistence, and innovation count for each pair.

    Pair ``k`` reads innovations on the predecessor chain through pair ``k``.
    Changing a later pair does not change an earlier pair. Fewer than two
    finite innovations leaves the temporal cue at 1. Persistence is
    ``(count + 1) / (pair_index + 2)`` when the current innovation is finite,
    and 1 when the point has no finite innovation.
    """
    if len(innovations) != len(predecessors):
        raise ValueError("each pair needs one predecessor row")
    temporal_rows: list[np.ndarray] = []
    persistence_rows: list[np.ndarray] = []
    count_rows: list[np.ndarray] = []
    previous_count: np.ndarray | None = None
    previous_sum: np.ndarray | None = None
    previous_square: np.ndarray | None = None
    for pair_index, (innovation, predecessor) in enumerate(
        zip(innovations, predecessors, strict=True)
    ):
        values = np.asarray(innovation, dtype=np.float64).reshape(-1)
        links = np.asarray(predecessor, dtype=np.int64).reshape(-1)
        if len(values) != len(links):
            raise ValueError(f"pair {pair_index} innovations and links differ")
        if np.any((links < -1) | (links >= (0 if previous_count is None else len(previous_count)))):
            raise ValueError(f"pair {pair_index} has a predecessor outside the previous pair")
        count = np.zeros(len(values), dtype=np.float64)
        total = np.zeros(len(values), dtype=np.float64)
        square = np.zeros(len(values), dtype=np.float64)
        finite = np.isfinite(values)
        count[finite] = 1.0
        total[finite] = values[finite]
        square[finite] = values[finite] * values[finite]
        if previous_count is not None and previous_sum is not None and previous_square is not None:
            linked = links >= 0
            parent = links[linked]
            count[linked] += previous_count[parent]
            total[linked] += previous_sum[parent]
            square[linked] += previous_square[parent]
        temporal = np.ones(len(values), dtype=np.float64)
        enough = count >= 2.0
        if np.any(enough):
            variance = square[enough] / count[enough] - (total[enough] / count[enough]) ** 2
            temporal[enough] = np.exp(-np.sqrt(np.maximum(variance, 0.0)) / TEMPORAL_SCALE_PX)
        persistence = np.ones(len(values), dtype=np.float64)
        persistence[finite] = (count[finite] + 1.0) / float(pair_index + 2)
        temporal_rows.append(temporal)
        persistence_rows.append(persistence)
        count_rows.append(count)
        previous_count = count
        previous_sum = total
        previous_square = square
    return temporal_rows, persistence_rows, count_rows


def cue_search_flags(
    temporal: Sequence[np.ndarray],
    persistence: Sequence[np.ndarray],
    history_count: Sequence[np.ndarray],
    scorable: Sequence[np.ndarray],
) -> dict[str, float | bool]:
    """Whether temporal and persistence vary enough to be search dimensions.

    Depth and appearance are not decided here. A temporal value is active when
    the point is scorable, has two innovations, and is below 0.999. Persistence
    is searched when the median within-frame standard deviation reaches the
    declared floor.
    """
    active = 0
    scored = 0
    spreads: list[float] = []
    for time_row, persist_row, count_row, mask_row in zip(
        temporal, persistence, history_count, scorable, strict=True
    ):
        mask = np.asarray(mask_row, dtype=bool).reshape(-1)
        scored += int(np.count_nonzero(mask))
        if not np.any(mask):
            continue
        time_values = np.asarray(time_row, dtype=np.float64).reshape(-1)[mask]
        counts = np.asarray(count_row, dtype=np.float64).reshape(-1)[mask]
        active += int(np.count_nonzero((counts >= 2.0) & (time_values < 0.999)))
        persist_values = np.asarray(persist_row, dtype=np.float64).reshape(-1)[mask]
        if len(persist_values) >= 2:
            spreads.append(float(np.std(persist_values)))
    fraction = 0.0 if scored == 0 else active / scored
    median_spread = 0.0 if not spreads else float(np.median(np.asarray(spreads)))
    return {
        "scorable": scored,
        "temporal_active_fraction": fraction,
        "persistence_median_within_frame_std": median_spread,
        "search_temporal": fraction >= TEMPORAL_ACTIVE_FRACTION,
        "search_persistence": median_spread >= PERSISTENCE_WITHIN_FRAME_STD,
    }


def _unit(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    filled = np.ones(array.shape, dtype=np.float64)
    finite = np.isfinite(array)
    filled[finite] = array[finite]
    return filled


def fuse_scores(
    spatial: np.ndarray,
    deformation: np.ndarray,
    temporal: np.ndarray,
    persistence: np.ndarray,
    residual_only: np.ndarray,
    policy: Policy,
    *,
    baseline: float = BASELINE,
) -> np.ndarray:
    """Sigmoid of the baseline minus each weight times one minus the cue.

    A missing cue stays at 1, so its weight deducts nothing. This is the same
    reduction the two-frame score uses for a neutral term.
    """
    if not math.isfinite(baseline):
        raise ValueError("baseline must be finite")
    logit = np.full(np.asarray(spatial).shape, float(baseline), dtype=np.float64)
    logit -= policy.spatial * (1.0 - _unit(spatial))
    logit -= policy.deformation * (1.0 - _unit(deformation))
    logit -= policy.temporal * (1.0 - _unit(temporal))
    logit -= policy.persistence * (1.0 - _unit(persistence))
    logit -= policy.residual * (1.0 - _unit(residual_only))
    return 1.0 / (1.0 + np.exp(-logit))


def historical_scores(
    spatial: np.ndarray,
    deformation: np.ndarray,
    weights: ReliabilityWeights,
) -> np.ndarray:
    """Published two-frame score. Time, persistence, depth, and appearance stay at 1."""
    logit = np.full(np.asarray(spatial).shape, float(weights.baseline), dtype=np.float64)
    logit -= weights.spatial * (1.0 - _unit(spatial))
    logit -= weights.deformation * (1.0 - _unit(deformation))
    return 1.0 / (1.0 + np.exp(-logit))


def select_kept(
    scores: np.ndarray,
    scorable: np.ndarray,
    threshold: float,
    retain: float,
) -> np.ndarray:
    """Kept candidate indexes in ascending order.

    The ranked prefix is ``retain`` of the scorable rows, ties breaking toward
    the earlier index. A prefix row below ``threshold`` is dropped and is not
    replaced. Every unscorable row is kept. No label array is an input.
    """
    if not math.isfinite(threshold):
        raise ValueError("threshold must be finite")
    values = np.asarray(scores, dtype=np.float64).reshape(-1)
    mask = np.asarray(scorable, dtype=bool).reshape(-1)
    if len(values) != len(mask):
        raise ValueError("scores and scorable must have the same length")
    indexes = np.arange(len(values), dtype=np.int64)
    kept = indexes[~mask]
    pool = indexes[mask]
    if len(pool):
        rank_score = np.where(np.isfinite(values[pool]), values[pool], -np.inf)
        order = np.lexsort((pool, -rank_score))
        chosen = pool[order[: kept_scorable_count(len(pool), retain)]]
        chosen = chosen[values[chosen] >= threshold]
        kept = np.concatenate((kept, chosen))
    kept.sort()
    return kept


def threshold_kept(scores: np.ndarray, scorable: np.ndarray, threshold: float) -> np.ndarray:
    """Keep every unscorable row and every scorable row at or above ``threshold``."""
    if not math.isfinite(threshold):
        raise ValueError("threshold must be finite")
    values = np.asarray(scores, dtype=np.float64).reshape(-1)
    mask = np.asarray(scorable, dtype=bool).reshape(-1)
    if len(values) != len(mask):
        raise ValueError("scores and scorable must have the same length")
    indexes = np.arange(len(values), dtype=np.int64)
    keep = (~mask) | (mask & np.isfinite(values) & (values >= threshold))
    return indexes[keep]


def matched_rank_kept(
    rank_values: np.ndarray,
    scorable: np.ndarray,
    scorable_budget: int,
) -> np.ndarray:
    """Keep a fixed number of scorable rows, highest rank first, plus every unscorable row."""
    values = np.asarray(rank_values, dtype=np.float64).reshape(-1)
    mask = np.asarray(scorable, dtype=bool).reshape(-1)
    if len(values) != len(mask):
        raise ValueError("rank values and scorable must have the same length")
    pool = np.flatnonzero(mask)
    if scorable_budget < 0 or scorable_budget > len(pool):
        raise ValueError("matched budget is outside the scorable count")
    rank_score = np.where(np.isfinite(values[pool]), values[pool], -np.inf)
    order = np.lexsort((pool, -rank_score))
    chosen = pool[order[:scorable_budget]]
    kept = np.concatenate((np.flatnonzero(~mask), chosen))
    kept.sort()
    return kept.astype(np.int64)


def matched_random_kept(
    scorable: np.ndarray,
    scorable_budget: int,
    seed: int,
    source_index: int,
    target_index: int,
) -> np.ndarray:
    """Draw the matched scorable budget. The draw depends on the seed and the two frames."""
    mask = np.asarray(scorable, dtype=bool).reshape(-1)
    pool = np.flatnonzero(mask)
    if scorable_budget < 0 or scorable_budget > len(pool):
        raise ValueError("matched budget is outside the scorable count")
    if scorable_budget == 0:
        chosen = np.zeros(0, dtype=np.int64)
    else:
        entropy = np.random.SeedSequence([int(seed), int(source_index), int(target_index)])
        drawn = np.random.default_rng(entropy).choice(pool, size=scorable_budget, replace=False)
        chosen = np.asarray(drawn, dtype=np.int64)
    kept = np.concatenate((np.flatnonzero(~mask), chosen))
    kept.sort()
    return kept


def scorable_budget(kept: np.ndarray, scorable: np.ndarray) -> int:
    """How many kept indexes are scorable."""
    mask = np.asarray(scorable, dtype=bool).reshape(-1)
    indexes = np.asarray(kept, dtype=np.int64).reshape(-1)
    if len(indexes) and (int(indexes.min()) < 0 or int(indexes.max()) >= len(mask)):
        raise ValueError("kept index is outside the candidate list")
    return int(np.count_nonzero(mask[indexes])) if len(indexes) else 0


def screen_score(injected_rejection: float, clean_retention: float) -> float:
    """Training-only rank. A clean retention below 0.90 is penalized, not dropped."""
    if not math.isfinite(injected_rejection) or not math.isfinite(clean_retention):
        raise ValueError("screen rates must be finite")
    deficit = max(0.0, CLEAN_RETENTION_FLOOR - clean_retention)
    return injected_rejection - RETENTION_PENALTY * deficit


def mean_objective(values: Sequence[float]) -> float:
    """Equal-recording mean. A failure penalty stays in the average."""
    if not values:
        raise ValueError("objective mean needs at least one recording")
    numbers = [float(value) for value in values]
    if any(not math.isfinite(number) for number in numbers):
        raise ValueError("objective values must be finite")
    return sum(numbers) / len(numbers)


def objective_or_penalty(
    position_rmse_m: float | None,
    orientation_rms_deg: float | None,
    terminal_position_m: float | None,
    complete: bool,
    objective: ObjectiveSettings = DEFAULT_OBJECTIVE,
) -> float:
    """Incomplete paths score the failure penalty even when a prefix has an error."""
    return objective.value(position_rmse_m, orientation_rms_deg, terminal_position_m, complete)


def passes_guardrail(
    position_rmse_m: float | None,
    orientation_rms_deg: float | None,
    reference_position_m: float | None,
    reference_orientation_deg: float | None,
    complete: bool,
    reference_complete: bool,
    *,
    position_extra_m: float = 0.0005,
    orientation_extra_deg: float = 0.02,
) -> bool:
    """Clean error may exceed the paired unfiltered path by at most the allowance."""
    if not complete or not reference_complete:
        return False
    if (
        position_rmse_m is None
        or orientation_rms_deg is None
        or reference_position_m is None
        or reference_orientation_deg is None
    ):
        return False
    if position_rmse_m > reference_position_m + position_extra_m:
        return False
    if orientation_rms_deg > reference_orientation_deg + orientation_extra_deg:
        return False
    return True


def passes_engineering(
    position_rmse_m: float | None,
    orientation_rms_deg: float | None,
    terminal_position_m: float | None,
    reference_position_m: float | None,
    complete: bool,
    reference_complete: bool,
) -> bool:
    """Primary-condition target: 80 percent lower position RMSE and the fixed limits."""
    if not complete or not reference_complete:
        return False
    if (
        position_rmse_m is None
        or orientation_rms_deg is None
        or terminal_position_m is None
        or reference_position_m is None
    ):
        return False
    if reference_position_m <= 0.0:
        reduced = position_rmse_m <= 0.0
    else:
        reduced = position_rmse_m <= (1.0 - REDUCTION_TARGET) * reference_position_m
    return (
        reduced
        and position_rmse_m <= 0.005
        and orientation_rms_deg <= 0.1
        and terminal_position_m <= 0.005
    )


def assert_training_only(recordings: Sequence[str], allowed: Sequence[str]) -> None:
    """A fold rank may see only its training recordings."""
    extra = sorted(set(recordings) - set(allowed))
    if extra:
        raise ValueError(f"fold saw recordings outside training: {', '.join(extra)}")


def sobol_policies(
    count: int,
    seed: int,
    *,
    search_temporal: bool,
    search_persistence: bool,
) -> tuple[Policy, ...]:
    """Fixed-seed Sobol weights. Discrete threshold and retain share the same draw."""
    if count <= 0:
        raise ValueError("Sobol count must be positive")
    names = ["spatial", "deformation", "residual"]
    limits = [SPATIAL_MAX, DEFORMATION_MAX, RESIDUAL_MAX]
    if search_temporal:
        names.append("temporal")
        limits.append(TEMPORAL_MAX)
    if search_persistence:
        names.append("persistence")
        limits.append(PERSISTENCE_MAX)
    sample = qmc.Sobol(d=len(names) + 2, scramble=True, seed=int(seed)).random(count)
    policies: list[Policy] = []
    for index, row in enumerate(np.asarray(sample, dtype=np.float64)):
        values = {
            name: 0.0 for name in ("spatial", "deformation", "temporal", "persistence", "residual")
        }
        for slot, name in enumerate(names):
            values[name] = round(float(row[slot]) * float(limits[slot]), 6)
        threshold = THRESHOLDS[min(int(float(row[-2]) * len(THRESHOLDS)), len(THRESHOLDS) - 1)]
        retain = RETAINS[min(int(float(row[-1]) * len(RETAINS)), len(RETAINS) - 1)]
        policies.append(
            Policy(
                f"sobol-{index:04d}",
                values["spatial"],
                values["deformation"],
                values["temporal"],
                values["persistence"],
                values["residual"],
                float(threshold),
                float(retain),
                "sobol",
            )
        )
    return tuple(policies)


def control_policies(*, search_temporal: bool, search_persistence: bool) -> tuple[Policy, ...]:
    """Zero, single-cue, leave-one-out, and the published two-frame weights."""
    rows: list[Policy] = [
        _control(
            "control-zero",
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ),
        _control("control-spatial", SPATIAL_MAX, 0.0, 0.0, 0.0, 0.0),
        _control("control-deformation", 0.0, DEFORMATION_MAX, 0.0, 0.0, 0.0),
        _control("control-residual", 0.0, 0.0, 0.0, 0.0, RESIDUAL_MAX),
        _control(
            "control-published",
            PUBLISHED_SPATIAL,
            PUBLISHED_DEFORMATION,
            0.0,
            0.0,
            0.0,
        ),
    ]
    if search_temporal:
        rows.append(_control("control-temporal", 0.0, 0.0, TEMPORAL_MAX, 0.0, 0.0))
    if search_persistence:
        rows.append(_control("control-persistence", 0.0, 0.0, 0.0, PERSISTENCE_MAX, 0.0))
    base_temporal = PUBLISHED_TEMPORAL if search_temporal else 0.0
    base_persistence = PUBLISHED_PERSISTENCE if search_persistence else 0.0
    base = (PUBLISHED_SPATIAL, PUBLISHED_DEFORMATION, base_temporal, base_persistence, 0.0)
    labels = ("spatial", "deformation", "temporal", "persistence", "residual")
    enabled = (True, True, search_temporal, search_persistence, False)
    for label, weight, include in zip(labels, base, enabled, strict=True):
        if not include or weight == 0.0:
            continue
        values = list(base)
        values[labels.index(label)] = 0.0
        rows.append(_control(f"control-loo-{label}", *values))
    return tuple(rows)


def _control(
    policy_id: str,
    spatial: float,
    deformation: float,
    temporal: float,
    persistence: float,
    residual: float,
) -> Policy:
    return Policy(
        policy_id,
        spatial,
        deformation,
        temporal,
        persistence,
        residual,
        0.70,
        0.90,
        "control",
    )


def deduplicate(policies: Sequence[Policy], digests: Sequence[str]) -> tuple[Policy, ...]:
    """Keep one policy per training selection digest. Named controls outrank Sobol draws."""
    if len(policies) != len(digests):
        raise ValueError("each policy needs one selection digest")
    rank = {"control": 0, "sobol": 1}
    chosen: dict[str, Policy] = {}
    for policy, digest in zip(policies, digests, strict=True):
        current = chosen.get(digest)
        if current is None or (rank[policy.origin], policy.policy_id) < (
            rank[current.origin],
            current.policy_id,
        ):
            chosen[digest] = policy
    return tuple(
        sorted(chosen.values(), key=lambda policy: (rank[policy.origin], policy.policy_id))
    )


def quantile_summary(values: np.ndarray) -> dict[str, float]:
    """Finite-value percentiles. An empty sample reports zeros and a zero count."""
    finite = np.asarray(values, dtype=np.float64).reshape(-1)
    finite = finite[np.isfinite(finite)]
    if len(finite) == 0:
        return {"count": 0.0, "p10": 0.0, "p50": 0.0, "p90": 0.0, "mean": 0.0}
    return {
        "count": float(len(finite)),
        "p10": float(np.quantile(finite, 0.10)),
        "p50": float(np.quantile(finite, 0.50)),
        "p90": float(np.quantile(finite, 0.90)),
        "mean": float(np.mean(finite)),
    }


def same_fused_value(spatial: float, deformation: float, weights: ReliabilityWeights) -> float:
    """Scalar published score, for checking the vectorized historical score."""
    return fused_score(spatial, deformation, 1.0, 1.0, 1.0, 1.0, weights)
