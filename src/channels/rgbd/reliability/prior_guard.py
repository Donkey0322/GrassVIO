"""Depth-valid coverage guard for a reliability selection.

The guard counts points that have usable source depth. Unscorable rows that
stay in the list do not count. A failed check falls back to the same
unfiltered candidates and the same solver seed. Completing after that fallback
is a completion result, not a recovered trajectory.
"""

# NumPy reductions are typed as partially unknown.
# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false
# pyright: reportUnknownVariableType=false

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

import numpy as np

from channels.rgbd.pose.backprojection import DEPTH_UNIT_M, MIN_DEPTH_M, bilinear_depth
from channels.rgbd.reliability.joint_weights import Policy, kept_scorable_count
from channels.rgbd.reliability.scoring import RESIDUAL_SCALE_PX

GRID_COLS = 8
GRID_ROWS = 6
MIN_VALID_POINTS = 20
MIN_GRID_CELLS = 6
SOLVER_ID = "epnp-ransac-2px-3000-iterative-v1"
KEPT = 0
RANKED_OUT = 1
THRESHOLD = 2
BOTH = 3
UNSCORABLE = 4


@dataclass(frozen=True)
class CandidateRank:
    """One screened policy after feasibility is already decided."""

    name: str
    eligible_robust: bool
    eligible_completion: bool
    worst: float
    mean: float


def depth_valid_mask(source_xy: np.ndarray, depth_mm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Usable bilinear depth at the source pixels. Zero depth is missing."""
    source = np.asarray(source_xy, dtype=np.float64)
    if source.ndim != 2 or source.shape[1] != 2:
        raise ValueError("source pixels must have shape (n, 2)")
    depth_m = bilinear_depth(np.asarray(depth_mm, dtype=np.float64) * DEPTH_UNIT_M, source)
    valid = np.isfinite(depth_m) & (depth_m > MIN_DEPTH_M)
    return valid, depth_m


def cell_ids(
    points: np.ndarray,
    width: int,
    height: int,
    cols: int = GRID_COLS,
    rows: int = GRID_ROWS,
) -> np.ndarray:
    """Image-cell id for each point, or -1 when the point is outside the image."""
    if cols <= 0 or rows <= 0 or width <= 0 or height <= 0:
        raise ValueError("grid and image sizes must be positive")
    coords = np.asarray(points, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] != 2:
        raise ValueError("points must have shape (n, 2)")
    column = np.floor(coords[:, 0] / (float(width) / float(cols))).astype(np.int64)
    row = np.floor(coords[:, 1] / (float(height) / float(rows))).astype(np.int64)
    inside = (
        np.isfinite(coords[:, 0])
        & np.isfinite(coords[:, 1])
        & (column >= 0)
        & (column < cols)
        & (row >= 0)
        & (row < rows)
    )
    ids = np.full(len(coords), -1, dtype=np.int64)
    ids[inside] = row[inside] * cols + column[inside]
    return ids


def occupied_cells(ids: np.ndarray) -> int:
    """How many distinct non-negative cell ids are present."""
    values = np.asarray(ids, dtype=np.int64).reshape(-1)
    if len(values) == 0:
        return 0
    return int(np.count_nonzero(np.unique(values) >= 0))


def checkerboard_masks(ids: np.ndarray, cols: int = GRID_COLS) -> tuple[np.ndarray, np.ndarray]:
    """Even cells are the fit set and odd cells are the check set."""
    values = np.asarray(ids, dtype=np.int64).reshape(-1)
    inside = values >= 0
    parity = np.zeros(len(values), dtype=bool)
    parity[inside] = ((values[inside] % cols) + (values[inside] // cols)) % 2 == 0
    return inside & parity, inside & ~parity


def exclusion_codes(
    scores: np.ndarray,
    scorable: np.ndarray,
    threshold: float,
    retain: float,
) -> np.ndarray:
    """Why each candidate was kept or dropped.

    Codes are kept, ranked out, below threshold, both, or unscorable. A point
    below the threshold and outside the ranked prefix is ``both``.
    """
    if not math.isfinite(threshold):
        raise ValueError("threshold must be finite")
    values = np.asarray(scores, dtype=np.float64).reshape(-1)
    mask = np.asarray(scorable, dtype=bool).reshape(-1)
    if len(values) != len(mask):
        raise ValueError("scores and scorable must have the same length")
    codes = np.full(len(values), UNSCORABLE, dtype=np.int8)
    pool = np.flatnonzero(mask)
    if len(pool) == 0:
        return codes
    rank_score = np.where(np.isfinite(values[pool]), values[pool], -np.inf)
    order = np.lexsort((pool, -rank_score))
    prefix = np.zeros(len(values), dtype=bool)
    prefix_count = kept_scorable_count(len(pool), retain)
    prefix[pool[order[:prefix_count]]] = True
    below = ~(np.isfinite(values) & (values >= threshold))
    codes[mask & prefix & ~below] = KEPT
    codes[mask & ~prefix & ~below] = RANKED_OUT
    codes[mask & prefix & below] = THRESHOLD
    codes[mask & ~prefix & below] = BOTH
    return codes


def residual_ceiling_px(
    residual_weight: float,
    threshold: float,
    baseline: float = 2.2,
    scale_px: float = RESIDUAL_SCALE_PX,
) -> float | None:
    """Residual magnitude that meets the threshold when every other cue is 1.

    This describes the residual penalty. It is not a selection rule. ``None``
    means the residual weight alone cannot push a perfect other-cue score
    under the threshold.
    """
    if residual_weight < 0 or scale_px <= 0 or not 0.0 < threshold < 1.0:
        raise ValueError("residual ceiling inputs are outside the score definition")
    if not math.isfinite(baseline) or not math.isfinite(residual_weight):
        raise ValueError("baseline and residual weight must be finite")
    if residual_weight == 0.0:
        return None
    logit_min = math.log(threshold / (1.0 - threshold))
    room = baseline - logit_min
    ratio = room / residual_weight
    if ratio >= 1.0:
        return None
    if ratio <= 0.0:
        return 0.0
    return float(-scale_px * math.log(1.0 - ratio))


def guard_trigger(
    valid_count: int,
    cells: int,
    solver_ok: bool,
    *,
    min_valid: int = MIN_VALID_POINTS,
    min_cells: int = MIN_GRID_CELLS,
) -> str:
    """``none`` when the filtered set may keep its pose. Otherwise the cause.

    Solver failure is recorded only after the count and coverage checks pass.
    Depth-invalid leftovers cannot satisfy ``min_valid``.
    """
    if min_valid < 1 or min_cells < 1:
        raise ValueError("guard floors must be positive")
    reasons: list[str] = []
    if valid_count < min_valid:
        reasons.append("valid_count")
    if cells < min_cells:
        reasons.append("coverage")
    if not reasons and not solver_ok:
        reasons.append("solver")
    return "none" if not reasons else "+".join(reasons)


def normalized_error(
    position_m: float,
    orientation_deg: float,
    endpoint_m: float,
) -> float:
    """The existing position, orientation, and endpoint scales, without a failure penalty."""
    return 0.5 * position_m / 0.005 + 0.25 * orientation_deg / 0.1 + 0.25 * endpoint_m / 0.005


def rank_candidates(rows: list[CandidateRank]) -> list[CandidateRank]:
    """Robust feasible policies come first. An incomplete path cannot outrank them.

    The historical failure penalty is not used. A completed but inaccurate path
    stays ahead of a failure only when both are ineligible, and it still cannot
    become the robust choice.
    """

    def key(row: CandidateRank) -> tuple[int, float, float, str]:
        if row.eligible_robust:
            tier = 0
        elif row.eligible_completion:
            tier = 1
        else:
            tier = 2
        worst = row.worst if math.isfinite(row.worst) else math.inf
        mean = row.mean if math.isfinite(row.mean) else math.inf
        return (tier, worst, mean, row.name)

    return sorted(rows, key=key)


def pose_cache_token(
    *,
    recording: str,
    pair_index: int,
    seed: int,
    opencv_version: str,
    solver_id: str,
    indexes: np.ndarray,
    coordinates: np.ndarray,
    depth_mm: np.ndarray,
    camera: np.ndarray,
) -> str:
    """Pose identity includes depth, calibration, and the solver, not only pixels."""
    digest = hashlib.sha256()
    digest.update(recording.encode())
    digest.update(np.int64(pair_index).tobytes())
    digest.update(np.int64(seed).tobytes())
    digest.update(opencv_version.encode())
    digest.update(solver_id.encode())
    digest.update(np.ascontiguousarray(indexes, dtype=np.int64).tobytes())
    digest.update(np.ascontiguousarray(coordinates, dtype=np.float64).tobytes())
    digest.update(np.ascontiguousarray(depth_mm, dtype=np.float64).tobytes())
    digest.update(np.ascontiguousarray(camera, dtype=np.float64).tobytes())
    return digest.hexdigest()


def penalty_terms(
    policy: Policy,
    spatial: np.ndarray,
    deformation: np.ndarray,
    temporal: np.ndarray,
    persistence: np.ndarray,
    residual_only: np.ndarray,
    baseline: float = 2.2,
) -> dict[str, np.ndarray]:
    """Per-candidate penalty ``weight * (1 - cue)``. A missing cue contributes 0."""

    def term(weight: float, cue: np.ndarray) -> np.ndarray:
        values = np.asarray(cue, dtype=np.float64).reshape(-1)
        filled = np.zeros(values.shape, dtype=np.float64)
        finite = np.isfinite(values)
        filled[finite] = weight * (1.0 - values[finite])
        return filled

    spatial_penalty = term(policy.spatial, spatial)
    deformation_penalty = term(policy.deformation, deformation)
    temporal_penalty = term(policy.temporal, temporal)
    persistence_penalty = term(policy.persistence, persistence)
    residual_penalty = term(policy.residual, residual_only)
    logit = (
        baseline
        - spatial_penalty
        - deformation_penalty
        - temporal_penalty
        - persistence_penalty
        - residual_penalty
    )
    return {
        "spatial": spatial_penalty,
        "deformation": deformation_penalty,
        "temporal": temporal_penalty,
        "persistence": persistence_penalty,
        "residual": residual_penalty,
        "logit": logit,
        "score": 1.0 / (1.0 + np.exp(-logit)),
    }


def resolve_guard(
    *,
    uses_guard: bool,
    reference: bool,
    requested_valid: int,
    requested_coverage: int,
    requested_solver_ok: bool | None,
    fallback_solver_ok: bool | None,
    min_valid: int = MIN_VALID_POINTS,
    min_cells: int = MIN_GRID_CELLS,
) -> tuple[str, str, str]:
    """Choose the branch and which candidate set reached the solver.

    The third value is ``requested`` or ``fallback``. A failed fallback still
    names the fallback set: that is the last attempt, and the branch is
    ``failed``. Solver inputs are not RANSAC inliers.
    """
    if not uses_guard:
        return ("reference" if reference else "diagnostic"), "none", "requested"
    precheck = guard_trigger(
        requested_valid,
        requested_coverage,
        True,
        min_valid=min_valid,
        min_cells=min_cells,
    )
    if precheck != "none":
        ok = bool(fallback_solver_ok)
        return ("fallback" if ok else "failed"), precheck, "fallback"
    if requested_solver_ok:
        return "keep", "none", "requested"
    ok = bool(fallback_solver_ok)
    return ("fallback" if ok else "failed"), "solver", "fallback"


def selection_counts(
    indexes: np.ndarray,
    valid: np.ndarray,
    source: np.ndarray,
    scorable: np.ndarray,
    injected: np.ndarray | None,
    width: int,
    height: int,
) -> dict[str, float]:
    """Counts for one candidate set. Injection flags are an offline argument."""
    chosen = np.asarray(indexes, dtype=np.int64).reshape(-1)
    usable = np.asarray(valid, dtype=bool).reshape(-1)
    points = np.asarray(source, dtype=np.float64)
    mask = np.asarray(scorable, dtype=bool).reshape(-1)
    count = len(usable)
    if len(points) != count or len(mask) != count:
        raise ValueError("selection arrays must have one row per candidate")
    if len(chosen) and (int(chosen.min()) < 0 or int(chosen.max()) >= count):
        raise ValueError("selection index is outside the candidate list")
    kept_valid = chosen[usable[chosen]] if len(chosen) else chosen
    coverage = occupied_cells(cell_ids(points[kept_valid], width, height)) if len(kept_valid) else 0
    keep = np.zeros(count, dtype=bool)
    if len(chosen):
        keep[chosen] = True
    injected_scorable = 0
    injected_rejected = 0
    if injected is not None:
        flags = np.asarray(injected, dtype=bool).reshape(-1)
        if len(flags) != count:
            raise ValueError("injection flags must have one row per candidate")
        injected_scorable = int(np.count_nonzero(flags & mask))
        injected_rejected = int(np.count_nonzero(flags & mask & ~keep))
    return {
        "kept_fraction": float(len(chosen) / max(1, count)),
        "valid_count": float(len(kept_valid)),
        "coverage": float(coverage),
        "scorable_count": float(np.count_nonzero(mask[chosen]) if len(chosen) else 0),
        "injected_scorable": float(injected_scorable),
        "injected_rejected": float(injected_rejected),
    }
