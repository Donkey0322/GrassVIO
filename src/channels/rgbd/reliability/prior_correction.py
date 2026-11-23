"""One shared rotation correction for a center-preserving motion prior.

The nominal rotation and translation are an input. The fit does not read the
true bias angle, the bias axis, an injection flag, or a future frame. A zero
rotation is always one of the starts. Rejecting the estimate returns that zero
correction and leaves scoring on the nominal prior.

``R_new = DeltaR @ R_pred`` and ``t_new = -R_new @ C`` with
``C = -R_pred.T @ t_pred``. This keeps the nominal camera-center step. It is
not a general 6-DoF update, and it is not a model of a real IMU.
"""

# NumPy reductions and lstsq are typed as partially unknown.
# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false
# pyright: reportUnknownVariableType=false

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from channels.geometry import rotation_angle_deg
from channels.rgbd.reliability.prior_guard import cell_ids, checkerboard_masks, occupied_cells
from channels.rgbd.reliability.scoring import predict_pixels

MAX_CORRECTION_DEG = 1.5
MAX_STARTS = 32
MAX_ITERATIONS = 40
START_MAGNITUDE_DEG = 0.75
MIN_CHECK_REDUCTION = 0.25
MIN_SUPPORT = 20


@dataclass(frozen=True)
class CorrectionEstimate:
    """The applied correction is zero when ``accepted`` is false.

    ``zero_loss`` is the Tukey loss of the nominal prior, before any step.
    ``start_loss`` is the loss after optimizing the zero start. Acceptance uses
    the check residual, the bound, and candidate disagreement. ``converged`` is
    recorded and is not itself an acceptance rule.
    """

    omega_deg: np.ndarray
    proposed_omega_deg: np.ndarray
    accepted: bool
    reason: str
    correction_deg: float
    on_bound: bool
    disagreement_deg: float
    converged: bool
    fit_median_px: float
    check_median_px: float
    zero_check_median_px: float
    check_reduction: float
    fit_cells: int
    check_cells: int
    fit_points: int
    check_points: int
    fit_loss: float
    zero_loss: float
    start_loss: float


def rodrigues(omega_rad: np.ndarray) -> np.ndarray:
    """Rotation matrix for a rotation vector in radians."""
    vector = np.asarray(omega_rad, dtype=np.float64).reshape(3)
    angle = float(np.linalg.norm(vector))
    if angle == 0.0:
        return np.eye(3, dtype=np.float64)
    direction = vector / angle
    skew = np.array(
        [
            [0.0, -direction[2], direction[1]],
            [direction[2], 0.0, -direction[0]],
            [-direction[1], direction[0], 0.0],
        ],
        dtype=np.float64,
    )
    return np.eye(3) + math.sin(angle) * skew + (1.0 - math.cos(angle)) * (skew @ skew)


def center_preserving_update(
    rotation: np.ndarray,
    translation: np.ndarray,
    omega_rad: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply one rotation while keeping the nominal camera center step."""
    predicted = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
    shift = np.asarray(translation, dtype=np.float64).reshape(3)
    center = -predicted.T @ shift
    updated = rodrigues(omega_rad) @ predicted
    return updated, -updated @ center


def loss_cap_px(noise_median_px: float, focal_px: float, max_correction_deg: float) -> float:
    """Tukey scale from training noise and the predeclared rotation cap.

    The cap's pixel size uses the focal length. It does not use the current
    pair's residual median or the true bias angle.
    """
    if noise_median_px < 0 or focal_px <= 0 or max_correction_deg <= 0:
        raise ValueError("loss scale inputs must be positive")
    motion_px = float(focal_px) * math.radians(max_correction_deg)
    return float(max(4.685 * noise_median_px, motion_px))


def fit_rotation(
    source: np.ndarray,
    target: np.ndarray,
    depth_m: np.ndarray,
    valid: np.ndarray,
    rotation: np.ndarray,
    translation: np.ndarray,
    camera: np.ndarray,
    *,
    loss_c_px: float,
    width: int,
    height: int,
    max_deg: float = MAX_CORRECTION_DEG,
    starts: int = MAX_STARTS,
    iterations: int = MAX_ITERATIONS,
    start_magnitude_deg: float = START_MAGNITUDE_DEG,
    min_check_reduction: float = MIN_CHECK_REDUCTION,
    min_check_cells: int = 6,
    max_disagreement_deg: float = 0.35,
    bound_margin_deg: float = 0.05,
) -> CorrectionEstimate:
    """Fit one rotation on even cells and accept it only from the odd-cell check."""
    if starts < 1 or starts > MAX_STARTS or iterations < 1 or iterations > MAX_ITERATIONS:
        raise ValueError("rotation search exceeds the declared start and iteration caps")
    if loss_c_px <= 0 or max_deg <= 0:
        raise ValueError("loss scale and rotation cap must be positive")
    points = np.asarray(source, dtype=np.float64)
    observed = np.asarray(target, dtype=np.float64)
    depth = np.asarray(depth_m, dtype=np.float64).reshape(-1)
    usable = np.asarray(valid, dtype=bool).reshape(-1)
    if not (len(points) == len(observed) == len(depth) == len(usable)):
        raise ValueError("rotation fit inputs must describe the same candidates")
    ids = cell_ids(points, width, height)
    fit_mask, check_mask = checkerboard_masks(ids)
    fit_mask = fit_mask & usable
    check_mask = check_mask & usable
    fit_points = int(np.count_nonzero(fit_mask))
    check_points = int(np.count_nonzero(check_mask))
    fit_cell_count = occupied_cells(ids[fit_mask]) if fit_points else 0
    check_cell_count = occupied_cells(ids[check_mask]) if check_points else 0
    zero = np.zeros(3, dtype=np.float64)
    zero_check = _median_residual(
        zero, points, observed, depth, check_mask, rotation, translation, camera
    )
    if fit_points < MIN_SUPPORT or check_points < MIN_SUPPORT or check_cell_count < min_check_cells:
        return _estimate(
            zero,
            zero,
            False,
            "support",
            False,
            0.0,
            False,
            math.nan,
            zero_check,
            zero_check,
            0.0,
            fit_cell_count,
            check_cell_count,
            fit_points,
            check_points,
            math.nan,
            math.nan,
            math.nan,
        )
    fit_index = np.flatnonzero(fit_mask)
    base_prediction = _predict_subset(zero, points, depth, fit_index, rotation, translation, camera)
    finite = np.isfinite(base_prediction).all(axis=1)
    fit_index = fit_index[finite]
    if len(fit_index) < MIN_SUPPORT:
        return _estimate(
            zero,
            zero,
            False,
            "support",
            False,
            0.0,
            False,
            math.nan,
            zero_check,
            zero_check,
            0.0,
            fit_cell_count,
            check_cell_count,
            int(len(fit_index)),
            check_points,
            math.nan,
            math.nan,
            math.nan,
        )
    weights = _spatial_weights(ids[fit_index])
    nominal_loss = _tukey_loss(
        _residual_rows(zero, points, observed, depth, fit_index, rotation, translation, camera),
        weights,
        loss_c_px,
    )
    seeds = _starts(starts, start_magnitude_deg, max_deg)
    losses: list[float] = []
    vectors: list[np.ndarray] = []
    converged_flags: list[bool] = []
    for seed in seeds:
        vector, converged, loss = _optimize(
            seed,
            points,
            observed,
            depth,
            fit_index,
            weights,
            rotation,
            translation,
            camera,
            loss_c_px,
            max_deg,
            iterations,
        )
        losses.append(loss)
        vectors.append(vector)
        converged_flags.append(converged)
    best = int(np.argmin(np.asarray(losses)))
    proposed = vectors[best]
    proposed_loss = losses[best]
    start_loss = losses[0]
    disagreement = _disagreement(proposed, vectors, losses, proposed_loss)
    on_bound = float(np.linalg.norm(proposed)) >= max_deg - bound_margin_deg
    check_median = _median_residual(
        proposed, points, observed, depth, check_mask, rotation, translation, camera
    )
    fit_median = _median_residual(
        proposed, points, observed, depth, fit_mask, rotation, translation, camera
    )
    if not math.isfinite(zero_check) or zero_check <= 1e-9:
        reduction = 0.0 if check_median > 1e-6 else 1.0
    else:
        reduction = 1.0 - check_median / zero_check
    reason = "accepted"
    accepted = True
    if on_bound:
        accepted = False
        reason = "bound"
    elif disagreement > max_disagreement_deg:
        accepted = False
        reason = "disagreement"
    elif reduction < min_check_reduction:
        accepted = False
        reason = "check"
    applied = proposed if accepted else zero
    return _estimate(
        applied,
        proposed,
        accepted,
        reason,
        on_bound,
        disagreement,
        converged_flags[best],
        fit_median,
        check_median,
        zero_check,
        reduction,
        fit_cell_count,
        check_cell_count,
        int(len(fit_index)),
        check_points,
        proposed_loss,
        nominal_loss,
        start_loss,
    )


def angle_error_deg(omega_deg: np.ndarray, axis: np.ndarray, bias_deg: float) -> float:
    """Offline angle between the estimated undo and the generator's bias rotation."""
    direction = np.asarray(axis, dtype=np.float64).reshape(3)
    length = float(np.linalg.norm(direction))
    if length == 0.0:
        raise ValueError("bias axis must be nonzero")
    bias = rodrigues(np.radians(bias_deg) * direction / length)
    estimated = rodrigues(np.radians(np.asarray(omega_deg, dtype=np.float64).reshape(3)))
    return float(rotation_angle_deg(estimated @ bias))


def flow_absorbed(
    estimated_flow: np.ndarray,
    true_flow: np.ndarray,
    offsets: np.ndarray,
    injected: np.ndarray,
    correction_deg: float,
    *,
    small_deg: float = 0.25,
    margin: float = 0.1,
) -> bool:
    """Whether the correction agrees with the injected offset more than the true bias flow.

    This is an offline check. A correction at or below ``small_deg`` is not
    called absorbed.
    """
    if correction_deg <= small_deg:
        return False
    cosine_true = _median_cosine(
        estimated_flow, true_flow, np.ones(len(estimated_flow), dtype=bool)
    )
    cosine_injected = _median_cosine(estimated_flow, offsets, np.asarray(injected, dtype=bool))
    if not math.isfinite(cosine_true) or not math.isfinite(cosine_injected):
        return False
    return cosine_injected > cosine_true + margin


def correction_gate(
    rows: list[dict[str, float | str | bool]],
    recordings: list[str],
    *,
    min_clean_reduction: float = MIN_CHECK_REDUCTION,
    max_angle_fraction: float = 0.5,
    max_exact_deg: float = 0.25,
    max_scattered_deg: float = 0.25,
) -> dict[str, object]:
    """Whether the training pairs show a repeatable correction benefit.

    ``rows`` are already aggregated per recording, condition, and prior. The
    caller must pass training recordings only.
    """
    failures: list[str] = []
    for recording in recordings:
        for prior in (0.5, 1.0):
            clean = _row(rows, recording, "clean", prior)
            reduction = float(clean["check_reduction"])
            error = float(clean["angle_error_deg"])
            if reduction < min_clean_reduction or error > max_angle_fraction * prior:
                failures.append(
                    f"{recording} clean {prior:.1f} reduction={reduction:.3f} error={error:.3f}"
                )
        exact = _row(rows, recording, "primary", 0.0)
        if float(exact["correction_deg"]) > max_exact_deg:
            failures.append(f"{recording} primary 0 moved {float(exact['correction_deg']):.3f}")
        for prior in (0.5, 1.0):
            primary = _row(rows, recording, "primary", prior)
            if bool(primary["absorbed"]):
                failures.append(f"{recording} primary {prior:.1f} absorbed")
        scattered = _row(rows, recording, "scattered", 0.0)
        if float(scattered["correction_deg"]) > max_scattered_deg:
            failures.append(f"{recording} scattered moved {float(scattered['correction_deg']):.3f}")
    return {"expand": not failures, "failures": failures}


def _row(
    rows: list[dict[str, float | str | bool]],
    recording: str,
    condition: str,
    prior: float,
) -> dict[str, float | str | bool]:
    for row in rows:
        if (
            row["recording"] == recording
            and row["condition"] == condition
            and float(row["prior_deg"]) == prior
        ):
            return row
    raise ValueError(f"missing correction summary for {recording} {condition} {prior}")


def _estimate(
    applied: np.ndarray,
    proposed: np.ndarray,
    accepted: bool,
    reason: str,
    on_bound: bool,
    disagreement: float,
    converged: bool,
    fit_median: float,
    check_median: float,
    zero_check: float,
    reduction: float,
    fit_cells: int,
    check_cells: int,
    fit_points: int,
    check_points: int,
    fit_loss: float,
    zero_loss: float,
    start_loss: float,
) -> CorrectionEstimate:
    return CorrectionEstimate(
        np.asarray(applied, dtype=np.float64).reshape(3).copy(),
        np.asarray(proposed, dtype=np.float64).reshape(3).copy(),
        accepted,
        reason,
        float(np.linalg.norm(applied)),
        on_bound,
        float(disagreement),
        converged,
        float(fit_median),
        float(check_median),
        float(zero_check),
        float(reduction),
        fit_cells,
        check_cells,
        fit_points,
        check_points,
        float(fit_loss),
        float(zero_loss),
        float(start_loss),
    )


def _starts(count: int, magnitude_deg: float, max_deg: float) -> list[np.ndarray]:
    seeds = [np.zeros(3, dtype=np.float64)]
    directions = _fibonacci(count - 1)
    for direction in directions:
        seeds.append(_project(magnitude_deg * direction, max_deg))
    return seeds


def _fibonacci(count: int) -> np.ndarray:
    if count <= 0:
        return np.zeros((0, 3), dtype=np.float64)
    index = np.arange(count, dtype=np.float64)
    z_value = 1.0 - 2.0 * (index + 0.5) / float(count)
    radius = np.sqrt(np.maximum(0.0, 1.0 - z_value * z_value))
    theta = math.pi * (3.0 - math.sqrt(5.0)) * index
    return np.stack(
        (radius * np.cos(theta), radius * np.sin(theta), z_value),
        axis=1,
    )


def _project(omega_deg: np.ndarray, max_deg: float) -> np.ndarray:
    vector = np.asarray(omega_deg, dtype=np.float64).reshape(3)
    length = float(np.linalg.norm(vector))
    if length <= max_deg or length == 0.0:
        return vector
    return vector * (max_deg / length)


def _spatial_weights(ids: np.ndarray) -> np.ndarray:
    values = np.asarray(ids, dtype=np.int64).reshape(-1)
    weights = np.ones(len(values), dtype=np.float64)
    for cell in np.unique(values):
        if int(cell) < 0:
            continue
        members = values == cell
        weights[members] = 1.0 / float(np.count_nonzero(members))
    total = float(np.sum(weights))
    if total <= 0.0:
        return np.ones(len(values), dtype=np.float64)
    return weights * (len(weights) / total)


def _optimize(
    start: np.ndarray,
    source: np.ndarray,
    target: np.ndarray,
    depth: np.ndarray,
    fit_index: np.ndarray,
    weights: np.ndarray,
    rotation: np.ndarray,
    translation: np.ndarray,
    camera: np.ndarray,
    loss_c_px: float,
    max_deg: float,
    iterations: int,
) -> tuple[np.ndarray, bool, float]:
    current = _project(start, max_deg)
    converged = False
    for _ in range(iterations):
        base = _residual_rows(
            current, source, target, depth, fit_index, rotation, translation, camera
        )
        step = _irls_step(
            current,
            base,
            weights,
            source,
            target,
            depth,
            fit_index,
            rotation,
            translation,
            camera,
            loss_c_px,
        )
        if step is None:
            converged = False
            break
        if float(np.linalg.norm(step)) < 1e-4:
            converged = True
            break
        trial = current
        accepted = False
        base_loss = _tukey_loss(base, weights, loss_c_px)
        for _shrink in range(8):
            candidate = _project(current + step, max_deg)
            candidate_rows = _residual_rows(
                candidate, source, target, depth, fit_index, rotation, translation, camera
            )
            if _tukey_loss(candidate_rows, weights, loss_c_px) <= base_loss + 1e-9:
                trial = candidate
                accepted = True
                break
            step = step * 0.5
        if not accepted:
            converged = False
            break
        if float(np.linalg.norm(trial - current)) < 1e-4:
            current = trial
            converged = True
            break
        current = trial
    final_rows = _residual_rows(
        current, source, target, depth, fit_index, rotation, translation, camera
    )
    return current, converged, _tukey_loss(final_rows, weights, loss_c_px)


def _irls_step(
    current: np.ndarray,
    base: np.ndarray,
    weights: np.ndarray,
    source: np.ndarray,
    target: np.ndarray,
    depth: np.ndarray,
    fit_index: np.ndarray,
    rotation: np.ndarray,
    translation: np.ndarray,
    camera: np.ndarray,
    loss_c_px: float,
) -> np.ndarray | None:
    jacobian = np.zeros((len(base), 2, 3), dtype=np.float64)
    step_deg = 1e-3
    for axis in range(3):
        pert = current.copy()
        pert[axis] += step_deg
        plus = _residual_rows(pert, source, target, depth, fit_index, rotation, translation, camera)
        jacobian[:, :, axis] = (plus - base) / step_deg
    norms = np.linalg.norm(base, axis=1)
    robust = _tukey_weight(norms, loss_c_px) * weights
    solved, status = weighted_least_squares(
        jacobian.reshape(-1, 3), base.reshape(-1), np.repeat(robust, 2)
    )
    if status != "ok" or solved is None:
        return None
    return solved.reshape(3)


def weighted_least_squares(
    design: np.ndarray,
    residual: np.ndarray,
    weights: np.ndarray,
) -> tuple[np.ndarray | None, str]:
    """Solve ``min ||sqrt(w) (J x + r)||``. Each weight is applied once.

    A non-finite value, a negative weight, or a weight vector with no positive
    mass returns no step. That state is not a converged zero update.
    """
    matrix = np.asarray(design, dtype=np.float64)
    target = np.asarray(residual, dtype=np.float64).reshape(-1)
    chosen = np.asarray(weights, dtype=np.float64).reshape(-1)
    if matrix.ndim != 2 or matrix.shape[0] != target.shape[0] or chosen.shape[0] != target.shape[0]:
        return None, "nonfinite"
    if not (np.isfinite(matrix).all() and np.isfinite(target).all() and np.isfinite(chosen).all()):
        return None, "nonfinite"
    if np.any(chosen < 0.0):
        return None, "negative"
    if float(np.sum(chosen)) <= 0.0:
        return None, "unsupported"
    scale = np.sqrt(chosen)
    solved, _, _, _ = np.linalg.lstsq(matrix * scale[:, None], -(target * scale), rcond=None)
    step = np.asarray(solved, dtype=np.float64).reshape(-1)
    if step.shape != (matrix.shape[1],) or not np.isfinite(step).all():
        return None, "nonfinite"
    return step, "ok"


def _residual_rows(
    omega_deg: np.ndarray,
    source: np.ndarray,
    target: np.ndarray,
    depth: np.ndarray,
    indexes: np.ndarray,
    rotation: np.ndarray,
    translation: np.ndarray,
    camera: np.ndarray,
) -> np.ndarray:
    predicted = _predict_subset(omega_deg, source, depth, indexes, rotation, translation, camera)
    rows = target[indexes] - predicted
    rows[~np.isfinite(rows).all(axis=1)] = 0.0
    return rows


def _predict_subset(
    omega_deg: np.ndarray,
    source: np.ndarray,
    depth: np.ndarray,
    indexes: np.ndarray,
    rotation: np.ndarray,
    translation: np.ndarray,
    camera: np.ndarray,
) -> np.ndarray:
    updated_rotation, updated_translation = center_preserving_update(
        rotation, translation, np.radians(omega_deg)
    )
    return predict_pixels(
        source[indexes],
        depth[indexes],
        updated_rotation,
        updated_translation,
        np.asarray(camera, dtype=np.float64),
    )


def _median_residual(
    omega_deg: np.ndarray,
    source: np.ndarray,
    target: np.ndarray,
    depth: np.ndarray,
    mask: np.ndarray,
    rotation: np.ndarray,
    translation: np.ndarray,
    camera: np.ndarray,
) -> float:
    indexes = np.flatnonzero(mask)
    if len(indexes) == 0:
        return math.nan
    rows = _residual_rows(omega_deg, source, target, depth, indexes, rotation, translation, camera)
    norms = np.linalg.norm(rows, axis=1)
    finite = norms[np.isfinite(norms)]
    if len(finite) == 0:
        return math.nan
    return float(np.median(finite))


def _tukey_loss(rows: np.ndarray, weights: np.ndarray, scale_px: float) -> float:
    norms = np.linalg.norm(rows, axis=1)
    finite = np.isfinite(norms)
    if not np.any(finite):
        return 1e9
    rho = _tukey_rho(norms[finite], scale_px)
    chosen = weights[finite]
    return float(np.sum(chosen * rho) / max(float(np.sum(chosen)), 1e-12))


def _tukey_rho(norms: np.ndarray, scale_px: float) -> np.ndarray:
    ratio = np.abs(norms) / scale_px
    loss = np.full(norms.shape, (scale_px * scale_px) / 6.0, dtype=np.float64)
    inside = ratio < 1.0
    clipped = 1.0 - np.square(ratio[inside])
    loss[inside] = (scale_px * scale_px) / 6.0 * (1.0 - clipped**3)
    return loss


def _tukey_weight(norms: np.ndarray, scale_px: float) -> np.ndarray:
    ratio = np.abs(norms) / scale_px
    weight = np.zeros(norms.shape, dtype=np.float64)
    inside = ratio < 1.0
    weight[inside] = np.square(1.0 - np.square(ratio[inside]))
    return weight


def _disagreement(
    best: np.ndarray,
    vectors: list[np.ndarray],
    losses: list[float],
    best_loss: float,
) -> float:
    limit = best_loss * 1.05 + 1e-6
    spread = 0.0
    for vector, loss in zip(vectors, losses, strict=True):
        if loss <= limit:
            spread = max(spread, float(np.linalg.norm(vector - best)))
    return spread


def _median_cosine(left: np.ndarray, right: np.ndarray, mask: np.ndarray) -> float:
    first = np.asarray(left, dtype=np.float64)
    second = np.asarray(right, dtype=np.float64)
    chosen = np.asarray(mask, dtype=bool).reshape(-1)
    if len(first) != len(second) or len(first) != len(chosen):
        raise ValueError("flow arrays must have the same length")
    if not np.any(chosen):
        return math.nan
    a_vec = first[chosen]
    b_vec = second[chosen]
    a_norm = np.linalg.norm(a_vec, axis=1)
    b_norm = np.linalg.norm(b_vec, axis=1)
    usable = (a_norm > 0.2) & (b_norm > 0.2) & np.isfinite(a_norm) & np.isfinite(b_norm)
    if not np.any(usable):
        return math.nan
    cosine = np.sum(a_vec[usable] * b_vec[usable], axis=1) / (a_norm[usable] * b_norm[usable])
    return float(np.median(np.clip(cosine, -1.0, 1.0)))
