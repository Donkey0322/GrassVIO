"""Two-view parallax check and the ordinary keyframe schedule.

``assess_two_view`` is ported from ``hvsr-uw/grassvio-tools``
``stitch-map/sfm_keyframes.py`` at ``060ba9e56c0a0b40c3110431a84036e1846895eb``.
Pure rotation is not a triangulation baseline. The stride schedule is the
ordinary sampling used for a full recording; the two-view result is stored
beside it and does not silently drop a requested anchor.
"""

# Essential-matrix outputs are only partly covered by the OpenCV stubs.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false, reportArgumentType=false
# pyright: reportCallIssue=false, reportUnnecessaryComparison=false

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from channels.sfm.geometry import apply_transform, fit_homography


def stride_indices(frame_count: int, stride: int, anchor: int | None = None) -> list[int]:
    """Return sorted reconstruction frames, always including 0 and ``anchor``."""
    if frame_count < 2:
        raise ValueError("reconstruction needs at least two frames")
    if stride < 1:
        raise ValueError("positive keyframe stride required")
    if anchor is not None and not 0 <= anchor < frame_count:
        raise ValueError(f"anchor f{anchor} is outside the recording")
    selected = set(range(0, frame_count, stride))
    selected.add(frame_count - 1)
    if anchor is not None:
        selected.add(anchor)
    return sorted(selected)


def assess_two_view(
    src: np.ndarray,
    dst: np.ndarray,
    calibration: np.ndarray,
    min_parallax_deg: float = 2.0,
    min_points: int = 20,
) -> dict[str, Any]:
    """Score whether a match pair has parallax beyond a rotation-only explanation."""
    src = np.asarray(src, float).reshape(-1, 2)
    dst = np.asarray(dst, float).reshape(-1, 2)
    matrix = np.asarray(calibration, float)
    if (
        matrix.shape != (3, 3)
        or not np.isfinite(matrix).all()
        or matrix[0, 0] <= 0
        or matrix[1, 1] <= 0
    ):
        raise ValueError("need a finite camera calibration matrix with positive focal lengths")
    if len(src) != len(dst) or not np.isfinite(np.stack((src, dst))).all():
        raise ValueError("need finite paired coordinates")
    result: dict[str, Any] = {
        "matches": len(src),
        "eligible": False,
        "reason": "too_few_matches",
        "translation_scale": "unknown",
        "min_parallax_deg": min_parallax_deg,
    }
    if len(src) < min_points:
        return result
    homography, mask = fit_homography(src, dst, min_inliers=min_points)
    result["plane_inlier_fraction"] = float(mask.mean()) if mask is not None else 0.0
    result["plane_check"] = (
        "supported" if result["plane_inlier_fraction"] >= 0.8 else "weak_or_nonplanar"
    )
    result["plane_homography"] = homography.tolist() if homography is not None else None
    if homography is not None:
        result["plane_median_error_px"] = float(
            np.median(np.linalg.norm(apply_transform(homography, src) - dst, axis=1))
        )
    inverse = np.linalg.inv(matrix)
    rays_a = np.column_stack((src, np.ones(len(src)))) @ inverse.T
    rays_b = np.column_stack((dst, np.ones(len(dst)))) @ inverse.T
    rays_a /= np.linalg.norm(rays_a, axis=1, keepdims=True)
    rays_b /= np.linalg.norm(rays_b, axis=1, keepdims=True)
    if mask is not None:
        consensus = mask.ravel() != 0
        left, _singular, right = np.linalg.svd(rays_b[consensus].T @ rays_a[consensus])
        correction = np.diag([1.0, 1.0, np.linalg.det(left @ right)])
        rotation = left @ correction @ right
        rotated_pixels = apply_transform(matrix @ rotation @ inverse, src)
        errors = np.linalg.norm(rotated_pixels - dst, axis=1)
        support = np.isfinite(errors) & (errors <= 1.0)
        result["rotation_only_inlier_fraction"] = float(support.mean())
        finite = errors[np.isfinite(errors)]
        result["rotation_only_median_error_px"] = float(np.median(finite)) if len(finite) else None
        if (
            int(support.sum()) >= min_points
            and float(consensus.mean()) >= 0.8
            and float(support[consensus].mean()) >= 0.9
        ):
            result["reason"] = "rotation_only_explains_matches"
            result["R_source_to_target"] = rotation.tolist()
            result["rotation_deg"] = _rotation_deg(rotation)
            return result
    essential, essential_mask = cv2.findEssentialMat(
        src, dst, matrix, method=cv2.RANSAC, prob=0.999, threshold=1.0
    )
    if essential is None or essential_mask is None:
        result["reason"] = "essential_fit_failed"
        return result
    best: tuple[int, np.ndarray, np.ndarray, float] | None = None
    for candidate in np.asarray(essential).reshape(-1, 3, 3):
        count, rotation, translation, cheirality = cv2.recoverPose(
            candidate, src, dst, matrix, mask=essential_mask.copy()
        )
        good = cheirality.ravel() != 0
        if count < min_points:
            continue
        rotated = rays_a @ rotation.T
        angles = np.rad2deg(np.arccos(np.clip(np.sum(rotated * rays_b, axis=1), -1, 1)))
        parallax = float(np.median(angles[good]))
        if best is None or count > best[0]:
            best = (int(count), rotation, translation, parallax)
    if best is None:
        result["reason"] = "no_cheirality_baseline_or_pure_rotation"
        return result
    count, rotation, translation, parallax = best
    result.update(
        cheirality_points=count,
        median_parallax_deg=parallax,
        rotation_deg=_rotation_deg(rotation),
        R_source_to_target=rotation.tolist(),
        t_unit_source_to_target=translation.ravel().tolist(),
        eligible=parallax >= min_parallax_deg,
        reason=(
            "sufficient_angular_baseline"
            if parallax >= min_parallax_deg
            else "insufficient_parallax"
        ),
    )
    if result["plane_check"] == "supported":
        result["caution"] = (
            "planar scene: essential decomposition can be ambiguous; "
            "verify with the plane model and an independent pose"
        )
    return result


def _rotation_deg(rotation: np.ndarray) -> float:
    cosine = float(np.clip((np.trace(rotation) - 1) / 2, -1, 1))
    return float(np.rad2deg(np.arccos(cosine)))
