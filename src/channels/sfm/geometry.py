"""Pixel homography used by the two-view keyframe check.

Ported from ``hvsr-uw/grassvio-tools`` ``stitch-map/geometry.py`` at
``060ba9e56c0a0b40c3110431a84036e1846895eb``.
"""

# OpenCV and NumPy stubs leave several geometry results partially unknown.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false, reportArgumentType=false
# pyright: reportCallIssue=false, reportUnnecessaryComparison=false

from __future__ import annotations

import cv2
import numpy as np


def apply_transform(homography: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Apply a 3x3 homography to Nx2 pixel coordinates."""
    source = np.asarray(points, dtype=float).reshape(-1, 2)
    lifted = np.column_stack((source, np.ones(len(source)))) @ np.asarray(homography).T
    with np.errstate(divide="ignore", invalid="ignore"):
        return lifted[:, :2] / lifted[:, 2:3]


def hartley_transform(points: np.ndarray) -> np.ndarray:
    """Hartley normalization that puts the point cloud near the unit circle."""
    cloud = np.asarray(points, dtype=float).reshape(-1, 2)
    center = cloud.mean(axis=0)
    distance = np.linalg.norm(cloud - center, axis=1).mean()
    if not np.isfinite(distance) or distance < 1e-10:
        raise ValueError("coincident or non-finite homography points")
    scale = np.sqrt(2) / distance
    return np.array([[scale, 0, -scale * center[0]], [0, scale, -scale * center[1]], [0, 0, 1.0]])


def fit_homography(
    src: np.ndarray,
    dst: np.ndarray,
    *,
    normalize: bool = True,
    threshold_px: float = 3.0,
    min_inliers: int = 4,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Map ``src`` to ``dst``. The threshold and mask are always in pixels.

    A failed fit returns ``(None, None)`` and is never treated as an identity pose.
    """
    src = np.asarray(src, dtype=float).reshape(-1, 2)
    dst = np.asarray(dst, dtype=float).reshape(-1, 2)
    if threshold_px <= 0 or min_inliers < 4:
        raise ValueError("positive threshold and at least four inliers required")
    if len(src) != len(dst):
        raise ValueError("source and destination lengths differ")
    if len(src) < min_inliers or not np.isfinite(np.stack((src, dst))).all():
        return None, None
    if any(np.linalg.matrix_rank(cloud - cloud.mean(axis=0)) < 2 for cloud in (src, dst)):
        return None, None
    try:
        left = hartley_transform(src) if normalize else np.eye(3)
        right = hartley_transform(dst) if normalize else np.eye(3)
        normalized, _mask = cv2.findHomography(
            apply_transform(left, src),
            apply_transform(right, dst),
            cv2.RANSAC,
            threshold_px * right[0, 0],
            maxIters=5000,
            confidence=0.999,
        )
        if normalized is None:
            return None, None
        homography = np.linalg.inv(right) @ normalized @ left
        if not np.isfinite(homography).all() or abs(homography[2, 2]) < 1e-12:
            return None, None
        homography = homography / homography[2, 2]
        errors = np.linalg.norm(apply_transform(homography, src) - dst, axis=1)
        keep = np.isfinite(errors) & (errors <= threshold_px)
        if int(keep.sum()) < min_inliers:
            return None, None
        refined_left, refined_right = hartley_transform(src[keep]), hartley_transform(dst[keep])
        refined, _unused = cv2.findHomography(
            apply_transform(refined_left, src[keep]),
            apply_transform(refined_right, dst[keep]),
            0,
        )
        if refined is not None:
            candidate = np.linalg.inv(refined_right) @ refined @ refined_left
            if abs(candidate[2, 2]) > 1e-12:
                candidate = candidate / candidate[2, 2]
                refined_error = np.linalg.norm(apply_transform(candidate, src) - dst, axis=1)
                if np.isfinite(refined_error[keep]).all() and np.mean(
                    refined_error[keep] ** 2
                ) <= np.mean(errors[keep] ** 2):
                    homography, errors = candidate, refined_error
        keep = np.isfinite(errors) & (errors <= threshold_px)
        if int(keep.sum()) < min_inliers or np.linalg.matrix_rank(homography) < 3:
            return None, None
        return homography, keep.astype(np.uint8).reshape(-1, 1)
    except (cv2.error, np.linalg.LinAlgError, ValueError):
        return None, None
