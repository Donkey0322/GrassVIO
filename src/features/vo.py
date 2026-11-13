"""Two-frame RGB-D odometry.

Matched pixels in view 0 are lifted to 3D with view-0 depth, then PnP-RANSAC
finds the motion that puts them where they were matched in view 1. View-1 depth
is used only afterwards, as an independent metric check. Poses use
``P1 = R10 @ P0 + t10`` in meters, the same as the simulator's ``r10`` and ``t10``.

Matches come from whichever feature method is under test. The Lowe ratio is
applied by the caller so every method shares it.
"""

# OpenCV's stubs do not fully cover solvePnPRansac.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false, reportCallIssue=false
# pyright: reportUnnecessaryComparison=false

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from .types import MatchPair

DEPTH_UNIT_M = 0.001
MIN_DEPTH_M = 0.05
MIN_POINTS = 6
RANSAC_PX = 2.0
RANSAC_ITERATIONS = 3000


@dataclass(frozen=True)
class PoseEstimate:
    """``rotation`` and ``translation`` are None when no pose was found."""

    matches: int
    with_depth: int
    inliers: int
    rotation: np.ndarray | None
    translation: np.ndarray | None
    median_reprojection_px: float | None
    median_depth_check_m: float | None
    depth_check_count: int | None = None
    # Indices into the match list. Empty when the pose did not solve.
    inlier_indices: tuple[int, ...] = ()

    @property
    def ok(self) -> bool:
        return self.rotation is not None


@dataclass(frozen=True)
class PoseError:
    rotation_deg: float
    # None for a pure rotation: the true translation has no direction.
    direction_deg: float | None
    translation_m: float


def bilinear_depth(depth_m: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Depth at sub-pixel points. NaN unless all four neighbours have depth."""
    height, width = depth_m.shape
    x, y = points[:, 0], points[:, 1]
    ix, iy = np.floor(x).astype(int), np.floor(y).astype(int)
    z = np.full(len(points), np.nan)
    inside = np.flatnonzero((ix >= 0) & (iy >= 0) & (ix + 1 < width) & (iy + 1 < height))
    xx, yy = ix[inside], iy[inside]
    a, b = x[inside] - xx, y[inside] - yy
    z00, z10 = depth_m[yy, xx], depth_m[yy, xx + 1]
    z01, z11 = depth_m[yy + 1, xx], depth_m[yy + 1, xx + 1]
    valid = (z00 > 0) & (z10 > 0) & (z01 > 0) & (z11 > 0)
    blended = (1 - a) * (1 - b) * z00 + a * (1 - b) * z10 + (1 - a) * b * z01 + a * b * z11
    z[inside[valid]] = blended[valid]
    return z


def backproject(points: np.ndarray, z: np.ndarray, camera_matrix: np.ndarray) -> np.ndarray:
    rays = np.linalg.solve(camera_matrix, np.column_stack([points, np.ones(len(points))]).T).T
    return rays * z[:, None]


def estimate_pose(
    matches: tuple[MatchPair, ...],
    depth0_mm: np.ndarray,
    camera_matrix: np.ndarray,
    depth1_mm: np.ndarray | None = None,
    ransac_px: float = RANSAC_PX,
) -> PoseEstimate:
    """Camera motion from view 0 to view 1. Zero depth is missing, not a distance."""
    failed = PoseEstimate(len(matches), 0, 0, None, None, None, None)
    if len(matches) < MIN_POINTS:
        return failed
    p0 = np.array([(m["x_a"], m["y_a"]) for m in matches], dtype=np.float64)
    p1 = np.array([(m["x_b"], m["y_b"]) for m in matches], dtype=np.float64)
    z0 = bilinear_depth(depth0_mm.astype(np.float64) * DEPTH_UNIT_M, p0)
    valid = np.flatnonzero(np.isfinite(z0) & (z0 > MIN_DEPTH_M))
    if len(valid) < MIN_POINTS:
        return PoseEstimate(len(matches), len(valid), 0, None, None, None, None)

    object_points = backproject(p0[valid], z0[valid], camera_matrix)
    found, rvec, tvec, inliers = cv2.solvePnPRansac(
        object_points,
        p1[valid],
        camera_matrix,
        None,
        flags=cv2.SOLVEPNP_EPNP,
        reprojectionError=ransac_px,
        confidence=0.999,
        iterationsCount=RANSAC_ITERATIONS,
    )
    if not found or inliers is None or len(inliers) < MIN_POINTS:
        return PoseEstimate(len(matches), len(valid), 0, None, None, None, None)
    keep = np.asarray(inliers, dtype=np.intp).ravel()
    _, rvec, tvec = cv2.solvePnP(
        object_points[keep],
        p1[valid[keep]],
        camera_matrix,
        None,
        rvec,
        tvec,
        True,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    rotation, _ = cv2.Rodrigues(rvec)
    translation = np.asarray(tvec, dtype=np.float64).ravel()
    projected, _ = cv2.projectPoints(object_points[keep], rvec, tvec, camera_matrix, None)
    reprojection = np.linalg.norm(projected.reshape(-1, 2) - p1[valid[keep]], axis=1)

    depth_check: float | None = None
    depth_count: int | None = None
    if depth1_mm is not None:
        z1 = bilinear_depth(depth1_mm.astype(np.float64) * DEPTH_UNIT_M, p1[valid[keep]])
        both = np.flatnonzero(np.isfinite(z1) & (z1 > MIN_DEPTH_M))
        depth_count = int(len(both))
        if len(both):
            observed = backproject(p1[valid[keep[both]]], z1[both], camera_matrix)
            predicted = (rotation @ object_points[keep[both]].T).T + translation
            depth_check = float(np.median(np.linalg.norm(predicted - observed, axis=1)))

    return PoseEstimate(
        len(matches),
        len(valid),
        len(keep),
        np.asarray(rotation, dtype=np.float64),
        translation,
        float(np.median(reprojection)),
        depth_check,
        depth_count,
        tuple(int(index) for index in valid[keep]),
    )


def format_float64(value: float) -> str:
    """Text that reads back as the same float64 value."""
    return f"{float(value):.17g}"


def rotation_angle_deg(rotation: np.ndarray) -> float:
    """Unsigned angle in degrees. The sine term keeps a small rotation intact."""
    matrix = np.asarray(rotation, dtype=np.float64)
    cosine = (float(np.trace(matrix)) - 1.0) / 2.0
    sine = 0.5 * math.sqrt(
        (matrix[2, 1] - matrix[1, 2]) ** 2
        + (matrix[0, 2] - matrix[2, 0]) ** 2
        + (matrix[1, 0] - matrix[0, 1]) ** 2
    )
    return math.degrees(math.atan2(sine, cosine))


def pose_error(
    estimate: PoseEstimate,
    rotation_gt: np.ndarray,
    translation_gt: np.ndarray,
) -> PoseError | None:
    """Rotation angle, translation direction angle, and translation distance error."""
    if estimate.rotation is None or estimate.translation is None:
        return None
    delta = estimate.rotation @ rotation_gt.T
    t_est = estimate.translation.ravel()
    t_gt = np.asarray(translation_gt, dtype=np.float64).ravel()
    norm_est, norm_gt = float(np.linalg.norm(t_est)), float(np.linalg.norm(t_gt))
    direction: float | None = None
    if norm_est >= 1e-12 and norm_gt >= 1e-9:
        cos_t = max(-1.0, min(1.0, float(t_est @ t_gt) / (norm_est * norm_gt)))
        direction = math.degrees(math.acos(cos_t))
    return PoseError(rotation_angle_deg(delta), direction, float(np.linalg.norm(t_est - t_gt)))
