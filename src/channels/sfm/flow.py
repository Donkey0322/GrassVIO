"""Anchor-to-window optical flow and the temporal residual filter.

Ported from ``hvsr-uw/grassvio-tools`` ``stitch-map/window_motion.py`` at
``060ba9e56c0a0b40c3110431a84036e1846895eb``. Semantic vegetation cues are not
part of this reconstruction.
"""

# Optical-flow results are only partly covered by the OpenCV stubs.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false, reportArgumentType=false
# pyright: reportCallIssue=false, reportUnnecessaryComparison=false

from __future__ import annotations

from typing import Literal, overload

import cv2
import numpy as np

from channels.sfm.geometry import apply_transform

_LK = {
    "winSize": (21, 21),
    "maxLevel": 3,
    "criteria": (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
}


@overload
def track_window(
    grays: list[np.ndarray],
    *,
    max_features: int = 2000,
    fb_threshold_px: float = 1.0,
    initial_points: np.ndarray | None = None,
    return_ids: Literal[False] = False,
) -> tuple[np.ndarray, int]: ...


@overload
def track_window(
    grays: list[np.ndarray],
    *,
    max_features: int = 2000,
    fb_threshold_px: float = 1.0,
    initial_points: np.ndarray | None = None,
    return_ids: Literal[True],
) -> tuple[np.ndarray, int, np.ndarray]: ...


def track_window(
    grays: list[np.ndarray],
    *,
    max_features: int = 2000,
    fb_threshold_px: float = 1.0,
    initial_points: np.ndarray | None = None,
    return_ids: bool = False,
) -> tuple[np.ndarray, int] | tuple[np.ndarray, int, np.ndarray]:
    """Track sites from the first gray image through the rest of the window."""
    if initial_points is None:
        starts = cv2.goodFeaturesToTrack(
            grays[0], maxCorners=max_features, qualityLevel=0.01, minDistance=7, blockSize=7
        )
    else:
        starts = np.asarray(initial_points, np.float32).reshape(-1, 1, 2)
    if starts is None or len(starts) == 0:
        empty = np.empty((len(grays), 0, 2))
        if return_ids:
            return empty, 0, np.empty(0, dtype=int)
        return empty, 0
    count = len(starts)
    history = np.full((len(grays), count, 2), np.nan)
    history[0] = starts.reshape(-1, 2)
    identities = np.arange(count)
    points = starts
    for step in range(1, len(grays)):
        if len(identities) == 0:
            break
        nxt, status, _err = cv2.calcOpticalFlowPyrLK(
            grays[step - 1], grays[step], points, None, **_LK
        )
        if nxt is None or status is None:
            break
        forward = status.ravel().astype(bool) & np.isfinite(nxt.reshape(-1, 2)).all(axis=1)
        identities, points, nxt = identities[forward], points[forward], nxt[forward]
        if len(identities) == 0:
            break
        back, back_status, _back_err = cv2.calcOpticalFlowPyrLK(
            grays[step], grays[step - 1], nxt, None, **_LK
        )
        if back is None or back_status is None:
            break
        height, width = grays[step].shape
        query = nxt.reshape(-1, 2)
        good = (
            back_status.ravel().astype(bool)
            & np.isfinite(back.reshape(-1, 2)).all(axis=1)
            & (np.linalg.norm(back - points, axis=2).ravel() <= fb_threshold_px)
            & (query[:, 0] >= 0)
            & (query[:, 0] < width)
            & (query[:, 1] >= 0)
            & (query[:, 1] < height)
        )
        identities, points = identities[good], nxt[good]
        history[step, identities] = points.reshape(-1, 2)
    complete = np.isfinite(history).all(axis=(0, 2))
    tracked = history[:, complete]
    if return_ids:
        return tracked, count, np.flatnonzero(complete)
    return tracked, count


def temporal_filter(
    history: np.ndarray,
    camera_models: np.ndarray | None = None,
    residual_threshold_px: float = 1.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Keep tracks whose median camera-compensated residual stays small.

    Without a camera prior, each offset uses an LMedS plane. That plane can
    follow grass that moves together, so the filter is not a wind label.
    """
    if residual_threshold_px <= 0:
        raise ValueError("motion residual threshold must be positive")
    steps, count, _xy = history.shape
    residuals: list[np.ndarray] = []
    for step in range(1, steps):
        if camera_models is not None:
            model = camera_models[step]
        elif count >= 4:
            model, _mask = cv2.findHomography(history[0], history[step], cv2.LMEDS)
        else:
            model = None
        if model is None:
            return np.zeros(count, bool), np.full(count, np.inf)
        predicted = apply_transform(model, history[0])
        residuals.append(np.linalg.norm(predicted - history[step], axis=1))
    scores = np.median(residuals, axis=0) if residuals else np.full(count, np.inf)
    return np.isfinite(scores) & (scores <= residual_threshold_px), scores
