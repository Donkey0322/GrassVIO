"""Select reliable matches using descriptor ambiguity and image geometry."""

# OpenCV's stubs do not fully cover findHomography.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false, reportCallIssue=false

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from channels.rgbd.method.types import MatchPair, MatchResult


@dataclass(frozen=True)
class SelectionResult:
    ratio_threshold: float
    reprojection_threshold_px: float
    ratio_kept: tuple[MatchPair, ...]
    ratio_rejected: tuple[MatchPair, ...]
    selected: tuple[MatchPair, ...]
    geometric_rejected: tuple[MatchPair, ...]
    homography_found: bool
    homography: np.ndarray | None


def select_matches(
    matches: list[MatchPair],
    ratio_threshold: float = 0.8,
    reprojection_threshold_px: float = 3.0,
) -> SelectionResult:
    """Keep distinctive pairs that agree with one planar image transform.

    A ratio near zero means the best descriptor candidate is much better than
    the second best. RANSAC then fits a homography without knowing ground truth
    and rejects pairs inconsistent with the dominant lawn-plane motion.
    """
    if not 0.0 <= ratio_threshold <= 1.0:
        raise ValueError("ratio_threshold must be between 0 and 1")
    if reprojection_threshold_px <= 0.0:
        raise ValueError("reprojection_threshold_px must be > 0")
    ratio_kept: list[MatchPair] = []
    ratio_rejected: list[MatchPair] = []
    for pair in matches:
        ratio = pair.get("ratio")
        if ratio is not None and ratio <= ratio_threshold:
            ratio_kept.append(pair)
        else:
            ratio_rejected.append(pair)
    if len(ratio_kept) < 4:
        return SelectionResult(
            ratio_threshold,
            reprojection_threshold_px,
            tuple(ratio_kept),
            tuple(ratio_rejected),
            (),
            tuple(ratio_kept),
            False,
            None,
        )

    source = np.array([(pair["x_a"], pair["y_a"]) for pair in ratio_kept], dtype=np.float32)
    target = np.array([(pair["x_b"], pair["y_b"]) for pair in ratio_kept], dtype=np.float32)
    homography, mask = cv2.findHomography(
        source,
        target,
        cv2.RANSAC,
        reprojection_threshold_px,
    )
    if homography is None or mask is None:  # pyright: ignore[reportUnnecessaryComparison]
        return SelectionResult(
            ratio_threshold,
            reprojection_threshold_px,
            tuple(ratio_kept),
            tuple(ratio_rejected),
            (),
            tuple(ratio_kept),
            False,
            None,
        )
    selected: list[MatchPair] = []
    geometric_rejected: list[MatchPair] = []
    flags = np.asarray(mask).reshape(-1)
    for index, pair in enumerate(ratio_kept):
        if bool(flags[index]):
            selected.append(pair)
        else:
            geometric_rejected.append(pair)
    return SelectionResult(
        ratio_threshold,
        reprojection_threshold_px,
        tuple(ratio_kept),
        tuple(ratio_rejected),
        tuple(selected),
        tuple(geometric_rejected),
        True,
        np.asarray(homography, dtype=np.float64),
    )


def selected_result(result: MatchResult, selection: SelectionResult) -> MatchResult:
    """The same detected points, with only selected pairs."""
    return {
        "points_a": result["points_a"],
        "points_b": result["points_b"],
        "matches": list(selection.selected),
    }
