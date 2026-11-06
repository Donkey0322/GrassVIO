"""Follow the same corners from one grayscale frame to the next.

The track is the observed place of a point. Lucas–Kanade proposes the next
place, and a backward check discards a step that does not return to where it
started. A point that fails the check ends there; it is not given a new id.
"""

# calcOpticalFlowPyrLK is not fully typed in the OpenCV stubs.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false, reportCallIssue=false
# pyright: reportArgumentType=false

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

from .patches import corners
from .reliability import Sighting

_WINDOW = (21, 21)
_LEVELS = 3
_BACKWARD_PX = 1.5


def follow_corners(grays: Sequence[np.ndarray]) -> tuple[Sighting, ...]:
    """Track Shi–Tomasi corners from the first frame for as long as they last.

    Frame numbers are ``0 .. len(grays) - 1`` in the order given. Sightings
    carry no depth; the caller attaches that from the depth image.
    """
    if len(grays) < 2:
        raise ValueError("following corners needs at least two frames")
    seeds = corners(grays[0])
    if not seeds:
        return ()
    current = np.array([[seed["x"], seed["y"]] for seed in seeds], dtype=np.float32)
    current = current.reshape(-1, 1, 2)
    alive = np.ones(len(seeds), dtype=bool)
    sightings = [
        Sighting(index, 0, float(seed["x"]), float(seed["y"])) for index, seed in enumerate(seeds)
    ]
    previous = grays[0]
    for frame, gray in enumerate(grays[1:], start=1):
        active = np.flatnonzero(alive)
        if len(active) == 0:
            break
        nxt, status, backward = _step(previous, gray, current[active])
        alive[:] = False
        updated = current.copy()
        for local, track_id in enumerate(active):
            if not bool(status[local]):
                continue
            x = float(nxt[local, 0])
            y = float(nxt[local, 1])
            if backward[local] > _BACKWARD_PX or not _inside(gray.shape, x, y):
                continue
            alive[track_id] = True
            updated[track_id, 0, 0] = x
            updated[track_id, 0, 1] = y
            sightings.append(Sighting(int(track_id), frame, x, y))
        current = updated
        previous = gray
    return tuple(sightings)


def _step(
    previous: np.ndarray,
    gray: np.ndarray,
    points: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return next positions, a keep-mask, and the backward error in pixels."""
    forward, status, _error = cv2.calcOpticalFlowPyrLK(
        previous,
        gray,
        points,
        None,
        winSize=_WINDOW,
        maxLevel=_LEVELS,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
    )
    count = len(points)
    if forward is None or status is None:
        empty = np.zeros((count, 2), dtype=np.float32)
        return empty, np.zeros(count, dtype=bool), np.full(count, np.inf)
    backward, back_status, _error = cv2.calcOpticalFlowPyrLK(
        gray,
        previous,
        forward,
        None,
        winSize=_WINDOW,
        maxLevel=_LEVELS,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
    )
    keep = status.reshape(-1) == 1
    if backward is None or back_status is None:
        return forward.reshape(-1, 2), keep, np.full(count, np.inf)
    gap = np.linalg.norm(backward.reshape(-1, 2) - points.reshape(-1, 2), axis=1)
    keep = keep & (back_status.reshape(-1) == 1)
    return forward.reshape(-1, 2), keep, gap


def _inside(shape: tuple[int, ...], x: float, y: float) -> bool:
    height, width = shape[:2]
    return 0.0 <= x < width and 0.0 <= y < height
