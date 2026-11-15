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

import math
from collections.abc import Sequence
from typing import Literal

import cv2
import numpy as np

from channels.rgbd.method.patches import corners
from channels.rgbd.reliability.scoring import Sighting

_WINDOW = (21, 21)
_LEVELS = 3
_BACKWARD_PX = 1.5
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID_SIZE = (8, 8)
PREPROCESS_MODES = ("none", "clahe")
Preprocess = Literal["none", "clahe"]


def normalize_preprocess(value: str) -> Preprocess:
    """Return ``value`` when it is a known preprocessing mode."""
    if value == "none" or value == "clahe":
        return value
    raise ValueError("preprocess must be 'none' or 'clahe'")


def follow_corners(
    grays: Sequence[np.ndarray],
    *,
    preprocess: str = "none",
    initial_points: Sequence[Sequence[float]] | np.ndarray | None = None,
) -> tuple[Sighting, ...]:
    """Track points from the first frame for as long as they last.

    The default detects Shi–Tomasi corners on the original first frame.
    ``initial_points`` uses those coordinates instead, and track ids are
    ``0 .. n-1`` in that order. ``preprocess`` changes only the images passed
    to optical flow: ``none`` leaves them, and ``clahe`` applies clip limit
    2.0 with 8 by 8 tiles to each frame. Frame numbers are
    ``0 .. len(grays) - 1``. Sightings carry no depth.
    """
    if len(grays) < 2:
        raise ValueError("following corners needs at least two frames")
    mode = normalize_preprocess(preprocess)
    if initial_points is None:
        seeds = [(float(seed["x"]), float(seed["y"])) for seed in corners(grays[0])]
    else:
        seeds = _parse_points(initial_points, grays[0].shape)
    if not seeds:
        return ()
    prepared = _prepare(grays, mode)
    current = np.array(seeds, dtype=np.float32).reshape(-1, 1, 2)
    alive = np.ones(len(seeds), dtype=bool)
    sightings = [Sighting(index, 0, x, y) for index, (x, y) in enumerate(seeds)]
    previous = prepared[0]
    for frame, gray in enumerate(prepared[1:], start=1):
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


def _prepare(grays: Sequence[np.ndarray], mode: Preprocess) -> Sequence[np.ndarray]:
    """Return the images optical flow should see, without writing into ``grays``."""
    if mode == "none":
        return grays
    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP_LIMIT, tileGridSize=CLAHE_TILE_GRID_SIZE)
    prepared: list[np.ndarray] = []
    for index, gray in enumerate(grays):
        if gray.ndim != 2 or gray.dtype != np.uint8:
            raise ValueError(f"frame {index} must be a uint8 grayscale image for clahe")
        prepared.append(clahe.apply(np.array(gray, copy=True)))
    return prepared


def _parse_points(
    points: Sequence[Sequence[float]] | np.ndarray,
    shape: tuple[int, ...],
) -> list[tuple[float, float]]:
    if isinstance(points, np.ndarray):
        array = np.asarray(points, dtype=np.float64)
        if array.ndim != 2 or array.shape[1] != 2:
            raise ValueError("initial_points array must have shape (n, 2)")
        rows = [(float(x), float(y)) for x, y in array]
    else:
        if isinstance(points, (str, bytes)):
            raise ValueError("initial_points must be a sequence of (x, y) pairs")
        if len(points) == 0:
            raise ValueError("initial_points is empty")
        rows = []
        for index, item in enumerate(points):
            try:
                pair = tuple(item)
                x = float(pair[0])
                y = float(pair[1])
            except (TypeError, ValueError, IndexError) as error:
                raise ValueError(f"initial_points[{index}] must be an (x, y) pair") from error
            if len(pair) != 2:
                raise ValueError(f"initial_points[{index}] must be an (x, y) pair")
            rows.append((x, y))
    if not rows:
        raise ValueError("initial_points is empty")
    height, width = int(shape[0]), int(shape[1])
    for index, (x, y) in enumerate(rows):
        if not math.isfinite(x) or not math.isfinite(y):
            raise ValueError(f"initial_points[{index}] must be finite")
        if not (0.0 <= x < width and 0.0 <= y < height):
            raise ValueError(
                f"initial_points[{index}] ({x}, {y}) is outside the {width}x{height} image"
            )
    return rows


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
