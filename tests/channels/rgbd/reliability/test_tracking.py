# Third-party stubs type OpenCV, NumPy, Matplotlib, or SciPy values as Unknown.
# pyright: reportMissingTypeArgument=false, reportUnknownArgumentType=false, reportUnknownMemberType=false, reportUnknownParameterType=false, reportUnknownVariableType=false
"""Corners that move together stay reliable when the camera is predicted still."""

from __future__ import annotations

import math
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from channels.calibration import COLOR
from channels.rgbd.reliability.recording import nearest_stamp, score_tracked_frames
from channels.rgbd.reliability.scoring import PredictedMotion
from channels.rgbd.reliability.tracking import (
    CLAHE_CLIP_LIMIT,
    CLAHE_TILE_GRID_SIZE,
    follow_corners,
)

_COLUMNS = 12
_ROWS = 8


def _board(
    shift: tuple[float, float],
    extra: dict[tuple[int, int], tuple[float, float]],
) -> np.ndarray:
    image = np.zeros((480, 640), dtype=np.uint8)
    for column in range(_COLUMNS):
        for row in range(_ROWS):
            dx, dy = extra.get((column, row), shift)
            x = int(round(40 + column * 50 + dx))
            y = int(round(40 + row * 50 + dy))
            image[y : y + 11, x : x + 11] = 255
    return image


def _median(values: list[float]) -> float:
    ordered = sorted(values)
    return ordered[len(ordered) // 2]


class FollowTests(unittest.TestCase):
    def test_rigid_shift_is_followed(self) -> None:
        frames = [_board((0.0, 0.0), {}), _board((12.0, -5.0), {})]
        sightings = follow_corners(frames)
        steps = _steps(sightings, 0, 1)
        self.assertGreater(len(steps), 20)
        self.assertAlmostEqual(_median([dx for dx, _dy in steps]), 12.0, delta=1.5)
        self.assertAlmostEqual(_median([dy for _dx, dy in steps]), -5.0, delta=1.5)

    def test_smooth_shift_stays_reliable_when_prediction_is_still(self) -> None:
        frames = [_board((0.0, 0.0), {}), _board((12.0, 0.0), {}), _board((24.0, 0.0), {})]
        depths = [np.full(frame.shape, 1.0) for frame in frames]
        motions = {0: _still(), 1: _still()}
        _sightings, scores = score_tracked_frames(frames, depths, motions, COLOR.matrix())
        last = [score for score in scores if score.frame == 2 and score.residual_px is not None]
        self.assertGreater(_median([score.residual_px or 0.0 for score in last]), 8.0)
        self.assertLess(_median([score.residual_only or 0.0 for score in last]), 0.2)
        self.assertGreater(_median([score.reliability for score in last]), 0.75)

    def test_scattered_squares_score_lower_than_the_rigid_side(self) -> None:
        extra = {
            (column, row): (8.0, float((row - 3) * 10))
            for column in range(8, _COLUMNS)
            for row in range(_ROWS)
        }
        later = {key: (value[0] + 8.0, value[1] * 0.2) for key, value in extra.items()}
        frames = [_board((0.0, 0.0), {}), _board((8.0, 0.0), extra), _board((16.0, 0.0), later)]
        depths = [np.full(frame.shape, 1.0) for frame in frames]
        motions = {0: _still(), 1: _still()}
        sightings, scores = score_tracked_frames(frames, depths, motions, COLOR.matrix())
        started = {item.track_id: item.x for item in sightings if item.frame == 0}
        last = [score for score in scores if score.frame == 2]
        left = [score for score in last if started.get(score.track_id, 999.0) < 300]
        right = [score for score in last if started.get(score.track_id, 0.0) > 430]
        self.assertGreater(len(left), 5)
        self.assertGreater(len(right), 5)
        left_score = _median([score.reliability for score in left])
        right_score = _median([score.reliability for score in right])
        right_spread = _median(
            [score.neighborhood_px for score in right if score.neighborhood_px is not None]
        )
        self.assertGreater(left_score, 0.85)
        self.assertLess(right_score, 0.7)
        self.assertLess(right_score, left_score - 0.2)
        self.assertGreater(right_spread, 5.0)

    def test_default_call_matches_explicit_none(self) -> None:
        frames = [_board((0.0, 0.0), {}), _board((12.0, -5.0), {})]
        plain = _places(follow_corners(frames))
        named = _places(follow_corners(frames, preprocess="none"))
        self.assertEqual(plain, named)
        self.assertGreater(len(plain), 20)

    def test_initial_points_keep_order_and_reject_bad_input(self) -> None:
        frames = [_board((0.0, 0.0), {}), _board((12.0, -5.0), {})]
        points = [(45.0, 45.0), (90.0, 45.0)]
        sightings = follow_corners(frames, initial_points=points)
        starts = [item for item in sightings if item.frame == 0]
        self.assertEqual(
            [(item.track_id, item.x, item.y) for item in starts],
            [(0, 45.0, 45.0), (1, 90.0, 45.0)],
        )
        array = np.array(points, dtype=np.float64)
        self.assertEqual(_places(follow_corners(frames, initial_points=array)), _places(sightings))
        with self.assertRaisesRegex(ValueError, "empty"):
            follow_corners(frames, initial_points=[])
        with self.assertRaisesRegex(ValueError, "empty"):
            follow_corners(frames, initial_points=np.zeros((0, 2)))
        with self.assertRaisesRegex(ValueError, "shape"):
            follow_corners(frames, initial_points=np.zeros((2, 3)))
        with self.assertRaisesRegex(ValueError, r"initial_points\[0\]"):
            follow_corners(frames, initial_points=[(1.0, 2.0, 3.0)])
        with self.assertRaisesRegex(ValueError, r"initial_points\[0\]"):
            follow_corners(frames, initial_points=[(10.0,)])
        with self.assertRaisesRegex(ValueError, "outside"):
            follow_corners(frames, initial_points=[(-1.0, 10.0)])
        with self.assertRaisesRegex(ValueError, "finite"):
            follow_corners(frames, initial_points=[(math.nan, 10.0)])
        with self.assertRaisesRegex(ValueError, "preprocess"):
            follow_corners(frames, preprocess="hist")

    def test_fixed_geometry_brightness_change(self) -> None:
        base, dark = _faded_texture()
        point = [(105.0, 85.0)]
        raw = follow_corners([base, dark], initial_points=point)
        clahe = follow_corners([base, dark], preprocess="clahe", initial_points=point)
        self.assertEqual([item.frame for item in raw], [0])
        kept = [item for item in clahe if item.frame == 1]
        self.assertEqual(len(kept), 1)
        self.assertLess(math.hypot(kept[0].x - 105.0, kept[0].y - 85.0), 1.0)
        same = follow_corners([base, base.copy()], preprocess="clahe", initial_points=point)
        arrived = [item for item in same if item.frame == 1][0]
        self.assertLess(math.hypot(arrived.x - 105.0, arrived.y - 85.0), 0.05)

    def test_clahe_leaves_the_input_arrays_unchanged(self) -> None:
        base, dark = _faded_texture()
        shared = base.copy()
        original_shared = shared.copy()
        original_dark = dark.copy()
        follow_corners([shared, shared], preprocess="clahe", initial_points=[(105.0, 85.0)])
        follow_corners([base, dark], preprocess="clahe", initial_points=[(105.0, 85.0)])
        np.testing.assert_array_equal(shared, original_shared)
        np.testing.assert_array_equal(base, _faded_texture()[0])
        np.testing.assert_array_equal(dark, original_dark)

    def test_scoring_forwards_preprocess(self) -> None:
        frames = [_board((0.0, 0.0), {}), _board((4.0, 0.0), {})]
        depths = [np.full(frame.shape, 1.0) for frame in frames]
        with patch(
            "channels.rgbd.reliability.recording.follow_corners", wraps=follow_corners
        ) as followed:
            score_tracked_frames(frames, depths, {0: _still()}, COLOR.matrix(), preprocess="clahe")
        self.assertEqual(followed.call_args.kwargs["preprocess"], "clahe")
        with patch(
            "channels.rgbd.reliability.tracking.cv2.createCLAHE", wraps=cv2.createCLAHE
        ) as created:
            follow_corners(frames, preprocess="clahe", initial_points=[(45.0, 45.0)])
        self.assertEqual(created.call_count, 1)
        self.assertEqual(created.call_args.kwargs["clipLimit"], CLAHE_CLIP_LIMIT)
        self.assertEqual(created.call_args.kwargs["tileGridSize"], CLAHE_TILE_GRID_SIZE)

    def test_nearest_stamp_rejects_a_far_frame(self) -> None:
        stamps = [0, 40_000_000, 80_000_000]
        self.assertEqual(nearest_stamp(stamps, 1_000_000, 40_000_000), 0)
        self.assertIsNone(nearest_stamp(stamps, 200_000_000, 40_000_000))


def _still() -> PredictedMotion:
    return PredictedMotion(np.eye(3), np.zeros(3))


def _places(sightings: tuple) -> list[tuple[int, int, float, float]]:
    return [(item.track_id, item.frame, item.x, item.y) for item in sightings]


def _faded_texture() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(3)
    base = np.full((180, 240), 90, dtype=np.uint8)
    base[70:101, 90:121] = rng.integers(20, 230, size=(31, 31), dtype=np.uint8)
    dark = np.clip(np.rint(0.45 * base.astype(np.float64) + 28.0), 0, 255).astype(np.uint8)
    return base, dark


def _steps(sightings: tuple, source: int, destination: int) -> list[tuple[float, float]]:
    by_frame: dict[int, dict[int, tuple[float, float]]] = {}
    for sighting in sightings:
        by_frame.setdefault(sighting.frame, {})[sighting.track_id] = (sighting.x, sighting.y)
    steps: list[tuple[float, float]] = []
    for track_id, end in by_frame.get(destination, {}).items():
        start = by_frame.get(source, {}).get(track_id)
        if start is None:
            continue
        steps.append((end[0] - start[0], end[1] - start[1]))
    return steps


if __name__ == "__main__":
    unittest.main()
