"""Corners that move together stay reliable when the camera is predicted still."""

from __future__ import annotations

import unittest

import numpy as np

from features.follow import follow_corners
from features.recording_score import nearest_stamp, score_tracked_frames
from features.reliability import PredictedMotion
from simulate.camera import COLOR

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

    def test_nearest_stamp_rejects_a_far_frame(self) -> None:
        stamps = [0, 40_000_000, 80_000_000]
        self.assertEqual(nearest_stamp(stamps, 1_000_000, 40_000_000), 0)
        self.assertIsNone(nearest_stamp(stamps, 200_000_000, 40_000_000))


def _still() -> PredictedMotion:
    return PredictedMotion(np.eye(3), np.zeros(3))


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
