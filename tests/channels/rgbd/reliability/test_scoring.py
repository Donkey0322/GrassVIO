# Third-party stubs type OpenCV, NumPy, Matplotlib, or SciPy values as Unknown.
# pyright: reportUnknownMemberType=false
"""Static points survive a wrong ego-motion; a deforming patch does not."""

from __future__ import annotations

import unittest

import numpy as np

from channels.calibration import COLOR
from channels.geometry import euler_rotation
from channels.rgbd.reliability.scoring import (
    LandmarkReliability,
    PredictedMotion,
    Sighting,
    score_landmarks,
)

_FRAMES = 5
_COLUMNS = 12
_ROWS = 9


def _median(values: list[float]) -> float:
    ordered = sorted(values)
    return ordered[len(ordered) // 2]


def _last(
    rows: tuple[LandmarkReliability, ...],
    frame: int = _FRAMES - 1,
) -> list[LandmarkReliability]:
    return [row for row in rows if row.frame == frame]


def _column(track_id: int) -> int:
    return track_id % _COLUMNS


class ReliabilityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.camera = COLOR.matrix()
        self.step_rotation = euler_rotation((1.0, -0.5, 2.0))
        self.step_translation = np.array([0.02, -0.01, 0.03])
        self.sightings = self._static_sightings()

    def _static_sightings(self) -> list[Sighting]:
        columns = np.linspace(100.0, 540.0, _COLUMNS)
        rows = np.linspace(80.0, 400.0, _ROWS)
        grid_x, grid_y = np.meshgrid(columns, rows)
        pixels = np.column_stack([grid_x.ravel(), grid_y.ravel()])
        points = np.linalg.solve(self.camera, np.column_stack([pixels, np.ones(len(pixels))]).T).T
        sightings: list[Sighting] = []
        for frame in range(_FRAMES):
            depth = points[:, 2]
            projected = (self.camera @ points.T).T
            observed = projected[:, :2] / projected[:, 2:3]
            for track_id in range(len(points)):
                sightings.append(
                    Sighting(
                        track_id,
                        frame,
                        float(observed[track_id, 0]),
                        float(observed[track_id, 1]),
                        float(depth[track_id]),
                    )
                )
            points = (self.step_rotation @ points.T).T + self.step_translation
        return sightings

    def _motions(self, rotation: np.ndarray, translation: np.ndarray) -> dict[int, PredictedMotion]:
        motion = PredictedMotion(rotation, translation)
        return {frame: motion for frame in range(_FRAMES - 1)}

    def test_correct_motion_keeps_static_points(self) -> None:
        rows = _last(
            score_landmarks(
                self.sightings,
                self._motions(self.step_rotation, self.step_translation),
                self.camera,
            )
        )
        residuals = [row.residual_px for row in rows if row.residual_px is not None]
        self.assertAlmostEqual(_median(residuals), 0.0, places=6)
        self.assertGreater(_median([row.reliability for row in rows]), 0.85)

    def test_rotation_error_keeps_static_points(self) -> None:
        wrong = euler_rotation((0.0, 3.0, 0.0)) @ self.step_rotation
        motions = self._motions(wrong, self.step_translation)
        rows = score_landmarks(self.sightings, motions, self.camera)
        self._wrong_motion_keeps_the_scene(_last(rows))

    def test_translation_error_keeps_static_points(self) -> None:
        wrong = self.step_translation + np.array([0.08, 0.0, 0.0])
        motions = self._motions(self.step_rotation, wrong)
        rows = score_landmarks(self.sightings, motions, self.camera)
        self._wrong_motion_keeps_the_scene(_last(rows))

    def _wrong_motion_keeps_the_scene(self, rows: list[LandmarkReliability]) -> None:
        residuals = [row.residual_px for row in rows if row.residual_px is not None]
        spreads = [row.neighborhood_px for row in rows if row.neighborhood_px is not None]
        residual_only = [row.residual_only for row in rows if row.residual_only is not None]
        self.assertGreater(_median(residuals), 15.0)
        self.assertLess(_median(spreads), 3.0)
        self.assertLess(max(residual_only), 0.05)
        self.assertGreater(_median([row.reliability for row in rows]), 0.75)

    def test_deforming_patch_is_rejected(self) -> None:
        wind = {track_id for track_id in range(_COLUMNS * _ROWS) if _column(track_id) >= 6}
        noisy = _jitter(self.sightings, wind, np.random.default_rng(0))
        rows = _last(
            score_landmarks(
                noisy,
                self._motions(self.step_rotation, self.step_translation),
                self.camera,
            )
        )
        static = [row for row in rows if _column(row.track_id) <= 2]
        moving = [row for row in rows if _column(row.track_id) >= 9]
        static_spread = [row.neighborhood_px for row in static if row.neighborhood_px is not None]
        moving_spread = [row.neighborhood_px for row in moving if row.neighborhood_px is not None]
        self.assertLess(_median(static_spread), 2.0)
        self.assertGreater(_median(moving_spread), 5.0)
        self.assertGreater(_median([row.reliability for row in static]), 0.8)
        self.assertLess(_median([row.reliability for row in moving]), 0.35)

    def test_one_frame_jump_is_rejected(self) -> None:
        jumped = [
            Sighting(item.track_id, item.frame, item.x + 50.0, item.y, item.depth_m)
            if item.track_id == 0 and item.frame == _FRAMES - 1
            else item
            for item in self.sightings
        ]
        rows = {
            row.track_id: row
            for row in _last(
                score_landmarks(
                    jumped,
                    self._motions(self.step_rotation, self.step_translation),
                    self.camera,
                )
            )
        }
        self.assertLess(rows[0].reliability, 0.3)
        self.assertGreater(rows[1].reliability, 0.85)

    def test_short_track_scores_lower(self) -> None:
        extra = _copy_track(self.sightings, source_id=1, track_id=10_000, frames=(3, 4))
        rows = {
            row.track_id: row
            for row in _last(
                score_landmarks(
                    [*self.sightings, *extra],
                    self._motions(self.step_rotation, self.step_translation),
                    self.camera,
                )
            )
        }
        self.assertLess(rows[10_000].reliability, 0.75)
        self.assertGreater(rows[1].reliability, 0.85)
        self.assertLess(rows[10_000].persistence, rows[1].persistence)

    def test_missing_depth_is_not_a_rejection(self) -> None:
        extra = [
            Sighting(10_001, item.frame, item.x, item.y, None)
            for item in self.sightings
            if item.track_id == 1
        ]
        rows = {
            row.track_id: row
            for row in _last(
                score_landmarks(
                    [*self.sightings, *extra],
                    self._motions(self.step_rotation, self.step_translation),
                    self.camera,
                )
            )
        }
        self.assertIsNone(rows[10_001].residual_px)
        self.assertGreater(rows[10_001].reliability, 0.75)
        self.assertLess(rows[10_001].reliability, rows[1].reliability)

    def test_missing_appearance_matches_a_perfect_one(self) -> None:
        perfect = _copy_track(self.sightings, source_id=1, track_id=10_002, appearance=1.0)
        omitted = _copy_track(self.sightings, source_id=1, track_id=10_003, appearance=None)
        changed = _copy_track(self.sightings, source_id=1, track_id=10_004, appearance=0.0)
        rows = {
            row.track_id: row
            for row in _last(
                score_landmarks(
                    [*self.sightings, *perfect, *omitted, *changed],
                    self._motions(self.step_rotation, self.step_translation),
                    self.camera,
                )
            )
        }
        self.assertAlmostEqual(rows[10_002].reliability, rows[10_003].reliability)
        self.assertLess(rows[10_004].reliability, rows[10_002].reliability - 0.1)

    def test_single_frame_has_no_score(self) -> None:
        only = [item for item in self.sightings if item.frame == 0]
        self.assertEqual(score_landmarks(only, {}, self.camera), ())

    def test_duplicate_sighting_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            score_landmarks([self.sightings[0], self.sightings[0]], {}, self.camera)

    def test_missing_motion_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            score_landmarks(self.sightings, {}, self.camera)


def _jitter(
    sightings: list[Sighting],
    track_ids: set[int],
    rng: np.random.Generator,
) -> list[Sighting]:
    noisy: list[Sighting] = []
    for item in sightings:
        if item.track_id not in track_ids:
            noisy.append(item)
            continue
        noisy.append(
            Sighting(
                item.track_id,
                item.frame,
                item.x + float(rng.normal(0.0, 12.0)),
                item.y + float(rng.normal(0.0, 12.0)),
                item.depth_m,
            )
        )
    return noisy


def _copy_track(
    sightings: list[Sighting],
    source_id: int,
    track_id: int,
    frames: tuple[int, ...] | None = None,
    appearance: float | None = None,
) -> list[Sighting]:
    copies: list[Sighting] = []
    for item in sightings:
        if item.track_id != source_id:
            continue
        if frames is not None and item.frame not in frames:
            continue
        copies.append(Sighting(track_id, item.frame, item.x, item.y, item.depth_m, appearance))
    return copies


if __name__ == "__main__":
    unittest.main()
