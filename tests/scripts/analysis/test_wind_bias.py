# Third-party stubs type OpenCV, NumPy, Matplotlib, or SciPy values as Unknown.
# Tests call helpers that the production module keeps private.
# pyright: reportPrivateUsage=false, reportUnknownMemberType=false
"""A wrong camera prediction rescores one wind track instead of tracking again."""

from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np

from channels.calibration import COLOR
from channels.geometry import rot_x
from channels.rgbd.reliability.scoring import PredictedMotion, fused_score, score_landmarks
from channels.rgbd.reliability.tracking import follow_corners
from channels.rgbd.simulation.deformation import score_still_wind, wind_frames
from scripts.analysis.rgbd.reliability.wind_bias import (
    AXIS,
    BIAS_DEGREES,
    comparison_points,
    evaluate_gray,
    median_of,
    operating_point,
    predicted_motion,
)
from tests.channels.rgbd.simulation.test_deformation import _lawn


class MotionBiasTests(unittest.TestCase):
    def test_prediction_is_fixed_before_looking_at_scores(self) -> None:
        self.assertEqual(AXIS, "camera_x")
        self.assertEqual(BIAS_DEGREES, (0.0, 0.25, 0.5, 1.0))
        still = predicted_motion(0.0)
        self.assertTrue(np.array_equal(still.rotation, np.eye(3)))
        self.assertTrue(np.array_equal(still.translation, np.zeros(3)))
        tilted = predicted_motion(1.0)
        self.assertTrue(np.allclose(tilted.rotation, rot_x(1.0)))
        self.assertTrue(np.array_equal(tilted.translation, np.zeros(3)))

    def test_ties_stay_together_when_keeping_still_points(self) -> None:
        still = [0.9, 0.9, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2]
        deformed = [0.9, 0.2, 0.1]
        decision = operating_point(still, deformed)
        self.assertEqual(decision.threshold, 0.2)
        self.assertAlmostEqual(decision.still_kept or 0.0, 1.0)
        self.assertAlmostEqual(decision.deformed_rejected or 0.0, 1.0 / 3.0)

        distinct = [index / 10 for index in range(1, 11)]
        decision = operating_point(distinct, [0.2, 0.19])
        self.assertAlmostEqual(decision.threshold or 0.0, 0.2)
        self.assertAlmostEqual(decision.still_kept or 0.0, 0.9)
        self.assertAlmostEqual(decision.deformed_rejected or 0.0, 0.5)

        empty = operating_point([], [0.1])
        self.assertIsNone(empty.threshold)
        self.assertIsNone(empty.deformed_rejected)

    def test_zero_bias_matches_the_still_camera_and_reuses_tracks(self) -> None:
        gray = _lawn()
        camera = COLOR.matrix()
        base = score_still_wind(gray, camera, split_x=320)
        calls: list[tuple[int, np.ndarray, np.ndarray]] = []

        def spy(
            sightings: tuple[object, ...],
            motions: dict[int, PredictedMotion],
            camera_matrix: np.ndarray,
            radius_px: float = 80.0,
        ) -> tuple[object, ...]:
            calls.append(
                (
                    id(sightings),
                    np.array(motions[0].rotation, copy=True),
                    np.array(motions[1].rotation, copy=True),
                )
            )
            return score_landmarks(sightings, motions, camera_matrix, radius_px)  # type: ignore[arg-type]

        with (
            patch(
                "scripts.analysis.rgbd.reliability.wind_bias.wind_frames", wraps=wind_frames
            ) as frames,
            patch(
                "channels.rgbd.reliability.recording.follow_corners", wraps=follow_corners
            ) as followed,
            patch("scripts.analysis.rgbd.reliability.wind_bias.score_landmarks", side_effect=spy),
        ):
            result = evaluate_gray(gray, camera, split_x=320, recording="lawn", frame_index=0)

        self.assertEqual(frames.call_count, 1)
        self.assertEqual(followed.call_count, 1)
        self.assertEqual(len(calls), 4)
        self.assertTrue(all(call[0] == calls[0][0] for call in calls))
        self.assertTrue(all(np.array_equal(call[1], call[2]) for call in calls))
        self.assertTrue(np.array_equal(calls[0][1], np.eye(3)))
        self.assertTrue(np.allclose(calls[1][1], rot_x(0.25)))
        self.assertTrue(np.allclose(calls[2][1], rot_x(0.5)))
        self.assertTrue(np.allclose(calls[3][1], rot_x(1.0)))

        zero = result.biases[0]
        self.assertEqual(result.frame2_still, base.still.count)
        self.assertEqual(result.frame2_deformed, base.wind.count)
        still_full = median_of([point.full for point in zero.points if point.region == "still"])
        self.assertEqual(still_full, base.still.reliability)
        self.assertEqual(
            median_of([point.full for point in zero.points if point.region == "deformed"]),
            base.wind.reliability,
        )
        ids = [
            tuple(point.track_id for point in comparison_points(result, bias))
            for bias in result.biases
        ]
        self.assertEqual(len(set(ids)), 1)
        self.assertGreater(len(ids[0]), 0)
        for point in zero.points[:8]:
            self.assertAlmostEqual(
                point.temporal_off,
                fused_score(
                    point.spatial,
                    point.deformation,
                    1.0,
                    point.persistence,
                    point.depth,
                    point.appearance,
                ),
            )
            self.assertAlmostEqual(
                point.full,
                fused_score(
                    point.spatial,
                    point.deformation,
                    point.temporal,
                    point.persistence,
                    point.depth,
                    point.appearance,
                ),
            )


if __name__ == "__main__":
    unittest.main()
