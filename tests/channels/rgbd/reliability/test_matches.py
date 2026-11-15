# Third-party stubs type OpenCV, NumPy, Matplotlib, or SciPy values as Unknown.
# Tests call helpers that the production module keeps private.
# Call sites pass plain fixture rows or tuples where the signature names a narrower record.
# pyright: reportArgumentType=false, reportPrivateUsage=false, reportUnknownArgumentType=false, reportUnknownMemberType=false, reportUnknownVariableType=false
"""SIFT-pair scores match the landmark formula, and both filters keep the same count."""

from __future__ import annotations

import unittest

import numpy as np

from channels.calibration import COLOR
from channels.rgbd.pose.pnp import DEPTH_UNIT_M
from channels.rgbd.reliability.matches import (
    PairScore,
    _neighborhood,
    filter_scored_matches,
    kept_scorable_count,
    score_match_pairs,
)
from channels.rgbd.reliability.scoring import (
    NEIGHBORHOOD_PX,
    PredictedMotion,
    Sighting,
    _local_structure,
    fused_score,
    score_landmarks,
)


def _pair(
    index: int,
    x: float,
    y: float,
    x_b: float | None = None,
    y_b: float | None = None,
) -> dict[str, object]:
    return {
        "index_a": index,
        "index_b": index,
        "x_a": x,
        "y_a": y,
        "x_b": x if x_b is None else x_b,
        "y_b": y if y_b is None else y_b,
    }


class MatchReliabilityTests(unittest.TestCase):
    def test_neighborhood_matches_the_existing_median(self) -> None:
        rng = np.random.default_rng(2)
        positions = rng.uniform([0, 0], [640, 480], size=(80, 2))
        positions = np.vstack([positions, positions[0] + np.array([NEIGHBORHOOD_PX, 0.0])])
        residuals = rng.normal(0.0, 3.0, size=(len(positions), 2))
        expected_gap, expected_spread = _local_structure(positions, residuals, NEIGHBORHOOD_PX)
        gap, spread = _neighborhood(positions, residuals, NEIGHBORHOOD_PX)
        np.testing.assert_allclose(gap, expected_gap, equal_nan=True)
        np.testing.assert_allclose(spread, expected_spread, equal_nan=True)

    def test_scores_match_the_two_frame_landmark_formula(self) -> None:
        pairs = []
        index = 0
        for y in range(60, 420, 30):
            for x in range(60, 580, 30):
                pairs.append(_pair(index, float(x), float(y), float(x) + 1.5, float(y) - 0.5))
                index += 1
        pairs[3]["x_b"] = float(pairs[3]["x_a"]) + 14.0
        depth_mm = np.full((COLOR.height, COLOR.width), 1000.0)
        motion = PredictedMotion(np.eye(3), np.zeros(3))
        scored = score_match_pairs(pairs, depth_mm, motion, COLOR.matrix())
        sightings = []
        for pair in pairs:
            sightings.append(
                Sighting(int(pair["index_a"]), 0, float(pair["x_a"]), float(pair["y_a"]), 1.0)
            )
            sightings.append(
                Sighting(int(pair["index_a"]), 1, float(pair["x_b"]), float(pair["y_b"]))
            )
        landmark_rows = score_landmarks(sightings, {0: motion}, COLOR.matrix())
        rows = {row.track_id: row for row in landmark_rows}
        self.assertGreater(sum(score.scorable for score in scored), 10)
        for score in scored:
            row = rows[score.index]
            self.assertEqual(score.scorable, row.neighborhood_px is not None)
            if row.residual_only is None:
                self.assertIsNone(score.residual_only)
                continue
            self.assertAlmostEqual(score.residual_only or 0.0, row.residual_only)
            expected = fused_score(row.spatial, row.deformation, 1.0, 1.0, 1.0, 1.0)
            self.assertAlmostEqual(score.spatial or 0.0, expected)
            self.assertAlmostEqual(expected, row.reliability)

    def test_depth_is_meters_from_the_aligned_millimeter_image(self) -> None:
        depth_mm = np.full((COLOR.height, COLOR.width), 1000.0)
        shift = COLOR.fx * 0.1 / 1.0
        pair = _pair(0, COLOR.cx, COLOR.cy, COLOR.cx + shift, COLOR.cy)
        motion = PredictedMotion(np.eye(3), np.array([0.1, 0.0, 0.0]))
        score = score_match_pairs((pair,), depth_mm, motion, COLOR.matrix())[0]
        self.assertIsNotNone(score.residual_only)
        self.assertGreater(score.residual_only or 0.0, 0.99)
        self.assertAlmostEqual(DEPTH_UNIT_M * 1000.0, 1.0)

    def test_both_modes_keep_the_same_count_and_break_ties_by_order(self) -> None:
        matches = [_pair(index, float(index), 10.0) for index in range(11)]
        scores = [PairScore(index, 1.0 - index / 20.0, index / 20.0, True) for index in range(10)]
        scores.append(PairScore(10, None, None, False))
        scores[8] = PairScore(8, 0.05, 0.95, True)
        scores[9] = PairScore(9, 0.05, 0.05, True)
        residual = filter_scored_matches(matches, scores, "residual")
        spatial = filter_scored_matches(matches, scores, "spatial")
        self.assertEqual(kept_scorable_count(10), 9)
        self.assertEqual(residual.scorable, spatial.scorable)
        self.assertEqual(residual.kept_scored, spatial.kept_scored)
        self.assertEqual(residual.kept_scored, 9)
        self.assertEqual(residual.unscorable, 1)
        self.assertEqual(len(residual.kept), 10)
        self.assertEqual(len(spatial.kept), 10)
        residual_ids = [int(pair["index_a"]) for pair in residual.kept]
        spatial_ids = [int(pair["index_a"]) for pair in spatial.kept]
        self.assertIn(10, residual_ids)
        self.assertIn(10, spatial_ids)
        self.assertNotIn(9, residual_ids)
        self.assertIn(8, residual_ids)
        tied = [PairScore(index, 0.5, 0.5, True) for index in range(10)]
        decision = filter_scored_matches(matches[:10], tied, "residual")
        kept_ids = {int(pair["index_a"]) for pair in decision.kept}
        dropped = {index for index in range(10) if index not in kept_ids}
        self.assertEqual(dropped, {9})

    def test_random_repeats_for_one_seed_and_keeps_the_spatial_count(self) -> None:
        matches = [_pair(index, float(index), 10.0) for index in range(22)]
        scores = [PairScore(index, 0.2, 0.8, True) for index in range(20)]
        scores.extend([PairScore(20, None, None, False), PairScore(21, None, None, False)])
        spatial = filter_scored_matches(matches, scores, "spatial", source_index=4, target_index=9)
        first = filter_scored_matches(
            matches, scores, "random", seed=11, source_index=4, target_index=9
        )
        again = filter_scored_matches(
            matches, scores, "random", seed=11, source_index=4, target_index=9
        )
        self.assertEqual(first.kept_scored, spatial.kept_scored)
        self.assertEqual(first.scorable, spatial.scorable)
        self.assertEqual(_ids(first.kept), _ids(again.kept))
        self.assertEqual(_ids(first.kept), sorted(_ids(first.kept)))
        self.assertIn(20, _ids(first.kept))
        self.assertIn(21, _ids(first.kept))
        half = filter_scored_matches(
            matches, scores, "random", 0.5, seed=11, source_index=4, target_index=9
        )
        half_again = filter_scored_matches(
            matches, scores, "random", 0.5, seed=11, source_index=4, target_index=9
        )
        other_seed = filter_scored_matches(
            matches, scores, "random", 0.5, seed=22, source_index=4, target_index=9
        )
        other_pair = filter_scored_matches(
            matches, scores, "random", 0.5, seed=11, source_index=4, target_index=10
        )
        self.assertEqual(half.kept_scored, kept_scorable_count(20, 0.5))
        self.assertEqual(_ids(half.kept), _ids(half_again.kept))
        self.assertNotEqual(_ids(half.kept), _ids(other_seed.kept))
        self.assertNotEqual(_ids(half.kept), _ids(other_pair.kept))


def _ids(pairs: tuple[dict[str, object], ...] | list[dict[str, object]]) -> list[int]:
    return [int(pair["index_a"]) for pair in pairs]


if __name__ == "__main__":
    unittest.main()
