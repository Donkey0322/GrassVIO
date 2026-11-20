"""Filtering policies stay distinct, and selection cannot see confirmation rows."""

from __future__ import annotations

import unittest

from channels.rgbd.reliability.matches import MatchCues, PairScore
from channels.rgbd.reliability.selection import (
    PolicyObservation,
    choose_policy,
    oracle_indexes,
    random_indexes,
    ranked_indexes,
    residual_indexes,
    score_indexes,
)


def _score(index: int, spatial: float, residual: float, scorable: bool = True) -> PairScore:
    return PairScore(index, residual, spatial, scorable)


def _cue(index: int, residual_px: float, spatial: float, scorable: bool = True) -> MatchCues:
    return MatchCues(index, residual_px, residual_px, 1.0, 1.0, spatial, spatial, scorable)


class LoopSelectionTests(unittest.TestCase):
    def test_score_threshold_and_retention_are_different_policies(self) -> None:
        scores = (
            _score(0, 0.95, 0.2),
            _score(1, 0.70, 0.9),
            _score(2, 0.40, 0.4),
            _score(3, 0.10, 0.1, False),
        )
        ranked = ranked_indexes(scores, 0.80)
        cutoff = score_indexes(scores, 0.80)
        self.assertIn(3, ranked)
        self.assertIn(3, cutoff)
        self.assertNotEqual(ranked, cutoff)
        self.assertEqual(ranked_indexes(scores, 1.0), (0, 1, 2, 3))

    def test_residual_and_random_match_the_fused_budget(self) -> None:
        scores = (
            _score(0, 0.2, 0.1),
            _score(1, 0.9, 0.2),
            _score(2, 0.4, 0.8),
            _score(3, 0.0, 0.0, False),
        )
        cues = (
            _cue(0, 4.0, 0.2),
            _cue(1, 0.2, 0.9),
            _cue(2, 1.0, 0.4),
            _cue(3, 9.0, 0.0, False),
        )
        fused = ranked_indexes(scores, 0.5)
        budget = sum(1 for index in fused if scores[index].scorable)
        residual = residual_indexes(cues, scores, budget)
        drawn = random_indexes(scores, budget, 11, 0, 1)
        self.assertEqual(sum(1 for index in residual if scores[index].scorable), budget)
        self.assertEqual(sum(1 for index in drawn if scores[index].scorable), budget)
        self.assertIn(3, residual)
        self.assertIn(3, drawn)
        self.assertEqual(drawn, random_indexes(scores, budget, 11, 0, 1))
        self.assertEqual(residual[0], 1)
        self.assertNotEqual(
            random_indexes(scores, 1, 1, 0, 1),
            random_indexes(scores, 1, 2, 0, 1),
        )

    def test_oracle_is_explicit_and_ordinary_selection_has_no_truth_argument(self) -> None:
        labels = [True, False, True]
        depth = [True, True, False]
        self.assertIsNone(oracle_indexes(labels, depth))
        enough = oracle_indexes([True] * 6, [True] * 6)
        self.assertEqual(enough, (0, 1, 2, 3, 4, 5))
        self.assertIsNone(ranked_indexes.__defaults__)

    def test_confirmation_recordings_cannot_choose_the_policy(self) -> None:
        development = _observation("dev", "unfiltered", "unfiltered", 0.01, True)
        confirmation = _observation("heldout", "ranked-0.90", "ranked", 0.001, True)
        with self.assertRaises(ValueError):
            choose_policy([development, confirmation], ["dev"])
        worse = _observation("dev", "ranked-0.50", "ranked", 0.02, True, parameter=0.5)
        result = choose_policy([development, worse], ["dev"])
        self.assertEqual(result["selection_status"], "no_supported_filtering_policy")
        self.assertEqual(result["selected_policy_id"], "unfiltered")
        better = _observation("dev", "ranked-0.90", "ranked", 0.001, True, parameter=0.9)
        supported = choose_policy([development, better], ["dev"])
        self.assertEqual(supported["selection_status"], "selected")
        self.assertEqual(supported["selected_policy_id"], "ranked-0.90")

    def test_an_incomplete_path_does_not_win_on_a_small_prefix(self) -> None:
        baseline = _observation("dev", "unfiltered", "unfiltered", 0.004, True)
        incomplete = _observation("dev", "ranked-0.50", "ranked", None, False, parameter=0.5)
        result = choose_policy([baseline, incomplete], ["dev"])
        self.assertEqual(result["selected_policy_id"], "unfiltered")


def _observation(
    recording: str,
    policy_id: str,
    kind: str,
    position: float | None,
    complete: bool,
    parameter: float = 1.0,
) -> PolicyObservation:
    return PolicyObservation(
        recording,
        "none",
        0.0,
        "case",
        policy_id,
        kind,
        parameter,
        complete,
        position,
        0.01 if position is not None else None,
        position,
        1.0 if kind == "unfiltered" else 0.9,
    )


if __name__ == "__main__":
    unittest.main()
