"""The optional residual penalty leaves the current score unchanged at weight zero."""

# The selection fixture builds rows before their dict type is narrowed.
# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false
# pyright: reportUnknownVariableType=false

from __future__ import annotations

import math
import unittest

from channels.rgbd.reliability.matches import MatchCues, PairScore, fuse_match_cues
from channels.rgbd.reliability.residual_fusion import (
    adjust_pair_scores,
    reliability_with_residual,
    select_residual_weight,
)
from channels.rgbd.reliability.scoring import DEFAULT_WEIGHTS, fused_score
from channels.rgbd.reliability.selection import SelectionPolicy


class ResidualFusionTest(unittest.TestCase):
    def test_zero_weight_matches_the_existing_score(self) -> None:
        existing = fused_score(0.2, 0.4, 1.0, 1.0, 1.0, 1.0)
        self.assertEqual(reliability_with_residual(existing, 0.0, 0.0), existing)
        self.assertEqual(reliability_with_residual(0.0, 0.2, 0.0), 0.0)
        self.assertEqual(reliability_with_residual(1.0, 0.2, 0.0), 1.0)
        weights = DEFAULT_WEIGHTS
        logit = weights.baseline - weights.spatial * (1.0 - 0.2) - weights.deformation * (1.0 - 0.4)
        adjusted = 1.0 / (1.0 + math.exp(-(logit - 0.5 * (1.0 - 0.3))))
        self.assertTrue(
            math.isclose(
                reliability_with_residual(existing, 0.3, 0.5),
                adjusted,
                rel_tol=1e-12,
                abs_tol=1e-12,
            )
        )

    def test_zero_weight_does_not_change_pair_scores(self) -> None:
        cues = (
            MatchCues(0, 1.0, 1.0, 1.0, 0.4, 0.2, 0.5, True),
            MatchCues(1, None, None, None, None, None, None, False),
        )
        base = fuse_match_cues(cues)
        adjusted = adjust_pair_scores(base, cues, 0.0)
        self.assertEqual(adjusted[0].spatial, base[0].spatial)
        self.assertIsNone(adjusted[1].spatial)
        lowered = adjust_pair_scores(base, cues, 1.0)
        assert base[0].spatial is not None
        assert lowered[0].spatial is not None
        self.assertLess(lowered[0].spatial, base[0].spatial)

    def test_default_policy_id_is_unchanged(self) -> None:
        self.assertEqual(SelectionPolicy("score", 0.70).policy_id, "score-0.70")
        self.assertEqual(
            SelectionPolicy("score", 0.70, residual_weight=0.25).policy_id,
            "rw0.25-score-0.70",
        )

    def test_selection_keeps_a_local_wind_guardrail(self) -> None:
        rows = []
        for recording in ("a", "b"):
            for wind, prior, baseline, mild, strong in (
                ("local_low_area", 0.0, 90, 88, 10),
                ("local_low_area", 0.5, 80, 78, 5),
                ("local_low_area", 1.0, 70, 68, 1),
                ("local_high_area", 0.0, 90, 88, 10),
                ("local_high_area", 0.5, 80, 78, 5),
                ("local_high_area", 1.0, 70, 68, 1),
                ("coherent_low_area", 0.0, 10, 40, 90),
                ("coherent_high_area", 0.0, 5, 30, 95),
            ):
                for model, rejected in (("0.00", baseline), ("0.25", mild), ("2.00", strong)):
                    rows.append(
                        {
                            "recording": recording,
                            "wind": wind,
                            "prior": prior,
                            "model": model,
                            "dynamic_rejected": rejected,
                            "dynamic_total": 100,
                        }
                    )
        choice = select_residual_weight(rows, (0.0, 0.25, 2.0), 0.05)
        self.assertEqual(choice["status"], "selected")
        self.assertEqual(choice["weight"], 0.25)
        collapsed = select_residual_weight(
            [row for row in rows if row["model"] != "0.25"],
            (0.0, 2.0),
            0.05,
        )
        self.assertEqual(collapsed["status"], "no_eligible_weight")
        self.assertIsNone(collapsed["weight"])

    def test_missing_dynamic_class_is_unavailable(self) -> None:
        from channels.rgbd.reliability.residual_fusion import recording_rate

        rate = recording_rate(
            [
                {
                    "recording": "a",
                    "wind": "none",
                    "prior": 0.0,
                    "model": "0.00",
                    "dynamic_rejected": 0,
                    "dynamic_total": 0,
                }
            ],
            "0.00",
            "none",
            0.0,
        )
        self.assertIsNone(rate)


class PairScoreIdentityTest(unittest.TestCase):
    def test_adjust_keeps_unscorable_rows(self) -> None:
        score = PairScore(1, None, None, False)
        cue = MatchCues(1, None, None, None, None, None, None, False)
        self.assertIsNone(adjust_pair_scores((score,), (cue,), 1.0)[0].spatial)
