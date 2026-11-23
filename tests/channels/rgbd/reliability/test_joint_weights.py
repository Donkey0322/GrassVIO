"""Cross-frame links, causal cues, and weight selection stay free of injection labels."""

# The synthetic pose uses plain dictionaries and OpenCV's solver types.
# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false
# pyright: reportUnknownVariableType=false

from __future__ import annotations

import unittest
from typing import cast

import cv2
import numpy as np

from channels.rgbd.method.types import MatchPair
from channels.rgbd.pose.pnp import estimate_pose
from channels.rgbd.reliability.corruption import Offset, apply_target_offsets, restore_targets
from channels.rgbd.reliability.joint_weights import (
    BASELINE,
    Policy,
    assert_training_only,
    causal_tracks,
    control_policies,
    deduplicate,
    fuse_scores,
    historical_scores,
    link_predecessors,
    matched_random_kept,
    matched_rank_kept,
    mean_objective,
    objective_or_penalty,
    passes_engineering,
    passes_guardrail,
    same_fused_value,
    scorable_budget,
    select_kept,
    sobol_policies,
    threshold_kept,
)
from channels.rgbd.reliability.scoring import ReliabilityWeights


class LinkTests(unittest.TestCase):
    def test_identity_follows_coordinates_and_is_one_to_one(self) -> None:
        previous = np.array([[0.0, 0.0], [10.0, 10.0]], dtype=np.float64)
        current = np.array([[10.2, 10.0], [0.1, 0.0]], dtype=np.float64)
        predecessors = link_predecessors(previous, current, 2.0)
        self.assertEqual(predecessors.tolist(), [1, 0])
        ambiguous_previous = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.float64)
        one_source = np.array([[0.1, 0.0]], dtype=np.float64)
        resolved = link_predecessors(ambiguous_previous, one_source, 2.0)
        self.assertEqual(resolved.tolist(), [0])

    def test_history_is_causal(self) -> None:
        innovations = [
            np.array([0.5, 1.5]),
            np.array([0.4, 2.0]),
            np.array([3.0, 4.0]),
        ]
        predecessors = [
            np.array([-1, -1]),
            np.array([0, 1]),
            np.array([0, 1]),
        ]
        original, _, _counts = causal_tracks(innovations, predecessors)
        changed = [innovations[0], innovations[1], np.array([0.0, 0.0])]
        updated, _, _counts = causal_tracks(changed, predecessors)
        np.testing.assert_allclose(original[0], updated[0])
        np.testing.assert_allclose(original[1], updated[1])
        self.assertFalse(np.allclose(original[2], updated[2]))

    def test_a_single_innovation_stays_neutral(self) -> None:
        temporal, persistence, counts = causal_tracks(
            [np.array([2.0])],
            [np.array([-1])],
        )
        self.assertEqual(float(temporal[0][0]), 1.0)
        self.assertEqual(float(counts[0][0]), 1.0)
        self.assertAlmostEqual(float(persistence[0][0]), 1.0)


class SelectionTests(unittest.TestCase):
    def test_zero_weights_match_the_baseline_and_ignore_labels(self) -> None:
        policy = Policy("control-zero", 0.0, 0.0, 0.0, 0.0, 0.0, 0.70, 0.90, "control")
        scores = fuse_scores(
            np.array([0.1, 0.2, np.nan]),
            np.array([0.3, 0.4, 0.5]),
            np.array([0.0, 1.0, 1.0]),
            np.array([0.2, 0.2, 0.2]),
            np.array([0.0, 0.0, 0.0]),
            policy,
        )
        expected = 1.0 / (1.0 + np.exp(-BASELINE))
        np.testing.assert_allclose(scores, expected)
        labels = np.array([1, 0, 1])
        first = select_kept(scores, np.array([True, True, False]), 0.50, 0.50)
        second = select_kept(scores, np.array([True, True, False]), 0.50, 0.50)
        np.testing.assert_array_equal(first, second)
        self.assertNotIn("label", select_kept.__code__.co_varnames)
        self.assertEqual(int(labels.sum()), 2)

    def test_historical_score_matches_the_neutral_time_term(self) -> None:
        weights = ReliabilityWeights(
            spatial=2.25,
            deformation=2.25,
            temporal=1.5,
            persistence=2.5,
            depth=0.6,
            appearance=1.5,
            baseline=2.2,
        )
        spatial = np.array([0.2, 0.8])
        deformation = np.array([0.4, 0.1])
        fused = historical_scores(spatial, deformation, weights)
        self.assertAlmostEqual(float(fused[0]), same_fused_value(0.2, 0.4, weights))
        self.assertAlmostEqual(float(fused[1]), same_fused_value(0.8, 0.1, weights))

    def test_threshold_and_rank_both_bind_and_keep_order(self) -> None:
        scores = np.array([0.95, 0.40, 0.90, 0.20])
        scorable = np.array([True, True, True, False])
        kept = select_kept(scores, scorable, 0.80, 0.90)
        self.assertEqual(kept.tolist(), [0, 2, 3])
        self.assertTrue(np.all(kept[:-1] <= kept[1:]))
        cutoff = threshold_kept(scores, scorable, 0.80)
        self.assertEqual(cutoff.tolist(), [0, 2, 3])

    def test_matched_budget_controls_keep_the_same_scorable_count(self) -> None:
        residual = np.array([0.2, 0.9, 0.1, 0.0, 0.4])
        scorable = np.array([True, True, True, False, True])
        searched = np.array([0, 1, 3])
        budget = scorable_budget(searched, scorable)
        residual_kept = matched_rank_kept(residual, scorable, budget)
        random_kept = matched_random_kept(scorable, budget, 11, 0, 1)
        self.assertEqual(scorable_budget(residual_kept, scorable), budget)
        self.assertEqual(scorable_budget(random_kept, scorable), budget)
        self.assertIn(3, residual_kept.tolist())
        again = matched_random_kept(scorable, budget, 11, 0, 1)
        np.testing.assert_array_equal(random_kept, again)

    def test_controls_include_zero_and_dedup_prefers_the_named_policy(self) -> None:
        policies = control_policies(search_temporal=True, search_persistence=True)
        self.assertTrue(any(policy.policy_id == "control-zero" for policy in policies))
        draws = sobol_policies(16, 20261106, search_temporal=True, search_persistence=True)
        self.assertEqual(len(draws), 16)
        duplicate = draws[0]
        named = Policy(
            "control-zero",
            duplicate.spatial,
            duplicate.deformation,
            duplicate.temporal,
            duplicate.persistence,
            duplicate.residual,
            duplicate.threshold,
            duplicate.retain,
            "control",
        )
        kept = deduplicate((duplicate, named), ("same", "same"))
        self.assertEqual([policy.policy_id for policy in kept], ["control-zero"])

    def test_fold_rank_rejects_a_held_out_recording(self) -> None:
        with self.assertRaises(ValueError):
            assert_training_only(["a", "b"], ["a"])

    def test_failure_penalty_stays_in_the_mean(self) -> None:
        self.assertEqual(objective_or_penalty(0.001, 0.01, 0.001, False), 20.0)
        self.assertAlmostEqual(mean_objective([1.0, 20.0]), 10.5)
        self.assertFalse(passes_guardrail(0.002, 0.01, 0.001, 0.01, True, True))
        self.assertTrue(passes_guardrail(0.0012, 0.02, 0.001, 0.01, True, True))
        self.assertTrue(passes_engineering(0.001, 0.05, 0.001, 0.010, True, True))
        self.assertFalse(passes_engineering(0.003, 0.05, 0.001, 0.010, True, True))


class DryRunTests(unittest.TestCase):
    def test_dry_run_exits_before_solving(self) -> None:
        from scripts.analysis.rgbd.reliability.joint_search import main

        self.assertEqual(main(["--dry-run", "--profile", "smoke"]), 0)


class RestorationTests(unittest.TestCase):
    def test_restored_coordinates_repeat_the_solver_pose(self) -> None:
        depth = np.full((480, 640), 2000.0, dtype=np.float64)
        camera = np.array([[400.0, 0.0, 320.0], [0.0, 400.0, 240.0], [0.0, 0.0, 1.0]])
        original = tuple(
            cast(
                MatchPair,
                {
                    "x_a": float(80 + index * 30),
                    "y_a": float(120 + (index % 3) * 40),
                    "x_b": float(82 + index * 30),
                    "y_b": float(118 + (index % 3) * 40),
                },
            )
            for index in range(12)
        )
        altered = apply_target_offsets(
            original,
            (Offset(0, 3.0, 0.0),),
            640,
            480,
            "synthetic",
        )
        restored = restore_targets(altered, original, (0,))
        self.assertEqual(
            [float(pair["x_a"]) for pair in restored], [float(pair["x_a"]) for pair in original]
        )
        cv2.setRNGSeed(0)
        baseline = estimate_pose(original, depth, camera)
        cv2.setRNGSeed(0)
        again = estimate_pose(restored, depth, camera)
        self.assertTrue(baseline.ok and again.ok)
        self.assertIsNotNone(baseline.rotation)
        self.assertIsNotNone(again.rotation)
        self.assertIsNotNone(baseline.translation)
        self.assertIsNotNone(again.translation)
        if (
            baseline.rotation is None
            or again.rotation is None
            or baseline.translation is None
            or again.translation is None
        ):
            self.fail("pose missing")
        self.assertLess(float(np.max(np.abs(baseline.rotation - again.rotation))), 1e-8)
        self.assertLess(float(np.max(np.abs(baseline.translation - again.translation))), 1e-8)


if __name__ == "__main__":
    unittest.main()
