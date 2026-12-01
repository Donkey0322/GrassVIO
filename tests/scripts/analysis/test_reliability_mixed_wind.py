"""Regression checks for deterministic injection and matched point budgets."""

# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false

from __future__ import annotations

import unittest

import numpy as np

from channels.rgbd.method.types import MatchPair
from channels.rgbd.reliability.corruption import restore_targets
from channels.rgbd.reliability.joint_weights import Policy
from channels.rgbd.reliability.mixed_wind import MixedWind, inject, target_points
from scripts.analysis.rgbd.reliability.mixed_wind import Cues, group_counts, matched_indexes, rates

SETTINGS = MixedWind(
    11,
    32,
    6.0,
    (0.04, 0.06, 0.48, 0.94),
    (0.52, 0.06, 0.96, 0.94),
    0.25,
    0.15,
    0.05,
    3.0,
    3.0,
    6.0,
)


class MixedWindTest(unittest.TestCase):
    def setUp(self) -> None:
        self.matches: tuple[MatchPair, ...] = tuple(
            {
                "index_a": 9 * y + x,
                "index_b": 9 * x + y,
                "x_a": float(x),
                "y_a": float(y),
                "x_b": float(x + 1),
                "y_b": float(y + 1),
            }
            for y in range(0, 100, 4)
            for x in range(0, 100, 4)
        )
        self.depth = np.full((100, 100), 1000, dtype=np.uint16)
        self.depth[40:60, 40:60] = 0

    def test_three_disjoint_classes_only_change_eligible_target_coordinates(self) -> None:
        mixed = inject(self.matches, self.depth, 100, 100, 7, SETTINGS, mixed=True)
        self.assertEqual(set(np.unique(mixed.category)), {0, 1, 2, 3})
        active = mixed.category != 0
        self.assertTrue(np.all(mixed.eligible[active]))
        self.assertTrue(np.any(~mixed.eligible))
        np.testing.assert_array_equal(active, np.any(mixed.delta_px != 0, axis=1))
        self.assertEqual(
            restore_targets(mixed.matches, self.matches, tuple(map(int, np.flatnonzero(active)))),
            self.matches,
        )
        target = target_points(mixed.matches)
        self.assertTrue(np.all((target >= 0) & (target < 100)))
        for original, changed in zip(self.matches, mixed.matches, strict=True):
            self.assertEqual(
                [original[key] for key in ("x_a", "y_a", "index_a", "index_b")],
                [changed[key] for key in ("x_a", "y_a", "index_a", "index_b")],
            )

        lengths = np.linalg.norm(mixed.delta_px, axis=1)
        coherent = mixed.delta_px[mixed.category == 1]
        np.testing.assert_allclose(coherent, np.broadcast_to(coherent[0], coherent.shape))
        local = mixed.delta_px[mixed.category == 2]
        self.assertGreater(np.unique(local, axis=0).shape[0], 1)
        scatter = mixed.category == 3
        self.assertTrue(np.all(lengths[scatter] >= 3))
        self.assertTrue(np.all(lengths[scatter] <= 6))
        self.assertLessEqual(int(scatter.sum()), int(mixed.eligible.sum() * 0.05))
        self.assertTrue(np.all(lengths[(mixed.category == 1) | (mixed.category == 2)] <= 3))

    def test_repeated_injection_and_clean_control(self) -> None:
        first = inject(self.matches, self.depth, 100, 100, 7, SETTINGS, mixed=True)
        repeated = inject(self.matches, self.depth, 100, 100, 7, SETTINGS, mixed=True)
        following = inject(self.matches, self.depth, 100, 100, 8, SETTINGS, mixed=True)
        clean = inject(self.matches, self.depth, 100, 100, 7, SETTINGS, mixed=False)
        self.assertEqual(first.matches, repeated.matches)
        np.testing.assert_array_equal(first.category, repeated.category)
        np.testing.assert_array_equal(first.delta_px, repeated.delta_px)
        np.testing.assert_array_equal(first.eligible, clean.eligible)
        np.testing.assert_array_equal(first.category == 1, following.category == 1)
        self.assertFalse(np.array_equal(first.category == 3, following.category == 3))
        self.assertEqual(clean.matches, self.matches)
        self.assertFalse(np.any(clean.category))
        self.assertFalse(np.any(clean.delta_px))


class MatchedBudgetTest(unittest.TestCase):
    def test_fixed_budget_bypasses_threshold_for_all_low_scores(self) -> None:
        scorable = np.array([True] * 10 + [False])
        ascending = np.linspace(0.01, 0.10, 11)
        ones = np.ones(11)
        cues = Cues(ascending, ones, ascending[::-1], ones, scorable)
        policy = Policy("all-low", 8, 0, 0, 0, 0, 0.5, 0.9, "test")
        args = cues, ones, ones, policy, 2.2
        _, full, residual = matched_indexes(*args)
        np.testing.assert_array_equal(full, [10])
        np.testing.assert_array_equal(residual, [10])
        for retain, budget in ((0.6, 6), (0.75, 8), (0.9, 9)):
            with self.subTest(retain=retain):
                _, full, residual = matched_indexes(*args, retain=retain)
                np.testing.assert_array_equal(full, np.arange(10 - budget, 11))
                np.testing.assert_array_equal(residual, [*range(budget), 10])

    def test_matches_realized_post_threshold_budget_and_preserves_unscorable(self) -> None:
        spatial = np.array([1.0, 1.0, 0.0, 0.0, 1.0])
        ones = np.ones(len(spatial))
        scorable = np.array([True, True, True, True, False])
        cues = Cues(spatial, ones, np.array([0.1, 0.6, 1.0, 0.9, np.nan]), ones, scorable)
        policy = Policy("fixed", 8, 0, 0, 0, 0, 0.5, 0.9, "test")
        all_points, full, residual = matched_indexes(cues, ones, ones, policy, 2.2)
        np.testing.assert_array_equal(all_points, [0, 1, 2, 3, 4])
        np.testing.assert_array_equal(full, [0, 1, 4])
        np.testing.assert_array_equal(residual, [2, 3, 4])

    def test_zero_group_and_link_denominators_are_unavailable(self) -> None:
        (false, true) = (np.array([False]), np.array([True]))
        for value in rates(group_counts(false, true, true, None, None)).values():
            self.assertIsNone(value)
        ratio = rates(group_counts(true, true, true, None, false))
        self.assertIsNone(ratio["incoming_link_rate"])
        self.assertEqual(ratio["outgoing_link_rate"], 0)
        self.assertEqual(ratio["retention_rate"], 1)


if __name__ == "__main__":
    unittest.main()
