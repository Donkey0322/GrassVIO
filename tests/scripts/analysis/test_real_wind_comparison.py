"""Adapter checks for the real-wind full reliability comparison."""

from __future__ import annotations

import unittest

import numpy as np

from channels.rgbd.method.types import MatchPair
from channels.rgbd.reliability.joint_weights import Policy, fuse_scores, select_kept
from channels.rgbd.reliability.prior_guard import MIN_GRID_CELLS, MIN_VALID_POINTS
from extract.repo import repo_root
from scripts.analysis.visual_inertial.real_wind_comparison import (
    PairBundle,
    SolvedPose,
    guarded_solve,
    load_operating_policy,
    make_run_id,
)


class RealWindComparisonTest(unittest.TestCase):
    def test_loads_operating_policy_not_frozen(self) -> None:
        path = (
            repo_root()
            / "out"
            / "analysis"
            / "rgbd"
            / "reliability"
            / "prior_robustness"
            / "prior-62a45e7f009b"
            / "repair"
            / "decision.json"
        )
        if not path.is_file():
            self.skipTest("prior robustness decision.json is not present")
        policy, document = load_operating_policy(path)
        self.assertEqual(policy.policy_id, "sobol-0074")
        self.assertEqual(document["frozen_policy"]["policy_id"], "sobol-0218")
        self.assertNotEqual(policy.policy_id, document["frozen_policy"]["policy_id"])
        self.assertAlmostEqual(policy.threshold, 0.6)
        self.assertAlmostEqual(policy.retain, 0.9)

    def test_select_kept_requires_rank_and_threshold(self) -> None:
        policy = Policy("unit", 1.0, 1.0, 1.0, 1.0, 1.0, 0.6, 0.9, "test")
        scores = np.array([0.95, 0.94, 0.93, 0.55, 0.50, 0.40, 0.30, 0.20, 0.10, 0.05])
        scorable = np.ones(10, dtype=bool)
        kept = select_kept(scores, scorable, policy.threshold, policy.retain)
        # retain 0.9 keeps 9 of 10 scorable, then threshold 0.6 drops 0.55 and below.
        for index in kept.tolist():
            self.assertGreaterEqual(float(scores[int(index)]), policy.threshold)
        self.assertLess(len(kept), 9)

    def test_unscorable_always_kept(self) -> None:
        scores = np.array([0.1, 0.2, 0.9])
        scorable = np.array([True, False, True])
        kept = select_kept(scores, scorable, threshold=0.5, retain=0.5)
        self.assertIn(1, set(kept.tolist()))

    def test_guard_fallback_reuses_unfiltered_pose(self) -> None:
        depth = np.zeros((480, 640), dtype=np.uint16)
        depth[100:140, 100:140] = 1000
        matches = tuple(
            MatchPair(
                index_a=index,
                index_b=index,
                x_a=float(20 + 40 * (index % 4)),
                y_a=float(20 + 40 * (index // 4)),
                x_b=float(22 + 40 * (index % 4)),
                y_b=float(21 + 40 * (index // 4)),
            )
            for index in range(8)
        )
        source = np.array([(row["x_a"], row["y_a"]) for row in matches], dtype=np.float64)
        target = np.array([(row["x_b"], row["y_b"]) for row in matches], dtype=np.float64)
        bundle = PairBundle(
            0,
            0,
            1,
            0,
            1,
            matches,
            depth,
            "000000.png",
            0,
            source,
            target,
        )
        unfiltered = SolvedPose(
            True,
            "",
            np.eye(3),
            np.array([0.01, 0.0, 0.0]),
            8,
            8,
            0.5,
        )
        # Request an empty selection so valid_count/coverage trip the guard.
        result = guarded_solve(
            bundle,
            np.zeros(0, dtype=np.int64),
            np.ones(len(matches), dtype=bool),
            unfiltered,
            np.eye(3),
            0,
            reuse_unfiltered=True,
        )
        self.assertEqual(result.branch, "fallback")
        self.assertIs(result.pose, unfiltered)
        self.assertGreaterEqual(MIN_VALID_POINTS, 1)
        self.assertGreaterEqual(MIN_GRID_CELLS, 1)

    def test_run_id_changes_with_fingerprint(self) -> None:
        policy = Policy("sobol-0074", 1, 1, 1, 1, 1, 0.6, 0.9, "sobol")
        left = make_run_id(policy, "aaa")
        right = make_run_id(policy, "bbb")
        self.assertNotEqual(left, right)
        self.assertTrue(left.startswith("sobol-0074-guard-"))

    def test_fuse_scores_matches_policy_weights(self) -> None:
        policy = Policy("unit", 2.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.9, "test")
        scores = fuse_scores(
            np.array([1.0, 0.0]),
            np.array([1.0, 1.0]),
            np.array([1.0, 1.0]),
            np.array([1.0, 1.0]),
            np.array([1.0, 1.0]),
            policy,
        )
        self.assertGreater(float(scores[0]), float(scores[1]))


if __name__ == "__main__":
    unittest.main()
