# Third-party stubs type OpenCV, NumPy, Matplotlib, or SciPy values as Unknown.
# pyright: reportArgumentType=false, reportUnknownArgumentType=false, reportUnknownMemberType=false
"""Explicit weights keep the current score, and a bad artifact is rejected."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from channels.rgbd.reliability.config import (
    default_artifact,
    dump_weight_artifact,
    load_weight_artifact,
)
from channels.rgbd.reliability.matches import MatchCues, filter_scored_matches, fuse_match_cues
from channels.rgbd.reliability.scoring import DEFAULT_WEIGHTS, ReliabilityWeights, fused_score
from scripts.analysis.rgbd.reliability.tune import weights_for_alpha


def _pair(index: int, x: float) -> dict[str, object]:
    return {"index_a": index, "index_b": index, "x_a": x, "y_a": 0.0, "x_b": x, "y_b": 0.0}


class WeightTests(unittest.TestCase):
    def test_omitted_weights_match_the_current_score(self) -> None:
        cues = (0.2, 0.4, 1.0, 1.0, 1.0, 1.0)
        self.assertEqual(fused_score(*cues), fused_score(*cues, DEFAULT_WEIGHTS))

    def test_alpha_reorders_conflicting_cues_and_a_common_scale_does_not(self) -> None:
        cues = (
            MatchCues(0, 1.0, 1.0, 1.0, 0.5, 0.9, 0.1, True),
            MatchCues(1, 1.0, 1.0, 1.0, 0.5, 0.1, 0.9, True),
        )
        matches = [_pair(0, 0.0), _pair(1, 20.0)]
        spatial = filter_scored_matches(
            matches, fuse_match_cues(cues, weights_for_alpha(1.0)), "spatial", 0.5
        )
        deformation = filter_scored_matches(
            matches, fuse_match_cues(cues, weights_for_alpha(0.0)), "spatial", 0.5
        )
        self.assertEqual(spatial.kept[0]["index_a"], 0)
        self.assertEqual(deformation.kept[0]["index_a"], 1)
        base = weights_for_alpha(5 / 9)
        scaled = ReliabilityWeights(
            base.spatial * 2,
            base.deformation * 2,
            base.temporal,
            base.persistence,
            base.depth,
            base.appearance,
            base.baseline,
        )
        self.assertEqual(_order(cues, base), _order(cues, scaled))

    def test_invalid_weights_and_artifacts_fail(self) -> None:
        with self.assertRaises(ValueError):
            ReliabilityWeights(spatial=float("nan"))
        artifact = default_artifact(
            DEFAULT_WEIGHTS,
            selected_alpha=5 / 9,
            selection_status="selected",
            split_hash="split",
            config_hash="config",
            input_hash="input",
            source_revision="rev",
            profile="smoke",
        )
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "weights.json"
            dump_weight_artifact(path, artifact)
            loaded = load_weight_artifact(path)
            self.assertEqual(loaded.weights, DEFAULT_WEIGHTS)
            self.assertEqual(loaded.profile, "smoke")
            text = path.read_text(encoding="utf-8").replace("2.5", "-1")
            path.write_text(text, encoding="utf-8")
            with self.assertRaises(ValueError):
                load_weight_artifact(path)


def _order(cues: tuple[MatchCues, ...], weights: ReliabilityWeights) -> tuple[int, ...]:
    scores = fuse_match_cues(cues, weights)
    ranked = sorted(scores, key=lambda score: (-(score.spatial or 0.0), score.index))
    return tuple(score.index for score in ranked)


if __name__ == "__main__":
    unittest.main()
