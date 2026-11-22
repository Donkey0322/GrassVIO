"""Masks, restoration, and checkpoint identity for coordinate contamination."""

# OpenCV and NumPy stubs are incomplete in this environment.
# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false
# pyright: reportUnknownVariableType=false, reportPrivateUsage=false
# pyright: reportArgumentType=false

from __future__ import annotations

import csv
import json
import unittest
from pathlib import Path

import cv2
import numpy as np

from channels.calibration import COLOR
from channels.rgbd.pose.pnp import estimate_pose
from channels.rgbd.reliability.corruption import (
    apply_target_offsets,
    cluster_center,
    decision_status,
    eligible_indexes,
    nested_indexes,
    offsets_for,
    ranking_indexes,
    restore_targets,
)
from channels.rgbd.reliability.fingerprint import completed_table, file_digest
from channels.rgbd.reliability.matches import MatchCues, PairScore
from extract.repo import repo_root
from scripts.analysis.rgbd.reliability.ablate import _schedule
from scripts.analysis.rgbd.reliability.corrupt import main


def _matches() -> tuple[dict[str, float | int], ...]:
    rows = []
    for index, (x, y) in enumerate(
        ((40, 40), (80, 50), (120, 70), (200, 90), (300, 120), (400, 200), (500, 300), (20, 20))
    ):
        rows.append(
            {
                "index_a": index,
                "index_b": index,
                "x_a": float(x),
                "y_a": float(y),
                "x_b": float(x + 1),
                "y_b": float(y + 1),
            }
        )
    return tuple(rows)


class CorruptionTests(unittest.TestCase):
    def test_masks_are_nested_and_share_a_cluster(self) -> None:
        matches = _matches()
        points = tuple((float(pair["x_b"]), float(pair["y_b"])) for pair in matches)
        eligible = tuple(range(len(matches) - 1))
        small = nested_indexes(eligible, points, "scattered_random", 0.25, 11, 640, 480)
        large = nested_indexes(eligible, points, "scattered_random", 0.75, 11, 640, 480)
        self.assertTrue(set(small).issubset(large))
        clustered = nested_indexes(eligible, points, "clustered_random", 0.5, 11, 640, 480)
        coherent = nested_indexes(eligible, points, "clustered_coherent", 0.5, 11, 640, 480)
        self.assertEqual(clustered, coherent)
        self.assertEqual(
            cluster_center(11, 640, 480),
            cluster_center(11, 640, 480),
        )

    def test_amplitude_reuses_direction_and_bounds_fail(self) -> None:
        small = offsets_for((1, 2), "scattered_random", 2.0, 11)
        large = offsets_for((1, 2), "scattered_random", 4.0, 11)
        self.assertAlmostEqual(large[0].dx_px, small[0].dx_px * 2)
        self.assertAlmostEqual(large[0].dy_px, small[0].dy_px * 2)
        coherent = offsets_for((1, 2), "clustered_coherent", 3.0, 11)
        self.assertAlmostEqual(coherent[0].dx_px, coherent[1].dx_px)
        matches = _matches()
        with self.assertRaises(ValueError):
            apply_target_offsets(
                matches,
                offsets_for((7,), "scattered_random", 30.0, 11),
                COLOR.width,
                COLOR.height,
                "bounds",
            )

    def test_restore_keeps_source_order_and_pose(self) -> None:
        matches = _matches()
        original = tuple(dict(pair) for pair in matches)
        offsets = offsets_for((0, 1), "clustered_random", 5.0, 11)
        altered = apply_target_offsets(original, offsets, COLOR.width, COLOR.height, "restore")
        self.assertEqual(altered[2]["x_a"], original[2]["x_a"])
        self.assertEqual(altered[2]["x_b"], original[2]["x_b"])
        self.assertNotEqual(altered[0]["x_b"], original[0]["x_b"])
        restored = restore_targets(altered, original, (0, 1))
        self.assertEqual(
            [(row["x_b"], row["y_b"]) for row in restored],
            [(row["x_b"], row["y_b"]) for row in original],
        )
        depth = np.full((COLOR.height, COLOR.width), 2000, dtype=np.uint16)
        camera = COLOR.matrix()
        cv2.setRNGSeed(11)
        first = estimate_pose(original, depth, camera)
        cv2.setRNGSeed(11)
        second = estimate_pose(restored, depth, camera)
        self.assertEqual(first.ok, second.ok)
        if first.rotation is not None and second.rotation is not None:
            self.assertTrue(np.array_equal(first.rotation, second.rotation))
            self.assertTrue(np.array_equal(first.translation, second.translation))

    def test_eligibility_uses_depth_and_margin(self) -> None:
        matches = _matches()
        depth = np.full((COLOR.height, COLOR.width), 2000, dtype=np.uint16)
        depth[20, 20] = 0
        eligible = eligible_indexes(matches, depth, COLOR.width, COLOR.height, 30)
        self.assertNotIn(7, eligible)
        self.assertIn(4, eligible)

    def test_ranking_budgets_match(self) -> None:
        scores = tuple(PairScore(index, 0.5, 0.2 + index / 10, True) for index in range(10))
        cues = tuple(
            MatchCues(index, float(index), 1.0, 1.0, 0.5, 0.5, 0.5, True) for index in range(10)
        )
        existing = ranking_indexes("existing", scores, scores, cues, 0.9)
        residual = ranking_indexes("residual_only", scores, scores, cues, 0.9)
        self.assertEqual(len(existing), len(residual))

    def test_decision_stops_at_the_first_supported_row(self) -> None:
        flags = {
            "restoration_exact": False,
            "zero_unfiltered_accurate": True,
            "unfiltered_and_filtered_accurate": True,
            "coherent_inliers_and_removal_recovers": True,
            "residual_prior_sensitive": True,
            "removal_matches_random": False,
            "removal_sparse": False,
            "threshold_deletes_few": False,
        }
        self.assertEqual(decision_status(flags), "fix_data_path")
        flags["restoration_exact"] = True
        flags["zero_unfiltered_accurate"] = False
        self.assertEqual(decision_status(flags), "fix_geometry")

    def test_checkpoint_requires_digest_and_schema(self) -> None:
        folder = Path(self.id())
        del folder
        import tempfile

        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "pairs.csv"
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=("a", "b"))
                writer.writeheader()
                writer.writerow({"a": "1", "b": "2"})
            marker = {
                "schedule": "abc",
                "status": "complete",
                "digest": file_digest(path),
                "rows": 1,
            }
            self.assertTrue(completed_table(marker, path, "abc", ("a", "b")))
            self.assertFalse(completed_table(marker, path, "abc", ("b", "a")))
            marker["digest"] = "0" * 64
            self.assertFalse(completed_table(marker, path, "abc", ("a", "b")))

    def test_weight_bytes_change_the_ablation_schedule(self) -> None:
        root = repo_root()
        config = root / "data/experiments/reliability_ablation.json"
        loop = root / "data/experiments/reliability_loop.json"
        ablation = json.loads(config.read_text(encoding="utf-8"))
        document = json.loads(loop.read_text(encoding="utf-8"))
        import tempfile

        with tempfile.TemporaryDirectory() as raw:
            first = Path(raw) / "weights.json"
            second = Path(raw) / "other.json"
            first.write_text('{"spatial": 1}\n', encoding="utf-8")
            second.write_text('{"spatial": 2}\n', encoding="utf-8")
            left = _schedule(config, loop, ablation, document, first)
            right = _schedule(config, loop, ablation, document, second)
        self.assertNotEqual(left, right)

    def test_dry_run_does_not_write(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as raw:
            code = main(["--profile", "smoke", "--dry-run", "--out", raw])
            self.assertEqual(code, 0)
            self.assertEqual(list(Path(raw).iterdir()), [])


if __name__ == "__main__":
    unittest.main()
