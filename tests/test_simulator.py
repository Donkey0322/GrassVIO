"""Simulator manifest handoff and evaluation."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from features.simulator import load_manifest, run_manifest


def _manifest() -> dict[str, object]:
    return {
        "camera_matrix": [[100.0, 0.0, 60.0], [0.0, 100.0, 60.0], [0.0, 0.0, 1.0]],
        "pairs": [
            {
                "id": "identity",
                "image_a": "a.png",
                "image_b": "b.png",
                "ground_truth_homography": [
                    [1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [0.0, 0.0, 1.0],
                ],
                "rotation_a_to_b": [
                    [1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [0.0, 0.0, 1.0],
                ],
                "translation_m": [0.0, 0.0, 0.0],
            }
        ],
    }


class SimulatorManifestTest(unittest.TestCase):
    def test_manifest_keeps_camera_and_motion_ground_truth(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.json"
            path.write_text(json.dumps(_manifest()))
            manifest = load_manifest(path)
            self.assertEqual(len(manifest.pairs), 1)
            self.assertIsNotNone(manifest.camera_matrix)
            self.assertEqual(manifest.pairs[0].translation_m, (0.0, 0.0, 0.0))
            self.assertEqual(manifest.pairs[0].image_a, path.parent / "a.png")

    def test_identity_pair_runs_all_four_methods(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rng = np.random.default_rng(4)
            image = rng.integers(0, 256, size=(120, 120), dtype=np.uint8)
            self.assertTrue(cv2.imwrite(str(root / "a.png"), image))
            self.assertTrue(cv2.imwrite(str(root / "b.png"), image))
            manifest_path = root / "manifest.json"
            manifest_path.write_text(json.dumps(_manifest()))

            output = run_manifest(manifest_path)

            self.assertTrue(output.table.is_file())
            self.assertTrue(output.match_table.is_file())
            self.assertTrue(output.summary_table.is_file())
            self.assertTrue(output.analysis.is_file())
            self.assertEqual(len(output.rows), 4)
            self.assertEqual(
                {row.method for row in output.rows},
                {"orb", "sift", "hog", "bfm"},
            )
            self.assertTrue(all(row.precision == 1.0 for row in output.rows))
            self.assertTrue(all(row.rotation_deg == 0.0 for row in output.rows))
            self.assertTrue(all(row.translation_norm_m == 0.0 for row in output.rows))
            self.assertTrue(all(row.image_shift_px == 0.0 for row in output.rows))

    def test_julius_ground_truth_pairs_source_with_later_frames(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rgb = root / "rgb"
            rgb.mkdir()
            rng = np.random.default_rng(7)
            image = rng.integers(0, 256, size=(80, 80), dtype=np.uint8)
            self.assertTrue(cv2.imwrite(str(rgb / "000000.png"), image))
            self.assertTrue(cv2.imwrite(str(rgb / "000001.png"), image))
            (root / "rgb_timestamps.csv").write_text(
                "index,filename,timestamp_ns,global_timestamp_ns\n"
                "0,000000.png,0,0\n"
                "1,000001.png,33333333,33333333\n"
            )
            (root / "simulation_ground_truth.json").write_text(
                json.dumps(
                    [
                        {
                            "index": 0,
                            "source": True,
                            "homography": [1, 0, 0, 0, 1, 0, 0, 0, 1],
                            "r10": [1, 0, 0, 0, 1, 0, 0, 0, 1],
                            "t10": [0.0, 0.0, 0.0],
                        },
                        {
                            "index": 1,
                            "source": False,
                            "homography": [1, 0, 0, 0, 1, 0, 0, 0, 1],
                            "r10": [1, 0, 0, 0, 1, 0, 0, 0, 1],
                            "t10": [0.05, 0.03, 0.0],
                            "motion_xyz": [0.05, 0.03, 0.0],
                            "motion_rpy": [-3.9, 2.7, 2.2],
                        },
                    ]
                )
            )

            manifest = load_manifest(root)

            self.assertEqual(len(manifest.pairs), 1)
            self.assertEqual(manifest.pairs[0].pair_id, "000000_000001")
            self.assertEqual(manifest.pairs[0].image_a, rgb / "000000.png")
            self.assertEqual(manifest.pairs[0].image_b, rgb / "000001.png")
            self.assertEqual(manifest.pairs[0].translation_m, (0.05, 0.03, 0.0))
            self.assertEqual(manifest.pairs[0].motion_xyz, (0.05, 0.03, 0.0))
            self.assertEqual(manifest.pairs[0].motion_rpy, (-3.9, 2.7, 2.2))
            self.assertIsNotNone(manifest.camera_matrix)


if __name__ == "__main__":
    unittest.main()
