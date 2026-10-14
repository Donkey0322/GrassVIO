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
            self.assertEqual(len(output.rows), 4)
            self.assertEqual(
                {row.method for row in output.rows},
                {"orb", "sift", "hog", "bfm"},
            )
            self.assertTrue(all(row.precision == 1.0 for row in output.rows))


if __name__ == "__main__":
    unittest.main()
