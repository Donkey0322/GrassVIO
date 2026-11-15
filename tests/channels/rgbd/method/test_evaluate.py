"""Simulator ground-truth loading and evaluation."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from channels.calibration import COLOR
from channels.rgbd.method.errors import FeatureError
from channels.rgbd.method.evaluate import load_manifest, run_manifest

_IDENTITY = [1, 0, 0, 0, 1, 0, 0, 0, 1]


def _write_batch(
    root: Path,
    count: int = 2,
    translation: tuple[float, float, float] = (0.0, 0.0, 0.0),
    motion_rpy: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> Path:
    rgb = root / "rgb"
    rgb.mkdir()
    rng = np.random.default_rng(4)
    image = rng.integers(0, 256, size=(120, 120), dtype=np.uint8)
    rows = ["index,filename,timestamp_ns,global_timestamp_ns"]
    frames: list[dict[str, object]] = []
    for index in range(count):
        name = f"{index:06d}.png"
        assert cv2.imwrite(str(rgb / name), image)
        stamp = index * 33_333_333
        rows.append(f"{index},{name},{stamp},{stamp}")
        if index == 0:
            frames.append(
                {
                    "index": 0,
                    "source": True,
                    "homography": _IDENTITY,
                    "r10": _IDENTITY,
                    "t10": [0.0, 0.0, 0.0],
                    "motion_xyz": [0.0, 0.0, 0.0],
                    "motion_rpy": [0.0, 0.0, 0.0],
                }
            )
            continue
        frames.append(
            {
                "index": index,
                "source": False,
                "homography": _IDENTITY,
                "r10": _IDENTITY,
                "t10": list(translation),
                "motion_xyz": list(translation),
                "motion_rpy": list(motion_rpy),
            }
        )
    (root / "rgb_timestamps.csv").write_text("\n".join(rows) + "\n")
    path = root / "simulation_ground_truth.json"
    path.write_text(json.dumps(frames))
    return path


class SimulatorManifestTest(unittest.TestCase):
    def test_batch_ground_truth_pairs_source_with_later_frames(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _write_batch(root, translation=(0.05, 0.03, 0.0), motion_rpy=(-3.9, 2.7, 2.2))
            manifest = load_manifest(root)

            self.assertEqual(len(manifest.pairs), 1)
            self.assertEqual(manifest.pairs[0].pair_id, "000000_000001")
            self.assertEqual(manifest.pairs[0].image_a, root / "rgb" / "000000.png")
            self.assertEqual(manifest.pairs[0].image_b, root / "rgb" / "000001.png")
            self.assertEqual(manifest.pairs[0].translation_m, (0.05, 0.03, 0.0))
            self.assertEqual(manifest.pairs[0].motion_xyz, (0.05, 0.03, 0.0))
            self.assertEqual(manifest.pairs[0].motion_rpy, (-3.9, 2.7, 2.2))
            self.assertIsNotNone(manifest.camera_matrix)
            assert manifest.camera_matrix is not None
            np.testing.assert_allclose(manifest.camera_matrix, COLOR.matrix())

    def test_identity_pair_runs_all_four_methods(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _write_batch(root)

            output = run_manifest(root)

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

    def test_source_frame_groups_pair_independently(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rgb = root / "rgb"
            rgb.mkdir()
            rng = np.random.default_rng(4)
            image = rng.integers(0, 256, size=(80, 80), dtype=np.uint8)
            rows = ["index,filename,timestamp_ns,global_timestamp_ns"]
            frames: list[dict[str, object]] = []
            for index, source_frame, is_source, translation in (
                (0, 0, True, (0.0, 0.0, 0.0)),
                (1, 0, False, (0.05, 0.0, 0.0)),
                (2, 1, True, (0.0, 0.0, 0.0)),
                (3, 1, False, (0.0, 0.04, 0.0)),
            ):
                name = f"{index:06d}.png"
                assert cv2.imwrite(str(rgb / name), image)
                stamp = index * 33_333_333
                rows.append(f"{index},{name},{stamp},{stamp}")
                frames.append(
                    {
                        "index": index,
                        "source": is_source,
                        "source_frame": source_frame,
                        "homography": _IDENTITY,
                        "r10": _IDENTITY,
                        "t10": list(translation),
                        "motion_xyz": list(translation),
                        "motion_rpy": [0.0, 0.0, 0.0],
                    }
                )
            (root / "rgb_timestamps.csv").write_text("\n".join(rows) + "\n")
            (root / "simulation_ground_truth.json").write_text(json.dumps(frames))

            manifest = load_manifest(root)
            self.assertEqual(len(manifest.pairs), 2)
            self.assertEqual(manifest.pairs[0].pair_id, "000000_000001")
            self.assertEqual(manifest.pairs[0].source_frame, 0)
            self.assertEqual(manifest.pairs[0].translation_m, (0.05, 0.0, 0.0))
            self.assertEqual(manifest.pairs[1].pair_id, "000002_000003")
            self.assertEqual(manifest.pairs[1].source_frame, 1)
            self.assertEqual(manifest.pairs[1].translation_m, (0.0, 0.04, 0.0))

    def test_object_manifest_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "simulation_ground_truth.json"
            path.write_text(json.dumps({"pairs": []}))
            with self.assertRaises(FeatureError):
                load_manifest(path)


if __name__ == "__main__":
    unittest.main()
