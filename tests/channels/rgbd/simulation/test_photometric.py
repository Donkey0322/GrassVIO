"""Photometric perturbations stay deterministic and preserve simulation geometry."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from channels.rgbd.simulation.camera_motion import AxisMotion, write_batch
from channels.rgbd.simulation.photometric import PhotometricPerturbation, apply


class PhotometricTests(unittest.TestCase):
    def test_identity_is_unchanged(self) -> None:
        image = np.array([[[10, 20, 30], [40, 50, 60]]], dtype=np.uint8)
        result = apply(image, PhotometricPerturbation())
        np.testing.assert_array_equal(result, image)
        self.assertIsNot(result, image)

    def test_global_gain_and_offset(self) -> None:
        image = np.array([[[100, 200, 0]]], dtype=np.uint8)
        settings = PhotometricPerturbation(gain=0.5, offset=10.0)
        result = apply(image, settings)
        np.testing.assert_array_equal(result, [[[60, 110, 10]]])

    def test_gamma_is_applied_before_gain(self) -> None:
        image = np.array([[[64, 128, 192]]], dtype=np.uint8)
        settings = PhotometricPerturbation(gamma=2.0)
        result = apply(image, settings)
        np.testing.assert_array_equal(result, [[[16, 64, 145]]])

    def test_hard_shadow_changes_its_inside_only(self) -> None:
        image = np.full((100, 100, 3), 128, dtype=np.uint8)
        settings = PhotometricPerturbation(
            shadow_gain=0.5,
            shadow_center=(0.5, 0.5),
            shadow_radius=(0.25, 0.25),
            shadow_softness=0.0,
        )
        result = apply(image, settings)
        self.assertTrue(bool((result[50, 50] == 64).all()))
        self.assertTrue(bool((result[5, 5] == 128).all()))

    def test_soft_shadow_has_an_intermediate_boundary(self) -> None:
        image = np.full((101, 101, 3), 200, dtype=np.uint8)
        settings = PhotometricPerturbation(
            shadow_gain=0.5,
            shadow_center=(0.5, 0.5),
            shadow_radius=(0.25, 0.25),
            shadow_softness=0.1,
        )
        result = apply(image, settings)
        self.assertEqual(int(result[50, 50, 0]), 100)
        self.assertEqual(int(result[0, 0, 0]), 200)
        self.assertLess(int(result[50, 75, 0]), 200)
        self.assertGreater(int(result[50, 75, 0]), 100)

    def test_valid_mask_preserves_unwarped_pixels(self) -> None:
        image = np.full((8, 8, 3), 100, dtype=np.uint8)
        mask = np.zeros((8, 8), dtype=bool)
        mask[:, :4] = True
        result = apply(
            image,
            PhotometricPerturbation(gain=0.5),
            valid_mask=mask,
        )
        self.assertTrue(bool((result[:, :4] == 50).all()))
        self.assertTrue(bool((result[:, 4:] == 100).all()))

    def test_invalid_parameters_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            PhotometricPerturbation(gain=0.0)
        with self.assertRaises(ValueError):
            PhotometricPerturbation(shadow_gain=1.1)
        with self.assertRaises(ValueError):
            PhotometricPerturbation(shadow_softness=-0.1)


class BatchIntegrationTests(unittest.TestCase):
    def test_batch_writes_perturbed_target_and_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            dataset = root / "extract"
            (dataset / "rgb").mkdir(parents=True)
            image = np.full((48, 64, 3), 120, dtype=np.uint8)
            self.assertTrue(cv2.imwrite(str(dataset / "rgb" / "000000.png"), image))
            (dataset / "rgb_timestamps.csv").write_text(
                "index,filename,timestamp_ns,global_timestamp_ns\n0,000000.png,0,0\n"
            )
            settings = PhotometricPerturbation(
                gain=0.8,
                shadow_gain=0.5,
                shadow_center=(0.5, 0.5),
                shadow_radius=(0.2, 0.2),
                shadow_softness=0.0,
            )
            out = root / "batch"
            motion = AxisMotion("yaw", 0.0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
            write_batch(
                dataset,
                out,
                [0],
                motion,
                1.0,
                "extract",
                photometric=settings,
            )

            source = cv2.imread(str(out / "rgb" / "000000.png"), cv2.IMREAD_COLOR)
            target = cv2.imread(str(out / "rgb" / "000001.png"), cv2.IMREAD_COLOR)
            assert source is not None
            assert target is not None
            self.assertTrue(bool((source == 120).all()))
            self.assertEqual(int(target[24, 32, 0]), 48)
            manifest = json.loads((out / "simulation_ground_truth.json").read_text())
            self.assertIsNone(manifest[0]["photometric"])
            self.assertEqual(manifest[1]["photometric"]["gain"], 0.8)
            self.assertEqual(manifest[1]["photometric"]["shadow_gain"], 0.5)


if __name__ == "__main__":
    unittest.main()
