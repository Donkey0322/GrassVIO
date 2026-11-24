"""The fitted IMU must stay tied to the visual result that produced it."""

# pyright: reportPrivateUsage=false

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from scripts.analysis.visual_inertial import motion_comparison as motion


class ImuCacheDependencyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.dataset = self.root / "clip-alpha"
        self.output = self.root / "results"
        self.dataset.mkdir()
        self.output.mkdir()
        self.fingerprint = {"source": "unchanged images and calibration"}
        self.dependencies = {
            "gyro_sha256": self.dataset / "gyro.csv",
            "accel_sha256": self.dataset / "accel.csv",
            "visual_sift_sha256": self.output / "visual_sift.csv",
            "imu_zero_v0_sha256": self.output / "imu_zero_v0.csv",
            "imu_rgbd_fit_sha256": self.output / "imu_rgbd_fit.csv",
            "fit_parameters_sha256": self.output / "fit_parameters.json",
        }
        for name, path in self.dependencies.items():
            path.write_text(name + " original\n", encoding="utf-8")
        self.document = {
            "schema_version": motion.MANIFEST_SCHEMA,
            "recording": self.dataset.name,
            "content_verified": True,
            "fit_method": "sift",
            "solver_seed": 0,
            "fit_settings": motion.IMU_FIT_SETTINGS,
            "visual_input_fingerprint": self.fingerprint,
            **{key: motion._sha256(path) for key, path in self.dependencies.items()},
        }
        self.manifest = self.output / "imu_manifest.json"
        self.write_manifest()

    def write_manifest(self) -> None:
        self.manifest.write_text(json.dumps(self.document), encoding="utf-8")

    def current(self, seed: int = 0) -> bool:
        return motion._imu_manifest_current(
            self.manifest, self.dataset, self.fingerprint, seed=seed
        )

    def test_unchanged_dependencies_are_accepted(self) -> None:
        self.assertTrue(self.current())

    def test_sift_result_change_rejects_the_old_fit(self) -> None:
        self.assertTrue(self.current())
        self.dependencies["visual_sift_sha256"].write_text("new SIFT result\n")
        self.assertFalse(self.current())

    def test_requested_solver_seed_must_match(self) -> None:
        self.assertTrue(self.current(0))
        self.assertFalse(self.current(22))

    def test_published_outputs_and_imu_inputs_are_checked(self) -> None:
        for key, path in self.dependencies.items():
            with self.subTest(key=key):
                original = path.read_bytes()
                path.write_bytes(original + b"changed\n")
                self.assertFalse(self.current())
                path.write_bytes(original)
                self.assertTrue(self.current())

    def test_missing_dependency_is_not_current(self) -> None:
        self.dependencies["imu_rgbd_fit_sha256"].unlink()
        self.assertFalse(self.current())

    def test_legacy_manifest_is_not_silently_verified(self) -> None:
        del self.document["fit_settings"]
        self.write_manifest()
        self.assertFalse(self.current())


if __name__ == "__main__":
    unittest.main()
