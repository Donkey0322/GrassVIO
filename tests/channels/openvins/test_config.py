"""Generated OpenVINS configuration follows the recorded camera setup."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from channels.calibration import COLOR_TO_IMU
from channels.openvins.config import camera_calibration, t_cam_imu, write_openvins_configs


class ConfigTests(unittest.TestCase):
    def test_camera_info_overrides_stored_ideal_intrinsics(self) -> None:
        calibration = camera_calibration(
            {
                "/device_0/sensor_1/Color_0/camera_info": (
                    "width=640;height=480;fx=400;fy=401;ppx=320;ppy=240;"
                    "model=Inverse Brown Conrady;coeffs=0.1,0.2,0.01,0.02,0.03"
                )
            }
        )
        self.assertEqual((calibration.fx, calibration.fy), (400.0, 401.0))
        self.assertEqual(calibration.source_model, "Inverse Brown Conrady")
        self.assertTrue(calibration.warnings)

    def test_camera_transform_is_inverse_of_project_transform(self) -> None:
        np.testing.assert_allclose(t_cam_imu() @ COLOR_TO_IMU, np.eye(4), atol=1e-10)

    def test_config_files_are_written(self) -> None:
        calibration = camera_calibration({})
        with tempfile.TemporaryDirectory() as folder:
            estimator, camera, imu = write_openvins_configs(Path(folder), calibration)
            estimator_text = estimator.read_text(encoding="utf-8")
            camera_text = camera.read_text(encoding="utf-8")
            imu_text = imu.read_text(encoding="utf-8")
            for path in (estimator, camera, imu):
                storage = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
                self.assertTrue(storage.isOpened(), path.name)
                storage.release()
        self.assertIn("max_cameras: 1", estimator_text)
        self.assertIn("calib_cam_timeoffset: false", estimator_text)
        self.assertIn("init_dyn_use: true", estimator_text)
        self.assertIn("try_zupt: false", estimator_text)
        self.assertIn('rostopic: "/camera/color/image_raw"', camera_text)
        self.assertIn('rostopic: "/camera/imu"', imu_text)


if __name__ == "__main__":
    unittest.main()
