"""Tests for the per-axis IMU/visual drift figure helpers."""

from __future__ import annotations

# The helper functions are intentionally private to the plotting module.
# pyright: reportPrivateUsage=false
import math
import tempfile
import unittest
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scripts.analysis.imu.drift_axes import (
    MotionTrack,
    _plot_axis_comparison,
    _position_error,
    _rotation_error_deg,
    remove_image_streams,
)


def _rot_z(angle: float) -> np.ndarray:
    cosine, sine = math.cos(angle), math.sin(angle)
    return np.array(
        [
            [cosine, -sine, 0.0],
            [sine, cosine, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )


def _track(translation: np.ndarray, rotation: np.ndarray) -> MotionTrack:
    frames = np.arange(len(translation), dtype=np.int64)
    timestamps = frames.astype(np.int64) * 100_000_000
    times = timestamps.astype(np.float64) / 1e9
    return MotionTrack(frames, timestamps, times, translation, np.zeros((len(frames), 3)), rotation)


class AxisComparisonTest(unittest.TestCase):
    def test_each_panel_overlays_raw_compensated_and_visual(self) -> None:
        figure, axis = plt.subplots()
        values = np.arange(9, dtype=np.float64).reshape(3, 3)
        _plot_axis_comparison(
            axis,
            np.asarray([0.0, 0.1, 0.2]),
            values,
            values + 1.0,
            values + 2.0,
            0,
            "Translation X",
            "x (m)",
        )
        self.assertEqual(
            [line.get_label() for line in axis.lines[:3]],
            ["raw IMU", "compensated IMU", "visual"],
        )
        plt.close(figure)


class ErrorTest(unittest.TestCase):
    def test_position_error_keeps_axes_and_magnitude(self) -> None:
        identity = np.asarray([np.eye(3), np.eye(3)], dtype=np.float64)
        reference = _track(np.zeros((2, 3)), identity)
        estimate = _track(
            np.array([[1.0, 2.0, 2.0], [0.0, 0.0, 0.0]]),
            identity,
        )
        error = _position_error(reference, estimate)
        np.testing.assert_allclose(error[0], [1.0, 2.0, 2.0, 3.0])

    def test_rotation_error_reports_z_axis_and_magnitude(self) -> None:
        identity = np.asarray([np.eye(3), np.eye(3)], dtype=np.float64)
        reference = _track(np.zeros((2, 3)), identity)
        estimate = _track(np.zeros((2, 3)), identity)
        rotated = estimate.rotation_matrix.copy()
        rotated[1] = _rot_z(math.radians(10.0))
        estimate = MotionTrack(
            estimate.frames,
            estimate.timestamps_ns,
            estimate.times_s,
            estimate.translation_m,
            estimate.rotation_deg,
            rotated,
        )
        error = _rotation_error_deg(reference, estimate)
        self.assertAlmostEqual(float(error[1, 2]), 10.0, places=6)
        self.assertAlmostEqual(float(error[1, 3]), 10.0, places=6)


class ImageCleanupTest(unittest.TestCase):
    def test_removes_rgb_and_depth_files_but_keeps_timestamps(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            dataset = Path(temporary) / "recording"
            for relative in (
                "rgb/000000.png",
                "rgb/nested/000001.png",
                "depth/000000.png",
                "depth/nested/000001.png",
            ):
                path = dataset / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"image")
            for relative in ("rgb_timestamps.csv", "depth_timestamps.csv", "gyro.csv"):
                (dataset / relative).write_text("kept\n", encoding="utf-8")

            removed, removed_bytes = remove_image_streams(dataset)

            self.assertEqual(removed, 4)
            self.assertEqual(removed_bytes, 20)
            remaining_images = [
                path
                for name in ("rgb", "depth")
                for path in (dataset / name).rglob("*.png")
            ]
            self.assertEqual(remaining_images, [])
            self.assertTrue((dataset / "rgb_timestamps.csv").is_file())
            self.assertTrue((dataset / "depth_timestamps.csv").is_file())
            self.assertTrue((dataset / "gyro.csv").is_file())


if __name__ == "__main__":
    unittest.main()
