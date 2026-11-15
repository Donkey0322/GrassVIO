"""Cross-recording statistics and real-camera motion from gyro."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from channels.rgbd.method.errors import FeatureError
from scripts.analysis.rgbd.method.recording_report import (
    _rotation_between_frames,  # pyright: ignore[reportPrivateUsage]
    block_bootstrap_mean,
    discover,
    interval,
)


class RealRotationTests(unittest.TestCase):
    def test_constant_gyro_integrates_to_expected_angle(self) -> None:
        frame_ns = 33_333_333
        stamps = [index * frame_ns for index in range(5)]
        gyro_t = np.arange(0, 5 * frame_ns, 5_000_000, dtype=np.int64)
        gyro_w = np.zeros((len(gyro_t), 3))
        gyro_w[:, 1] = 0.2
        angles = _rotation_between_frames(stamps, gyro_t, gyro_w)
        expected = math.degrees(0.2 * frame_ns / 1e9)
        # The first gyro sample is held across the interval, so the angle is close, not exact.
        for angle in angles[:-1]:
            self.assertAlmostEqual(angle, expected, delta=expected * 0.2)

    def test_stationary_gyro_is_zero(self) -> None:
        stamps = [0, 33_000_000, 66_000_000]
        gyro_t = np.arange(0, 70_000_000, 5_000_000, dtype=np.int64)
        gyro_w = np.zeros((len(gyro_t), 3))
        self.assertEqual(_rotation_between_frames(stamps, gyro_t, gyro_w), [0.0, 0.0, 0.0])


class BootstrapTests(unittest.TestCase):
    def test_constant_series_has_zero_width_interval(self) -> None:
        rng = np.random.default_rng(0)
        draws = block_bootstrap_mean([np.full(100, 0.4)], rng, iterations=50)
        low, high = interval(draws)
        self.assertAlmostEqual(low, 0.4)
        self.assertAlmostEqual(high, 0.4)

    def test_interval_covers_the_sample_mean(self) -> None:
        rng = np.random.default_rng(1)
        values = rng.uniform(0.0, 1.0, size=200)
        low, high = interval(block_bootstrap_mean([values], rng, iterations=400, block=20))
        self.assertLess(low, float(values.mean()))
        self.assertGreater(high, float(values.mean()))

    def test_block_as_long_as_the_series_cannot_move(self) -> None:
        rng = np.random.default_rng(3)
        values = np.linspace(0.0, 1.0, 30)
        draws = block_bootstrap_mean([values], rng, iterations=30, block=30)
        self.assertEqual(len(set(np.round(draws, 10))), 1)

    def test_single_frames_can_move(self) -> None:
        rng = np.random.default_rng(4)
        values = np.linspace(0.0, 1.0, 30)
        low, high = interval(block_bootstrap_mean([values], rng, iterations=200, block=1))
        self.assertLess(low, float(values.mean()))
        self.assertGreater(high, float(values.mean()))

    def test_short_recording_is_not_replaced_by_a_long_one(self) -> None:
        rng = np.random.default_rng(2)
        draws = block_bootstrap_mean([np.zeros(10), np.ones(990)], rng, iterations=100, block=5)
        self.assertAlmostEqual(float(draws.mean()), 0.99, delta=0.01)


class DiscoverTests(unittest.TestCase):
    def test_missing_extract_names_the_bag(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            batch = root / "batches" / "sim_20260101_000000"
            batch.mkdir(parents=True)
            (batch / "simulation_ground_truth.json").write_text("[]")
            (root / "extracts").mkdir()
            with self.assertRaises(FeatureError) as caught:
                discover(root / "batches", root / "extracts")
            self.assertIn("20260101_000000", str(caught.exception))

    def test_pairs_batch_with_extract(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            batch = root / "batches" / "sim_20260101_000000"
            batch.mkdir(parents=True)
            (batch / "simulation_ground_truth.json").write_text("[]")
            (root / "extracts" / "20260101_000000").mkdir(parents=True)
            pairs = discover(root / "batches", root / "extracts")
            self.assertEqual(len(pairs), 1)
            self.assertEqual(pairs[0][1].name, "20260101_000000")


if __name__ == "__main__":
    unittest.main()
