"""One-axis sweep batches load in the simulator evaluator and mean what they say."""

# NumPy linalg stubs are partially unknown under strict mode.
# pyright: reportUnknownMemberType=false

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from channels.rgbd.method.errors import FeatureError
from channels.rgbd.method.evaluate import load_manifest
from channels.rgbd.simulation.camera_motion import (
    AxisMotion,
    axis_motions,
    combined_motion,
    pick_frames,
    write_batch,
)
from scripts.analysis.rgbd.method.axis_report import find_batches, parse_motion


def _extract(root: Path, count: int) -> Path:
    dataset = root / "extract"
    (dataset / "rgb").mkdir(parents=True)
    rng = np.random.default_rng(5)
    rows = ["index,filename,timestamp_ns,global_timestamp_ns"]
    for index in range(count):
        name = f"{index:06d}.png"
        image = rng.integers(0, 256, size=(96, 128, 3), dtype=np.uint8)
        assert cv2.imwrite(str(dataset / "rgb" / name), image)
        rows.append(f"{index},{name},{index},{index}")
    (dataset / "rgb_timestamps.csv").write_text("\n".join(rows) + "\n")
    return dataset


def _read(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    assert image is not None, path
    return image


class MotionListTests(unittest.TestCase):
    def test_six_axes_three_sizes_each(self) -> None:
        motions = axis_motions()
        self.assertEqual(len(motions), 18)
        self.assertEqual(len({m.name for m in motions}), 18)
        for motion in motions:
            moved = [v for v in (*motion.xyz, *motion.rpy) if v != 0.0]
            self.assertEqual(len(moved), 1, motion.name)

    def test_names_round_trip(self) -> None:
        for motion in axis_motions():
            axis, level = parse_motion(motion.name)
            self.assertEqual(axis, motion.axis)
            self.assertAlmostEqual(level, motion.level)

    def test_unknown_folder_name_is_an_error(self) -> None:
        with self.assertRaises(FeatureError):
            parse_motion("study")

    def test_pick_frames_spreads_without_repeats(self) -> None:
        picked = pick_frames(5, 100)
        self.assertEqual(picked[0], 0)
        self.assertEqual(picked[-1], 99)
        self.assertEqual(len(picked), len(set(picked)))
        self.assertEqual(pick_frames(10, 4), [0, 1, 2, 3])


class BatchTests(unittest.TestCase):
    def test_yaw_batch_loads_with_the_commanded_angle(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            dataset = _extract(root, 6)
            motion = AxisMotion("yaw", 10.0, (0.0, 0.0, 0.0), (0.0, 0.0, 10.0))
            out = root / "yaw_10deg"
            write_batch(dataset, out, [1, 4], motion, 1.0, "extract")
            manifest = load_manifest(out)
            self.assertEqual([pair.source_frame for pair in manifest.pairs], [1, 4])
            pair = manifest.pairs[0]
            assert pair.rotation_a_to_b is not None
            assert pair.translation_m is not None
            angle = math.degrees(math.acos((float(np.trace(pair.rotation_a_to_b)) - 1.0) / 2.0))
            self.assertAlmostEqual(angle, 10.0, places=3)
            self.assertLess(float(np.linalg.norm(pair.translation_m)), 1e-9)
            self.assertIsNotNone(pair.depth_a)

    def test_translation_batch_moves_the_camera_not_the_axes(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            dataset = _extract(root, 3)
            motion = AxisMotion("x", 0.1, (0.1, 0.0, 0.0), (0.0, 0.0, 0.0))
            out = root / "x_0.1m"
            write_batch(dataset, out, [0], motion, 1.0, "extract")
            pair = load_manifest(out).pairs[0]
            assert pair.rotation_a_to_b is not None
            assert pair.translation_m is not None
            np.testing.assert_allclose(pair.rotation_a_to_b, np.eye(3), atol=1e-12)
            self.assertAlmostEqual(float(np.linalg.norm(pair.translation_m)), 0.1, places=9)


class BatchLayoutTests(unittest.TestCase):
    def test_masks_and_depth_follow_the_warp(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            dataset = _extract(root, 2)
            motion = AxisMotion("yaw", 20.0, (0.0, 0.0, 0.0), (0.0, 0.0, 20.0))
            out = root / "yaw_20deg"
            write_batch(dataset, out, [0], motion, 1.0, "extract")
            names = ("depth", "geometry_depth", "valid_mask", "rgb")
            for folder in names:
                self.assertEqual(len(list((out / folder).glob("*.png"))), 2)
            source_mask = _read(out / "valid_mask" / "000000.png")
            sim_mask = _read(out / "valid_mask" / "000001.png")
            depth = _read(out / "depth" / "000001.png")
            geometry = _read(out / "geometry_depth" / "000001.png")
            self.assertTrue(bool((source_mask == 255).all()))
            self.assertTrue(bool((sim_mask == 0).any()))
            self.assertTrue(bool((geometry > 0).all()))
            self.assertTrue(bool((depth[sim_mask == 0] == 0).all()))
            self.assertTrue(bool((depth[sim_mask > 0] == geometry[sim_mask > 0]).all()))

    def test_combined_motion_matches_the_simulate_defaults(self) -> None:
        self.assertEqual(combined_motion().xyz, (0.05, 0.03, 0.10))
        self.assertEqual(combined_motion().rpy, (5.0, 10.0, 20.0))
        self.assertEqual(combined_motion().name, "combined")


class DiscoverBatchTests(unittest.TestCase):
    def test_empty_sweep_is_an_error(self) -> None:
        with tempfile.TemporaryDirectory() as raw, self.assertRaises(FeatureError):
            find_batches(Path(raw))


if __name__ == "__main__":
    unittest.main()
