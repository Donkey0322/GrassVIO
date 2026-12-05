"""Numeric checks for the image-only SfM solver. These scenes are synthetic."""

# NumPy and OpenCV stubs leave several array members partially unknown.
# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from channels.rgbd.method.errors import FeatureError
from channels.sfm.adaptive import densify_gaps
from channels.sfm.keyframes import assess_two_view, stride_indices
from channels.sfm.pipeline import SfmConfig, reconstruct_recording, source_fingerprint
from channels.sfm.scale import camera_to_world, estimate_scale, scale_points
from channels.sfm.solver import TrackUnion, bundle_adjust, reconstruct, triangulate

_K = np.array([[500.0, 0, 320], [0, 500, 240], [0, 0, 1]])


def _scene() -> tuple[
    np.ndarray, dict[int, np.ndarray], list[dict[str, np.ndarray]], list[dict[int, int]]
]:
    rng = np.random.default_rng(566)
    xyz = rng.uniform([-1.0, -0.7, 3.0], [1.0, 0.7, 6.0], (100, 3))
    poses: dict[int, np.ndarray] = {}
    features: list[dict[str, np.ndarray]] = []
    for index in range(5):
        pose = np.eye(4)
        pose[:3, :3] = cv2.Rodrigues(np.array([0.01 * index, -0.015 * index, 0.003 * index]))[0]
        pose[:3, 3] = [-0.17 * index, -0.03 * index, 0.01 * index]
        poses[index] = pose
        camera = xyz @ pose[:3, :3].T + pose[:3, 3]
        features.append(
            {
                "xy": camera[:, :2] / camera[:, 2:],
                "pixels": camera[:, :2] / camera[:, 2:],
                "descriptors": np.zeros((len(xyz), 128), np.float32),
            }
        )
    tracks = [{camera: track for camera in poses} for track in range(len(xyz))]
    return xyz, poses, features, tracks


def _pair(tx: float = 0.0, rotation_deg: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(13)
    world = rng.uniform([-2, -1.5, 4], [2, 1.5, 8], (250, 3))
    rotation = cv2.Rodrigues(np.array([0.0, np.deg2rad(rotation_deg), 0.0]))[0]

    def project(points: np.ndarray) -> np.ndarray:
        pixels = points @ _K.T
        return pixels[:, :2] / pixels[:, 2:]

    return project(world), project(world @ rotation.T + np.array([tx, 0.0, 0.0]))


class SfmSolverTests(unittest.TestCase):
    def test_track_union_rejects_two_features_in_one_camera(self) -> None:
        union = TrackUnion()
        self.assertTrue(union.merge((0, 0), (1, 0)))
        self.assertTrue(union.merge((1, 0), (2, 0)))
        self.assertFalse(union.merge((2, 0), (0, 1)))
        self.assertEqual(len(union.members[union.find((0, 0))]), 3)

    def test_triangulation_rejects_pure_rotation_and_recovers_baseline(self) -> None:
        xyz, poses, features, tracks = _scene()
        point = triangulate(tracks[0], features, poses, 600.0)
        self.assertIsNotNone(point)
        assert point is not None
        np.testing.assert_allclose(point, xyz[0], atol=1e-8)
        still = {0: np.eye(4), 1: np.eye(4)}
        stationary = [{"xy": features[0]["xy"]}, {"xy": features[0]["xy"]}]
        self.assertIsNone(triangulate({0: 0, 1: 0}, stationary, still, 600.0))

    def test_bundle_adjustment_keeps_the_fixed_camera_and_scale_gauge(self) -> None:
        xyz, poses, features, tracks = _scene()
        rng = np.random.default_rng(9)
        perturbed = {index: pose.copy() for index, pose in poses.items()}
        for index in range(2, 5):
            perturbed[index][:3, 3] += rng.normal(0, 0.015, 3)
        points = {index: point + rng.normal(0, 0.025, 3) for index, point in enumerate(xyz)}
        refined, _points, info = bundle_adjust(
            perturbed, points, tracks, features, 1, 600.0, max_nfev=80
        )
        self.assertLess(info["after_median_px"], info["before_median_px"] * 0.05)
        np.testing.assert_allclose(refined[0], poses[0], atol=1e-10)
        self.assertLess(abs(refined[1][0, 3] - poses[1][0, 3]), 1e-12)

    def test_incremental_reconstruction_reserves_landmarks(self) -> None:
        _xyz, true_poses, features, tracks = _scene()
        poses, points, info = reconstruct(features, tracks, 600.0, max_points=200)
        self.assertEqual(len(poses), 5)
        self.assertGreaterEqual(len(points), 50)
        self.assertGreaterEqual(info["validation_observations"], 20)
        self.assertLess(info["validation_median_px"], 0.05)
        scale = np.linalg.norm(poses[4][:3, 3]) / np.linalg.norm(true_poses[4][:3, 3])
        np.testing.assert_allclose(poses[2][:3, 3] / scale, true_poses[2][:3, 3], atol=0.002)

    def test_rotation_alone_is_not_a_baseline(self) -> None:
        for rotation_deg in (0.0, 8.0, 25.0):
            with self.subTest(rotation_deg=rotation_deg):
                src, dst = _pair(rotation_deg=rotation_deg)
                result = assess_two_view(src, dst, _K)
                self.assertFalse(result["eligible"])
                self.assertEqual(result["plane_check"], "supported")
                self.assertEqual(result["reason"], "rotation_only_explains_matches")

    def test_noisy_rotation_and_narrow_baseline_stay_ineligible(self) -> None:
        src, dst = _pair(rotation_deg=8.0)
        rng = np.random.default_rng(21)
        noisy = assess_two_view(
            src + rng.normal(0, 0.15, src.shape),
            dst + rng.normal(0, 0.15, dst.shape),
            _K,
        )
        self.assertFalse(noisy["eligible"])
        self.assertEqual(noisy["reason"], "rotation_only_explains_matches")
        narrow = assess_two_view(*_pair(tx=0.01), _K)
        self.assertFalse(narrow["eligible"])
        wide = assess_two_view(*_pair(tx=0.6, rotation_deg=3.0), _K)
        self.assertTrue(wide["eligible"])
        self.assertGreater(wide["median_parallax_deg"], 2)
        self.assertEqual(wide["translation_scale"], "unknown")

    def test_schedule_keeps_the_anchor_and_dense_retry_brackets_gaps(self) -> None:
        self.assertEqual(stride_indices(101, 25, 2)[:3], [0, 2, 25])
        self.assertEqual(stride_indices(101, 25, 2)[-1], 100)
        self.assertEqual(
            densify_gaps([0, 25, 50, 75], {50}),
            [0, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75],
        )
        self.assertEqual(densify_gaps([0, 25, 50], set()), [0, 25, 50])
        with self.assertRaises(ValueError):
            densify_gaps([0, 25], {25}, step=0)

    def test_scale_is_shared_and_a_dispersed_depth_sample_is_not_applied(self) -> None:
        tracks = [{0: index} for index in range(40)]
        points = {index: np.array([0.0, 0.0, 1.0]) for index in range(40)}
        pixels = np.column_stack((np.full(40, 10.0), np.arange(40, dtype=float)))
        features = [{"pixels": pixels, "xy": pixels, "descriptors": np.zeros((40, 8))}]
        depth = np.full((50, 20), np.nan)
        depth[np.arange(40), 10] = 2.0
        scale, info = estimate_scale(points, tracks, features, depth)
        self.assertTrue(info["usable"])
        assert scale is not None
        _order, poses = camera_to_world(
            {0: np.eye(4), 1: _translated(np.array([-0.4, 0.0, 0.0]))}, scale
        )
        _ids, cloud = scale_points(points, scale)
        self.assertAlmostEqual(float(poses[1][0, 3]), 0.4 * scale)
        self.assertAlmostEqual(float(cloud[0, 2]), scale)
        scattered = depth.copy()
        scattered[np.arange(40), 10] = np.linspace(0.2, 5.0, 40)
        rejected, rejected_info = estimate_scale(points, tracks, features, scattered)
        self.assertIsNone(rejected)
        self.assertFalse(rejected_info["usable"])
        self.assertEqual(rejected_info["status"], "dispersion_too_high")
        missing, missing_info = estimate_scale(points, tracks, features, None)
        self.assertIsNone(missing)
        self.assertEqual(missing_info["status"], "insufficient_initial_depth")

    def test_cache_reuses_a_matching_fingerprint_and_rejects_a_new_config(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            dataset = root / "clip_cache"
            dataset.mkdir()
            with (dataset / "rgb_timestamps.csv").open("w", newline="") as handle:
                handle.write(
                    "index,filename,global_timestamp_ns\n0,000000.png,10\n1,000001.png,20\n"
                )
            config = SfmConfig()
            fingerprint = source_fingerprint(dataset, config, 2)
            internal = root / "out" / "internal"
            internal.mkdir(parents=True)
            payload: dict[str, Any] = {
                "recording": "clip_cache",
                "source_fingerprint": fingerprint,
                "registered_frames": [],
            }
            (internal / "reconstruction.json").write_text(json.dumps(payload))
            np.savez_compressed(
                internal / "structure.npz", points=np.zeros((1, 3)), track_ids=np.array([0])
            )
            loaded = reconstruct_recording(dataset, root / "out", config)
            self.assertTrue(loaded.cached)
            self.assertEqual(loaded.fingerprint, fingerprint)
            with self.assertRaises(FeatureError):
                reconstruct_recording(dataset, root / "out", SfmConfig(stride=10))


def _translated(translation: np.ndarray) -> np.ndarray:
    pose = np.eye(4)
    pose[:3, 3] = translation
    return pose
