# Third-party stubs type OpenCV, NumPy, Matplotlib, or SciPy values as Unknown.
# pyright: reportUnknownMemberType=false
"""Known planar routes stay separate from the estimator inputs."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from channels.calibration import COLOR, DEPTH_SCALE
from channels.geometry import camera_pose_world
from channels.rgbd.pose.depth_alignment import align_depth_to_color
from channels.rgbd.simulation.loop_route import (
    HEIGHT_M,
    NEAR_OFFSET_M,
    NEAR_YAW_DEG,
    OPEN_DISTANCE_M,
    OPEN_STEPS,
    SIDE_M,
    STEPS_PER_SIDE,
    endpoint_pose,
    exact_return_route,
    near_return_route,
    open_route,
    render_unaligned_depth_mm,
    write_sequence,
)
from channels.rgbd.simulation.render import plane_depth_m
from channels.rgbd.trajectory.odometry import read_frames


def _texture() -> np.ndarray:
    image = np.zeros((COLOR.height, COLOR.width, 3), dtype=np.uint8)
    image[40:440, 40:600] = (40, 140, 70)
    image[::20, :, :] = (20, 80, 30)
    image[:, ::20, :] = (20, 80, 30)
    return image


class RouteEndpointTests(unittest.TestCase):
    def test_exact_square_returns_to_the_start(self) -> None:
        route = exact_return_route()
        self.assertEqual(route.steps, 4 * STEPS_PER_SIDE)
        rotation, _translation, center = endpoint_pose(route)
        np.testing.assert_allclose(center, 0.0, atol=1e-12)
        np.testing.assert_allclose(rotation, np.eye(3), atol=1e-12)
        np.testing.assert_allclose(route.views[-1].center, route.views[0].center)

    def test_near_route_keeps_two_centimetres_and_two_degrees(self) -> None:
        route = near_return_route()
        rotation, translation, center = endpoint_pose(route)
        self.assertAlmostEqual(float(np.linalg.norm(center)), float(np.linalg.norm(NEAR_OFFSET_M)))
        np.testing.assert_allclose(center[:2], NEAR_OFFSET_M, atol=1e-12)
        cosine = (float(np.trace(rotation)) - 1.0) / 2.0
        self.assertAlmostEqual(float(np.degrees(np.arccos(cosine))), NEAR_YAW_DEG, places=6)
        point = np.array([0.1, -0.2, 0.0])
        start, end = route.views[0], route.views[-1]
        source = start.r_wc.T @ (point - start.center)
        target = end.r_wc.T @ (point - end.center)
        np.testing.assert_allclose(rotation @ source + translation, target, atol=1e-9)
        manual = -rotation.T @ translation
        np.testing.assert_allclose(center, manual, atol=1e-12)

    def test_open_route_ends_at_the_chosen_distance(self) -> None:
        route = open_route()
        self.assertEqual(route.steps, OPEN_STEPS)
        _rotation, _translation, center = endpoint_pose(route)
        self.assertAlmostEqual(float(np.linalg.norm(center)), OPEN_DISTANCE_M)
        self.assertGreater(float(np.linalg.norm(center)), 0.1)
        self.assertAlmostEqual(float(route.views[-1].center[0]), OPEN_DISTANCE_M)
        self.assertLess(SIDE_M, 0.5)


class DepthAndSplitTests(unittest.TestCase):
    def test_depth_is_millimetres_on_the_depth_camera_until_alignment(self) -> None:
        center, rotation = camera_pose_world((0.0, 0.0, HEIGHT_M), (0.0, 0.0, 0.0))
        mask = np.ones((COLOR.height, COLOR.width), dtype=bool)
        raw = render_unaligned_depth_mm(center, rotation, mask)
        positive = raw[raw > 0]
        self.assertGreater(int(positive.size), 1000)
        self.assertAlmostEqual(float(np.median(positive)) * DEPTH_SCALE, HEIGHT_M, delta=0.03)
        aligned = align_depth_to_color(raw)
        color_depth = plane_depth_m(COLOR.matrix(), center, rotation, mask.shape)
        both = (aligned > 0) & np.isfinite(color_depth)
        self.assertGreater(int(np.count_nonzero(both)), 1000)
        error = np.abs(aligned[both] * DEPTH_SCALE - color_depth[both])
        self.assertLess(float(np.median(error)), 0.01)

    def test_truth_is_not_written_into_the_recording_directory(self) -> None:
        route = exact_return_route()
        short = type(route)(route.name, route.kind, route.views[:2])
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            dataset = root / "dataset"
            truth = root / "truth"
            write_sequence(_texture(), short, dataset, truth, texture_source="synthetic-grid")
            self.assertTrue((dataset / "rgb" / "000000.png").is_file())
            self.assertTrue((dataset / "depth" / "000001.png").is_file())
            self.assertTrue((dataset / "valid" / "000001.png").is_file())
            self.assertFalse((dataset / "endpoint.json").exists())
            self.assertFalse((dataset / "poses.csv").exists())
            self.assertTrue((truth / "endpoint.json").is_file())
            self.assertTrue((truth / "poses.csv").is_file())
            metadata = json.loads((dataset / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["scene"], "static_plane")
            self.assertEqual(metadata["streams"]["depth"]["depth_units"], "0.001000")
            frames = read_frames(dataset / "rgb_timestamps.csv")
            self.assertEqual([frame.index for frame in frames], [0, 1])
            endpoint = json.loads((truth / "endpoint.json").read_text(encoding="utf-8"))
            self.assertIn("P_b = R_ba @ P_a + t_ba", endpoint["pose_direction"])


if __name__ == "__main__":
    unittest.main()
