# Third-party stubs type OpenCV, NumPy, Matplotlib, or SciPy values as Unknown.
# pyright: reportUnknownMemberType=false
"""Verify the simulator's geometry, depth, and IMU against known poses."""

from __future__ import annotations

import unittest

import cv2
import numpy as np

from channels.calibration import COLOR, DEPTH_SCALE
from channels.geometry import (
    camera_pose_world,
    plane_homography,
    plane_in_camera,
    relative_transform,
)
from channels.imu.simulation import synthesize_imu
from channels.rgbd.simulation.render import (
    depth_planar,
    plane_depth_m,
    warp_coverage_mask,
    warp_planar,
)
from channels.rgbd.simulation.sequences import perturbed_pose


def _project(
    point_world: np.ndarray, c_w: np.ndarray, r_wc: np.ndarray, k: np.ndarray
) -> np.ndarray:
    point_camera = r_wc.T @ (point_world - c_w)
    pixel = k @ point_camera
    return pixel[:2] / pixel[2]


def _optical_depth(pixel: np.ndarray, c_w: np.ndarray, r_wc: np.ndarray, k: np.ndarray) -> float:
    n_c, d_c = plane_in_camera(c_w, r_wc)
    bearing = np.linalg.inv(k) @ np.array([pixel[0], pixel[1], 1.0])
    return float(-d_c / (n_c @ bearing))


class GeometryTest(unittest.TestCase):
    def setUp(self) -> None:
        self.k = COLOR.matrix()
        self.c0, self.r0 = camera_pose_world((0.0, 0.0, 1.0), (0.0, 0.0, 0.0))
        self.c1, self.r1 = perturbed_pose(self.c0, self.r0, (0.05, 0.03, 0.10), (5.0, 10.0, 20.0))

    def test_homography_maps_ground_points(self) -> None:
        n0, d0 = plane_in_camera(self.c0, self.r0)
        r10, t10 = relative_transform(self.c0, self.r0, self.c1, self.r1)
        homography = plane_homography(self.k, self.k, r10, t10, n0, d0)
        points = [
            np.array([0.0, 0.0, 0.0]),
            np.array([0.2, 0.3, 0.0]),
            np.array([-0.4, 0.5, 0.0]),
            np.array([0.1, -0.2, 0.0]),
        ]
        for point in points:
            p0 = _project(point, self.c0, self.r0, self.k)
            p1 = _project(point, self.c1, self.r1, self.k)
            mapped = homography @ np.array([p0[0], p0[1], 1.0])
            mapped = mapped[:2] / mapped[2]
            np.testing.assert_allclose(mapped, p1, atol=1e-6)

    def test_homography_third_row_encodes_depth_ratio(self) -> None:
        n0, d0 = plane_in_camera(self.c0, self.r0)
        r10, t10 = relative_transform(self.c0, self.r0, self.c1, self.r1)
        homography = plane_homography(self.k, self.k, r10, t10, n0, d0)
        point = np.array([0.2, 0.3, 0.0])
        p0 = _project(point, self.c0, self.r0, self.k)
        z0 = _optical_depth(p0, self.c0, self.r0, self.k)
        z1 = _optical_depth(_project(point, self.c1, self.r1, self.k), self.c1, self.r1, self.k)
        homogeneous = homography @ np.array([p0[0], p0[1], 1.0])
        self.assertAlmostEqual(float(homogeneous[2]), z1 / z0, places=6)

    def test_planar_depth_matches_camera_height_at_center(self) -> None:
        depth = depth_planar(self.k, self.c0, self.r0, (480, 640), DEPTH_SCALE)
        cx = int(round(self.k[0, 2]))
        cy = int(round(self.k[1, 2]))
        self.assertAlmostEqual(depth[cy, cx] * DEPTH_SCALE, 1.0, places=3)

    def test_plane_depth_m_is_finite_everywhere_for_downward_camera(self) -> None:
        depth = plane_depth_m(self.k, self.c0, self.r0, (480, 640))
        self.assertEqual(depth.shape, (480, 640))
        self.assertEqual(depth.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(depth)))

    def test_depth_planar_respects_valid_mask(self) -> None:
        geometry = depth_planar(self.k, self.c0, self.r0, (480, 640), DEPTH_SCALE)
        mask = np.zeros((480, 640), dtype=bool)
        mask[100:200, 100:200] = True
        masked = depth_planar(self.k, self.c0, self.r0, (480, 640), DEPTH_SCALE, valid_mask=mask)
        self.assertTrue(np.all(masked[~mask] == 0))
        np.testing.assert_array_equal(masked[mask], geometry[mask])

    def test_warp_coverage_mask_marks_valid_source_pixels(self) -> None:
        identity = np.eye(3)
        self.assertTrue(np.all(warp_coverage_mask((480, 640), identity)))
        _, homography = warp_planar(
            np.zeros((480, 640, 3), dtype=np.uint8),
            self.k,
            self.c0,
            self.r0,
            self.c1,
            self.r1,
        )
        mask = warp_coverage_mask((480, 640), homography)
        self.assertEqual(mask.shape, (480, 640))
        self.assertTrue(np.any(mask))
        self.assertTrue(np.any(~mask))

    def test_warp_keeps_image_shape(self) -> None:
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        warped, homography = warp_planar(image, self.k, self.c0, self.r0, self.c1, self.r1)
        self.assertEqual(warped.shape, image.shape)
        self.assertEqual(homography.shape, (3, 3))


class ImuTest(unittest.TestCase):
    def setUp(self) -> None:
        self.dt = 1.0 / 30.0
        self.c0, self.r0 = camera_pose_world((0.0, 0.0, 1.0), (0.0, 0.0, 0.0))

    def test_static_camera_reads_only_gravity(self) -> None:
        segment = synthesize_imu(self.c0, self.r0, self.c0, self.r0, self.dt, 200.0, 100.0, 0.0)
        for sample in segment.gyro:
            self.assertEqual(sample.values, (0.0, 0.0, 0.0))
        expected = self.r0.T @ np.array([0.0, 0.0, 9.80665])
        for sample in segment.accel:
            np.testing.assert_allclose(sample.values, expected, atol=1e-6)

    def test_gyro_encodes_the_known_rotation(self) -> None:
        c1, r1 = perturbed_pose(self.c0, self.r0, (0.0, 0.0, 0.0), (5.0, 10.0, 20.0))
        segment = synthesize_imu(self.c0, self.r0, c1, r1, self.dt, 200.0, 100.0, 0.0)
        r10 = r1.T @ self.r0
        expected_omega = cv2.Rodrigues(r10)[0].ravel() / self.dt
        np.testing.assert_allclose(segment.gyro[0].values, expected_omega, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
