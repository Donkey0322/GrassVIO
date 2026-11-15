# Third-party stubs type OpenCV, NumPy, Matplotlib, or SciPy values as Unknown.
# pyright: reportUnknownMemberType=false
"""Continuous IMU integration keeps velocity and removes a rotating gravity."""

from __future__ import annotations

import unittest

import numpy as np

from channels.calibration import motion_color_to_imu, motion_imu_to_color
from channels.imu.integration.trajectory import (
    ImuBias,
    center_displacement_m,
    estimate_bias,
    integrate_from_rest,
    integrate_orientation,
    integrate_trajectory,
    pose_in_frame,
)
from channels.imu.types import ImuReading


def reading(
    seconds: float,
    rate: tuple[float, float, float],
    force: tuple[float, float, float],
) -> ImuReading:
    return {
        "timestamp_ns": round(seconds * 1e9),
        "angular_velocity": rate,
        "linear_acceleration": force,
    }


class ImuTrajectoryTest(unittest.TestCase):
    def test_velocity_is_carried_across_output_frames(self) -> None:
        start = 1_000_000_000
        stamps = [start, start + 500_000_000, start + 1_000_000_000]
        samples = [
            reading(index / 100, (0.0, 0.0, 0.004), (float(index >= 100), 0.0, 9.81))
            for index in range(50, 201)
        ]
        poses = integrate_trajectory(samples, samples, stamps, 500_000_000)
        for stamp in stamps:
            elapsed = (stamp - start) / 1e9
            rotation, translation = motion_imu_to_color(
                np.eye(3),
                np.array([-0.5 * elapsed**2, 0.0, 0.0]),
            )
            np.testing.assert_allclose(poses[stamp].rotation, rotation, atol=1e-6)
            np.testing.assert_allclose(poses[stamp].translation, translation, atol=1e-6)

    def test_rotating_gravity_does_not_translate_the_imu(self) -> None:
        start, end = 1_000_000_000, 2_000_000_000
        samples: list[ImuReading] = []
        for index in range(100, 401):
            elapsed = max(0.0, index / 200 - 1.0)
            angle = 0.2 * elapsed
            samples.append(
                reading(
                    index / 200,
                    (0.2 if index >= 200 else 0.0, 0.0, 0.0),
                    (0.0, 9.81 * float(np.sin(angle)), 9.81 * float(np.cos(angle))),
                )
            )
        pose = integrate_trajectory(samples, samples, [start, end], 500_000_000)[end]
        cosine, sine = np.cos(0.2), np.sin(0.2)
        rotation, translation = motion_imu_to_color(
            np.array([[1.0, 0.0, 0.0], [0.0, cosine, sine], [0.0, -sine, cosine]]),
            np.zeros(3),
        )
        np.testing.assert_allclose(pose.rotation, rotation, atol=1e-7)
        np.testing.assert_allclose(pose.translation, translation, atol=2e-6)

    def test_orientation_matches_the_unbiased_trajectory_rotation(self) -> None:
        start, end = 1_000_000_000, 2_000_000_000
        samples: list[ImuReading] = []
        for index in range(100, 401):
            elapsed = max(0.0, index / 200 - 1.0)
            angle = 0.2 * elapsed
            samples.append(
                reading(
                    index / 200,
                    (0.2 if index >= 200 else 0.0, 0.0, 0.0),
                    (0.0, 9.81 * float(np.sin(angle)), 9.81 * float(np.cos(angle))),
                )
            )
        pose = integrate_trajectory(samples, samples, [start, end], 500_000_000)[end]
        rotation = integrate_orientation(samples, [start, end])[end]
        np.testing.assert_allclose(rotation, pose.rotation, atol=1e-7)

    def test_rest_velocity_carries_into_a_later_frame(self) -> None:
        samples = [
            reading(index / 100, (0.0, 0.0, 0.0), (float(index >= 100), 0.0, 9.81))
            for index in range(0, 201)
        ]
        start, end = 1_000_000_000, 2_000_000_000
        direct = integrate_trajectory(samples, samples, [start, end], 0)[end]
        bias = estimate_bias(samples, samples, 0, start)
        carried = integrate_from_rest(samples, samples, [0, start, end], bias)
        relative = pose_in_frame(carried[start], carried[end])
        np.testing.assert_allclose(relative.rotation, direct.rotation, atol=1e-7)
        # The rest-to-clip grid splits the acceleration step differently from
        # an integration that begins on the step, by a few millimeters here.
        np.testing.assert_allclose(relative.translation, direct.translation, atol=1e-2)
        self.assertGreater(abs(float(relative.translation[0])), 0.4)

    def test_carried_speed_moves_6_6_mm_in_33_ms(self) -> None:
        """0.2 m/s with no linear acceleration displaces the camera 6.6 mm in 33 ms."""
        rest = (0.0, 0.0, 9.81)
        drive = (0.2, 0.0, 9.81)
        samples = [reading(index / 100, (0.0, 0.0, 0.0), drive) for index in range(0, 101)]
        samples.append(reading(1.0 + 1e-6, (0.0, 0.0, 0.0), rest))
        samples.append(reading(1.033, (0.0, 0.0, 0.0), rest))
        bias = ImuBias(np.zeros(3), np.array(rest), 2, 2)
        poses = integrate_from_rest(
            samples,
            samples,
            [0, 1_000_000_000, 1_033_000_000],
            bias,
        )
        moved = center_displacement_m(poses[1_000_000_000], poses[1_033_000_000])
        self.assertAlmostEqual(moved * 1000.0, 6.6, delta=0.01)

    def test_stationary_interval_does_not_move_the_camera(self) -> None:
        samples = [
            reading(index / 200, (0.0, 0.0, 0.0), (0.0, 0.0, 9.81)) for index in range(0, 401)
        ]
        bias = estimate_bias(samples, samples, 0, 1_000_000_000)
        start, end = 1_000_000_000, 1_033_000_000
        poses = integrate_from_rest(samples, samples, [start, end], bias)
        self.assertLess(center_displacement_m(poses[start], poses[end]), 1e-6)

    def test_initial_velocity_is_set_once_and_then_carried(self) -> None:
        rest = (0.0, 0.0, 9.81)
        samples = [
            reading(index / 100, (0.0, 0.0, 0.0), (1.0, 0.0, 9.81)) for index in range(0, 201)
        ]
        bias = ImuBias(np.zeros(3), np.array(rest), 2, 2)
        stamps = [0, 1_000_000_000, 1_033_000_000]
        moving = integrate_from_rest(
            samples,
            samples,
            stamps,
            bias,
            initial_velocity_m_s=np.array([0.2, 0.0, 0.0]),
        )
        # Constant 1 m/s^2 and 0.2 m/s: the second step uses about 1.2 m/s,
        # which a reset back to 0.2 m/s would miss.
        second = center_displacement_m(moving[1_000_000_000], moving[1_033_000_000])
        self.assertAlmostEqual(second, 1.2 * 0.033 + 0.5 * 0.033**2, delta=0.002)
        self.assertGreater(second, 0.03)

    def test_color_rotation_about_the_imu_is_not_imu_translation(self) -> None:
        rotation = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        camera_rotation, camera_translation = motion_imu_to_color(rotation, np.zeros(3))
        self.assertGreater(float(np.linalg.norm(camera_translation)), 1e-4)
        recovered_rotation, recovered_translation = motion_color_to_imu(
            camera_rotation, camera_translation
        )
        np.testing.assert_allclose(recovered_rotation, rotation, atol=1e-8)
        np.testing.assert_allclose(recovered_translation, np.zeros(3), atol=1e-8)
        center = -recovered_rotation.T @ recovered_translation
        np.testing.assert_allclose(center, np.zeros(3), atol=1e-8)

    def test_missing_sensor_coverage_is_rejected(self) -> None:
        row = reading(1.0, (0.0, 0.0, 0.0), (0.0, 0.0, 9.81))
        with self.assertRaisesRegex(ValueError, "cover both windows"):
            integrate_trajectory([row], [row], [1_000_000_000, 2_000_000_000], 500_000_000)
        with self.assertRaisesRegex(ValueError, "cover both windows"):
            integrate_orientation([row], [1_000_000_000, 2_000_000_000])


if __name__ == "__main__":
    unittest.main()
