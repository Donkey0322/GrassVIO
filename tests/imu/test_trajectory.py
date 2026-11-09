"""Continuous IMU integration keeps velocity and removes a rotating gravity."""

from __future__ import annotations

import unittest

import numpy as np

from imu.calibration import motion_imu_to_color
from imu.trajectory import (
    estimate_bias,
    integrate_from_rest,
    integrate_orientation,
    integrate_trajectory,
    pose_in_frame,
)
from imu.types import ImuReading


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

    def test_missing_sensor_coverage_is_rejected(self) -> None:
        row = reading(1.0, (0.0, 0.0, 0.0), (0.0, 0.0, 9.81))
        with self.assertRaisesRegex(ValueError, "cover both windows"):
            integrate_trajectory([row], [row], [1_000_000_000, 2_000_000_000], 500_000_000)
        with self.assertRaisesRegex(ValueError, "cover both windows"):
            integrate_orientation([row], [1_000_000_000, 2_000_000_000])


if __name__ == "__main__":
    unittest.main()
