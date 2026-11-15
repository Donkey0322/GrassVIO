# Third-party stubs type OpenCV, NumPy, Matplotlib, or SciPy values as Unknown.
# Tests call helpers that the production module keeps private.
# pyright: reportPrivateUsage=false, reportUnknownMemberType=false
"""Assumed zero-initial-velocity IMU reference."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from channels.imu.integration.trajectory import ImuBias, integrate_from_rest
from channels.imu.types import ImuReading
from extract.frames import Frame
from scripts.analysis.rgbd.trajectory.loop import (
    Label,
    LoopSpec,
    Recording,
    measure,
    write_position_overlay,
)
from scripts.analysis.visual_inertial.assumed_velocity import (
    ASSUMED_IMU_LEGEND,
    assumed_output,
    carried_pose,
    integrate_assumed_zero,
    integrate_carried,
    uses_assumed_zero,
)
from tests.scripts.analysis.test_loop import _frames, _pose


def _signals() -> tuple[list[Frame], list[ImuReading], list[ImuReading], ImuBias]:
    """Constant gravity, then a 2 m/s^2 specific-force step after 0.5 s."""
    frames = [Frame(index, f"{index:06d}.png", index * 100_000_000) for index in range(12)]
    gyro: list[ImuReading] = []
    accel: list[ImuReading] = []
    stamp = -20_000_000
    while stamp <= 1_200_000_000:
        az = 9.81 if stamp < 500_000_000 else 11.81
        gyro.append(
            ImuReading(
                timestamp_ns=stamp,
                angular_velocity=(0.0, 0.0, 0.0),
                linear_acceleration=(0.0, 0.0, 0.0),
            )
        )
        accel.append(
            ImuReading(
                timestamp_ns=stamp,
                angular_velocity=(0.0, 0.0, 0.0),
                linear_acceleration=(0.0, 0.0, az),
            )
        )
        stamp += 10_000_000
    window = [row["linear_acceleration"] for row in accel if 0 <= row["timestamp_ns"] < 500_000_000]
    bias = ImuBias(np.zeros(3), np.mean(window, axis=0), 0, len(window))
    return frames, gyro, accel, bias


class AssumedVelocityTests(unittest.TestCase):
    def test_the_path_is_generated_only_when_the_flag_is_enabled(self) -> None:
        frames, gyro, accel, _bias = _signals()
        refused, refused_text = integrate_assumed_zero(frames, gyro, accel, enabled=False)
        self.assertIsNone(refused)
        self.assertIn("not requested", refused_text)
        self.assertFalse(uses_assumed_zero(False, False))
        self.assertFalse(uses_assumed_zero(True, True))
        self.assertTrue(uses_assumed_zero(False, True))
        ready, text = integrate_assumed_zero(frames, gyro, accel, enabled=True)
        assert ready is not None
        self.assertEqual(ready.frame, 0)
        self.assertEqual(ready.timestamp_ns, 0)
        self.assertIn("heuristic", text)
        self.assertIn("not a ground-truth error", text)
        same, _same_text = integrate_carried(frames, gyro, accel, initial_velocity_m_s=np.zeros(3))
        moved, moved_text = integrate_carried(
            frames, gyro, accel, initial_velocity_m_s=np.array([0.2, 0.0, 0.0])
        )
        assert same is not None and moved is not None
        self.assertEqual(same.frame, ready.frame)
        self.assertEqual(same.timestamp_ns, ready.timestamp_ns)
        np.testing.assert_allclose(same.specific_force_m_s2, ready.specific_force_m_s2)
        for stamp, pose in ready.poses.items():
            np.testing.assert_allclose(same.poses[stamp].translation, pose.translation, atol=1e-9)
        self.assertIn("average velocity", moved_text)
        self.assertIn("approximates the starting velocity", moved_text)
        later = max(ready.poses)
        gap = abs(float(moved.poses[later].translation[0] - ready.poses[later].translation[0]))
        self.assertGreater(gap, 0.05)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            poses = (
                _pose(0, (0.0, 0.0, 0.0)),
                _pose(1, (0.2, 0.0, 0.1)),
                _pose(2, (0.4, 0.1, 0.2)),
            )
            end = measure(list(_frames(3)), list(poses), [], 0, 2)
            hidden = Recording(
                LoopSpec("rec", "return_to_start", 2, "visual_revisit", "note"),
                Label("visible_revisit", "visual", "reviewed"),
                root,
                tuple(_frames(3)),
                poses,
                None,
                end,
                None,
                False,
                position_overlay_available=False,
                position_overlay_reason="position_overlay_available = false.",
                imu_legend=ASSUMED_IMU_LEGEND,
            )
            self.assertIsNone(write_position_overlay(hidden))
            drawn = (root / "trajectory_comparison.svg").exists()
        self.assertFalse(drawn)
        self.assertNotIn(ASSUMED_IMU_LEGEND, refused_text)

    def test_velocity_carries_into_a_later_interval(self) -> None:
        frames, gyro, accel, bias = _signals()
        ready, _text = integrate_assumed_zero(frames, gyro, accel, enabled=True)
        assert ready is not None
        origin = frames[7].global_timestamp_ns
        final = frames[11].global_timestamp_ns
        carried = carried_pose(ready, origin, final)
        restarted = integrate_from_rest(gyro, accel, [origin, final], bias)[final]
        carried_step = float(np.linalg.norm(carried.translation))
        restarted_step = float(np.linalg.norm(restarted.translation))
        self.assertGreater(carried_step, restarted_step + 1e-3)
        self.assertEqual(ready.frame, frames[0].index)
        later = integrate_assumed_zero(frames[8:], gyro, accel, enabled=True)[0]
        assert later is not None
        self.assertNotEqual(later.frame, ready.frame)
        self.assertNotEqual(later.timestamp_ns, ready.timestamp_ns)

    def test_output_directory_stays_separate_from_the_default_run(self) -> None:
        default = Path("out/analysis/rgbd/trajectory/loop")
        self.assertEqual(assumed_output(default, None, False, False), default)
        assumed = default / "assumed_zero_velocity"
        self.assertEqual(assumed_output(default, None, False, True), assumed)
        self.assertEqual(assumed_output(default, None, True, True), assumed / "selected")
        chosen = Path("/tmp/explicit")
        self.assertEqual(assumed_output(default, chosen, True, True), chosen)


if __name__ == "__main__":
    unittest.main()
