# Third-party stubs type OpenCV, NumPy, Matplotlib, or SciPy values as Unknown.
# Tests call helpers that the production module keeps private.
# Call sites pass plain fixture rows or tuples where the signature names a narrower record.
# pyright: reportArgumentType=false, reportCallIssue=false, reportPrivateUsage=false, reportUnknownMemberType=false
"""Pose accumulation and the shared visual-inertial alignment table."""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from channels.calibration import motion_imu_to_color
from channels.rgbd.trajectory.odometry import camera_center, compose_pose
from scripts.analysis.visual_inertial.align import (
    INTEGRATION_VERSION,
    PAIR_FIELDS,
    RelativeStep,
    _integration_version,
    chain_centers,
    imu_pose_in_color,
    load_alignment,
)


def _rotation_x(degrees: float) -> np.ndarray:
    angle = np.deg2rad(degrees)
    cosine, sine = float(np.cos(angle)), float(np.sin(angle))
    return np.array([[1.0, 0.0, 0.0], [0.0, cosine, -sine], [0.0, sine, cosine]])


def _rotation_z(degrees: float) -> np.ndarray:
    angle = np.deg2rad(degrees)
    cosine, sine = float(np.cos(angle)), float(np.sin(angle))
    return np.array([[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]])


def _transform(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    matrix = np.eye(4)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = translation
    return matrix


class ChainTests(unittest.TestCase):
    def test_three_frames_compose_then_take_the_camera_center(self) -> None:
        rotation_1 = _rotation_z(90.0)
        translation_1 = -rotation_1 @ np.array([1.0, 0.0, 0.0])
        rotation_2 = np.eye(3)
        translation_2 = np.array([0.0, 0.0, -0.5])
        rotation_3 = _rotation_x(90.0)
        translation_3 = -rotation_3 @ np.array([0.2, 0.0, 0.0])
        steps = (
            RelativeStep(4, 5, 100, 200, rotation_1, translation_1),
            RelativeStep(5, 6, 200, 300, rotation_2, translation_2),
            RelativeStep(6, 7, 300, 400, rotation_3, translation_3),
        )
        centers = chain_centers(steps)
        self.assertEqual([item.frame for item in centers], [4, 5, 6, 7])
        self.assertEqual([item.timestamp_ns for item in centers], [100, 200, 300, 400])
        np.testing.assert_allclose(centers[1].center_m, [1.0, 0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(centers[2].center_m, [1.0, 0.0, 0.5], atol=1e-12)
        composed = (
            _transform(rotation_3, translation_3)
            @ _transform(rotation_2, translation_2)
            @ _transform(rotation_1, translation_1)
        )
        expected = camera_center(composed[:3, :3], composed[:3, 3])
        np.testing.assert_allclose(centers[3].center_m, expected, atol=1e-12)
        np.testing.assert_allclose(centers[3].center_m, [1.0, -0.2, 0.5], atol=1e-12)
        origin = composed @ np.array([*centers[3].center_m, 1.0])
        np.testing.assert_allclose(origin[:3], 0.0, atol=1e-12)
        reversed_pose = (
            _transform(rotation_1, translation_1)
            @ _transform(rotation_2, translation_2)
            @ _transform(rotation_3, translation_3)
        )
        reversed_center = camera_center(reversed_pose[:3, :3], reversed_pose[:3, 3])
        self.assertGreater(float(np.linalg.norm(reversed_center - expected)), 1e-3)
        rotation, translation = np.eye(3), np.zeros(3)
        for step in steps:
            assert step.rotation is not None and step.translation is not None
            rotation, translation = compose_pose(
                step.rotation, step.translation, rotation, translation
            )
        np.testing.assert_allclose(camera_center(rotation, translation), expected, atol=1e-12)

    def test_a_missing_pose_stops_the_chain(self) -> None:
        step = RelativeStep(0, 1, 10, 20, np.eye(3), np.array([-1.0, 0.0, 0.0]))
        gap = RelativeStep(1, 2, 20, 30, None, None)
        later = RelativeStep(2, 3, 30, 40, np.eye(3), np.array([0.0, -1.0, 0.0]))
        centers = chain_centers((step, gap, later))
        self.assertEqual([item.frame for item in centers], [0, 1])
        np.testing.assert_allclose(centers[1].center_m, [1.0, 0.0, 0.0], atol=1e-12)


class TableTests(unittest.TestCase):
    def test_pairs_match_by_timestamp_and_missing_stays_blank(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "aligned_pairs.csv"
            first = {name: "" for name in PAIR_FIELDS}
            second = {name: "" for name in PAIR_FIELDS}
            first.update(
                {
                    "recording": "demo",
                    "pair_index": "1",
                    "frame_a": "2",
                    "frame_b": "3",
                    "t0_ns": "500",
                    "t1_ns": "800",
                    "imu_status": "missing",
                    "imu_reason": "gyro.csv and accel.csv do not both cover this RGB interval",
                    "visual_status": "ok",
                    "visual_reason": "",
                    "coordinate_frame": "color",
                    "extrinsic_applications": "1",
                    "vo_tx": "0.01",
                    "vo_ty": "0",
                    "vo_tz": "0",
                }
            )
            for row in range(3):
                for col in range(3):
                    first[f"vo_r{row}{col}"] = "1" if row == col else "0"
            second.update(
                {
                    "recording": "demo",
                    "pair_index": "0",
                    "frame_a": "0",
                    "frame_b": "1",
                    "t0_ns": "100",
                    "t1_ns": "400",
                    "imu_status": "ok",
                    "visual_status": "missing",
                    "visual_reason": "SIFT RGB-D pose failed",
                    "coordinate_frame": "color",
                    "extrinsic_applications": "1",
                    "imu_tx": "-0.2",
                    "imu_ty": "0",
                    "imu_tz": "0",
                }
            )
            for row in range(3):
                for col in range(3):
                    second[f"imu_r{row}{col}"] = "1" if row == col else "0"
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=PAIR_FIELDS)
                writer.writeheader()
                writer.writerow(first)
                writer.writerow(second)
            table = load_alignment(path)
            by_time = table.by_interval()
            self.assertIsNone(by_time[(500, 800)].imu_rotation)
            self.assertEqual(
                by_time[(500, 800)].imu_reason,
                "gyro.csv and accel.csv do not both cover this RGB interval",
            )
            self.assertIsNone(by_time[(100, 400)].visual_rotation)
            self.assertIsNone(by_time.get((999, 1000)))
            np.testing.assert_allclose(by_time[(100, 400)].imu_translation, [-0.2, 0.0, 0.0])

    def test_an_old_table_is_not_the_current_integration(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "aligned_pairs.csv"
            row = {name: "" for name in PAIR_FIELDS if name != "integration"}
            row.update(
                {
                    "recording": "demo",
                    "pair_index": "0",
                    "frame_a": "0",
                    "frame_b": "1",
                    "t0_ns": "1",
                    "t1_ns": "2",
                    "imu_status": "missing",
                    "visual_status": "missing",
                    "coordinate_frame": "color",
                    "extrinsic_applications": "1",
                }
            )
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(row))
                writer.writeheader()
                writer.writerow(row)
            self.assertEqual(_integration_version(path), "")
            row["integration"] = INTEGRATION_VERSION
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(row))
                writer.writeheader()
                writer.writerow(row)
            self.assertEqual(_integration_version(path), INTEGRATION_VERSION)

    def test_the_extrinsic_is_applied_once(self) -> None:
        rotation = _rotation_z(90.0)
        translation = np.array([0.1, -0.2, 0.3])
        once_r, once_t = imu_pose_in_color(rotation, translation)
        direct_r, direct_t = motion_imu_to_color(rotation, translation)
        np.testing.assert_allclose(once_r, direct_r, atol=1e-12)
        np.testing.assert_allclose(once_t, direct_t, atol=1e-12)
        _twice_r, twice_t = motion_imu_to_color(once_r, once_t)
        self.assertGreater(float(np.linalg.norm(twice_t - once_t)), 1e-6)


if __name__ == "__main__":
    unittest.main()
