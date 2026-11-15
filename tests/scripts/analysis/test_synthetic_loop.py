"""Plane-sequence acceptance keeps small angles and fails closed."""

from __future__ import annotations

import csv
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from channels.rgbd.pose.pnp import format_float64, rotation_angle_deg
from channels.rgbd.trajectory.odometry import TrajectoryNode, write_trajectory_csv
from scripts.analysis.rgbd.trajectory.acceptance import (
    DEFAULT_MAX_POSITION_ERROR_M,
    DEFAULT_MAX_ROTATION_ERROR_DEG,
    PAIR_SUCCESS,
    assess_route,
    exit_code,
    position_error_m,
    rotation_error_deg,
)
from scripts.analysis.rgbd.trajectory.revisit_pose import LoopPairResult, PairGeometry, write_pair

SMALL_DEG = 0.00185


def _yaw(degrees: float) -> np.ndarray:
    radians = math.radians(degrees)
    cosine, sine = math.cos(radians), math.sin(radians)
    return np.array(
        [[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def _pose_fields(
    rotation: np.ndarray, center: np.ndarray, x_key: str, y_key: str, z_key: str
) -> dict[str, str]:
    row = {
        x_key: format_float64(float(center[0])),
        y_key: format_float64(float(center[1])),
        z_key: format_float64(float(center[2])),
    }
    for r in range(3):
        for c in range(3):
            row[f"r{r}{c}"] = format_float64(float(rotation[r, c]))
    return row


def _trajectory(frame: int, rotation: np.ndarray, center: np.ndarray) -> dict[str, str]:
    row = _pose_fields(rotation, center, "x_m", "y_m", "z_m")
    row["frame"] = str(frame)
    return row


def _direct(
    rotation: np.ndarray,
    center: np.ndarray,
    status: str = PAIR_SUCCESS,
) -> dict[str, str]:
    row = _pose_fields(
        rotation, center, "camera_center_x_m", "camera_center_y_m", "camera_center_z_m"
    )
    row["status"] = status
    row["reason"] = "" if status == PAIR_SUCCESS else "pose_failed"
    row["ratio_matches"] = "8"
    row["with_depth"] = "8"
    row["inliers"] = "8" if status == PAIR_SUCCESS else "0"
    row["reprojection_px"] = "0.01"
    return row


def _attempts() -> list[dict[str, str]]:
    return [{"source_frame": "0", "target_frame": "1", "success": "success", "reason": ""}]


def _pair_result(rotation: np.ndarray, center: np.ndarray) -> LoopPairResult:
    translation = -rotation.T @ center
    geometry = PairGeometry(
        4,
        4,
        4,
        4,
        4,
        1.0,
        0.01,
        4,
        0.0,
        rotation,
        translation,
        center,
        rotation_angle_deg(rotation),
        None,
        None,
        False,
        True,
        "",
    )
    return LoopPairResult(
        Path("dataset"),
        0,
        1,
        "000000.png",
        "000001.png",
        0,
        33_333_333,
        0.0,
        0.033333,
        0.033333,
        0.001,
        True,
        "ok",
        0.0,
        "ok",
        0.0,
        geometry,
        None,
        True,
        "",
    )


def _assess(
    trajectory: list[dict[str, str]] | None,
    direct: dict[str, str] | None,
    *,
    frame_count: int = 1,
    true_rotation: np.ndarray | None = None,
    true_center: np.ndarray | None = None,
    vo_code: int = 0,
    pair_code: int = 0,
    trajectory_problem: str | None = None,
    direct_problem: str | None = None,
    max_position_error_m: float = DEFAULT_MAX_POSITION_ERROR_M,
    max_rotation_error_deg: float = DEFAULT_MAX_ROTATION_ERROR_DEG,
) -> tuple[dict[str, str], list[str]]:
    return assess_route(
        "sample",
        frame_count=frame_count,
        true_rotation=np.eye(3) if true_rotation is None else true_rotation,
        true_center=np.zeros(3) if true_center is None else true_center,
        true_distance_m=0.0,
        true_rotation_deg=0.0,
        trajectory=trajectory,
        attempts=_attempts(),
        direct=direct,
        vo_code=vo_code,
        pair_code=pair_code,
        trajectory_problem=trajectory_problem,
        direct_problem=direct_problem,
        max_position_error_m=max_position_error_m,
        max_rotation_error_deg=max_rotation_error_deg,
    )


class AngleTests(unittest.TestCase):
    def test_zero_and_small_angles_stay_distinct(self) -> None:
        self.assertEqual(rotation_angle_deg(np.eye(3)), 0.0)
        self.assertEqual(rotation_error_deg(np.eye(3), np.eye(3)), 0.0)
        small = _yaw(SMALL_DEG)
        self.assertAlmostEqual(rotation_angle_deg(small), SMALL_DEG, delta=1e-12)
        self.assertAlmostEqual(rotation_error_deg(small, np.eye(3)), SMALL_DEG, delta=1e-12)
        self.assertEqual(DEFAULT_MAX_POSITION_ERROR_M, 0.005)
        self.assertEqual(DEFAULT_MAX_ROTATION_ERROR_DEG, 0.1)

    def test_saved_pose_round_trips_angle_and_position_error(self) -> None:
        rotation = _yaw(SMALL_DEG)
        center = np.array([0.123456789012345, -1.23456789e-8, 9.87654321e-9])
        truth_rotation = np.eye(3)
        truth_center = np.zeros(3)
        before_angle = rotation_error_deg(rotation, truth_rotation)
        before_position = position_error_m(center, truth_center)
        identity = np.eye(3)
        origin = np.zeros(3)
        nodes = [
            TrajectoryNode(0, 0, None, identity, origin.copy(), origin.copy()),
            TrajectoryNode(1, 33_333_333, 0, rotation, -rotation.T @ center, center),
        ]
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            write_trajectory_csv(root / "trajectory.csv", nodes)
            write_pair(_pair_result(rotation, center), root / "pair")
            write_pair(_pair_result(identity, origin), root / "zero")
            with (root / "trajectory.csv").open(newline="", encoding="utf-8") as handle:
                trajectory = list(csv.DictReader(handle))
            with (root / "pair" / "result.csv").open(newline="", encoding="utf-8") as handle:
                direct = next(csv.DictReader(handle))
            with (root / "zero" / "result.csv").open(newline="", encoding="utf-8") as handle:
                zero_direct = next(csv.DictReader(handle))
        self.assertEqual(float(trajectory[-1]["x_m"]), center[0])
        self.assertEqual(float(trajectory[-1]["y_m"]), center[1])
        self.assertEqual(float(direct["tx_m"]), float((-rotation.T @ center)[0]))
        self.assertEqual(float(direct["r01"]), rotation[0, 1])
        row, failures = _assess(
            trajectory,
            direct,
            frame_count=2,
            max_position_error_m=1.0,
            max_rotation_error_deg=1.0,
        )
        self.assertEqual(failures, [])
        self.assertEqual(exit_code(failures), 0)
        self.assertAlmostEqual(float(row["vo_rotation_error_deg"]), before_angle, delta=1e-12)
        self.assertAlmostEqual(float(row["vo_position_error_m"]), before_position, delta=1e-12)
        self.assertAlmostEqual(float(row["pair_rotation_error_deg"]), before_angle, delta=1e-12)
        self.assertAlmostEqual(float(row["pair_position_error_m"]), before_position, delta=1e-12)
        self.assertGreater(float(row["pair_rotation_error_deg"]), 0.001)
        zero_row, zero_failures = _assess([_trajectory(0, identity, origin)], zero_direct)
        self.assertEqual(zero_failures, [])
        self.assertEqual(float(zero_row["vo_rotation_error_deg"]), 0.0)
        self.assertEqual(float(zero_row["pair_rotation_error_deg"]), 0.0)
        self.assertEqual(float(zero_row["vo_position_error_m"]), 0.0)
        self.assertEqual(float(zero_row["pair_position_error_m"]), 0.0)


class FailureStatusTests(unittest.TestCase):
    def test_subprocess_failure_returns_nonzero(self) -> None:
        identity = np.eye(3)
        origin = np.zeros(3)
        _row, failures = _assess(
            [_trajectory(0, identity, origin)],
            _direct(identity, origin),
            vo_code=1,
            pair_code=2,
        )
        self.assertEqual(exit_code(failures), 1)
        self.assertIn("sample: scripts.analysis.rgbd.trajectory.odometry exit status 1", failures)
        self.assertIn(
            "sample: scripts.analysis.rgbd.trajectory.revisit_pose exit status 2",
            failures,
        )

    def test_interrupted_vo_returns_nonzero(self) -> None:
        identity = np.eye(3)
        origin = np.zeros(3)
        _row, failures = _assess(
            [_trajectory(0, identity, origin)],
            _direct(identity, origin),
            frame_count=61,
        )
        self.assertEqual(exit_code(failures), 1)
        self.assertIn("sample: VO stops at frame 0 and does not reach the last frame 60", failures)

    def test_threshold_and_missing_output_return_nonzero(self) -> None:
        rotation = _yaw(0.2)
        center = np.array([0.02, 0.0, 0.0])
        _row, failures = _assess([_trajectory(0, rotation, center)], _direct(rotation, center))
        self.assertEqual(exit_code(failures), 1)
        self.assertTrue(
            any(
                "stepwise VO position error" in item and "exceeds the limit" in item
                for item in failures
            )
        )
        self.assertTrue(
            any(
                "direct registration rotation error" in item and "exceeds the limit" in item
                for item in failures
            )
        )
        _missing, missing = _assess(
            None,
            _direct(np.eye(3), np.zeros(3)),
            trajectory_problem="missing vo/trajectory.csv",
        )
        self.assertEqual(exit_code(missing), 1)
        self.assertIn("sample: missing vo/trajectory.csv", missing)
        broken = _trajectory(0, np.eye(3), np.zeros(3))
        broken["x_m"] = "nan"
        _finite, nonfinite = _assess([broken], _direct(np.eye(3), np.zeros(3)))
        self.assertEqual(exit_code(nonfinite), 1)
        self.assertTrue(any("is not finite" in item for item in nonfinite))


if __name__ == "__main__":
    unittest.main()
