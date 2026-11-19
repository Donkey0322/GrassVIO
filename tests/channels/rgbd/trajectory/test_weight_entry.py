# Third-party stubs type OpenCV, NumPy, Matplotlib, or SciPy values as Unknown.
# pyright: reportArgumentType=false, reportUnknownArgumentType=false, reportUnknownMemberType=false
"""A weight artifact selects the same pairs as scoring that artifact directly."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from channels.calibration import COLOR
from channels.rgbd.pose.pnp import PoseEstimate
from channels.rgbd.reliability.matches import filter_scored_matches, score_match_pairs
from channels.rgbd.trajectory.odometry import DepthMatch, Frame, color_motion, estimate_between
from scripts.analysis.rgbd.reliability.tune import weights_for_alpha


class WeightEntryTests(unittest.TestCase):
    def test_estimate_between_uses_the_artifact_weights(self) -> None:
        matches = [
            {
                "index_a": index,
                "index_b": index,
                "x_a": 80.0 + (index % 5) * 30,
                "y_a": 80.0 + (index // 5) * 30,
                "x_b": 82.0 + (index % 5) * 30,
                "y_b": 80.0 + (index // 5) * 30,
            }
            for index in range(25)
        ]
        captured: dict[str, tuple[int, ...]] = {}

        def fake_pose(
            kept: tuple[dict[str, object], ...],
            depth: np.ndarray,
            camera: np.ndarray,
            depth1: np.ndarray | None = None,
            ransac_px: float = 2.0,
        ) -> PoseEstimate:
            del depth, camera, depth1, ransac_px
            captured["ids"] = tuple(int(item["index_a"]) for item in kept)
            return PoseEstimate(len(kept), len(kept), len(kept), np.eye(3), np.zeros(3), 0.1, None)

        gyro = (
            {
                "timestamp_ns": 0,
                "angular_velocity": (0.0, 0.0, 0.0),
                "linear_acceleration": (0.0, 0.0, 0.0),
            },
            {
                "timestamp_ns": 33_333_333,
                "angular_velocity": (0.0, 0.0, 0.0),
                "linear_acceleration": (0.0, 0.0, 0.0),
            },
        )
        accel = (
            {
                "timestamp_ns": 0,
                "angular_velocity": (0.0, 0.0, 0.0),
                "linear_acceleration": (0.0, 0.0, 9.8),
            },
            {
                "timestamp_ns": 33_333_333,
                "angular_velocity": (0.0, 0.0, 0.0),
                "linear_acceleration": (0.0, 0.0, 9.8),
            },
        )
        weights = weights_for_alpha(0.0)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "rgb").mkdir()
            (root / "depth").mkdir()
            blank = np.zeros((8, 8), dtype=np.uint8)
            cv2.imwrite(str(root / "rgb" / "000000.png"), blank)
            cv2.imwrite(str(root / "rgb" / "000001.png"), blank)
            cv2.imwrite(str(root / "depth" / "000000.png"), np.zeros((8, 8), dtype=np.uint16))
            source = Frame(0, "000000.png", 0)
            target = Frame(1, "000001.png", 33_333_333)
            depth = np.full((COLOR.height, COLOR.width), 1000.0)
            with (
                patch(
                    "channels.rgbd.trajectory.odometry.match_method",
                    return_value={"matches": matches},
                ),
                patch(
                    "channels.rgbd.trajectory.odometry.select_matches",
                    return_value=SimpleNamespace(ratio_kept=tuple(matches)),
                ),
                patch(
                    "channels.rgbd.trajectory.odometry.align_depth_to_color",
                    return_value=depth,
                ),
                patch(
                    "channels.rgbd.trajectory.odometry.estimate_pose",
                    side_effect=fake_pose,
                ),
            ):
                estimate_between(
                    root,
                    source,
                    target,
                    {0: DepthMatch(source, 0)},
                    COLOR.matrix(),
                    {},
                    "sift",
                    "spatial",
                    (gyro, accel),
                    11,
                    weights,
                )
        motion = color_motion(gyro, accel, source.global_timestamp_ns, target.global_timestamp_ns)
        direct = filter_scored_matches(
            matches,
            score_match_pairs(matches, depth, motion, COLOR.matrix(), weights=weights),
            "spatial",
        )
        self.assertEqual(captured["ids"], tuple(int(item["index_a"]) for item in direct.kept))


if __name__ == "__main__":
    unittest.main()
