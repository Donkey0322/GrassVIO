"""OpenVINS and visual backend tables produce aligned comparison artifacts."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from channels.trajectory.io import write_trajectory
from channels.trajectory.types import TrajectoryPoint
from scripts.analysis.openvins.compare import main


class CompareTests(unittest.TestCase):
    def test_comparison_writes_aligned_trajectory(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            openvins = [
                TrajectoryPoint(
                    timestamp,
                    np.array([float(index), 0.0, 0.0]),
                    np.eye(3),
                    "openvins_camera",
                )
                for index, timestamp in enumerate((100, 200, 300, 400))
            ]
            visual = [
                TrajectoryPoint(
                    point.timestamp_ns,
                    point.position_m + np.array([2.0, -1.0, 0.5]),
                    point.rotation_world_from_body,
                    "visual_rgbd",
                )
                for point in openvins
            ]
            openvins_path = root / "openvins.csv"
            visual_path = root / "visual.csv"
            write_trajectory(openvins_path, openvins)
            write_trajectory(visual_path, visual)
            output = root / "comparison"
            code = main(
                [
                    "--openvins",
                    str(openvins_path),
                    "--visual",
                    str(visual_path),
                    "--out",
                    str(output),
                ]
            )
            summary = json.loads((output / "alignment_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(code, 0)
        self.assertLess(summary["position_rmse_m"], 1e-10)
        self.assertEqual(summary["time_pairs"], 4)


if __name__ == "__main__":
    unittest.main()
