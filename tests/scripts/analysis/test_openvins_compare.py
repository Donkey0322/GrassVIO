"""OpenVINS and visual backend tables produce aligned comparison artifacts."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from channels.trajectory.io import trajectory_coordinate_frame, write_trajectory
from channels.trajectory.types import TrajectoryPoint
from scripts.analysis.openvins.compare import main
from scripts.analysis.trajectory_world import RECORDED_FORMAT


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
        self.assertIsNone(summary["coordinate_frame"])

    def test_shared_world_sidecars_are_reused_without_rewriting_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            metadata = {
                "format": RECORDED_FORMAT,
                "recording": "20261119_fixture",
                "reference": {"frame": 2, "timestamp_ns": 100},
                "rotation_world_from_camera": np.eye(3).tolist(),
                "translation_world_from_camera_m": [0.0, 0.0, 0.1],
            }
            openvins = [
                TrajectoryPoint(
                    timestamp,
                    np.array([float(index), 0.0, 0.0]),
                    np.eye(3),
                    "openvins_camera",
                    frame=2 + index,
                )
                for index, timestamp in enumerate((100, 200, 300, 400))
            ]
            visual = [
                TrajectoryPoint(
                    point.timestamp_ns,
                    point.position_m + np.array([2.0, -1.0, 0.5]),
                    point.rotation_world_from_body,
                    "visual_rgbd",
                    frame=point.frame,
                )
                for point in openvins
            ]
            openvins_dir = root / "openvins"
            visual_dir = root / "visual"
            openvins_dir.mkdir()
            visual_dir.mkdir()
            openvins_path = openvins_dir / "openvins_camera_trajectory.csv"
            visual_path = visual_dir / "visual_camera_trajectory.csv"
            write_trajectory(openvins_path, openvins, coordinate_frame=RECORDED_FORMAT)
            write_trajectory(visual_path, visual, coordinate_frame=RECORDED_FORMAT)
            (openvins_dir / "world_frame.json").write_text(json.dumps(metadata), encoding="utf-8")
            (visual_dir / "world_frame.json").write_text(json.dumps(metadata), encoding="utf-8")
            before = openvins_path.read_bytes()
            output = root / "comparison"
            code = main(
                [
                    "--openvins",
                    str(openvins_dir),
                    "--visual",
                    str(visual_dir),
                    "--out",
                    str(output),
                ]
            )
            summary = json.loads((output / "alignment_summary.json").read_text(encoding="utf-8"))
            after = openvins_path.read_bytes()
            published = trajectory_coordinate_frame(output / "openvins_grassvio_world.csv")
        self.assertEqual(code, 0)
        self.assertEqual(before, after)
        self.assertLess(summary["position_rmse_m"], 1e-10)
        self.assertEqual(summary["coordinate_frame"], RECORDED_FORMAT)
        self.assertEqual(published, RECORDED_FORMAT)

    def test_world_inputs_reject_mixed_anchors_and_timestamps(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            points = [
                TrajectoryPoint(100, np.zeros(3), np.eye(3), "visual_rgbd", frame=2),
                TrajectoryPoint(200, np.array([1.0, 0.0, 0.0]), np.eye(3), "visual_rgbd", frame=3),
                TrajectoryPoint(300, np.array([2.0, 0.0, 0.0]), np.eye(3), "visual_rgbd", frame=4),
            ]
            openvins_dir = root / "openvins"
            visual_dir = root / "visual"
            openvins_dir.mkdir()
            visual_dir.mkdir()
            write_trajectory(
                openvins_dir / "openvins_camera_trajectory.csv",
                points,
                coordinate_frame=RECORDED_FORMAT,
            )
            write_trajectory(
                visual_dir / "visual_camera_trajectory.csv",
                points,
                coordinate_frame=RECORDED_FORMAT,
            )
            base = {
                "format": RECORDED_FORMAT,
                "recording": "20261119_fixture",
                "reference": {"frame": 2, "timestamp_ns": 100},
                "rotation_world_from_camera": np.eye(3).tolist(),
                "translation_world_from_camera_m": [0.0, 0.0, 0.1],
            }
            other = dict(base)
            other["recording"] = "20261119_other"
            (openvins_dir / "world_frame.json").write_text(json.dumps(base), encoding="utf-8")
            (visual_dir / "world_frame.json").write_text(json.dumps(other), encoding="utf-8")
            mixed = main(
                [
                    "--openvins",
                    str(openvins_dir),
                    "--visual",
                    str(visual_dir),
                    "--out",
                    str(root / "mixed"),
                ]
            )
            shifted = dict(base)
            shifted["reference"] = {"frame": 2, "timestamp_ns": 999}
            (visual_dir / "world_frame.json").write_text(json.dumps(shifted), encoding="utf-8")
            (openvins_dir / "world_frame.json").write_text(json.dumps(shifted), encoding="utf-8")
            stale = main(
                [
                    "--openvins",
                    str(openvins_dir),
                    "--visual",
                    str(visual_dir),
                    "--out",
                    str(root / "stale"),
                ]
            )
        self.assertEqual(mixed, 1)
        self.assertEqual(stale, 1)


if __name__ == "__main__":
    unittest.main()
