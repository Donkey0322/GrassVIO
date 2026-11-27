"""Exercise the world plot entry points with a non-origin visual camera anchor."""

# NumPy stubs expose partially unknown array helpers.
# pyright: reportUnknownMemberType=false

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from channels.camera_world import CameraToWorldConverter
from channels.trajectory.io import read_trajectory, write_trajectory
from channels.trajectory.types import TrajectoryPoint
from scripts.analysis import world_frame
from scripts.plot import openvins, openvins_effect


class WorldFramePlotsTests(unittest.TestCase):
    def test_one_visual_anchor_for_openvins_overlay_and_effect(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            dataset = root / "recording"
            dataset.mkdir()
            gravity = dataset / "gravity_unit_vector.csv"
            gravity.write_text(
                "recording,frame,timestamp_ns,coordinate_frame,"
                "gravity_unit_x,gravity_unit_y,gravity_unit_z\n"
                "recording,2,2000000000,rgb_camera_at_common_anchor,0,0.8,0.6\n"
            )
            anchor_position = np.array([2.0, -3.0, 4.0])
            anchor_rotation = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
            frames = (1, 2, 4)
            local_points = np.array([[-0.2, 0.0, 0.0], [0.0, 0.0, 0.0], [0.3, 0.1, 0.2]])
            visual = [
                TrajectoryPoint(
                    frame * 10**9,
                    anchor_position + anchor_rotation @ position,
                    anchor_rotation,
                    "visual_camera",
                    frame,
                )
                for frame, position in zip(frames, local_points, strict=True)
            ]
            visual_path = root / "visual.csv"
            write_trajectory(visual_path, visual)
            baseline, filtered = root / "baseline", root / "filtered"
            _write_comparison(baseline, visual, 0.04)
            _write_comparison(filtered, visual, 0.02)
            overlay_out = root / "overlay"
            shared = [
                "--visual",
                str(visual_path),
                "--frame",
                "grassvio-world",
                "--dataset",
                str(dataset),
                "--grass-depth-m",
                "1.0",
            ]
            self.assertEqual(
                openvins.main(
                    [
                        *shared,
                        "--comparison",
                        str(baseline),
                        "--out",
                        str(overlay_out),
                    ]
                ),
                0,
            )
            for name in ("trajectory_overlay", "trajectory_3d", "position_diagnostics"):
                self.assertGreater((overlay_out / f"{name}.png").stat().st_size, 1000)
            effect_out = root / "effect"
            self.assertEqual(
                openvins_effect.main(
                    [
                        *shared,
                        "--baseline-comparison",
                        str(baseline),
                        "--filtered-comparison",
                        str(filtered),
                        "--out",
                        str(effect_out),
                    ]
                ),
                0,
            )
            self.assertGreater((effect_out / "grassvio_openvins_effect.png").stat().st_size, 1000)
            converter = CameraToWorldConverter([0, 0.8, 0.6], 1)
            for output in (overlay_out, effect_out):
                converted = read_trajectory(output / "visual_grassvio_world.csv")
                self.assertEqual([point.frame for point in converted], list(frames))
                np.testing.assert_allclose(
                    np.vstack([point.position_m for point in converted]),
                    converter.camera_to_world(local_points),
                    atol=1e-10,
                )
                np.testing.assert_allclose(
                    converted[1].rotation_world_from_body,
                    converter.rotation_world_from_camera,
                    atol=1e-10,
                )
            sidecar = json.loads((effect_out / "world_frame.json").read_text())
            checks = sidecar["saved_time_match_validation"]
            self.assertAlmostEqual(checks["baseline"]["rmse_before_m"], 0.04)
            self.assertAlmostEqual(checks["baseline"]["rmse_after_m"], 0.04)
            self.assertAlmostEqual(checks["filtered"]["rmse_after_m"], 0.02)
            self.assertEqual(sidecar["validation"]["series"]["visual"]["gaps"], [[2, 4]])
            self.assertEqual(
                world_frame.main(
                    [
                        str(dataset),
                        "--source-trajectory",
                        str(visual_path),
                        "--grass-depth-m",
                        "1.0",
                        "--plot",
                        "--out-root",
                        str(root / "independent"),
                    ]
                ),
                0,
            )
            independent = read_trajectory(
                root / "independent" / dataset.name / "world_trajectory.csv"
            )
            np.testing.assert_allclose(independent[1].position_m, [0, 0, 0.7])
            svg = root / "independent" / dataset.name / "world_trajectory.svg"
            self.assertIn("Top view (XY)", svg.read_text())


def _write_comparison(folder: Path, visual: list[TrajectoryPoint], error_m: float) -> None:
    folder.mkdir()
    aligned = [
        TrajectoryPoint(
            point.timestamp_ns + 7,
            point.position_m + [error_m, 0, 0],
            point.rotation_world_from_body,
            "openvins_camera_aligned",
            point.frame,
        )
        for point in visual
    ]
    write_trajectory(folder / "openvins_camera_aligned.csv", aligned)
    (folder / "alignment_summary.json").write_text(json.dumps({"position_rmse_m": error_m}))
    with (folder / "time_matches.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            (
                "visual_timestamp_ns",
                "openvins_timestamp_ns",
                "delta_ns",
                *(f"visual_{axis}_m" for axis in "xyz"),
                *(f"aligned_openvins_{axis}_m" for axis in "xyz"),
                "position_error_m",
            )
        )
        for point, estimate in zip(visual, aligned, strict=True):
            writer.writerow(
                (
                    point.timestamp_ns,
                    estimate.timestamp_ns,
                    7,
                    *point.position_m.tolist(),
                    *estimate.position_m.tolist(),
                    error_m,
                )
            )
