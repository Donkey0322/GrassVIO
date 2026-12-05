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
from scripts.analysis.openvins import plot_compensated_axes, plot_two_record_comparison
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
            redraw = root / "world-redraw"
            self.assertEqual(
                openvins.main(
                    [
                        "--visual",
                        str(overlay_out / "visual_grassvio_world.csv"),
                        "--aligned-openvins",
                        str(overlay_out / "openvins_grassvio_world.csv"),
                        "--comparison",
                        str(baseline),
                        "--dataset",
                        str(dataset),
                        "--out",
                        str(redraw),
                    ]
                ),
                0,
            )
            self.assertEqual(
                (redraw / "visual_grassvio_world.csv").read_bytes(),
                (overlay_out / "visual_grassvio_world.csv").read_bytes(),
            )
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

    def test_openvins_world_component_plotters(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            rotate = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])
            kind = "grassvio-world-frame-v1"
            for name in ("first", "second"):
                dataset = root / name
                dataset.mkdir()
                fields = [
                    "frame",
                    "timestamp_ns",
                    "coordinate_frame",
                    *(
                        f"{source}_{quantity}_{axis}_{unit}"
                        for source in ("imu", "visual", "compensated")
                        for quantity, unit in (("translation", "m"), ("rotation", "deg"))
                        for axis in "xyz"
                    ),
                ]
                with (dataset / "drift_axes.csv").open("w", newline="") as handle:
                    writer = csv.writer(handle)
                    writer.writerow(fields)
                    for frame in range(3):
                        writer.writerow((frame, frame * 10**9, kind, *([0, frame, 0, 0, 0, 0] * 3)))
                meta = {
                    "format": kind,
                    "recording": name,
                    "display_start_camera_to_world": rotate.tolist(),
                }
                (dataset / "drift_axes_world_frame.json").write_text(json.dumps(meta))
                runtime = root / "runtime" / name / "runtime/openvins_camera_trajectory.csv"
                runtime.parent.mkdir(parents=True)
                write_trajectory(
                    runtime,
                    [
                        TrajectoryPoint(
                            frame * 10**9, np.array([2.0 + frame, 3, 4]), np.eye(3), name, frame
                        )
                        for frame in range(3)
                    ],
                )
            out = root / "figures"
            self.assertEqual(
                plot_compensated_axes.main(
                    [
                        "--dataset",
                        str(root / "second"),
                        "--openvins",
                        str(root / "runtime/second/runtime/openvins_camera_trajectory.csv"),
                        "--out",
                        str(out / "single"),
                    ]
                ),
                0,
            )
            self.assertEqual(
                plot_two_record_comparison.main(
                    [
                        "--dataset-root",
                        str(root),
                        "--recordings",
                        "first",
                        "second",
                        "--openvins-root",
                        str(root / "runtime"),
                        "--out",
                        str(out / "two.png"),
                    ]
                ),
                0,
            )
            self.assertGreater((out / "two.png").stat().st_size, 1000)
            summary = json.loads((out / "two.json").read_text())
            self.assertEqual([r["alignment_position_rmse_m"] for r in summary["records"]], [0, 0])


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
