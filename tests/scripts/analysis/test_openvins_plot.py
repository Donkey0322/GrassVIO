"""Saved OpenVINS comparisons have a plotting-only presentation path."""

# NumPy stubs expose partially unknown linear-algebra members.
# pyright: reportUnknownArgumentType=false, reportUnknownMemberType=false

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from channels.trajectory.io import write_trajectory
from channels.trajectory.types import TrajectoryPoint
from scripts.plot.openvins import plot_comparison


class OpenVinsPlotTests(unittest.TestCase):
    def test_plotting_writes_three_images(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            visual = [
                TrajectoryPoint(
                    100 + index * 10,
                    np.array([index * 0.001, index * 0.0005, index * 0.0002]),
                    np.eye(3),
                    "visual_rgbd",
                )
                for index in range(8)
            ]
            aligned = [
                TrajectoryPoint(
                    point.timestamp_ns,
                    point.position_m + np.array([0.002, -0.001, 0.0005]),
                    np.eye(3),
                    "openvins_camera_aligned",
                )
                for point in visual[3:]
            ]
            visual_path = root / "visual.csv"
            aligned_path = root / "aligned.csv"
            write_trajectory(visual_path, visual)
            write_trajectory(aligned_path, aligned)
            comparison = root / "comparison"
            comparison.mkdir()
            with (comparison / "time_matches.csv").open(
                "w", newline="", encoding="utf-8"
            ) as handle:
                writer = csv.writer(handle)
                writer.writerow(
                    (
                        "visual_timestamp_ns",
                        "openvins_timestamp_ns",
                        "delta_ns",
                        "visual_x_m",
                        "visual_y_m",
                        "visual_z_m",
                        "openvins_x_m",
                        "openvins_y_m",
                        "openvins_z_m",
                        "aligned_openvins_x_m",
                        "aligned_openvins_y_m",
                        "aligned_openvins_z_m",
                        "position_error_m",
                    )
                )
                for expected, observed in zip(visual[3:], aligned, strict=True):
                    writer.writerow(
                        (
                            expected.timestamp_ns,
                            observed.timestamp_ns,
                            0,
                            *expected.position_m,
                            *observed.position_m,
                            *observed.position_m,
                            float(np.linalg.norm(observed.position_m - expected.position_m)),
                        )
                    )
            (comparison / "alignment_summary.json").write_text(
                json.dumps({"position_rmse_m": 0.001}),
                encoding="utf-8",
            )
            written = plot_comparison(
                comparison,
                visual_path,
                aligned_path,
                root / "figures",
            )
            all_exist = all(path.is_file() and path.stat().st_size > 1000 for path in written)
        self.assertEqual(len(written), 3)
        self.assertTrue(all_exist)


if __name__ == "__main__":
    unittest.main()
