"""Plotting reads stored tables and leaves them unchanged."""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from scripts.plot.reliability_tuning import plot_directory


class ReliabilityTuningPlotTests(unittest.TestCase):
    def test_replotting_does_not_touch_the_tables_or_the_simulator(self) -> None:
        source = Path(__file__).resolve().parents[3] / "scripts" / "plot" / "reliability_tuning.py"
        text = source.read_text(encoding="utf-8")
        self.assertNotIn("wind_motion", text)
        self.assertNotIn("estimate_pose", text)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            tables = root / "tables"
            tables.mkdir()
            _write(
                tables / "candidate_weights.csv",
                ["alpha", "train_loss", "selected"],
                [["0.0", "1.0", "no"], ["1.0", "0.5", "yes"]],
            )
            _write(
                tables / "summary.csv",
                [
                    "split",
                    "method",
                    "weight_id",
                    "selection_seed",
                    "median_rotation_deg",
                    "median_center_m",
                ],
                [["test", "off", "", "", "0.1", "0.001"]],
            )
            _write(
                tables / "subgroup_summary.csv",
                ["split", "method", "motion", "wind", "prediction_bias_deg", "loss"],
                [["test", "candidate", "stationary", "none", "0", "0.2"]],
            )
            _write(
                tables / "trajectories.csv",
                [
                    "sequence_id",
                    "split",
                    "method",
                    "prediction_bias_deg",
                    "frame",
                    "reached",
                    "x_m",
                    "y_m",
                ],
                [
                    ["seq", "test", "off", "0", "0", "yes", "0", "0"],
                    ["seq", "test", "off", "0", "1", "yes", "0.01", "0"],
                ],
            )
            stamps = {path.name: path.stat().st_mtime_ns for path in tables.iterdir()}
            written = plot_directory(tables, root / "plots")
            self.assertEqual(
                {path.name for path in written},
                {
                    "weight_search.png",
                    "pose_errors.png",
                    "subgroup_errors.png",
                    "trajectories.png",
                },
            )
            self.assertEqual(
                {path.name: path.stat().st_mtime_ns for path in tables.iterdir()},
                stamps,
            )


def _write(path: Path, header: list[str], rows: list[list[str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


if __name__ == "__main__":
    unittest.main()
