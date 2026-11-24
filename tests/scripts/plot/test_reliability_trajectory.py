# Third-party stubs type Matplotlib values as Unknown.
# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false
"""Trajectory figures read tables and keep three named series."""

from __future__ import annotations

import csv
import hashlib
import math
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

from scripts.plot.reliability_trajectory import (
    format_position_delta_mm,
    motion_series,
    plot_directory,
    retention_panels,
    select_case_ids,
    trajectory_series,
)


def _row(method: str, pair: int, success: str, rotation: str, displacement: str) -> dict[str, str]:
    return {
        "case_id": "case",
        "method": method,
        "pair_index": str(pair),
        "success": success,
        "rotation_magnitude_deg": rotation,
        "displacement_mm": displacement,
        "recording": "rec",
        "source_frame": "0",
        "motion": "gentle_arc",
        "wind": "none",
        "frame_count": "3",
        "bias_deg": "0",
        "pnp_seed": "11",
        "retention": "0.9",
        "weight_hash": "abc123abc123",
    }


def _frame(method: str, frame: int, reached: str, x_m: str, y_m: str, z_m: str) -> dict[str, str]:
    values = _row(method, 0, "yes", "0", "0")
    values.update(
        {
            "frame": str(frame),
            "reached": reached,
            "x_m": x_m,
            "y_m": y_m,
            "z_m": z_m,
        }
    )
    return values


class TrajectoryPlotTests(unittest.TestCase):
    def test_three_series_keep_missing_estimates_blank(self) -> None:
        pairs = [
            _row("ground_truth", 0, "yes", "1", "2"),
            _row("unfiltered", 0, "yes", "1", "2"),
            _row("filtered", 0, "yes", "1.5", "2.5"),
            _row("ground_truth", 1, "yes", "1", "0"),
            _row("unfiltered", 1, "no", "", ""),
            _row("filtered", 1, "yes", "1", "0"),
        ]
        motion = motion_series(pairs)
        self.assertEqual(set(motion), {"ground_truth", "unfiltered", "filtered"})
        self.assertIsNone(motion["unfiltered"][1][1])
        self.assertIsNone(motion["unfiltered"][2][1])
        frames = [
            _frame("ground_truth", 0, "yes", "0", "0", "0"),
            _frame("unfiltered", 0, "yes", "0", "0", "0"),
            _frame("filtered", 0, "yes", "0", "0", "0"),
            _frame("ground_truth", 1, "yes", "0.1", "0", "0"),
            _frame("unfiltered", 1, "no", "", "", ""),
            _frame("filtered", 1, "yes", "0.1", "0", "0"),
        ]
        path = trajectory_series(frames)
        self.assertIsNone(path["unfiltered"][0][1])
        self.assertEqual(path["filtered"][0][1], 0.1)
        source = Path(__file__).parents[3] / "scripts" / "plot" / "reliability_trajectory.py"
        text = source.read_text(encoding="utf-8")
        self.assertNotIn("estimate_pose", text)
        self.assertNotIn("render_view", text)
        self.assertNotIn("match_method", text)

    def test_plotting_does_not_change_the_tables(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            source = base / "analysis"
            source.mkdir()
            pairs = [
                _row(method, 0, "yes", "0", "0")
                for method in ("ground_truth", "unfiltered", "filtered")
            ]
            frames = [
                _frame(method, 0, "yes", "0", "0", "0")
                for method in ("ground_truth", "unfiltered", "filtered")
            ]
            cases = [
                {
                    "case_id": "case",
                    "presentation": "yes",
                    "retention": "0.9",
                }
            ]
            for name, rows in (
                ("pairs.csv", pairs),
                ("trajectories.csv", frames),
                ("cases.csv", cases),
            ):
                path = source / name
                with path.open("w", newline="", encoding="utf-8") as handle:
                    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
            before = {
                path.name: (path.stat().st_mtime_ns, hashlib.sha256(path.read_bytes()).hexdigest())
                for path in source.glob("*.csv")
            }
            chosen = select_case_ids(
                cases,
                Namespace(case=None, retain_fraction=None, all_cases=False),
            )
            written = plot_directory(source, base / "plots", chosen, pairs, frames)
            after = {
                path.name: (path.stat().st_mtime_ns, hashlib.sha256(path.read_bytes()).hexdigest())
                for path in source.glob("*.csv")
            }
            self.assertEqual(before, after)
            self.assertTrue(any(path.name == "motion_comparison.png" for path in written))
            self.assertTrue(any(path.name == "trajectory_comparison.png" for path in written))
            svg = [path for path in written if path.suffix == ".svg"]
            self.assertGreaterEqual(len(svg), 2)
            motion_text = next(
                path for path in svg if path.name == "motion_comparison.svg"
            ).read_text(encoding="utf-8")
            self.assertIn("Ground truth", motion_text)
            self.assertIn("RGB-D VO — Unfiltered", motion_text)
            self.assertIn("RGB-D VO — Reliability filtered", motion_text)

    def test_retain_fraction_keeps_the_other_presentation_conditions(self) -> None:
        cases = [
            _case("arc-none-0.9", "gentle_arc", "none", "0", "0.9", "yes"),
            _case("arc-strong-1.0", "gentle_arc", "strong", "1", "0.9", "yes"),
            _case("still-none-0.9", "stationary", "none", "0", "0.9", "no"),
            _case("arc-none-0.7", "gentle_arc", "none", "0", "0.7", "no"),
            _case("arc-strong-0.7", "gentle_arc", "strong", "1", "0.7", "no"),
            _case("still-none-0.7", "stationary", "none", "0", "0.7", "no"),
        ]
        chosen = select_case_ids(
            cases,
            Namespace(case=None, retain_fraction=0.7, all_cases=False),
        )
        self.assertEqual(chosen, ["arc-none-0.7", "arc-strong-0.7"])
        with self.assertRaises(ValueError):
            select_case_ids(
                cases,
                Namespace(case=None, retain_fraction=0.5, all_cases=False),
            )

    def test_retention_panels_share_a_zero_centered_millimeter_scale(self) -> None:
        rows = [
            _delta("none", "0", "0.9", "0.001"),
            _delta("strong", "0", "0.7", "-0.000086"),
            _delta("none", "1", "0.9", "0.0002"),
            _delta("none", "1", "0.7", ""),
        ]
        _biases, _winds, _retentions, grids, limit = retention_panels(rows)
        self.assertEqual(limit, 1.0)
        self.assertEqual(grids[0][0, 0], 1.0)
        self.assertAlmostEqual(float(grids[0][1, 1]), -0.086)
        self.assertTrue(math.isnan(float(grids[1][0, 1])))
        self.assertEqual(format_position_delta_mm(-0.086), "-0.086")
        self.assertNotEqual(format_position_delta_mm(0.086), "0.000")


def _case(
    case_id: str,
    motion: str,
    wind: str,
    bias: str,
    retention: str,
    presentation: str,
) -> dict[str, str]:
    return {
        "case_id": case_id,
        "recording": "rec",
        "source_frame": "20",
        "motion": motion,
        "wind": wind,
        "frame_count": "33",
        "simulation_seed": "11",
        "bias_deg": bias,
        "pnp_seed": "11",
        "retention": retention,
        "presentation": presentation,
    }


def _delta(wind: str, bias: str, retention: str, delta_m: str) -> dict[str, str]:
    return {
        "wind": wind,
        "bias_deg": bias,
        "retention": retention,
        "median_position_delta_m": delta_m,
    }


if __name__ == "__main__":
    unittest.main()
