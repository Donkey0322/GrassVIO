"""Closed-route figures keep three named series and do not invent a case."""

from __future__ import annotations

import csv
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

from scripts.plot.reliability_loop import gallery_cases, plot_directory, select_case_ids


def _case(case_id: str, wind: str, unfiltered: str, filtered: str) -> dict[str, str]:
    return {
        "case_id": case_id,
        "recording": "rec",
        "route": "primary",
        "wind": wind,
        "bias_deg": "0",
        "policy_id": "ranked-0.90",
        "policy_kind": "ranked",
        "unfiltered_position_rmse_m": unfiltered,
        "position_rmse_m": filtered,
    }


class ReliabilityLoopPlotTests(unittest.TestCase):
    def test_gallery_uses_unfiltered_difficulty_for_the_typical_case(self) -> None:
        cases = [
            _case("none", "none", "0.001", "0.004"),
            _case("local-easy", "local_low_area", "0.001", "0.004"),
            _case("local-mid", "local_high_area", "0.003", "0.003"),
            _case("local-hard", "local_low_area", "0.009", "0.008"),
        ]
        chosen = gallery_cases(cases)
        ids = [row["case_id"] for row in chosen]
        self.assertIn("none", ids)
        self.assertIn("local-mid", ids)
        self.assertNotIn("local-easy", ids)

    def test_three_series_and_missing_estimates_stay_blank(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            source = base / "analysis"
            source.mkdir()
            case = _case("case", "none", "0.001", "0.002")
            pairs: list[dict[str, str]] = []
            frames: list[dict[str, str]] = []
            for method in ("ground_truth", "unfiltered", "filtered"):
                pairs.append(
                    {
                        "case_id": "case",
                        "pair_index": "0",
                        "time_s": "0",
                        "method": method,
                        "success": "no" if method == "unfiltered" else "yes",
                        "rotation_magnitude_deg": "" if method == "unfiltered" else "1",
                        "displacement_mm": "" if method == "unfiltered" else "4",
                        "route": "primary",
                        "wind": "none",
                        "bias_deg": "0",
                        "policy_id": "ranked-0.90",
                    }
                )
                frames.append(
                    {
                        "case_id": "case",
                        "frame": "1",
                        "time_s": "0.033",
                        "method": method,
                        "reached": "no" if method == "filtered" else "yes",
                        "x_m": "" if method == "filtered" else "0.01",
                        "y_m": "" if method == "filtered" else "0",
                        "z_m": "" if method == "filtered" else "0",
                    }
                )
            for name, rows in (
                ("pairs.csv", pairs),
                ("trajectories.csv", frames),
                ("cases.csv", [case]),
            ):
                path = source / name
                with path.open("w", newline="", encoding="utf-8") as handle:
                    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
            chosen = select_case_ids([case], Namespace(case=None, all_cases=False))
            written = plot_directory(source, base / "plots", chosen, pairs, frames, [case])
            motion = next(path for path in written if path.name == "motion_comparison.svg")
            text = motion.read_text(encoding="utf-8")
            self.assertIn("Ground truth", text)
            self.assertIn("RGB-D VO — Unfiltered", text)
            self.assertIn("RGB-D VO — Reliability filtered", text)


if __name__ == "__main__":
    unittest.main()
