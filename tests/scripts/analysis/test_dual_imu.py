# Third-party stubs type NumPy reductions as Unknown.
# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false
"""The dual-IMU table keeps gaps, zeros, and identical visual rows."""

from __future__ import annotations

import importlib
import unittest

import numpy as np

_dual = importlib.import_module("scripts.analysis.visual_inertial.dual_imu")
_plot = importlib.import_module("scripts.plot.dual_imu")
_normalized_grid = _dual.__dict__["_normalized_grid"]
_optional_number = _dual.__dict__["_optional_number"]
_require_same_visual = _dual.__dict__["_require_same_visual"]
_column = _plot.__dict__["_column"]
_style = _plot.__dict__["_style"]


def _row(
    method: str,
    source: int,
    *,
    visual: str = "1.5",
    translation: str = "2.5",
    imu: str = "0.2",
    imu_translation: str = "3.5",
    visual_status: str = "ok",
    imu_status: str = "ok",
) -> dict[str, str]:
    if source < 2:
        imu = ""
        imu_translation = ""
        imu_status = "unavailable"
    return {
        "method": method,
        "source_frame": str(source),
        "target_frame": str(source + 1),
        "t0_ns": str(1_000 + source),
        "t1_ns": str(2_000 + source),
        "visual_status": visual_status,
        "imu_status": imu_status,
        "visual_rotation_deg": visual,
        "visual_translation_mm": translation,
        "imu_rotation_deg": imu,
        "imu_translation_mm": imu_translation,
    }


def _tables() -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    zero: list[dict[str, str]] = []
    fitted: list[dict[str, str]] = []
    for method in ("orb", "sift", "hog", "bfm"):
        for source in range(900):
            visual = "" if method == "hog" and source == 40 else "1.25"
            status = "failed" if visual == "" else "ok"
            translation = "0" if source == 7 else "4.5"
            zero.append(
                _row(
                    method,
                    source,
                    visual=visual,
                    translation=translation,
                    visual_status=status,
                    imu="0",
                    imu_translation="9",
                )
            )
            fitted.append(
                _row(
                    method,
                    source,
                    visual=visual,
                    translation=translation,
                    visual_status=status,
                    imu="0.4",
                    imu_translation="1",
                )
            )
    return zero, fitted


class JoinTests(unittest.TestCase):
    def test_identical_visual_rows_keep_a_real_zero_and_a_gap(self) -> None:
        zero, fitted = _tables()
        _require_same_visual(zero, fitted)
        grid = _normalized_grid(zero, fitted)
        hog = [row for row in grid if row["method"] == "hog" and row["source_frame"] == "40"]
        self.assertEqual(hog[0]["visual_rotation_deg"], "")
        self.assertEqual(hog[0]["imu_zero_rotation_deg"], "0")
        untouched = [row for row in grid if row["method"] == "orb" and row["source_frame"] == "7"]
        self.assertEqual(untouched[0]["visual_translation_mm"], "0")
        early = [row for row in grid if row["source_frame"] == "0"]
        self.assertTrue(all(row["imu_zero_status"] == "unavailable" for row in early))
        self.assertTrue(all(row["imu_zero_rotation_deg"] == "" for row in early))
        values = _column(
            [{"value": "0"}, {"value": ""}, {"value": "1.5"}],
            "value",
        )
        self.assertEqual(values[0], 0.0)
        self.assertTrue(np.isnan(values[1]))
        self.assertEqual(values[2], 1.5)

    def test_a_visual_mismatch_is_rejected(self) -> None:
        zero, fitted = _tables()
        fitted[0]["visual_rotation_deg"] = "9"
        with self.assertRaises(ValueError):
            _require_same_visual(zero, fitted)

    def test_a_duplicate_key_is_rejected(self) -> None:
        zero, fitted = _tables()
        zero.append(dict(zero[0]))
        with self.assertRaises(ValueError):
            _normalized_grid(zero, fitted)

    def test_zero_velocity_imu_uses_a_distinct_light_blue_dashed_style(self) -> None:
        zero_color, zero_style, zero_hollow = _style("imu_initial_v0")
        fit_color, fit_style, fit_hollow = _style("imu_fitted_to_sift_rgbd")
        self.assertEqual(zero_color, "#60a5fa")
        self.assertEqual(zero_style, "--")
        self.assertTrue(zero_hollow)
        self.assertEqual((fit_color, fit_style, fit_hollow), ("#2563eb", "-", False))
        self.assertEqual(_plot.ZERO_LABEL, "IMU (v0 = 0 m/s)")
        self.assertEqual(_plot.FIT_LABEL, "IMU (RGB-D fitted)")
        self.assertEqual(_plot.WORLD_LABELS["sift_rgbd"], "RGB-D VO (SIFT)")

    def test_a_blank_measurement_stays_blank_and_zero_text_stays_zero(self) -> None:
        self.assertEqual(_optional_number(""), "")
        self.assertEqual(_optional_number("0"), "0")
        self.assertEqual(_optional_number("0.0"), "0.0")


if __name__ == "__main__":
    unittest.main()
