"""Figure artists keep labels and omit explanatory notes."""

# pyright: reportUnknownMemberType=false, reportPrivateUsage=false
# pyright: reportUnknownArgumentType=false, reportUnknownVariableType=false

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from scripts.analysis.visual_inertial import motion_comparison
from scripts.plot import dual_imu, real_wind_comparison, reliability_corruption, reliability_loop


def _artists(figure: Figure) -> list[str]:
    texts: list[str] = []
    suptitle = getattr(figure, "_suptitle", None)
    if suptitle is not None:
        texts.append(str(suptitle.get_text()))
    for axis in figure.axes:
        texts.extend(
            str(value)
            for value in (axis.get_title(), axis.get_xlabel(), axis.get_ylabel())
            if value
        )
        legend = axis.get_legend()
        if legend is not None:
            texts.extend(str(item.get_text()) for item in legend.get_texts())
    for item in figure.texts:
        if item is suptitle:
            continue
        texts.append(str(item.get_text()))
    for legend in figure.legends:
        texts.extend(str(item.get_text()) for item in legend.get_texts())
    return texts


class CleanFigureTextTests(unittest.TestCase):
    def setUp(self) -> None:
        self.captured: list[list[str]] = []
        self.locations: list[str] = []

        def capture(module: Any, figure: Figure, stem: Path) -> list[Path]:
            self.captured.append(_artists(figure))
            for axis in figure.axes:
                legend = axis.get_legend()
                if legend is not None:
                    location: object = getattr(legend, "_loc", "")
                    self.locations.append(str(location))
            plt.close(figure)
            return [stem.with_suffix(".png")]

        self._dual_save = dual_imu._save
        self._wind_save = real_wind_comparison._save
        dual_imu._save = lambda figure, stem: capture(dual_imu, figure, stem)  # type: ignore[method-assign]
        real_wind_comparison._save = lambda figure, stem: capture(  # type: ignore[method-assign]
            real_wind_comparison, figure, stem
        )
        self.addCleanup(self._restore)

    def _restore(self) -> None:
        dual_imu._save = self._dual_save  # type: ignore[method-assign]
        real_wind_comparison._save = self._wind_save  # type: ignore[method-assign]

    def test_motion_world_and_wind_keep_labels_without_notes(self) -> None:
        pairs: list[dict[str, str]] = []
        for method in ("orb", "sift", "hog", "bfm"):
            pairs.append(
                {
                    "method": method,
                    "source_frame": "0",
                    "visual_rotation_deg": "0",
                    "visual_translation_mm": "",
                    "imu_fit_rotation_deg": "0.1",
                    "imu_fit_translation_mm": "1",
                    "imu_zero_rotation_deg": "0",
                    "imu_zero_translation_mm": "0",
                }
            )
        dual_imu._plot_pairs(pairs, Path("comparison_motion"), "clip")
        world: list[dict[str, str]] = []
        for frame, far in ((0, 0.0), (1, 12.0)):
            world.append(_world("imu_initial_v0", frame, far, 0.0, 0.0))
            world.append(_world("imu_fitted_to_sift_rgbd", frame, 0.01 * frame, 0.0, 0.0))
            world.append(_world("sift_rgbd", frame, 0.02 * frame, 0.0, 0.0))
        dual_imu._plot_world(world, Path("world"), anchor_frame=2)
        grouped = {
            name: [_wind_row(name, 90, 0.0), _wind_row(name, 100, 1.0), _wind_row(name, 210, 2.0)]
            for name, _label, _color in real_wind_comparison.SERIES
        }
        manifest = {"recording": "clip"}
        real_wind_comparison._plot_full(
            grouped, {"common_support_frames": [90, 210]}, manifest, Path("full"), [(95, 209)]
        )
        real_wind_comparison._plot_wind(grouped, Path("wind"), [(95, 209)])
        joined = "\n".join(text for group in self.captured for text in group)
        for phrase in (
            "neither IMU is ground truth",
            "yaw set by camera heading",
            "See the main figure",
            "agreement is not independent",
            "relative displacement from the first sample",
            "Same world rotation",
        ):
            self.assertNotIn(phrase, joined)
        self.assertIn("IMU (RGB-D fitted)", joined)
        self.assertIn("IMU (v0 = 0 m/s)", joined)
        self.assertIn("Relative displacement (mm)", joined)
        self.assertIn("Height Z (m)", joined)
        self.assertIn("Wind segment, frames 95–209", joined)
        self.assertIn("ΔX (m)", joined)
        self.assertTrue(any(item in {"upper left", "2"} for item in self.locations))
        self.assertGreaterEqual(len(self.captured), 4)

    def test_failed_pose_status_stays_off_the_figure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            destination = Path(tmp)
            rows = [
                {
                    "method": "hog",
                    "source_frame": "0",
                    "target_frame": "1",
                    "t0_ns": "1",
                    "t1_ns": "2",
                    "visual_status": "failed",
                    "imu_status": "ok",
                    "visual_rotation_deg": "",
                    "visual_translation_mm": "",
                    "imu_rotation_deg": "0",
                    "imu_translation_mm": "0",
                }
            ]
            for name in ("comparison_zero_v0.csv", "comparison_rgbd_fit.csv"):
                _write(destination / name, rows)
            motion_comparison._write_motion_figure(destination)
            document = json.loads((destination / "comparison_acceptance.json").read_text())
            self.assertIn("HOG RGB-D has no successful pose", document["pose_status_notes"])
        joined = "\n".join(text for group in self.captured for text in group)
        self.assertNotIn("no successful pose", joined)

    def test_dynamic_titles_drop_explanations(self) -> None:
        title = reliability_loop._title(
            {"bias_deg": "0"},
            {
                "recording": "clip",
                "source_frame": "1",
                "route": "square",
                "wind": "none",
                "field_seed": "0",
                "pnp_seed": "0",
                "bias_deg": "0",
                "policy_id": "ranked-0.9",
                "selection_status": "no_supported_filtering_policy",
            },
        )
        self.assertNotIn("reference, not a recommended policy", title)
        self.assertNotIn("True rotation is zero", title)
        rendered = reliability_corruption._example_title(
            {
                "statement": (
                    "The RGB frame is the original rendering. The arrow is a coordinate offset."
                ),
                "recording": "clip",
                "frame": 4,
                "pattern": "shift",
            }
        )
        self.assertEqual(rendered, "Injected correspondence offsets (clip, frame 4, shift)")
        self.assertNotIn("original rendering", rendered)


def _world(
    source: str, frame: int, x_value: float, y_value: float, z_value: float
) -> dict[str, str]:
    return {
        "source": source,
        "frame": str(frame),
        "world_x_m": str(x_value),
        "world_y_m": str(y_value),
        "world_z_m": str(z_value),
    }


def _wind_row(source: str, frame: int, value: float) -> dict[str, str]:
    return {
        "source": source,
        "frame": str(frame),
        "world_x_m": str(value),
        "world_y_m": "0",
        "world_z_m": "0",
        "in_wind_segment": "true" if 95 <= frame <= 209 else "false",
    }


def _write(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    unittest.main()
