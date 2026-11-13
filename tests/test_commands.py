"""Installed commands stay aligned with the registry, and plots only read tables."""

from __future__ import annotations

import csv
import importlib.util
import io
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path

from grassvio_help import ENTRIES, command_names, help_lines, spec_source

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, path: Path) -> object:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise AssertionError(f"could not load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class RegistryTests(unittest.TestCase):
    def test_pyproject_scripts_match_the_registry(self) -> None:
        project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        scripts = project["project"]["scripts"]
        self.assertEqual(set(scripts), set(command_names()))
        self.assertEqual(scripts, ENTRIES)

    def test_help_lists_every_command_and_the_preview(self) -> None:
        text = help_lines()
        self.assertIn("python preview", text)
        for name in command_names():
            self.assertIn(name, text)

    def test_completion_spec_uses_the_bundle_shape(self) -> None:
        source = spec_source("grassvio-help", "List commands.", (("--list", "Show names."),))
        self.assertIn("const completion = {", source)
        self.assertIn('"name": "grassvio-help"', source)
        self.assertIn("export default completion;", source)
        self.assertIn("--list", source)


class PreviewCatalogTests(unittest.TestCase):
    def test_list_shows_motion_wind_and_review(self) -> None:
        preview = _load("preview_under_test", ROOT / "scripts" / "preview.py")
        recordings, segments = preview.load_catalog(ROOT / "data" / "recording_labels")
        text = preview.format_catalog(recordings, segments)
        self.assertIn("camera", text)
        self.assertIn("wind", text)
        self.assertIn("review", text)
        self.assertGreater(len(recordings), 0)

    def test_a_long_menu_keeps_the_highlight_in_view(self) -> None:
        preview = _load("preview_range", ROOT / "scripts" / "preview.py")
        start, stop = preview._visible_range(40, 10, 25)
        self.assertLessEqual(start, 25)
        self.assertGreater(stop, 25)
        self.assertLessEqual(stop - start, 10)

    def test_a_noninteractive_run_asks_for_a_recording(self) -> None:
        preview = _load("preview_cli", ROOT / "scripts" / "preview.py")
        stdout = io.StringIO()
        stderr = io.StringIO()
        with (
            unittest.mock.patch("sys.stdout", stdout),
            unittest.mock.patch("sys.stderr", stderr),
            unittest.mock.patch("sys.stdin.isatty", return_value=False),
        ):
            code = preview.main([])
        self.assertEqual(code, 2)
        self.assertIn("--list", stderr.getvalue())


class PlotSourceTests(unittest.TestCase):
    def test_plot_scripts_do_not_recompute(self) -> None:
        banned = ("estimate_pose", "chain_frames", "integrate_trajectory", "extract(")
        for name in (
            "plot_matches.py",
            "plot_motion.py",
            "plot_trajectory.py",
            "plot_reliability.py",
        ):
            text = (ROOT / "scripts" / name).read_text(encoding="utf-8")
            for token in banned:
                self.assertNotIn(token, text, f"{name} contains {token}")

    def test_missing_imu_translation_keeps_the_rgbd_curve(self) -> None:
        plot = _load("plot_motion_under_test", ROOT / "scripts" / "plot_motion.py")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "pairs.csv"
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=(
                        "recording",
                        "start_frame",
                        "end_frame",
                        "method",
                        "pair_index",
                        "visual_status",
                        "visual_rotation_deg",
                        "visual_translation_mm",
                        "imu_rotation_deg",
                        "imu_translation_mm",
                        "imu_translation",
                    ),
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "recording": "clip",
                        "start_frame": "0",
                        "end_frame": "2",
                        "method": "sift",
                        "pair_index": "0",
                        "visual_status": "success",
                        "visual_rotation_deg": "1.5",
                        "visual_translation_mm": "12.0",
                        "imu_rotation_deg": "1.4",
                        "imu_translation_mm": "",
                        "imu_translation": "unavailable",
                    }
                )
            written = plot.plot_file(path, Path(folder))
            self.assertEqual(len(written), 1)
            self.assertGreater(written[0].stat().st_size, 1000)


if __name__ == "__main__":
    unittest.main()
