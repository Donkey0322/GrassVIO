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
from typing import Any
from unittest import mock

from extract.repo import repo_root

ROOT = repo_root()
TASKS = (
    "extract",
    "preview",
    "visualize",
    "rgbd-benchmark",
    "rgbd-match",
    "rgbd-pose",
    "rgbd-trajectory",
    "revisit-pose",
    "loop",
    "synthetic-loop",
    "reliability-score",
    "reliability-validate",
    "reliability-tune",
    "reliability-trajectory",
    "reliability-loop",
    "reliability-diagnose",
    "reliability-ablate",
    "reliability-corrupt",
    "reliability-residual-gate",
    "reliability-joint-search",
    "reliability-prior-robustness",
    "imu-pairs",
    "imu-trajectory",
    "imu-drift",
    "align",
    "compare-motion",
    "compare-trajectories",
    "dual-imu",
    "motion-comparison",
    "gravity-vectors",
    "wind-trajectory",
    "real-wind-comparison",
    "simulate-motion",
    "openvins-export",
    "openvins-replay",
    "openvins-record",
    "openvins-visual",
    "openvins-filter-visual",
    "openvins-compare",
    "plot-matches",
    "plot-benchmark",
    "plot-motion",
    "plot-dual-imu",
    "plot-trajectory",
    "plot-real-wind-comparison",
    "plot-reliability",
    "plot-reliability-tuning",
    "plot-reliability-trajectory",
    "plot-reliability-loop",
    "plot-reliability-diagnostics",
    "plot-reliability-ablation",
    "plot-reliability-corruption",
    "plot-reliability-residual-gate",
    "plot-reliability-joint-search",
    "plot-reliability-prior-robustness",
    "plot-alignment",
    "plot-openvins",
    "plot-openvins-effect",
    "plot-openvins-aggregate",
    "test",
    "lint",
    "typecheck",
)


def _load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise AssertionError(f"could not load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class RegistryTests(unittest.TestCase):
    def test_poe_tasks_call_python_modules(self) -> None:
        project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        tasks = project["tool"]["poe"]["tasks"]
        self.assertEqual(set(tasks), set(TASKS))
        self.assertNotIn("scripts", project["project"])
        for name in TASKS:
            command = tasks[name]["cmd"]
            if name in {"lint", "typecheck"}:
                self.assertTrue(command.split()[0] in {"ruff", "pyright"}, name)
            else:
                self.assertTrue(command.startswith("python -m "), name)
            self.assertIn("help", tasks[name])


class PreviewCatalogTests(unittest.TestCase):
    def test_list_shows_motion_wind_and_review(self) -> None:
        preview = _load("preview_under_test", ROOT / "scripts" / "dev" / "preview.py")
        recordings, segments = preview.load_catalog(ROOT / "data" / "recording_labels")
        text = preview.format_catalog(recordings, segments)
        self.assertIn("camera", text)
        self.assertIn("wind", text)
        self.assertIn("review", text)
        self.assertGreater(len(recordings), 0)

    def test_a_long_menu_keeps_the_highlight_in_view(self) -> None:
        preview = _load("preview_range", ROOT / "scripts" / "dev" / "preview.py")
        start, stop = preview._visible_range(40, 10, 25)
        self.assertLessEqual(start, 25)
        self.assertGreater(stop, 25)
        self.assertLessEqual(stop - start, 10)

    def test_a_noninteractive_run_asks_for_a_recording(self) -> None:
        preview = _load("preview_cli", ROOT / "scripts" / "dev" / "preview.py")
        stdout = io.StringIO()
        stderr = io.StringIO()
        with (
            mock.patch("sys.stdout", stdout),
            mock.patch("sys.stderr", stderr),
            mock.patch("sys.stdin.isatty", return_value=False),
        ):
            code = preview.main([])
        self.assertEqual(code, 2)
        self.assertIn("--list", stderr.getvalue())


class PlotSourceTests(unittest.TestCase):
    def test_plot_scripts_do_not_recompute(self) -> None:
        banned = ("estimate_pose", "chain_frames", "integrate_trajectory", "extract(")
        for name in ("matches.py", "motion.py", "trajectory.py", "reliability.py", "benchmark.py"):
            text = (ROOT / "scripts" / "plot" / name).read_text(encoding="utf-8")
            for token in banned:
                self.assertNotIn(token, text, f"{name} contains {token}")

    def test_missing_imu_translation_keeps_the_rgbd_curve(self) -> None:
        plot = _load("plot_motion_under_test", ROOT / "scripts" / "plot" / "motion.py")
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
