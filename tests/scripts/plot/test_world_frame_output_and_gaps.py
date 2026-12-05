"""Regression coverage for world output paths and missing trajectory frames."""

# Matplotlib and NumPy stubs expose partially unknown types.
# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false
# pyright: reportPrivateUsage=false

from __future__ import annotations

import csv
import io
import json
import tempfile
import unittest
from collections.abc import Callable
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from scripts.plot import (
    dual_imu,
    openvins,
    openvins_effect,
    reliability_ablation,
    reliability_corruption,
    reliability_joint_search,
    reliability_loop,
    reliability_prior_robustness,
    reliability_trajectory,
    trajectory,
)
from scripts.plot import (
    real_wind_comparison as wind,
)


class WorldOutputTests(unittest.TestCase):
    def test_world_modes_require_explicit_output_before_reading_inputs(self) -> None:
        cases: list[tuple[Callable[[list[str]], int], str, list[str]]] = [
            (entry, "simulation-world", [argument, "missing"])
            for entry, argument in (
                (reliability_joint_search.main, "--stage"),
                (reliability_prior_robustness.main, "--stage"),
                (reliability_loop.main, "--input"),
                (reliability_trajectory.main, "--input"),
                (reliability_ablation.main, "--input"),
                (reliability_corruption.main, "--input"),
            )
        ]
        cases.extend(
            (entry, "grassvio-world", arguments)
            for entry, arguments in (
                (wind.main, ["--input", "missing"]),
                (dual_imu.main, ["--input", "missing"]),
                (trajectory.main, ["--input", "missing"]),
                (openvins.main, ["--comparison", "missing"]),
                (
                    openvins_effect.main,
                    [
                        "--baseline-comparison",
                        "missing",
                        "--filtered-comparison",
                        "missing",
                        "--visual",
                        "missing.csv",
                    ],
                ),
            )
        )
        for main, frame, arguments in cases:
            with self.subTest(cli=main.__module__):
                stderr = io.StringIO()
                with redirect_stderr(stderr), self.assertRaises(SystemExit) as caught:
                    main([*arguments, "--frame", frame])
                self.assertEqual(caught.exception.code, 2)
                self.assertIn("--out", stderr.getvalue().splitlines()[-1])

    def test_legacy_still_uses_default_output(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder).resolve()
            (source / "trajectory.csv").touch()
            with patch.object(wind, "plot_run", return_value=[]) as draw:
                self.assertEqual(wind.main(["--input", str(source)]), 0)
                self.assertEqual(draw.call_args.args[:2], (source, source / "plots"))
            destination = source / "legacy-default"
            with (
                patch.object(reliability_joint_search, "_default_output", return_value=destination),
                patch.object(reliability_joint_search, "plot_stage", return_value=[]) as draw,
                redirect_stdout(io.StringIO()),
            ):
                self.assertEqual(reliability_joint_search.main(["--stage", str(source)]), 0)
                self.assertEqual(draw.call_args.args[:2], (source, destination))

    def test_world_list_only_needs_the_case_table(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder)
            (source / "cases.csv").write_text("case_id\nexample\n")
            for main in (reliability_loop.main, reliability_trajectory.main):
                with self.subTest(cli=main.__module__):
                    stdout = io.StringIO()
                    with redirect_stdout(stdout):
                        result = main(
                            [
                                "--input",
                                folder,
                                "--list",
                                "--case",
                                "example",
                                "--frame",
                                "simulation-world",
                            ]
                        )
                    self.assertEqual(result, 0)
                    self.assertEqual(stdout.getvalue().strip(), "example")
                    self.assertEqual(list(source.iterdir()), [source / "cases.csv"])


def _row(frame: int, offset: int = 0) -> dict[str, str]:
    return {
        "frame": str(frame),
        "timestamp_ns": str(frame * 100),
        "world_x_m": str(frame + offset),
        "world_y_m": str(2 * frame + offset),
        "world_z_m": str(3 * frame + offset),
        "in_wind_segment": str(95 <= frame <= 209),
    }


class TrajectoryGapTests(unittest.TestCase):
    def test_real_wind_full_and_detail_split_both_projections(self) -> None:
        grouped = {
            name: [_row(f, offset) for f in (209, 95, 208, 96)]
            for offset, (name, _, _) in enumerate(wind.SERIES)
        }
        # The unfiltered curve has a point before the first common wind frame.
        grouped["unfiltered"].append(_row(94))

        def check(figure: Figure, stem: Path) -> list[Path]:
            self.addCleanup(plt.close, figure)
            detail = stem.name == "detail"
            self.assertEqual(len(figure.legends[0].get_texts()), 3 if detail else 4)
            for vertical, axis in enumerate(figure.axes, start=2):
                lines = [line for line in axis.lines if line.get_color() == wind.COLOR_UNFILTERED]
                expected = [[-1, 0, 1], [113, 114]] if detail else [[94], [95, 96], [208, 209]]
                self.assertEqual(
                    [np.asarray(line.get_xdata()).tolist() for line in lines], expected
                )
                self.assertEqual(
                    [np.asarray(line.get_ydata()).tolist() for line in lines],
                    [[vertical * point for point in chunk] for chunk in expected],
                )
                widths = [2.0, 2.0] if detail else [1.3, 2.8, 2.8]
                self.assertEqual([line.get_linewidth() for line in lines], widths)
                self.assertEqual(len(axis.collections), 6)
            return []

        with patch.object(wind, "_save", side_effect=check):
            wind._plot_full(grouped, {}, {}, Path("full"), [(94, 209)])
            wind._plot_wind(grouped, Path("detail"), [(94, 209)])

    def test_dual_imu_spatial_and_pair_lines_break_at_missing_frames(self) -> None:
        figure, axes = plt.subplots(1, 2)
        self.addCleanup(plt.close, figure)
        rows = [_row(frame) for frame in (95, 96, 208, 209)]
        dual_imu._trace(list(axes), rows, "sift_rgbd", "RGB-D")
        expected = [[95, 96], [208, 209]]
        for axis in axes:
            self.assertEqual(
                [np.asarray(line.get_xdata()).tolist() for line in axis.lines], expected
            )
            self.assertEqual(len(axis.collections), 2)
        axes[0].clear()
        pair_rows = [
            {"visual_rotation_deg": "1", "imu_zero_rotation_deg": "2", "imu_fit_rotation_deg": "3"}
            for _ in rows
        ]
        dual_imu._panel(
            axes[0], np.array([95, 96, 208, 209]), pair_rows, "black", "RGB-D", "rotation"
        )
        self.assertEqual(
            [np.asarray(line.get_xdata()).tolist() for line in axes[0].lines], expected * 3
        )


class WorldRowLabelTests(unittest.TestCase):
    def test_canonical_world_rows_are_not_labeled_as_a_camera(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "20261119_073137"
            source.mkdir()
            rows: list[dict[str, str | int | float]] = []
            for source_name, end in (("rgbd", 1.0), ("imu", 1.2)):
                for frame, timestamp, position in ((2, 100, 0.0), (3, 200, end)):
                    rows.append(
                        {
                            "source": source_name,
                            "frame": frame,
                            "timestamp_ns": timestamp,
                            "world_x_m": position,
                            "world_y_m": 0.0,
                            "world_z_m": 0.1,
                            "coordinate_frame": "grassvio-world-frame-v1",
                        }
                    )
            with (source / "aligned_centers.csv").open("w", newline="") as handle:
                writer = csv.DictWriter(handle, list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            (source / "world_frame.json").write_text(
                json.dumps({"format": "grassvio-world-frame-v1", "recording": source.name})
            )
            stdout = io.StringIO()
            with redirect_stdout(stdout):
                written = trajectory.aligned_overview(source, Path(folder) / "out")
            text = stdout.getvalue()
            self.assertTrue(written[0].is_file())
        self.assertIn("coordinate frame: GrassVIO world", text)
        self.assertNotIn("camera of frame", text)
