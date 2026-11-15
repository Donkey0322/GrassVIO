"""Progress display and chart labels for the feature study."""

# The chart helpers are module-private; these tests check their layout directly.
# pyright: reportPrivateUsage=false

from __future__ import annotations

import json
import tempfile
import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path

from channels.rgbd.method.registry import METHOD_NAMES
from scripts.analysis.rgbd.method.benchmark import _bag_id, _simulation_matches, main, study_layout
from scripts.analysis.rgbd.method.recording_report import _group_captions, _write_bar_chart
from scripts.analysis.support.progress import Progress, format_bar, format_duration


class ProgressTests(unittest.TestCase):
    def test_duration_uses_compact_units(self) -> None:
        self.assertEqual(format_duration(3000), "3s")
        self.assertEqual(format_duration(65000), "1m05s")
        self.assertEqual(format_duration(3661000), "1h01m01s")
        self.assertEqual(format_duration(float("nan")), "--")

    def test_bar_fills_and_names_the_step(self) -> None:
        line = format_bar(1, 2, 1000, 1000, "extract bag", width=10)
        self.assertEqual(line, "[█████-----] 1/2 (50.0%) 1s ETA 1s  extract bag")

    def test_non_tty_logs_each_update(self) -> None:
        stream = StringIO()
        progress = Progress(stream)
        progress.start(2)
        progress.update(1, "extract")
        progress.update(2, "done")
        text = stream.getvalue()
        self.assertIn("1/2", text)
        self.assertIn("extract", text)
        self.assertNotIn("\r", text)


class ChartLabelTests(unittest.TestCase):
    def test_recording_captions_use_the_unique_suffix(self) -> None:
        captions = _group_captions(["20260926_102608b", "20261007_080033"])
        self.assertEqual(captions, ["102608b", "080033"])

    def test_bar_labels_sit_a_group_apart(self) -> None:
        groups = [f"20260926_{index:06d}b" for index in range(15)]
        values = {method: [0.5] * len(groups) for method in METHOD_NAMES}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "bars.svg"
            _write_bar_chart(path, "Precision", "Mean precision", groups, values, None, 1.0)
            xs = _label_xs(path.read_text(), "000000b")
        self.assertEqual(len(xs), 15)
        gaps = [right - left for left, right in zip(xs, xs[1:], strict=False)]
        self.assertTrue(all(gap >= 70 for gap in gaps))


class StudyCommandTests(unittest.TestCase):
    def test_missing_bags_fail(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "data").mkdir()
            code = main(["--root", str(root)])
        self.assertEqual(code, 1)

    def test_unknown_bag_names_the_missing_recording(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "data").mkdir()
            (root / "data" / "20260926_102608b.db3").touch()
            stderr = StringIO()
            with redirect_stderr(stderr):
                code = main(["--root", str(root), "--bag", "20990101_000000"])
        self.assertEqual(code, 1)
        self.assertIn("20990101_000000.db3", stderr.getvalue())
        self.assertIn("20260926_102608b", stderr.getvalue())

    def test_one_bag_writes_beside_the_full_study(self) -> None:
        out = Path("out")
        full = study_layout(out, Path("data"), None, None)
        one = study_layout(out, Path("data"), None, "bag")
        self.assertEqual(full.source, one.source)
        self.assertEqual(one.simulation, out / "simulation" / "rgbd" / "single" / "bag")
        self.assertEqual(one.feature, out / "analysis" / "rgbd" / "method" / "single" / "bag")
        self.assertNotEqual(full.combined_score("bag"), one.combined_score("bag"))
        explicit = study_layout(out, Path("data"), Path("dataset"), "bag")
        self.assertEqual(explicit.source, Path("dataset"))

    def test_simulation_is_reused_only_for_the_same_frames(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            batch = Path(folder)
            self.assertFalse(_simulation_matches(batch, (0, 5)))
            truth = [
                {"index": 0, "source": True, "source_frame": 0},
                {"index": 1, "source": False, "source_frame": 0},
                {"index": 2, "source": True, "source_frame": 5},
                {"index": 3, "source": False, "source_frame": 5},
            ]
            (batch / "simulation_ground_truth.json").write_text(json.dumps(truth))
            self.assertTrue(_simulation_matches(batch, (0, 5)))
            self.assertFalse(_simulation_matches(batch, (0, 3, 5)))

    def test_bag_accepts_a_db3_path(self) -> None:
        self.assertEqual(_bag_id("data/20260926_102608b.db3"), "20260926_102608b")
        self.assertEqual(_bag_id("20260926_102608b"), "20260926_102608b")


def _label_xs(svg: str, sample: str) -> list[float]:
    xs: list[float] = []
    for line in svg.splitlines():
        if sample not in line and not any(f">{index:06d}b<" in line for index in range(15)):
            continue
        if "text x=" not in line:
            continue
        xs.append(float(line.split('text x="', 1)[1].split('"', 1)[0]))
    return xs


if __name__ == "__main__":
    unittest.main()
