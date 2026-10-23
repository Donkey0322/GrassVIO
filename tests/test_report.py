"""Progress display and chart labels for the feature study."""

# The chart helpers are module-private; these tests check their layout directly.
# pyright: reportPrivateUsage=false

from __future__ import annotations

import tempfile
import unittest
from io import StringIO
from pathlib import Path

from features.progress import Progress, format_bar, format_duration
from features.recordings import _group_captions, _write_bar_chart
from features.registry import METHOD_NAMES
from features.study import main


class ProgressTests(unittest.TestCase):
    def test_duration_matches_the_jobradar_shape(self) -> None:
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
        captions = _group_captions(
            ["20260926_102608b (still)", "20261007_080033 (moving)"],
        )
        self.assertEqual(captions, [("102608b", "still"), ("080033", "moving")])

    def test_bar_labels_sit_a_group_apart(self) -> None:
        groups = [f"20260926_{index:06d}b (still)" for index in range(15)]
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
