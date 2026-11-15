"""Selection flags and the full-run command."""

from __future__ import annotations

import io
import unittest
from pathlib import Path

from channels.rgbd.method.errors import FeatureError
from scripts.analysis.support.choose import choose_recordings, resolved_output, selection_help


class SelectionTests(unittest.TestCase):
    def test_noninteractive_without_a_choice_does_not_select(self) -> None:
        stdin = io.StringIO("")
        stdin.isatty = lambda: False  # type: ignore[method-assign]
        self.assertIsNone(choose_recordings(("a", "b"), None, False, stdin))
        self.assertIn("--all", selection_help("python -m scripts.analysis.rgbd.trajectory.loop"))
        self.assertIn("--bag", selection_help("python -m scripts.analysis.rgbd.trajectory.loop"))

    def test_bag_selection_preserves_eligible_order(self) -> None:
        chosen = choose_recordings(("a", "b", "c"), ["c", "a"], False, None)
        self.assertEqual(chosen, ["a", "c"])

    def test_unknown_bag_names_the_list_flag(self) -> None:
        with self.assertRaises(FeatureError) as raised:
            choose_recordings(("a",), ["missing"], False, None)
        self.assertIn("--list", str(raised.exception))

    def test_a_partial_run_uses_a_separate_directory(self) -> None:
        default = Path("out/analysis/rgbd/trajectory/loop")
        self.assertEqual(resolved_output(default, None, True), default / "selected")
        self.assertEqual(resolved_output(default, None, False), default)
        custom = Path("/tmp/explicit")
        self.assertEqual(resolved_output(default, custom, True), custom)


if __name__ == "__main__":
    unittest.main()
