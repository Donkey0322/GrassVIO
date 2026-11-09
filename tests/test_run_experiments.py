"""Selection flags and the full-run command."""

from __future__ import annotations

import io
import unittest
from pathlib import Path

from features.errors import FeatureError
from features.run_select import choose_recordings, resolved_output, selection_help


class SelectionTests(unittest.TestCase):
    def test_noninteractive_without_a_choice_does_not_select(self) -> None:
        stdin = io.StringIO("")
        stdin.isatty = lambda: False  # type: ignore[method-assign]
        self.assertIsNone(choose_recordings(("a", "b"), None, False, stdin))
        self.assertIn("--all", selection_help("python -m features.loop_drift"))
        self.assertIn("--bag", selection_help("python -m features.loop_drift"))

    def test_bag_selection_preserves_eligible_order(self) -> None:
        chosen = choose_recordings(("a", "b", "c"), ["c", "a"], False, None)
        self.assertEqual(chosen, ["a", "c"])

    def test_unknown_bag_names_the_list_flag(self) -> None:
        with self.assertRaises(FeatureError) as raised:
            choose_recordings(("a",), ["missing"], False, None)
        self.assertIn("--list", str(raised.exception))

    def test_a_partial_run_uses_a_separate_directory(self) -> None:
        default = Path("out/feature/loop_drift")
        self.assertEqual(resolved_output(default, None, True), default / "selected")
        self.assertEqual(resolved_output(default, None, False), default)
        custom = Path("/tmp/explicit")
        self.assertEqual(resolved_output(default, custom, True), custom)


class FullRunTests(unittest.TestCase):
    def test_a_failed_step_stops_and_names_the_experiment(self) -> None:
        from features.experiment_runner import commands, run_all

        names = [name for name, _command in commands()]
        self.assertEqual(
            names,
            [
                "feature study",
                "synthetic loop validation",
                "real loop comparison",
                "reliability validation",
                "wind trajectory comparison",
            ],
        )
        seen: list[str] = []

        def runner(command: list[str]) -> int:
            text = " ".join(command)
            seen.append(text)
            if "features.loop_drift" in text:
                return 7
            return 0

        code = run_all(runner)
        self.assertEqual(code, 7)
        self.assertEqual(len(seen), 3)
        self.assertNotIn("wind_trajectory", seen[-1])


if __name__ == "__main__":
    unittest.main()
