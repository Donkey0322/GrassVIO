"""Run the five GrassVIO experiments in dependency order.

    .venv/bin/python scripts/run_experiments.py --all

The command does not delete or rename ``out/``. Each experiment reuses work
it already finds there, and extracts a recording when its bag is present and
its frames are not.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from features.experiment_runner import commands, run_all  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments == ["--dry-run"]:
        for name, command in commands():
            print(f"{name}: {' '.join(command)}")
        return 0
    if arguments != ["--all"]:
        print(
            "Run every experiment, in order, without deleting out/:\n"
            "  .venv/bin/python scripts/run_experiments.py --all\n"
            "Print the commands without starting them:\n"
            "  .venv/bin/python scripts/run_experiments.py --dry-run",
            file=sys.stderr,
        )
        return 2
    return run_all()


if __name__ == "__main__":
    raise SystemExit(main())
