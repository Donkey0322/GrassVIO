"""The five experiment commands, in the order a clean ``out/`` can rebuild."""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

STEPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("feature study", ("-m", "features.study")),
    (
        "synthetic loop validation",
        ("scripts/synthetic_loop.py", "--out", "out/feature/loop_drift/synthetic"),
    ),
    ("real loop comparison", ("-m", "features.loop_drift", "--all")),
    ("reliability validation", ("-m", "features.reliability_validation")),
    ("wind trajectory comparison", ("-m", "features.wind_trajectory", "--all")),
)


def commands(python: str = sys.executable) -> list[tuple[str, list[str]]]:
    return [(name, [python, *args]) for name, args in STEPS]


def run_all(
    runner: Callable[[Sequence[str]], int] | None = None,
    python: str = sys.executable,
) -> int:
    """Run every step. Stop at the first nonzero exit and name that experiment."""

    def default_runner(command: Sequence[str]) -> int:
        completed = subprocess.run(list(command), cwd=ROOT)
        return int(completed.returncode)

    execute = default_runner if runner is None else runner
    for name, command in commands(python):
        print(f"=== {name} ===", flush=True)
        print(" ".join(command), flush=True)
        code = execute(command)
        if code != 0:
            print(f"failed: {name} (exit {code})", file=sys.stderr)
            return code
    return 0
