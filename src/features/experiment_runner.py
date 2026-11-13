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


_FORCE = {
    "feature study": ("--force",),
    "real loop comparison": ("--force",),
    "reliability validation": ("--force",),
    "wind trajectory comparison": ("--force",),
}


def slugs() -> list[str]:
    """Short names accepted by ``--only``."""
    return [_slug(name) for name, _args in STEPS]


def planned(
    python: str = sys.executable,
    only: list[str] | None = None,
    *,
    force: bool = False,
    smoke: bool = False,
    report_only: bool = False,
    out: str | None = None,
) -> list[tuple[str, list[str]]]:
    """Commands for one invocation. ``commands()`` stays the full default list."""
    if smoke or report_only:
        args = [python, "-m", "features.experiment_index"]
        if out:
            args.extend(["--out", out])
        if smoke:
            args.append("--smoke")
        return [("experiment index", args)]
    chosen = _selected(only)
    rows: list[tuple[str, list[str]]] = []
    for name, step in chosen:
        args = [python, *step]
        if force:
            args.extend(_FORCE.get(name, ()))
        rows.append((name, args))
    if out:
        rows.append(
            (
                "experiment index",
                [python, "-m", "features.experiment_index", "--out", out],
            )
        )
    return rows


def _slug(name: str) -> str:
    return name.replace(" ", "-")


def _selected(only: list[str] | None) -> list[tuple[str, tuple[str, ...]]]:
    if not only:
        return list(STEPS)
    wanted = set(only)
    known = {name: step for name, step in STEPS}
    by_slug = {_slug(name): (name, step) for name, step in STEPS}
    missing = [item for item in only if item not in known and item not in by_slug]
    if missing:
        raise ValueError(
            f"unknown experiment {', '.join(missing)}; choose from {', '.join(slugs())}"
        )
    selected: list[tuple[str, tuple[str, ...]]] = []
    for name, step in STEPS:
        if name in wanted or _slug(name) in wanted:
            selected.append((name, step))
    return selected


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
