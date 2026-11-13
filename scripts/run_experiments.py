"""Run GrassVIO experiments without deleting ``out/``.

    .venv/bin/python scripts/run_experiments.py --list
    .venv/bin/python scripts/run_experiments.py --all
    .venv/bin/python scripts/run_experiments.py --only wind-trajectory-comparison --dry-run
    .venv/bin/python scripts/run_experiments.py --report-only --out out/experiments/current

``--all`` still runs the five experiments in order and stops at the first failure.
``--out`` is the index directory. It does not move the five experiments' own outputs.
``--force`` is forwarded only to experiments that already accept it.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from features.experiment_runner import planned, run_all, slugs  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run GrassVIO experiments in order.")
    parser.add_argument("--list", action="store_true", help="Print experiment names and exit.")
    parser.add_argument("--all", action="store_true", help="Run every experiment.")
    parser.add_argument(
        "--only",
        action="append",
        default=None,
        help="Run this experiment. Repeat to run several. Use the name or its slug.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print commands and do not run them.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Directory for the experiment index.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Forward --force to experiments that recompute when asked.",
    )
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="Write the index from existing products. Do not rerun experiments.",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Write the short index, including the timestamp and IMU-coverage checks.",
    )
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    if args.list:
        for slug in slugs():
            print(slug)
        print("experiment-index")
        return 0
    if args.all and args.only:
        print("Use either --all or --only.", file=sys.stderr)
        return 2
    if (args.report_only or args.smoke) and (args.all or args.only or args.force):
        print(
            "A report-only or smoke run does not take --all, --only, or --force.",
            file=sys.stderr,
        )
        return 2
    if not any((args.all, args.only, args.dry_run, args.report_only, args.smoke, args.list)):
        parser.print_help(sys.stderr)
        return 2
    out = None if args.out is None else str(args.out)
    rows = planned(
        only=args.only,
        force=args.force,
        smoke=args.smoke,
        report_only=args.report_only,
        out=out,
    )
    if args.dry_run:
        for name, command in rows:
            print(f"{name}: {' '.join(command)}")
        return 0
    if args.report_only or args.smoke or args.out and not args.all and not args.only:
        from features.experiment_index import build

        build(args.out or (ROOT / "out" / "experiments" / "current"))
        return 0
    if args.only or args.force or args.out:
        return _run_rows(rows)
    return run_all()


def _run_rows(rows: list[tuple[str, list[str]]]) -> int:
    import subprocess

    for name, command in rows:
        print(f"=== {name} ===", flush=True)
        print(" ".join(command), flush=True)
        completed = subprocess.run(command, cwd=ROOT)
        if completed.returncode != 0:
            print(f"failed: {name} (exit {completed.returncode})", file=sys.stderr)
            return int(completed.returncode)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
