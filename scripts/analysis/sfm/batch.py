"""Reconstruct every requested extract with the single-recording SfM entry."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from scripts.analysis.sfm.reconstruct import main as reconstruct_main


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, action="append", default=[])
    parser.add_argument("--extract-root", type=Path)
    parser.add_argument("--recordings", nargs="*", default=[])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stride", type=int, default=25)
    parser.add_argument("--support-frames", type=int, default=25)
    parser.add_argument("--adaptive-step", type=int, default=5)
    parser.add_argument("--no-adaptive", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    datasets = list(args.dataset)
    if args.extract_root is not None:
        if args.recordings:
            datasets.extend(args.extract_root / name for name in args.recordings)
        else:
            datasets.extend(sorted(path for path in args.extract_root.iterdir() if path.is_dir()))
    if not datasets:
        parser.error("provide --dataset or --extract-root")
    failed = 0
    for dataset in datasets:
        command = [
            "--dataset",
            str(dataset),
            "--out",
            str(args.out / dataset.name),
            "--stride",
            str(args.stride),
            "--support-frames",
            str(args.support_frames),
            "--adaptive-step",
            str(args.adaptive_step),
        ]
        if args.no_adaptive:
            command.append("--no-adaptive")
        if args.force:
            command.append("--force")
        print(f"reconstruct {dataset.name}", flush=True)
        failed += reconstruct_main(command)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
