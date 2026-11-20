"""Create an OpenVINS image dataset filtered by GrassVIO SIFT reliability."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from channels.openvins.io import OpenVinsDataError
from channels.openvins.visual_mask import build_visual_filter_dataset
from extract.repo import repo_root

REPO = repo_root()


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Mask GrassVIO-rejected SIFT neighborhoods and write a derived OpenVINS dataset."
        )
    )
    parser.add_argument("--extract", type=Path, required=True)
    parser.add_argument(
        "--dataset",
        type=Path,
        required=True,
        help="Base dataset produced by openvins-export",
    )
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument(
        "--mode",
        choices=("residual", "spatial"),
        default="spatial",
    )
    parser.add_argument("--keep-fraction", type=float, default=0.9)
    parser.add_argument("--radius-px", type=int, default=20)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    extract = args.extract.resolve()
    dataset = args.dataset.resolve()
    output = (
        args.out or REPO / "out" / "openvins" / f"{dataset.name}_grassvio-{args.mode}"
    ).resolve()
    try:
        summary = build_visual_filter_dataset(
            extract,
            dataset,
            output,
            mode=args.mode,
            keep_fraction=args.keep_fraction,
            radius_px=args.radius_px,
        )
    except (OpenVinsDataError, OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"filtered OpenVINS dataset: {summary.output_dataset}")
    print(f"masks: {summary.masks}")
    print(
        f"frames: {summary.images}    pairs: {summary.pairs}    "
        f"rejected: {summary.rejected}/{summary.scorable}"
    )
    print(f"masked pixels: {summary.masked_pixels}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
