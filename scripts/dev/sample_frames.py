# Third-party stubs type OpenCV, NumPy, Matplotlib, or SciPy values as Unknown.
# pyright: reportUnknownArgumentType=false, reportUnknownVariableType=false
"""Sample original RGB frames for visual review.

The frame number is the ``index`` column from ``rgb_timestamps.csv``, read
through ``extract.frames.list_frames``. Time is seconds after the earliest
color timestamp.

    .venv/bin/python scripts/sample_frames.py \
        --dataset out/extract/20261030_174702 \
        --every-s 0.5 \
        --out out/analysis/loop_check/revisit_review/174702_samples
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

from extract.repo import repo_root

ROOT = repo_root()

from channels.rgbd.method.errors import FeatureError  # noqa: E402
from extract.frames import Frame, list_frames  # noqa: E402

THUMB_WIDTH = 240
THUMB_HEIGHT = 180
LABEL_HEIGHT = 28
COLUMNS = 8


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Extract color frames by original index for a visual revisit check"
    )
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--every-s", type=float, default=0.5)
    parser.add_argument(
        "--indices", type=int, nargs="*", help="Extract these original frame indexes, with time"
    )
    args = parser.parse_args(argv)
    if args.every_s <= 0:
        print("--every-s must be greater than 0", file=sys.stderr)
        return 1
    if not args.dataset.is_dir():
        print(f"recording directory not found: {args.dataset}", file=sys.stderr)
        return 1
    try:
        frames = list_frames(args.dataset)
    except FeatureError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    ordered = sorted(frames, key=lambda frame: (frame.global_timestamp_ns, frame.index))
    origin = ordered[0].global_timestamp_ns
    known = {frame.index for frame in frames}
    missing = [index for index in (args.indices or []) if index not in known]
    if missing:
        listed = ", ".join(str(index) for index in missing)
        print(f"RGB index is not in the RGB timestamp table: {listed}", file=sys.stderr)
        return 1
    chosen = _choose(ordered, origin, args.every_s, args.indices)
    thumbs = args.out / "thumbs"
    thumbs.mkdir(parents=True, exist_ok=True)
    rows = [_write_thumb(args.dataset, frame, origin, thumbs) for frame in chosen]
    _write_csv(args.out / "samples.csv", rows)
    _write_sheet(args.out / "sheet.jpg", [thumbs / row["thumb"] for row in rows])
    print(f"{args.dataset.name}: {len(rows)} frames -> {args.out}")
    return 0


def _choose(
    ordered: list[Frame],
    origin: int,
    every_s: float,
    indices: list[int] | None,
) -> list[Frame]:
    by_index = {frame.index: frame for frame in ordered}
    if indices:
        return [by_index[index] for index in indices]
    duration = (ordered[-1].global_timestamp_ns - origin) / 1e9
    ticks = [step * every_s for step in range(int(duration / every_s) + 1)]
    ticks.append(duration)
    chosen: list[Frame] = []
    seen: set[int] = set()
    for tick in ticks:
        target = origin + int(round(tick * 1e9))
        frame = min(ordered, key=lambda item: abs(item.global_timestamp_ns - target))
        if frame.index in seen:
            continue
        seen.add(frame.index)
        chosen.append(frame)
    return chosen


def _write_thumb(dataset: Path, frame: Frame, origin: int, thumbs: Path) -> dict[str, str]:
    time_s = (frame.global_timestamp_ns - origin) / 1e9
    image = cv2.imread(str(dataset / "rgb" / frame.filename), cv2.IMREAD_COLOR)
    if image is None:
        raise SystemExit(f"image cannot be read: {frame.filename}")
    thumb = cv2.resize(image, (THUMB_WIDTH, THUMB_HEIGHT), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((THUMB_HEIGHT + LABEL_HEIGHT, THUMB_WIDTH, 3), dtype=np.uint8)
    canvas[:THUMB_HEIGHT] = thumb
    cv2.putText(
        canvas,
        f"{frame.index}  {time_s:.3f}s",
        (6, THUMB_HEIGHT + 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    name = f"{frame.index:06d}_{time_s:.3f}s.jpg"
    cv2.imwrite(str(thumbs / name), canvas, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return {
        "index": str(frame.index),
        "filename": frame.filename,
        "global_timestamp_ns": str(frame.global_timestamp_ns),
        "time_s": f"{time_s:.6f}",
        "thumb": name,
    }


def _write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("index", "filename", "global_timestamp_ns", "time_s", "thumb"),
        )
        writer.writeheader()
        writer.writerows(rows)  # pyright: ignore[reportArgumentType]


def _write_sheet(path: Path, thumbs: list[Path]) -> None:
    loaded = [cv2.imread(str(thumb), cv2.IMREAD_COLOR) for thumb in thumbs]
    if any(image is None for image in loaded):
        raise SystemExit(f"thumbnail cannot be read: {path}")
    images = [image for image in loaded if image is not None]
    height, width = images[0].shape[:2]
    columns = min(COLUMNS, len(images))
    rows = (len(images) + columns - 1) // columns
    sheet = np.zeros((rows * height, columns * width, 3), dtype=np.uint8)
    for position, image in enumerate(images):
        y = (position // columns) * height
        x = (position % columns) * width
        sheet[y : y + height, x : x + width] = image
    cv2.imwrite(str(path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])


if __name__ == "__main__":
    raise SystemExit(main())
