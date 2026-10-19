"""File naming and writers shared by the simulator command-line tools."""

# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false

from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np

FRAME_INTERVAL_NS = 33_333_333


def filename(index: int, digits: int) -> str:
    return f"{index:0{digits}d}.png"


def write_image(path: Path, image: np.ndarray) -> None:
    if not cv2.imwrite(str(path), image):
        raise RuntimeError(f"could not write {path}")


def write_timestamps(path: Path, count: int, digits: int) -> None:
    """Write the simplified ``index * 33.33 ms`` timestamp table."""
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["index", "filename", "timestamp_ns", "global_timestamp_ns"],
        )
        writer.writeheader()
        for index in range(count):
            stamp = index * FRAME_INTERVAL_NS
            writer.writerow(
                {
                    "index": index,
                    "filename": filename(index, digits),
                    "timestamp_ns": stamp,
                    "global_timestamp_ns": stamp,
                }
            )
