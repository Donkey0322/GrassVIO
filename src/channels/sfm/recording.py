"""Read one extracted recording for SfM without resampling the bag.

RGB frames, timestamps, and the color calibration come from the GrassVIO
extract. Depth is paired by ``global_timestamp_ns`` within 20 ms and aligned
onto the color camera. The original files are not modified.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import cv2
import numpy as np

from channels.rgbd.pose.depth_alignment import depth_meters_on_color
from extract.frames import Frame, list_frames, read_frames, read_gray

DEPTH_PAIR_LIMIT_NS = 20_000_000


class RecordingView:
    """Color frames and optional registered depth for one extract directory."""

    def __init__(self, dataset: Path) -> None:
        self.dataset = dataset
        stored = list_frames(dataset)
        by_index = {frame.index: frame for frame in stored}
        if len(by_index) != len(stored):
            raise ValueError(f"{dataset}: duplicate RGB frame index")
        expected = list(range(len(stored)))
        if sorted(by_index) != expected:
            raise ValueError(f"{dataset}: RGB indices are not contiguous from 0")
        self.frames = [by_index[index] for index in expected]
        self.depth_frames = _depth_frames(dataset)
        self.depth_units = _depth_units(dataset / "metadata.json")

    def __len__(self) -> int:
        return len(self.frames)

    def frame(self, index: int) -> Frame:
        return self.frames[index]

    def gray(self, index: int) -> np.ndarray:
        return read_gray(self.dataset / "rgb" / self.frames[index].filename)

    def depth_meters(self, index: int) -> np.ndarray | None:
        """Aligned color-camera depth in meters, or None when pairing fails."""
        paired = self.paired_depth(index)
        if paired is None or self.depth_units is None:
            return None
        path = self.dataset / "depth" / paired.filename
        raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if raw is None:
            return None
        aligned = depth_meters_on_color(raw, self.depth_units)
        invalid = aligned <= 0.05
        meters = aligned.astype(np.float64)
        meters[invalid] = np.nan
        return meters

    def paired_depth(self, index: int) -> Frame | None:
        if not self.depth_frames:
            return None
        stamp = self.frames[index].global_timestamp_ns
        nearest = min(self.depth_frames, key=lambda frame: abs(frame.global_timestamp_ns - stamp))
        if abs(nearest.global_timestamp_ns - stamp) > DEPTH_PAIR_LIMIT_NS:
            return None
        return nearest

    def support_indices(self, index: int, support_frames: int) -> list[int]:
        """Frames used to admit features at ``index``. The keyframe stays first."""
        if support_frames < 1:
            raise ValueError("feature support must cover at least one frame step")
        count = len(self.frames)
        if index + support_frames < count:
            return list(range(index, min(index + support_frames + 1, count)))
        return list(range(index, max(-1, index - support_frames - 1), -1))


def _depth_frames(dataset: Path) -> list[Frame]:
    path = dataset / "depth_timestamps.csv"
    if not path.is_file():
        return []
    return read_frames(path)


def _depth_units(path: Path) -> float | None:
    if not path.is_file():
        return None
    loaded: Any = json.loads(path.read_text())
    found: list[float] = []

    def walk(node: object) -> None:
        if not isinstance(node, dict):
            return
        mapping = cast(dict[str, Any], node)
        value = mapping.get("depth_units")
        if isinstance(value, str):
            found.append(float(value))
        for child in mapping.values():
            walk(child)

    walk(loaded)
    if not found or not np.isfinite(found[0]) or found[0] <= 0:
        return None
    return found[0]
