"""RGB frame records and image reads for one extract."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from channels.rgbd.method.errors import FeatureError

# imread and cvtColor are not fully typed in the OpenCV stubs.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportCallIssue=false, reportArgumentType=false


@dataclass(frozen=True)
class Frame:
    index: int
    filename: str
    global_timestamp_ns: int


def list_frames(dataset: Path) -> list[Frame]:
    """Every color frame, in the order stored in ``rgb_timestamps.csv``."""
    csv_path = dataset / "rgb_timestamps.csv"
    if not csv_path.is_file():
        raise FeatureError(f"timestamp table not found: {csv_path}")
    frames: list[Frame] = []
    with csv_path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            index = row.get("index") or ""
            filename = row.get("filename") or ""
            stamp = row.get("global_timestamp_ns") or ""
            if not index or not filename or not stamp:
                raise FeatureError(f"{csv_path} has a row without index, filename, or global time")
            frames.append(Frame(int(index), filename, int(stamp)))
    if not frames:
        raise FeatureError(f"no frames in {csv_path}")
    return frames


def gray_of(dataset: Path, frame: Frame) -> np.ndarray:
    return read_gray(dataset / "rgb" / frame.filename)


def load_frame(dataset: Path, index: int) -> tuple[Frame, np.ndarray]:
    for frame in list_frames(dataset):
        if frame.index != index:
            continue
        path = dataset / "rgb" / frame.filename
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise FeatureError(f"could not read {path}")
        return frame, image
    raise FeatureError(f"frame {index} is not in {dataset / 'rgb_timestamps.csv'}")


def read_gray(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FeatureError(f"could not read {path}")
    return image


def as_gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def read_frames(path: Path) -> list[Frame]:
    """Timestamp rows sorted by ``global_timestamp_ns``. The original index stays."""
    if not path.is_file():
        raise FeatureError(f"timestamp table not found: {path}")
    frames: list[Frame] = []
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            index = row.get("index") or ""
            filename = row.get("filename") or ""
            stamp = row.get("global_timestamp_ns") or ""
            if not index or not filename or not stamp:
                raise FeatureError(f"{path} has a row without index, filename, or global time")
            frames.append(Frame(int(index), filename, int(stamp)))
    if not frames:
        raise FeatureError(f"no frames in {path}")
    frames.sort(key=lambda frame: (frame.global_timestamp_ns, frame.index))
    return frames
