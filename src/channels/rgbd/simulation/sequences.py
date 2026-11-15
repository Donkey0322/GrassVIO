"""Load extracted frames and generate simulated pose pairs."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from channels.calibration import Intrinsics
from channels.geometry import euler_rotation


@dataclass(frozen=True)
class PosePair:
    c0: np.ndarray
    r_wc0: np.ndarray
    c1: np.ndarray
    r_wc1: np.ndarray
    r10: np.ndarray
    t10: np.ndarray
    homography: np.ndarray


def load_rgb_frame(dataset: Path, index: int) -> np.ndarray:
    """Read one extracted RGB frame by its CSV index."""
    table = dataset / "rgb_timestamps.csv"
    if not table.is_file():
        raise FileNotFoundError(f"missing RGB table: {table}")
    filename: str | None = None
    with table.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("index") == str(index):
                filename = row.get("filename") or None
                break
    if filename is None:
        raise ValueError(f"frame {index} is not in {table}")
    image = cv2.imread(str(dataset / "rgb" / filename), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"could not read {dataset / 'rgb' / filename}")
    return image


def scale_intrinsics(intrinsics: Intrinsics, shape: tuple[int, int]) -> np.ndarray:
    """Return the intrinsics matrix scaled to a different image size."""
    height, width = shape
    k = intrinsics.matrix()
    if (width, height) != (intrinsics.width, intrinsics.height):
        k[0, :] *= width / intrinsics.width
        k[1, :] *= height / intrinsics.height
    return k


def perturbed_pose(
    c0: np.ndarray,
    r_wc0: np.ndarray,
    motion_xyz: tuple[float, float, float],
    motion_rpy: tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Return a second pose given world-frame translation and camera-local rotation."""
    c1 = c0 + np.asarray(motion_xyz, dtype=float)
    r_wc1 = r_wc0 @ euler_rotation(motion_rpy)
    return c1, r_wc1
