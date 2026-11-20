"""Small value types shared by the OpenVINS adapter."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

Vector3 = tuple[float, float, float]


@dataclass(frozen=True)
class TimedVector:
    """One three-axis sensor reading on the RealSense global clock."""

    timestamp_ns: int
    values: Vector3


@dataclass(frozen=True)
class MergedImu:
    """A combined gyroscope and accelerometer sample."""

    timestamp_ns: int
    angular_velocity: Vector3
    linear_acceleration: Vector3


@dataclass(frozen=True)
class CameraFrame:
    """One color frame and its image path."""

    timestamp_ns: int
    image: Path
    source_index: int


@dataclass(frozen=True)
class CameraCalibration:
    """Pinhole calibration and the source model reported by RealSense."""

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    distortion_coeffs: tuple[float, ...]
    source_model: str
    source: str
    warnings: tuple[str, ...] = ()
