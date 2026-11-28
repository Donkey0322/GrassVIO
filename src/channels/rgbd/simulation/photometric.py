"""Deterministic intensity perturbations for the planar simulator.

The source frames are already tone-mapped 8-bit images, so these transforms are
controlled appearance perturbations rather than a calibrated radiometric model.
Geometry and depth are never changed here.
"""

from __future__ import annotations

# Numpy's clipping overloads are partially unknown under strict mode.
# pyright: reportUnknownMemberType=false
import argparse
import math
from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True)
class PhotometricPerturbation:
    """One post-warp intensity, tone-curve, and shadow configuration.

    ``offset`` is measured in 8-bit intensity levels. Shadow centre and radius
    are normalised by image width and height. A radius component of 0.25 spans
    one quarter of the corresponding image dimension from the centre.
    """

    gain: float = 1.0
    offset: float = 0.0
    gamma: float = 1.0
    shadow_gain: float = 1.0
    shadow_center: tuple[float, float] = (0.5, 0.5)
    shadow_radius: tuple[float, float] = (0.25, 0.25)
    shadow_softness: float = 0.08
    shadow_drift: tuple[float, float] = (0.0, 0.0)

    def __post_init__(self) -> None:
        values = (
            self.gain,
            self.offset,
            self.gamma,
            self.shadow_gain,
            *self.shadow_center,
            *self.shadow_radius,
            self.shadow_softness,
            *self.shadow_drift,
        )
        if not all(math.isfinite(value) for value in values):
            raise ValueError("photometric parameters must be finite")
        if self.gain <= 0.0:
            raise ValueError("gain must be positive")
        if self.gamma <= 0.0:
            raise ValueError("gamma must be positive")
        if not 0.0 <= self.shadow_gain <= 1.0:
            raise ValueError("shadow_gain must be in [0, 1]")
        if self.shadow_radius[0] <= 0.0 or self.shadow_radius[1] <= 0.0:
            raise ValueError("shadow_radius components must be positive")
        if self.shadow_softness < 0.0:
            raise ValueError("shadow_softness must be non-negative")

    @property
    def active(self) -> bool:
        """Whether applying the transform can change any pixel."""
        return (
            self.gain != 1.0 or self.offset != 0.0 or self.gamma != 1.0 or self.shadow_gain != 1.0
        )

    def at_sample(self, sample: int) -> PhotometricPerturbation:
        """Move the shadow centre by ``sample`` times ``shadow_drift``."""
        if sample < 0:
            raise ValueError("sample must be non-negative")
        return replace(
            self,
            shadow_center=(
                self.shadow_center[0] + sample * self.shadow_drift[0],
                self.shadow_center[1] + sample * self.shadow_drift[1],
            ),
        )

    def as_dict(self) -> dict[str, object]:
        """Return a JSON-compatible record for the simulation manifest."""
        return {
            "gain": self.gain,
            "offset_8bit": self.offset,
            "gamma": self.gamma,
            "shadow_gain": self.shadow_gain,
            "shadow_center": list(self.shadow_center),
            "shadow_radius": list(self.shadow_radius),
            "shadow_softness": self.shadow_softness,
            "shadow_drift": list(self.shadow_drift),
        }


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the shared photometric command-line options to a simulator parser."""
    parser.add_argument(
        "--intensity-gain",
        type=float,
        default=1.0,
        help="Multiplicative intensity gain after gamma (default: 1)",
    )
    parser.add_argument(
        "--intensity-offset",
        type=float,
        default=0.0,
        help="Additive intensity offset in 8-bit levels (default: 0)",
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=1.0,
        help="Tone-curve exponent applied before gain and offset (default: 1)",
    )
    parser.add_argument(
        "--shadow-gain",
        type=float,
        default=1.0,
        help="Relative intensity inside the shadow; 1 disables it (default: 1)",
    )
    parser.add_argument(
        "--shadow-center",
        type=float,
        nargs=2,
        default=[0.5, 0.5],
        metavar=("X", "Y"),
        help="Normalised shadow centre in [0, 1] (default: 0.5 0.5)",
    )
    parser.add_argument(
        "--shadow-radius",
        type=float,
        nargs=2,
        default=[0.25, 0.25],
        metavar=("RX", "RY"),
        help="Normalised ellipse radii (default: 0.25 0.25)",
    )
    parser.add_argument(
        "--shadow-softness",
        type=float,
        default=0.08,
        help="Normalised radial softness; 0 gives a hard boundary (default: 0.08)",
    )
    parser.add_argument(
        "--shadow-drift",
        type=float,
        nargs=2,
        default=[0.0, 0.0],
        metavar=("DX", "DY"),
        help="Normalised shadow-centre movement per simulated sample",
    )


def apply(
    image: np.ndarray,
    settings: PhotometricPerturbation,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Apply a photometric transform, preserving pixels outside ``valid_mask``."""
    if image.dtype != np.uint8:
        raise ValueError("photometric simulation requires an 8-bit image")
    if image.ndim not in (2, 3):
        raise ValueError("image must be grayscale or colour")
    if not settings.active:
        return image.copy()
    if valid_mask is not None:
        if valid_mask.shape != image.shape[:2]:
            raise ValueError("valid_mask must match the image height and width")
        checked_mask = np.asarray(valid_mask, dtype=bool)
    else:
        checked_mask = None

    values = image.astype(np.float64) / 255.0
    if settings.gamma != 1.0:
        values = np.power(values, settings.gamma)
    shade = 1.0 - (1.0 - settings.shadow_gain) * _shadow_mask(image.shape[:2], settings)
    intensity = settings.gain * shade
    if image.ndim == 3:
        values *= intensity[:, :, np.newaxis]
    else:
        values *= intensity
    values += settings.offset / 255.0
    transformed = np.rint(np.clip(values, 0.0, 1.0) * 255.0).astype(np.uint8)
    if checked_mask is not None:
        result = image.copy()
        result[checked_mask] = transformed[checked_mask]
        return result
    return transformed


def _shadow_mask(shape: tuple[int, int], settings: PhotometricPerturbation) -> np.ndarray:
    if settings.shadow_gain == 1.0:
        return np.zeros(shape, dtype=np.float64)
    height, width = shape
    x = (np.arange(width, dtype=np.float64) + 0.5) / width
    y = (np.arange(height, dtype=np.float64) + 0.5) / height
    dx = (x[np.newaxis, :] - settings.shadow_center[0]) / settings.shadow_radius[0]
    dy = (y[:, np.newaxis] - settings.shadow_center[1]) / settings.shadow_radius[1]
    distance = np.sqrt(dx * dx + dy * dy)
    if settings.shadow_softness == 0.0:
        return (distance <= 1.0).astype(np.float64)
    return np.clip(
        (1.0 + settings.shadow_softness - distance) / (2.0 * settings.shadow_softness),
        0.0,
        1.0,
    )
