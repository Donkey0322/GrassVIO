"""Still camera, moving grass, made from one real frame.

The camera and the IMU stay still, so a static point is predicted to stay
where it is. One side of the picture is left untouched. The other side is
pushed by a short wave that changes direction between frames, so neighboring
bits of grass do not share one shift.
"""

# remap is not fully typed in the OpenCV stubs.
# pyright: reportUnknownMemberType=false, reportArgumentType=false

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from channels.rgbd.reliability.recording import score_tracked_frames
from channels.rgbd.reliability.scoring import LandmarkReliability, PredictedMotion

_AMPLITUDE_PX = 6.0
_WAVELENGTH_PX = 48.0
_RAMP_PX = 12.0


@dataclass(frozen=True)
class SideScore:
    count: int
    reliability: float | None
    residual_px: float | None
    neighborhood_px: float | None


@dataclass(frozen=True)
class WindScore:
    """Still side and wind side, both under a camera that did not move."""

    still: SideScore
    wind: SideScore

    def text(self) -> str:
        return "\n".join(
            [
                f"still grass: {_side(self.still)}",
                f"wind grass:  {_side(self.wind)}",
            ]
        )


def wind_frames(
    gray: np.ndarray,
    split_x: float,
    amplitude_px: float = _AMPLITUDE_PX,
    wavelength_px: float = _WAVELENGTH_PX,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the original frame and two frames with wind on the right of ``split_x``."""
    if wavelength_px <= 0 or amplitude_px < 0:
        raise ValueError("wavelength must be positive and amplitude must be >= 0")
    first = _push(gray, split_x, amplitude_px, wavelength_px, 0.0)
    second = _push(gray, split_x, amplitude_px, wavelength_px, math.pi / 2)
    return gray, first, second


def side_limits(width: int, split_x: float | None = None) -> tuple[float, float, float]:
    """Return ``(cut, still_max_x, wind_min_x)``. Points between the limits are unused."""
    cut = width / 2 if split_x is None else split_x
    return cut, cut - 4 * _RAMP_PX, cut + 4 * _RAMP_PX


def score_still_wind(
    gray: np.ndarray,
    camera_matrix: np.ndarray,
    split_x: float | None = None,
) -> WindScore:
    """Score one picture after adding wind on its right half. The camera stays still."""
    height = int(gray.shape[0])
    width = int(gray.shape[1])
    cut, still_limit, wind_limit = side_limits(width, split_x)
    frames = wind_frames(gray, cut)
    depths = [np.full((height, width), 1.0) for _ in frames]
    still = PredictedMotion(np.eye(3), np.zeros(3))
    sightings, scores = score_tracked_frames(frames, depths, {0: still, 1: still}, camera_matrix)
    started = {item.track_id: item.x for item in sightings if item.frame == 0}
    last = [score for score in scores if score.frame == 2]
    still_ids = [score for score in last if started.get(score.track_id, cut) < still_limit]
    wind_ids = [score for score in last if started.get(score.track_id, cut) > wind_limit]
    return WindScore(_side_score(still_ids), _side_score(wind_ids))


def wind_displacement(
    x: np.ndarray,
    y: np.ndarray,
    split_x: float,
    phase: float,
    amplitude_px: float = _AMPLITUDE_PX,
    wavelength_px: float = _WAVELENGTH_PX,
) -> tuple[np.ndarray, np.ndarray]:
    """Offset ``d`` at output pixel ``(x, y)``: that pixel shows the input at ``(x, y) - d``."""
    ramp = 1.0 / (1.0 + np.exp(-(x - split_x) / _RAMP_PX))
    horizontal = amplitude_px * np.sin(2 * math.pi * y / wavelength_px + phase) * ramp
    vertical = amplitude_px * np.cos(2 * math.pi * x / wavelength_px + phase) * ramp
    return horizontal, vertical


def wind_position(
    x: float,
    y: float,
    split_x: float,
    phase: float,
    amplitude_px: float = _AMPLITUDE_PX,
    wavelength_px: float = _WAVELENGTH_PX,
) -> tuple[float, float]:
    """Where input pixel ``(x, y)`` appears after the push with ``phase``.

    Solves ``p - d(p) = (x, y)`` by fixed-point iteration. The default field is a
    contraction, so this converges well below a hundredth of a pixel.
    """
    px, py = float(x), float(y)
    for _ in range(500):
        dx, dy = wind_displacement(
            np.array(px), np.array(py), split_x, phase, amplitude_px, wavelength_px
        )
        nx, ny = x + float(dx), y + float(dy)
        if abs(nx - px) < 1e-9 and abs(ny - py) < 1e-9:
            return nx, ny
        px, py = nx, ny
    raise ValueError(f"wind position did not converge at ({x}, {y})")


def _push(
    gray: np.ndarray,
    split_x: float,
    amplitude_px: float,
    wavelength_px: float,
    phase: float,
) -> np.ndarray:
    height = int(gray.shape[0])
    width = int(gray.shape[1])
    columns = np.tile(np.arange(width, dtype=np.float64), (height, 1))
    rows = np.tile(np.arange(height, dtype=np.float64).reshape(height, 1), (1, width))
    horizontal, vertical = wind_displacement(
        columns, rows, split_x, phase, amplitude_px, wavelength_px
    )
    sample_x = (columns - horizontal).astype(np.float32)
    sample_y = (rows - vertical).astype(np.float32)
    warped = cv2.remap(
        gray,
        sample_x,
        sample_y,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    return np.asarray(warped)


def _side_score(scores: list[LandmarkReliability]) -> SideScore:
    reliability = _median([score.reliability for score in scores])
    residual = _median([score.residual_px for score in scores if score.residual_px is not None])
    spread = _median(
        [score.neighborhood_px for score in scores if score.neighborhood_px is not None]
    )
    return SideScore(len(scores), reliability, residual, spread)


def _median(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2 == 1:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def _side(score: SideScore) -> str:
    def number(value: float | None) -> str:
        return "none" if value is None else f"{value:.3f}"

    return (
        f"n={score.count} reliability={number(score.reliability)} "
        f"residual={number(score.residual_px)} px spread={number(score.neighborhood_px)} px"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score still-camera wind made from one frame.")
    parser.add_argument("image", type=Path, help="One grayscale or color lawn frame")
    parser.add_argument("--out", type=Path, default=None, help="Where to write the three frames")
    args = parser.parse_args(argv)
    from channels.calibration import COLOR

    image = cv2.imread(str(args.image), cv2.IMREAD_GRAYSCALE)
    if image is None:
        print(f"could not read {args.image}", file=sys.stderr)
        return 1
    gray = np.asarray(image)
    result = score_still_wind(gray, COLOR.matrix())
    if args.out is not None:
        args.out.mkdir(parents=True, exist_ok=True)
        for index, frame in enumerate(wind_frames(gray, gray.shape[1] / 2)):
            cv2.imwrite(str(args.out / f"frame_{index}.png"), frame)
    print(result.text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
