"""Deterministic, disjoint perturbations for the mixed-wind experiment."""

# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from channels.rgbd.method.types import MatchPair
from channels.rgbd.reliability.corruption import Offset, apply_target_offsets, eligible_indexes

CLASSES = ("untouched", "coherent", "local", "scattered")


@dataclass(frozen=True)
class MixedWind:
    seed: int
    period_pairs: int
    margin_px: float
    coherent_roi: tuple[float, float, float, float]
    local_roi: tuple[float, float, float, float]
    coherent_fraction: float
    local_fraction: float
    scattered_fraction: float
    patch_max_px: float
    scattered_min_px: float
    scattered_max_px: float
    local_max_px: float | None = None

    def __post_init__(self) -> None:
        for left, top, right, bottom in (self.coherent_roi, self.local_roi):
            if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
                raise ValueError("patch ROIs must be nonempty and normalized")
        if self.coherent_roi[2] > self.local_roi[0]:
            raise ValueError("patch ROIs must be disjoint and ordered left to right")
        if self.seed < 0 or self.period_pairs < 2:
            raise ValueError("the seed and period must support a temporal sequence")
        if not 0 < self.patch_max_px <= self.margin_px:
            raise ValueError("the margin must contain the largest patch offset")
        if self.local_max_px is not None and not 0 < self.local_max_px <= self.margin_px:
            raise ValueError("the margin must contain the local displacement scale")
        if not 0 < self.scattered_min_px <= self.scattered_max_px <= self.margin_px:
            raise ValueError("the margin must contain the largest scattered offset")
        for fraction in (self.coherent_fraction, self.local_fraction, self.scattered_fraction):
            if not 0 <= fraction <= 1:
                raise ValueError("injection fractions must be in [0, 1]")


@dataclass(frozen=True)
class Injection:
    matches: tuple[MatchPair, ...]
    eligible: np.ndarray
    category: np.ndarray
    delta_px: np.ndarray


def target_points(matches: tuple[MatchPair, ...]) -> np.ndarray:
    return np.asarray([(p["x_b"], p["y_b"]) for p in matches], dtype=np.float64).reshape(-1, 2)


def _patch(
    points: np.ndarray,
    pool: np.ndarray,
    roi: tuple[float, float, float, float],
    budget: int,
) -> tuple[np.ndarray, np.ndarray]:
    low, high = np.asarray(roi, dtype=np.float64).reshape(2, 2)
    pixels = points[pool]
    inside = np.all((pixels >= low) & (pixels < high), axis=1)
    local = (pixels[inside] - (low + high) / 2) / ((high - low) / 2)
    candidates = pool[inside]
    order = np.lexsort((candidates, np.sum(local**2, axis=1)))[:budget]
    return candidates[order], local[order]


def inject(
    matches: tuple[MatchPair, ...],
    depth_mm: np.ndarray,
    width: int,
    height: int,
    pair_index: int,
    settings: MixedWind,
    *,
    mixed: bool,
) -> Injection:
    """Only copy target coordinates. Class 0 denotes zero realized displacement."""
    pool = np.asarray(
        eligible_indexes(matches, depth_mm, width, height, settings.margin_px), dtype=np.int64
    )
    eligible = np.zeros(len(matches), dtype=bool)
    eligible[pool] = True
    category = np.zeros(len(matches), dtype=np.uint8)
    delta = np.zeros((len(matches), 2), dtype=np.float64)
    if not mixed or not len(pool):
        return Injection(matches, eligible, category, delta)

    original = target_points(matches)
    points = original / (width, height)
    phase = math.tau * (pair_index + 0.5) / settings.period_pairs
    coherent, _ = _patch(
        points, pool, settings.coherent_roi, int(len(pool) * settings.coherent_fraction)
    )
    local, uv = _patch(points, pool, settings.local_roi, int(len(pool) * settings.local_fraction))
    delta[coherent] = settings.patch_max_px * math.sin(phase) * np.array([0.8, 0.6])
    u, v = uv.T
    shear = np.column_stack((v * math.cos(phase), u * math.sin(phase)))
    envelope = np.exp(-(u**2 + v**2))
    local_scale = settings.patch_max_px if settings.local_max_px is None else settings.local_max_px
    delta[local] = local_scale * envelope[:, None] * shear

    category[coherent] = 1
    category[local] = 2
    remaining = pool[category[pool] == 0]
    count = min(len(remaining), int(len(pool) * settings.scattered_fraction))
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([settings.seed, pair_index])))
    scattered = rng.choice(remaining, count, replace=False)
    angle = rng.uniform(0, math.tau, count)
    magnitude = rng.uniform(settings.scattered_min_px, settings.scattered_max_px, count)
    delta[scattered] = magnitude[:, None] * np.column_stack((np.cos(angle), np.sin(angle)))
    category[scattered] = 3
    active = np.flatnonzero(np.linalg.norm(delta, axis=1) > 1e-10)
    offsets = tuple(Offset(int(i), float(delta[i, 0]), float(delta[i, 1])) for i in active)
    altered = apply_target_offsets(matches, offsets, width, height, f"mixed pair {pair_index}")
    actual = target_points(altered) - original
    category[~np.any(actual != 0, axis=1)] = 0
    return Injection(altered, eligible, category, actual)
