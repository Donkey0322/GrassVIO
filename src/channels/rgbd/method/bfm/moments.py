"""Bessel–Fourier moments of one square patch.

Xiao, Ma, and Wang, Pattern Recognition 2010. On the unit disk,

    B_nm = 1 / (2 π a_n) ∫ f(r, θ) J_1(λ_n r) exp(-i m θ) r dr dθ

λ_n is the n-th positive zero of J_1, and a_n = J_2(λ_n)^2 / 2.
The cartesian pixel area replaces r dr dθ. A rotation by γ multiplies
B_nm by exp(-i m γ), so the magnitude |B_nm| does not change.
"""

from __future__ import annotations

import math
from typing import cast

import numpy as np
from scipy.special import jn_zeros, jv  # pyright: ignore[reportUnknownVariableType]

_Float1 = np.ndarray[tuple[int], np.dtype[np.float64]]
_Float2 = np.ndarray[tuple[int, int], np.dtype[np.float64]]
_Kernel = np.ndarray[tuple[int, int, int, int], np.dtype[np.complex128]]
_Magnitude = np.ndarray[tuple[int], np.dtype[np.float32]]

_KERNELS: dict[tuple[int, int], _Kernel] = {}


def magnitudes(patch: np.ndarray, order: int) -> _Magnitude:
    """Unit-length |B_nm| for radial index n = 1..order and repetition m = 0..order.

    The patch mean is removed first, so a uniform brightness change does not
    become part of the description. An all-zero vector means the patch was flat.
    """
    if patch.ndim != 2 or patch.shape[0] != patch.shape[1]:
        raise ValueError("BFM patch must be square")
    if order < 1:
        raise ValueError("order must be a positive integer")
    values = _zero_mean(patch)
    kernels = _kernels(values.shape[0], order)
    length = np.empty(order * (order + 1), dtype=np.float64)
    cursor = 0
    for radial in range(order):
        for repetition in range(order + 1):
            moment = np.einsum("ij,ij->", kernels[radial, repetition], values)
            length[cursor] = abs(complex(moment))
            cursor += 1
    scale = _norm(length)
    if scale == 0.0:
        return np.zeros(length.shape[0], dtype=np.float32)
    return (length / scale).astype(np.float32)


def _zero_mean(patch: np.ndarray) -> _Float2:
    size = patch.shape[0]
    values = np.empty((size, size), dtype=np.float64)
    total = 0.0
    for row in range(size):
        for col in range(size):
            sample = float(patch[row, col])
            values[row, col] = sample
            total += sample
    values -= total / (size * size)
    return values


def _norm(length: _Float1) -> float:
    total = 0.0
    for value in length:
        sample = float(value)
        total += sample * sample
    return math.sqrt(total)


def _kernels(size: int, order: int) -> _Kernel:
    found = _KERNELS.get((size, order))
    if found is None:
        found = _build_kernels(size, order)
        _KERNELS[(size, order)] = found
    return found


def _build_kernels(size: int, order: int) -> _Kernel:
    zeros = _zeros(order)
    radius, theta, pixel_area = _unit_disk(size)
    second = np.empty(order, dtype=np.float64)
    for index in range(order):
        second[index] = _bessel(2.0, float(zeros[index]))
    weight = pixel_area / (2.0 * math.pi * (0.5 * second * second))

    kernels = np.empty((order, order + 1, size, size), dtype=np.complex128)
    for index in range(order):
        radial = _j_on_disk(float(zeros[index]), radius) * float(weight[index])
        for repetition in range(order + 1):
            kernels[index, repetition] = radial * np.exp(-1j * repetition * theta)
    return kernels


def _zeros(count: int) -> _Float1:
    values: list[float] = []
    for item in jn_zeros(1, count):  # pyright: ignore[reportUnknownVariableType]
        values.append(float(cast(float, item)))
    return np.array(values, dtype=np.float64)


def _bessel(order: float, sample: float) -> float:
    return float(cast(float, jv(order, sample)))


def _j_on_disk(root: float, radius: _Float2) -> _Float2:
    height, width = radius.shape
    out = np.empty((height, width), dtype=np.float64)
    for row in range(height):
        for col in range(width):
            out[row, col] = _bessel(1.0, root * float(radius[row, col]))
    return out


def _unit_disk(size: int) -> tuple[_Float2, _Float2, float]:
    """Map pixel centers into the unit disk. The four corners sit on the circle."""
    step = math.sqrt(2.0) / size
    origin = 1.0 / math.sqrt(2.0)
    coord = np.empty(size, dtype=np.float64)
    for index in range(size):
        coord[index] = (index + 0.5) * step - origin
    y = np.empty((size, size), dtype=np.float64)
    x = np.empty((size, size), dtype=np.float64)
    for row in range(size):
        for col in range(size):
            y[row, col] = coord[row]
            x[row, col] = coord[col]
    # Adjacent pixels are sqrt(2)/size apart, so each one covers 2/size^2 of the disk.
    return np.sqrt(x * x + y * y), np.arctan2(y, x), step * step
