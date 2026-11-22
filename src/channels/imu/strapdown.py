"""Shared strapdown pieces: trapezoidal gyro attitude and rest-period detection.

Gyro attitude
-------------
The angular rate is piecewise linear between samples. On each segment
``[t_k, t_k+1]`` the increment is the trapezoid ``(omega_k + omega_k+1) / 2 * dt``
and increments are composed on SO(3), ``R_k+1 = R_k @ exp(increment)``.
Interval edges between samples use the linearly interpolated rate, so edge
segments are trapezoids too (no held sample).

Rest periods
------------
A rest period is a contiguous stretch where a sliding window of gyro samples
has a small spread and mean rate and the accelerometer spread is small. The
whole period is used for static initialisation instead of a fixed window.
"""

# Numpy reduction and interpolation overloads are partially unknown.
# pyright: reportUnknownMemberType=false

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# The spread test does not depend on the gyro bias: still windows on the D455f
# reach about 0.0045 rad/s RMS, slow handheld motion about 0.014 rad/s.
REST_GYRO_STD_RAD_S = 0.008
REST_GYRO_MEAN_RAD_S = 0.02
REST_ACCEL_STD_M_S2 = 0.1
REST_WINDOW_S = 0.2
REST_MIN_S = 0.3


def exp_so3(rotation_vector: np.ndarray) -> np.ndarray:
    """Rotation matrix of a rotation vector (Rodrigues)."""
    vector = np.asarray(rotation_vector, dtype=np.float64)
    angle = float(np.linalg.norm(vector))
    if angle < 1e-12:
        return np.eye(3)
    axis = vector / angle
    skew = np.array(
        [
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ]
    )
    return np.eye(3) + math.sin(angle) * skew + (1.0 - math.cos(angle)) * (skew @ skew)


def rate_at(stamps_ns: np.ndarray, omega: np.ndarray, times_ns: np.ndarray) -> np.ndarray:
    """Linearly interpolated angular rate at ``times_ns`` (held beyond the ends)."""
    stamps = np.asarray(stamps_ns, dtype=np.float64)
    times = np.asarray(times_ns, dtype=np.float64)
    return np.column_stack([np.interp(times, stamps, omega[:, axis]) for axis in range(3)])


@dataclass(frozen=True)
class AttitudeTrack:
    """Trapezoidal attitude over one interval.

    ``rotations[k]`` maps the body axes at ``times_ns[k]`` into the body axes at
    ``times_ns[0]``; ``rates[k]`` is the interpolated rate there.
    """

    times_ns: np.ndarray
    rotations: np.ndarray
    rates: np.ndarray

    @property
    def final(self) -> np.ndarray:
        return self.rotations[-1]

    def at(self, time_ns: float) -> np.ndarray:
        """Attitude at ``time_ns``, with a trapezoid over the partial segment."""
        index = int(np.searchsorted(self.times_ns, time_ns, side="right")) - 1
        index = max(0, min(index, len(self.times_ns) - 2))
        start = float(self.times_ns[index])
        end = float(self.times_ns[index + 1])
        fraction = 0.0 if end == start else (time_ns - start) / (end - start)
        rate = self.rates[index] + fraction * (self.rates[index + 1] - self.rates[index])
        increment = 0.5 * (self.rates[index] + rate) * ((time_ns - start) / 1e9)
        return self.rotations[index] @ exp_so3(increment)


def trapezoid_attitude(
    stamps_ns: np.ndarray,
    omega: np.ndarray,
    t0_ns: float,
    t1_ns: float,
) -> AttitudeTrack:
    """Trapezoidal attitude from ``t0`` to ``t1``; ``omega`` is already bias-corrected."""
    stamps = np.asarray(stamps_ns, dtype=np.float64)
    inside = stamps[(stamps > t0_ns) & (stamps < t1_ns)]
    times = np.concatenate([[float(t0_ns)], inside, [float(t1_ns)]])
    rates = rate_at(stamps, omega, times)
    rotations = np.empty((len(times), 3, 3))
    rotations[0] = np.eye(3)
    for k in range(len(times) - 1):
        increment = 0.5 * (rates[k] + rates[k + 1]) * ((times[k + 1] - times[k]) / 1e9)
        rotations[k + 1] = rotations[k] @ exp_so3(increment)
    return AttitudeTrack(times, rotations, rates)


def trapezoid_rotation(
    stamps_ns: np.ndarray,
    omega: np.ndarray,
    t_from_ns: float,
    t_to_ns: float,
) -> np.ndarray:
    """Body attitude at ``t_to`` in the body axes at ``t_from`` (either order)."""
    if t_to_ns < t_from_ns:
        return trapezoid_rotation(stamps_ns, omega, t_to_ns, t_from_ns).T
    return trapezoid_attitude(stamps_ns, omega, t_from_ns, t_to_ns).final


@dataclass(frozen=True)
class RestPeriod:
    start_ns: int
    end_ns: int

    @property
    def duration_s(self) -> float:
        return (self.end_ns - self.start_ns) / 1e9

    @property
    def middle_ns(self) -> float:
        return 0.5 * (self.start_ns + self.end_ns)


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    flags = np.concatenate([[False], np.asarray(mask, dtype=bool), [False]])
    edges = np.flatnonzero(np.diff(flags.astype(np.int8)))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2], strict=True)]


def _window_stats(
    centres_ns: np.ndarray,
    stamps_ns: np.ndarray,
    values: np.ndarray,
    half_ns: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-centre window mean, RMS per-axis std, and sample count."""
    cum = np.vstack([np.zeros(3), np.cumsum(values, axis=0)])
    cum2 = np.vstack([np.zeros(3), np.cumsum(values**2, axis=0)])
    left = np.searchsorted(stamps_ns, centres_ns - half_ns, side="left")
    right = np.searchsorted(stamps_ns, centres_ns + half_ns, side="right")
    count = right - left
    safe = np.maximum(count, 1).astype(np.float64)[:, None]
    mean = (cum[right] - cum[left]) / safe
    variance = np.maximum((cum2[right] - cum2[left]) / safe - mean**2, 0.0)
    return mean, np.sqrt(variance.mean(axis=1)), count


def rest_periods(
    gyro_ns: np.ndarray,
    gyro: np.ndarray,
    accel_ns: np.ndarray,
    accel: np.ndarray,
    window_s: float = REST_WINDOW_S,
    min_s: float = REST_MIN_S,
) -> list[RestPeriod]:
    """Contiguous rest periods of at least ``min_s`` seconds, in time order.

    Each accelerometer sample is tested on the centred ``window_s`` window: the
    accelerometer RMS per-axis std must be below ``REST_ACCEL_STD_M_S2`` and,
    where the window holds gyro samples, the gyro RMS std and mean rate must be
    below ``REST_GYRO_STD_RAD_S`` and ``REST_GYRO_MEAN_RAD_S``. Without gyro
    samples the accelerometer test alone decides.
    """
    a_ns = np.asarray(accel_ns, dtype=np.int64)
    if a_ns.size < 4:
        return []
    half = int(window_s * 1e9 / 2)
    _, a_std, a_count = _window_stats(a_ns, a_ns, np.asarray(accel, dtype=np.float64), half)
    still = (a_count >= 3) & (a_std < REST_ACCEL_STD_M_S2)
    g_ns = np.asarray(gyro_ns, dtype=np.int64)
    if g_ns.size >= 4:
        g_mean, g_std, g_count = _window_stats(
            a_ns, g_ns, np.asarray(gyro, dtype=np.float64).reshape(-1, 3), half
        )
        gyro_ok = (g_std < REST_GYRO_STD_RAD_S) & (
            np.linalg.norm(g_mean, axis=1) < REST_GYRO_MEAN_RAD_S
        )
        still &= (g_count < 5) | gyro_ok
    periods: list[RestPeriod] = []
    for start, end in _runs(still):
        period = RestPeriod(int(a_ns[start]), int(a_ns[end - 1]))
        if period.duration_s >= min_s:
            periods.append(period)
    return periods


def rest_at(
    periods: list[RestPeriod],
    time_ns: float,
    tolerance_s: float = 0.15,
    before_only: bool = False,
) -> RestPeriod | None:
    """The rest period at ``time_ns`` (within ``tolerance_s``), if any.

    The rest test uses a centred window, so a rest period that ends where the
    motion starts stops about half a window early; ``tolerance_s`` covers that.
    A period that starts before ``time_ns`` is preferred; ``before_only`` keeps
    only those (causal use).
    """
    tolerance = tolerance_s * 1e9
    near = [p for p in periods if p.start_ns - tolerance <= time_ns <= p.end_ns + tolerance]
    earlier = [p for p in near if p.start_ns <= time_ns]
    if earlier:
        return earlier[-1]
    if near and not before_only:
        return near[0]
    return None


def calibration_period(
    periods: list[RestPeriod],
    start_ns: float,
    before_only: bool = False,
) -> tuple[RestPeriod | None, bool]:
    """Rest period to initialise from, and whether the sequence starts at rest.

    The period at ``start_ns`` wins; otherwise the longest period (only those
    starting before ``start_ns`` when ``before_only``).
    """
    at_start = rest_at(periods, start_ns, before_only=before_only)
    if at_start is not None:
        return at_start, True
    pool = [p for p in periods if p.start_ns <= start_ns] if before_only else periods
    if pool:
        return max(pool, key=lambda period: period.duration_s), False
    return None, False
