"""Detect IMU drift against the SIFT RGB-D trajectory, and screen the raw IMU.

Trajectory mode (default)
-------------------------
The IMU is dead-reckoned from the first frame where a SIFT RGB-D pose and IMU
coverage both exist. Nothing is fitted to the visual sequence, so the
IMU-vs-visual divergence is preserved:

* gyro bias, gravity, and the accelerometer offset along gravity come from the
  quietest one-second window; gravity is rotated from that window into the
  start frame with the bias-corrected gyro (before or after the start), so a
  quiet window away from the start does not tilt gravity;
* the initial velocity is the least-squares slope of the first visual camera
  centres over ``--v0-window-s`` (along the motion), moved to the IMU origin.

Unaided strapdown error always grows, so a fixed distance only says how long
dead-reckoning stays usable; that is reported as the *horizon*
(``--horizon-m``). Drift *onset* is a statistically significant departure
from what the sensors' own stochastic errors explain. With gravity measured
at ``q`` (quiet-window centre, seconds from the start), the per-axis 1-sigma
position envelope is::

    sigma^2(t) = (sigma_v0 t)^2                       initial-velocity estimate
               + N_a^2 t^3 / 3                        accelerometer white noise (VRW)
               + (sigma_ba t^2 / 2)^2                 accelerometer offset / tilt estimate
               + (g sigma_bg (t^3/6 - q t^2/2))^2     gyro bias error, tilt zero at q
               + Var[g int_0^t (t-s)(W(s)-W(q)) ds]   gyro white noise (ARW), numerically
               + sigma_vis^2 n                        visual chain random walk, n steps

``N_a``, ``N_g`` and the bias-estimate sigmas come from this recording's quiet
window when it is still (gyro spread below ``QUIET_GYRO_STD_RAD_S``). Otherwise
``--bias-from`` borrows the gyro bias and densities from still recordings of the
same session (their bias spread joins ``sigma_bg``); without it the BMI055
datasheet densities are used and the gyro bias is assumed zero, so the envelope
is only a lower bound. ``sigma_v0`` is the regression standard error and
``sigma_vis`` a robust estimate of the visual step noise.
With an isotropic per-axis sigma, ``|e|/sigma`` follows a chi distribution with
three degrees of freedom, so the threshold is
``max(--floor-m, sigma * sqrt(chi2_3^-1(--confidence)))``. Onset is the first
frame above that threshold for ``--min-confirm-frames`` consecutive frames.

Diagnostics written beside the onset:

* growth fit: ``e(t) = v t + a t^2/2 + j t^3/6`` per axis gives the constant
  velocity, acceleration, and gyro-bias (``|j|/g``) errors that explain the
  drift, plus the log-log growth exponent;
* attitude ablation: the same specific force is integrated at frame rate once
  with the gyro attitude and once with the visual attitude, each with gravity
  calibrated against its own attitude at the quiet window. The error removed
  by the visual attitude is gravity leaking through gyro attitude error; the
  tilt error (the part of the attitude error that moves gravity) is per frame.

Raw mode (``--mode raw``)
-------------------------
Bias is only observable while the rig is still, so bias shifts are tested
between consecutive static intervals. Gyro bias is compared per axis; the
accelerometer through its magnitude, because its per-axis values change with
orientation. Each comparison is a z-test on 0.1 s block means (which absorbs
sample correlation) plus a physical minimum step. Spikes are residuals from a
7-sample median; a single-sample excursion with no counterpart in the other
IMU stream is a ``glitch``, anything wider or coincident is a ``motion_impulse``.
"""

# Numpy, SciPy, Matplotlib, and CSV row overloads are only partially known.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false, reportArgumentType=false
# pyright: reportMissingImports=false, reportMissingTypeStubs=false

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import chi2

from channels.calibration import COLOR_TO_IMU, motion_imu_to_color
from channels.geometry import rotation_angle_deg
from channels.imu.alignment.fit import QUIET_WINDOW_NS, quietest_window, reintegrate
from channels.imu.io import load_imu_csv
from channels.imu.strapdown import calibration_period, rest_periods, trapezoid_rotation
from channels.rgbd.method.errors import FeatureError
from channels.rgbd.trajectory.odometry import read_frames
from extract.frames import Frame
from extract.recording import REPO, ensure_extract, extract_ids
from scripts.analysis.trajectory_world import source_frame
from scripts.analysis.visual_inertial.align import (
    AlignmentTable,
    ChainedPose,
    RelativeStep,
    chain_poses,
    ensure_alignment,
)

CSV_FIELDS = (
    "timestamp_ns",
    "t_s",
    "frame",
    "imu_x_m",
    "imu_y_m",
    "imu_z_m",
    "rgbd_x_m",
    "rgbd_y_m",
    "rgbd_z_m",
    "position_error_m",
    "sigma_m",
    "threshold_m",
    "z_score",
    "exceeds_threshold",
    "drift_status",
    "error_x_m",
    "error_y_m",
    "error_z_m",
    "imu_rot_x_deg",
    "imu_rot_y_deg",
    "imu_rot_z_deg",
    "rgbd_rot_x_deg",
    "rgbd_rot_y_deg",
    "rgbd_rot_z_deg",
    "rotation_error_deg",
    "rotation_error_x_deg",
    "rotation_error_y_deg",
    "rotation_error_z_deg",
    "tilt_error_deg",
    "error_gyro_attitude_frame_rate_m",
    "error_visual_attitude_frame_rate_m",
    "chain_direct_step",
    "chain_direct_error_px",
)

RAW_CSV_FIELDS = (
    "timestamp_ns",
    "t_s",
    "stream",
    "axis",
    "anomaly_type",
    "value",
    "reference",
    "residual",
    "z_score",
    "threshold",
    "bracket_start_t_s",
    "bracket_end_t_s",
    "isolated",
    "coincident",
)

LEGEND = (
    "Unfitted IMU strapdown vs SIFT RGB-D. Gyro bias, gravity, and accelerometer offset "
    "from the quietest one-second window (gravity rotated to the start frame); initial "
    "velocity from a least-squares fit of the first visual camera centres. Onset is the "
    "first sustained exceedance of the noise-model envelope; horizon is the first "
    "sustained exceedance of a fixed distance."
)

GRAVITY_MAGNITUDE = 9.80665
# Raw-mode per-sample stillness.
STATIC_GYRO_RAD_S = 0.05
STATIC_ACCEL_TOL_M_S2 = 0.3
ARW_GRID_POINTS = 240
# A 0.2 s rest test passes slow handheld motion over short stretches (0.3 s on
# 20261106_085301), so drift initialisation needs a longer rest period.
MIN_REST_S = 1.0
ABLATION_MAX_INTEGRATOR_GAP = 0.25
# Below this the tilt disagreement is within visual rotation noise.
ABLATION_MIN_TILT_DEG = 0.5
# Bosch BMI055 (the D455 IMU) datasheet noise densities.
DATASHEET_ACCEL_DENSITY = 150e-6 * GRAVITY_MAGNITUDE  # m/s^2/sqrt(Hz)
DATASHEET_GYRO_DENSITY = math.radians(0.014)  # rad/s/sqrt(Hz)
SPIKE_FLOOR = {"gyro": 0.1, "accel": 0.2}
SPIKE_MEDIAN_SAMPLES = 7
ISOLATION_RATIO = 0.25
GROWTH_TERMS = (
    (1.0, "initial-velocity error"),
    (1.5, "accelerometer white noise"),
    (2.0, "constant acceleration error (offset or gravity leaked by tilt)"),
    (2.5, "gyro white noise leaking gravity"),
    (3.0, "gyro bias leaking gravity"),
)


@dataclass(frozen=True)
class DriftArgs:
    dataset: Path
    out: Path
    confidence: float
    min_confirm_frames: int
    floor_m: float
    horizon_m: float
    v0_window_s: float
    reference: BiasReference | None = None
    gravity_carry: str = "gyro"
    min_rest_s: float = MIN_REST_S


@dataclass(frozen=True)
class RawArgs:
    dataset: Path
    out: Path
    min_static_s: float
    block_s: float
    shift_z: float
    gyro_jump_rad_s: float
    accel_jump_m_s2: float
    spike_sigma: float
    coincidence_ms: float


@dataclass(frozen=True)
class ImuStreams:
    gyro_ns: np.ndarray
    gyro: np.ndarray
    accel_ns: np.ndarray
    accel: np.ndarray


@dataclass(frozen=True)
class QuietWindow:
    start_ns: float
    end_ns: float
    gyro_mean_norm: float
    gyro_sigma: np.ndarray
    accel_sigma: np.ndarray
    mean_force: np.ndarray
    gyro_rate_hz: float
    accel_rate_hz: float
    n_gyro: int
    n_accel: int
    static: bool
    at_rest: bool = False

    @property
    def duration_s(self) -> float:
        return (self.end_ns - self.start_ns) / 1e9


@dataclass(frozen=True)
class BiasReference:
    """Gyro bias and noise densities borrowed from still recordings of the same session."""

    gyro_bias: np.ndarray
    gyro_bias_spread: float
    accel_density: float
    gyro_density: float
    recordings: tuple[str, ...]


@dataclass(frozen=True)
class InitialState:
    gravity: np.ndarray
    gravity_quiet: np.ndarray
    quiet_mid_ns: float
    accel_bias: np.ndarray
    gyro_bias: np.ndarray
    gyro_bias_source: str
    velocity_imu: np.ndarray
    velocity_color: np.ndarray
    velocity_sigma: float
    velocity_frames: int
    gravity_rotation_deg: float
    at_rest: bool = False
    gravity_carry: str = "gyro"
    # Mean visual acceleration removed from a non-still quiet window (body frame).
    window_motion: np.ndarray | None = None
    window_motion_sigma: float = math.nan


@dataclass(frozen=True)
class NoiseModel:
    """Per-axis stochastic position error of the unaided strapdown.

    ``calibration_t_s`` is when gravity was measured (quiet-window centre, in
    seconds from the start). Gyro errors tilt gravity relative to that instant,
    so the gyro terms vanish there rather than at the start.
    """

    accel_density: float
    gyro_density: float
    accel_offset_sigma: float
    gyro_bias_sigma: float
    velocity_sigma: float
    visual_step_sigma: float
    calibration_t_s: float
    source: str

    def sigma(self, t_s: np.ndarray, steps: np.ndarray) -> np.ndarray:
        """Per-axis 1-sigma position error after ``t_s`` seconds and ``steps`` frames."""
        t = np.asarray(t_s, dtype=np.float64)
        n = np.asarray(steps, dtype=np.float64)
        g = GRAVITY_MAGNITUDE
        q = self.calibration_t_s
        variance = (
            (self.velocity_sigma * t) ** 2
            + self.accel_density**2 * t**3 / 3.0
            + (0.5 * self.accel_offset_sigma * t**2) ** 2
            # Constant gyro-bias error b: tilt b (s - q), position g b (t^3/6 - q t^2/2).
            + (g * self.gyro_bias_sigma * (t**3 / 6.0 - q * t**2 / 2.0)) ** 2
            + self.arw_variance(t)
            + self.visual_step_sigma**2 * n
        )
        return np.sqrt(variance)

    def arw_variance(self, t_s: np.ndarray) -> np.ndarray:
        """Position variance from gyro white noise, tilt anchored at the calibration time.

        The tilt is ``W(s) - W(q)`` for a Brownian ``W`` of intensity ``N_g^2`` and
        the position is ``g * integral_0^t (t - s) tilt(s) ds``; the double
        integral of the covariance is evaluated on a uniform grid.
        """
        t = np.asarray(t_s, dtype=np.float64)
        horizon = float(t.max()) if t.size else 0.0
        if horizon <= 0 or self.gyro_density == 0:
            return np.zeros_like(t)
        step = horizon / ARW_GRID_POINTS
        grid = (np.arange(ARW_GRID_POINTS) + 0.5) * step
        # Shift so every time is >= 0 for the one-sided Brownian covariance.
        shift = -min(0.0, self.calibration_t_s)
        s = grid + shift
        q = self.calibration_t_s + shift
        covariance = (
            np.minimum.outer(s, s) - np.minimum(s, q)[:, None] - np.minimum(s, q)[None, :] + q
        ) * self.gyro_density**2
        ends = (np.arange(ARW_GRID_POINTS) + 1) * step
        weights = GRAVITY_MAGNITUDE * np.clip(ends[:, None] - grid[None, :], 0.0, None) * step
        variance = np.einsum("ij,jk,ik->i", weights, covariance, weights)
        return np.interp(t, np.concatenate([[0.0], ends]), np.concatenate([[0.0], variance]))


@dataclass(frozen=True)
class DriftChains:
    """Unfitted IMU poses and SIFT RGB-D poses over the same frames."""

    start_ns: int
    streams: ImuStreams
    quiet: QuietWindow
    state: InitialState
    imu_chain: list[ChainedPose]
    visual_chain: list[ChainedPose]
    reference: BiasReference | None = None


# --------------------------------------------------------------------------- shared


def load_streams(dataset: Path) -> ImuStreams:
    gyro = load_imu_csv(dataset / "gyro.csv", "gyro")
    accel = load_imu_csv(dataset / "accel.csv", "accel")
    return ImuStreams(
        np.asarray([row["timestamp_ns"] for row in gyro], dtype=np.int64),
        np.asarray([row["angular_velocity"] for row in gyro], dtype=np.float64).reshape(-1, 3),
        np.asarray([row["timestamp_ns"] for row in accel], dtype=np.int64),
        np.asarray([row["linear_acceleration"] for row in accel], dtype=np.float64).reshape(-1, 3),
    )


def _sample_rate_hz(stamps_ns: np.ndarray) -> float:
    deltas = np.diff(np.asarray(stamps_ns, dtype=np.float64))
    deltas = deltas[deltas > 0]
    if deltas.size == 0:
        return 0.0
    return 1e9 / float(np.median(deltas))


def _robust_sigma(values: np.ndarray) -> float:
    data = np.asarray(values, dtype=np.float64).ravel()
    if data.size == 0:
        return 0.0
    return float(1.4826 * np.median(np.abs(data - np.median(data))))


def gyro_rotation(
    stamps_ns: np.ndarray,
    omega: np.ndarray,
    t_from_ns: float,
    t_to_ns: float,
) -> np.ndarray:
    """Body attitude at ``t_to`` in the body frame at ``t_from`` (trapezoid on SO(3)).

    A vector ``v`` in the body frame at ``t_to`` is ``R @ v`` in the body frame
    at ``t_from``. Reversed times return the transpose.
    """
    return trapezoid_rotation(stamps_ns, omega, t_from_ns, t_to_ns)


# --------------------------------------------------------------------------- trajectory


def _coverage(streams: ImuStreams, t0_ns: int, t1_ns: int) -> bool:
    return (
        streams.gyro_ns.size >= 2
        and streams.accel_ns.size >= 2
        and int(streams.gyro_ns[0]) <= t0_ns
        and int(streams.gyro_ns[-1]) >= t1_ns
        and int(streams.accel_ns[0]) <= t0_ns
        and int(streams.accel_ns[-1]) >= t1_ns
    )


def first_common_start(
    table: AlignmentTable,
    frames: list[Frame],
    streams: ImuStreams,
) -> int | None:
    """First pair index with a SIFT RGB-D pose and full IMU coverage."""
    for index, pair in enumerate(table.pairs):
        visual_ok = pair.visual_rotation is not None and pair.visual_translation is not None
        if visual_ok and _coverage(
            streams,
            frames[index].global_timestamp_ns,
            frames[index + 1].global_timestamp_ns,
        ):
            return index
    return None


def quiet_window(
    streams: ImuStreams,
    start_ns: float | None = None,
    min_rest_s: float = MIN_REST_S,
) -> QuietWindow:
    """Statistics of the static-initialisation window.

    The window is the whole rest period (``strapdown.rest_periods``) at
    ``start_ns``, else the longest rest period, else the quietest one-second
    gyro window. ``static`` is true only for a rest period, and ``at_rest`` only
    when that period contains ``start_ns``.
    """
    gyro_ns = streams.gyro_ns.astype(np.float64)
    accel_ns = streams.accel_ns.astype(np.float64)
    periods = rest_periods(
        streams.gyro_ns, streams.gyro, streams.accel_ns, streams.accel, min_s=min_rest_s
    )
    anchor = float(streams.gyro_ns[0]) if start_ns is None else float(start_ns)
    period, at_rest = calibration_period(periods, anchor)
    if period is not None:
        start, end = float(period.start_ns), float(period.end_ns)
    else:
        start, _ = quietest_window(gyro_ns, streams.gyro)
        end = start + QUIET_WINDOW_NS
        at_rest = False
    g_mask = (gyro_ns >= start) & (gyro_ns <= end)
    a_mask = (accel_ns >= start) & (accel_ns <= end)
    gyro_sigma = streams.gyro[g_mask].std(axis=0, ddof=1)
    accel_sigma = streams.accel[a_mask].std(axis=0, ddof=1)
    mean_norm = float(np.linalg.norm(streams.gyro[g_mask], axis=1).mean())
    return QuietWindow(
        start_ns=start,
        end_ns=end,
        gyro_mean_norm=mean_norm,
        gyro_sigma=gyro_sigma,
        accel_sigma=accel_sigma,
        mean_force=streams.accel[a_mask].mean(axis=0),
        gyro_rate_hz=_sample_rate_hz(streams.gyro_ns[g_mask]),
        accel_rate_hz=_sample_rate_hz(streams.accel_ns[a_mask]),
        n_gyro=int(g_mask.sum()),
        n_accel=int(a_mask.sum()),
        static=period is not None,
        at_rest=at_rest,
    )


def visual_velocity(
    times_s: np.ndarray,
    centers: np.ndarray,
    window_s: float,
) -> tuple[np.ndarray, float, int]:
    """Least-squares camera-centre velocity over the first ``window_s`` seconds.

    Returns ``(velocity, per-axis RMS standard error, frames used)``. At least
    three frames are used when available; two frames give a finite difference
    with ``nan`` standard error.
    """
    count = int(np.searchsorted(times_s, window_s, side="right"))
    count = max(min(3, len(times_s)), count)
    slope, standard_error = _regression_velocity(times_s[:count], centers[:count])
    return slope, standard_error, count


def _regression_velocity(times_s: np.ndarray, centers: np.ndarray) -> tuple[np.ndarray, float]:
    """Least-squares slope of ``centers`` against time, and its per-axis RMS standard error."""
    t = np.asarray(times_s, dtype=np.float64)
    x = np.asarray(centers, dtype=np.float64)
    count = len(t)
    if count < 2:
        return np.zeros(3), math.nan
    if count == 2:
        return (x[1] - x[0]) / (t[1] - t[0]), math.nan
    t_mean = float(t.mean())
    sxx = float(((t - t_mean) ** 2).sum())
    slope = ((t - t_mean)[:, None] * (x - x.mean(axis=0))).sum(axis=0) / sxx
    intercept = x.mean(axis=0) - slope * t_mean
    residual = x - (intercept + slope[None, :] * t[:, None])
    standard_error = np.sqrt((residual**2).sum(axis=0) / (count - 2) / sxx)
    return slope, float(np.sqrt(np.mean(standard_error**2)))


def window_motion_acceleration(
    visual: list[ChainedPose],
    quiet: QuietWindow,
    half_width_s: float = 0.1,
) -> tuple[np.ndarray, float] | None:
    """Mean visual acceleration over the quiet window, in the window's IMU body frame.

    ``(v_end - v_start) / T`` from regression velocities at the window edges,
    rotated into the body frame with the visual attitude at the window centre.
    Returns ``(acceleration, per-axis 1-sigma)`` or ``None`` when the visual
    chain does not cover the window.
    """
    stamps = np.asarray([pose.timestamp_ns for pose in visual], dtype=np.float64)
    if stamps.size < 6 or quiet.start_ns < stamps[0] or quiet.end_ns > stamps[-1]:
        return None
    times = (stamps - stamps[0]) / 1e9
    centers = np.asarray([pose.center_m for pose in visual], dtype=np.float64)
    width_ns = half_width_s * 1e9
    edges: list[tuple[np.ndarray, float]] = []
    for edge in (quiet.start_ns, quiet.end_ns):
        mask = np.abs(stamps - edge) <= width_ns
        if mask.sum() < 3:
            return None
        edges.append(_regression_velocity(times[mask], centers[mask]))
    duration = (quiet.end_ns - quiet.start_ns) / 1e9
    acceleration_color = (edges[1][0] - edges[0][0]) / duration
    sigma = math.hypot(edges[0][1], edges[1][1]) / duration
    middle = visual[int(np.argmin(np.abs(stamps - 0.5 * (quiet.start_ns + quiet.end_ns))))]
    acceleration_body = body_to_start(middle).T @ (COLOR_TO_IMU[:3, :3] @ acceleration_color)
    return acceleration_body, sigma


def visual_step_sigma(centers: np.ndarray) -> float:
    """Robust per-axis visual step noise from second differences of the centres.

    For a chain whose steps carry independent noise ``s``, the second difference
    is ``s_k - s_(k-1)`` plus true acceleration times ``dt^2``, so its robust
    spread divided by ``sqrt(2)`` bounds the step noise from above.
    """
    if len(centers) < 3:
        return 0.0
    second = centers[2:] - 2.0 * centers[1:-1] + centers[:-2]
    return _robust_sigma(second) / math.sqrt(2.0)


def bias_reference(datasets: list[Path]) -> BiasReference | None:
    """Gyro bias and noise densities from the still quiet windows of ``datasets``.

    Recordings whose quiet window is not still are skipped. The bias spread is
    the per-axis RMS sample standard deviation across the accepted recordings,
    i.e. the session repeatability of the bias.
    """
    biases: list[np.ndarray] = []
    accel_densities: list[float] = []
    gyro_densities: list[float] = []
    names: list[str] = []
    for dataset in datasets:
        streams = load_streams(dataset)
        quiet = quiet_window(streams)
        if not quiet.static:
            print(f"bias reference {dataset.name} skipped: quiet window is not still")
            continue
        gyro_ns = streams.gyro_ns.astype(np.float64)
        mask = (gyro_ns >= quiet.start_ns) & (gyro_ns < quiet.end_ns)
        biases.append(streams.gyro[mask].mean(axis=0))
        accel_densities.append(
            float(np.sqrt(np.mean(quiet.accel_sigma**2))) / math.sqrt(quiet.accel_rate_hz)
        )
        gyro_densities.append(
            float(np.sqrt(np.mean(quiet.gyro_sigma**2))) / math.sqrt(quiet.gyro_rate_hz)
        )
        names.append(dataset.name)
    if not biases:
        return None
    stacked = np.asarray(biases)
    spread = float(np.sqrt(np.mean(stacked.std(axis=0, ddof=1) ** 2))) if len(biases) > 1 else 0.0
    return BiasReference(
        gyro_bias=stacked.mean(axis=0),
        gyro_bias_spread=spread,
        accel_density=float(np.median(accel_densities)),
        gyro_density=float(np.median(gyro_densities)),
        recordings=tuple(names),
    )


def initial_state(
    streams: ImuStreams,
    quiet: QuietWindow,
    start_ns: int,
    visual: list[ChainedPose],
    v0_window_s: float,
    reference: BiasReference | None = None,
    gravity_carry: str = "gyro",
) -> InitialState:
    """Static initialisation from the rest period, RGB-D pose when not at rest.

    * Starting at rest: gravity, gyro bias, and accelerometer offset come from
      the whole rest period, whose body axes are the start axes, and the
      initial velocity is zero.
    * Not starting at rest: the initial velocity is the RGB-D camera-centre
      velocity, and gravity measured in the rest period is carried to the start
      with the gyro (``gravity_carry="gyro"``) or the RGB-D attitude (``"rgbd"``).
    """
    gyro_ns = streams.gyro_ns.astype(np.float64)
    if quiet.static:
        gyro_bias = streams.gyro[(gyro_ns >= quiet.start_ns) & (gyro_ns <= quiet.end_ns)].mean(
            axis=0
        )
        bias_source = f"this recording's rest period ({quiet.duration_s:.2f} s)"
    elif reference is not None:
        gyro_bias = reference.gyro_bias.copy()
        bias_source = "borrowed from " + ", ".join(reference.recordings)
    else:
        gyro_bias = np.zeros(3)
        bias_source = "unknown (no still window, no --bias-from): assumed zero"
    # Specific force is f = a - g. A still window has a = 0; otherwise the mean
    # visual acceleration over the window is removed before reading gravity.
    mean_force = quiet.mean_force
    motion: tuple[np.ndarray, float] | None = None
    if not quiet.static:
        motion = window_motion_acceleration(visual, quiet)
        if motion is not None:
            mean_force = mean_force - motion[0]
    norm = float(np.linalg.norm(mean_force))
    gravity_quiet = (
        np.array([0.0, 0.0, -GRAVITY_MAGNITUDE])
        if norm < 1e-6
        else -mean_force / norm * GRAVITY_MAGNITUDE
    )
    accel_bias = mean_force + gravity_quiet
    quiet_mid = 0.5 * (quiet.start_ns + quiet.end_ns)
    omega = streams.gyro - gyro_bias
    if quiet.at_rest:
        # At rest through the start: the rest body axes are the start axes.
        start_from_quiet = np.eye(3)
        carry = "none (starts at rest)"
    elif gravity_carry == "rgbd":
        # RGB-D attitude at the frame nearest the rest window; the gyro covers
        # only the remaining fraction of a frame (or a gap beyond the chain).
        stamps = np.asarray([pose.timestamp_ns for pose in visual], dtype=np.float64)
        nearest = int(np.argmin(np.abs(stamps - quiet_mid)))
        frame_from_quiet = gyro_rotation(gyro_ns, omega, float(stamps[nearest]), quiet_mid)
        start_from_quiet = body_to_start(visual[nearest]) @ frame_from_quiet
        carry = "rgbd"
    else:
        start_from_quiet = gyro_rotation(gyro_ns, omega, start_ns, quiet_mid)
        carry = "gyro"
    gravity = start_from_quiet @ gravity_quiet

    times = np.asarray([(pose.timestamp_ns - start_ns) / 1e9 for pose in visual])
    centers = np.asarray([pose.center_m for pose in visual], dtype=np.float64)
    if quiet.at_rest:
        velocity_color, velocity_sigma, used = np.zeros(3), 0.0, 0
        velocity_imu = np.zeros(3)
    else:
        velocity_color, velocity_sigma, used = visual_velocity(times, centers, v0_window_s)
        rotation_c2i = COLOR_TO_IMU[:3, :3]
        lever = COLOR_TO_IMU[:3, 3]
        window_end = start_ns + v0_window_s * 1e9
        omega_mask = (gyro_ns >= start_ns) & (gyro_ns <= window_end)
        omega0 = omega[omega_mask].mean(axis=0) if omega_mask.any() else np.zeros(3)
        # The camera centre moves with the IMU origin plus omega x lever arm.
        velocity_imu = rotation_c2i @ velocity_color - np.cross(omega0, lever)
    return InitialState(
        gravity=gravity,
        gravity_quiet=gravity_quiet,
        quiet_mid_ns=quiet_mid,
        accel_bias=accel_bias,
        gyro_bias=gyro_bias,
        gyro_bias_source=bias_source,
        velocity_imu=velocity_imu,
        velocity_color=velocity_color,
        velocity_sigma=velocity_sigma,
        velocity_frames=used,
        gravity_rotation_deg=rotation_angle_deg(start_from_quiet),
        at_rest=quiet.at_rest,
        gravity_carry=carry,
        window_motion=None if motion is None else motion[0],
        window_motion_sigma=math.nan if motion is None else motion[1],
    )


def noise_model(
    quiet: QuietWindow,
    state: InitialState,
    step_sigma: float,
    frame_dt_s: float,
    start_ns: int,
    reference: BiasReference | None = None,
) -> NoiseModel:
    window_s = max(quiet.duration_s, 1e-3)
    notes: list[str] = []
    if quiet.static and quiet.n_accel > 1 and quiet.n_gyro > 1:
        accel_rms = float(np.sqrt(np.mean(quiet.accel_sigma**2)))
        gyro_rms = float(np.sqrt(np.mean(quiet.gyro_sigma**2)))
        accel_density = accel_rms / math.sqrt(max(quiet.accel_rate_hz, 1e-9))
        gyro_density = gyro_rms / math.sqrt(max(quiet.gyro_rate_hz, 1e-9))
        # Averaging white noise of density N for T seconds leaves N / sqrt(T).
        gyro_bias_sigma = gyro_density / math.sqrt(window_s)
        notes.append("densities and bias measured in this recording's still quiet window")
    elif reference is not None:
        accel_density = reference.accel_density
        gyro_density = reference.gyro_density
        gyro_bias_sigma = math.hypot(gyro_density / math.sqrt(window_s), reference.gyro_bias_spread)
        notes.append("densities and gyro bias borrowed from " + ", ".join(reference.recordings))
    else:
        accel_density = DATASHEET_ACCEL_DENSITY
        gyro_density = DATASHEET_GYRO_DENSITY
        gyro_bias_sigma = gyro_density / math.sqrt(window_s)
        notes.append(
            "BMI055 datasheet densities; no still window and no --bias-from, so the gyro "
            "bias is unmodelled and the envelope is a lower bound"
        )
    accel_offset_sigma = accel_density / math.sqrt(window_s)
    if not quiet.static:
        if math.isfinite(state.window_motion_sigma):
            accel_offset_sigma = math.hypot(accel_offset_sigma, state.window_motion_sigma)
            notes.append("visual mean acceleration removed from the moving quiet window")
        else:
            # The mean motion acceleration of the window is bounded by its spread.
            accel_offset_sigma = max(
                accel_offset_sigma, float(np.sqrt(np.mean(quiet.accel_sigma**2)))
            )
            notes.append(
                "moving quiet window outside the visual chain; its accelerometer spread "
                "bounds the gravity error"
            )
    velocity_sigma = state.velocity_sigma
    if not math.isfinite(velocity_sigma):
        velocity_sigma = math.sqrt(2.0) * step_sigma / max(frame_dt_s, 1e-6)
    source = "; ".join(notes)
    return NoiseModel(
        accel_density=accel_density,
        gyro_density=gyro_density,
        accel_offset_sigma=accel_offset_sigma,
        gyro_bias_sigma=gyro_bias_sigma,
        velocity_sigma=velocity_sigma,
        visual_step_sigma=step_sigma,
        # Gravity carried by RGB-D is referred to the start, so gyro errors grow
        # from there; otherwise from the rest window where gravity was measured.
        calibration_t_s=(
            0.0 if state.gravity_carry == "rgbd" else (state.quiet_mid_ns - start_ns) / 1e9
        ),
        source=source,
    )


def detect_onset(
    errors: np.ndarray,
    thresholds: np.ndarray | float,
    min_confirm_frames: int,
) -> int | None:
    """First index where ``errors > thresholds`` holds for ``min_confirm_frames`` frames."""
    values = np.asarray(errors, dtype=np.float64)
    limit = np.broadcast_to(np.asarray(thresholds, dtype=np.float64), values.shape)
    confirm = max(1, int(min_confirm_frames))
    run = 0
    for index, flag in enumerate(values > limit):
        run = run + 1 if flag else 0
        if run >= confirm:
            return index - confirm + 1
    return None


def growth_fit(t_s: np.ndarray, error_vectors: np.ndarray) -> dict[str, float]:
    """Fit ``e(t) = v t + a t^2/2 + j t^3/6`` per axis (``e(0) = 0``)."""
    t = np.asarray(t_s, dtype=np.float64)
    if len(t) < 3:
        return {}
    design = np.column_stack([t, t**2 / 2.0, t**3 / 6.0])
    coefficients, *_ = np.linalg.lstsq(design, error_vectors, rcond=None)
    residual = error_vectors - design @ coefficients
    jerk = float(np.linalg.norm(coefficients[2]))
    return {
        "velocity_error_m_s": float(np.linalg.norm(coefficients[0])),
        "acceleration_error_m_s2": float(np.linalg.norm(coefficients[1])),
        "jerk_m_s3": jerk,
        "implied_gyro_bias_deg_s": math.degrees(jerk / GRAVITY_MAGNITUDE),
        "fit_rms_m": float(np.sqrt(np.mean(np.sum(residual**2, axis=1)))),
    }


def growth_exponent(t_s: np.ndarray, errors: np.ndarray, floor_m: float) -> float | None:
    """Log-log slope of error against time over samples above ``floor_m``."""
    t = np.asarray(t_s, dtype=np.float64)
    e = np.asarray(errors, dtype=np.float64)
    mask = (t > 0) & (e > floor_m)
    if mask.sum() < 3:
        return None
    return float(np.polyfit(np.log(t[mask]), np.log(e[mask]), 1)[0])


def interpret_exponent(exponent: float | None) -> str:
    if exponent is None:
        return "too few samples above the floor"
    power, label = min(GROWTH_TERMS, key=lambda term: abs(term[0] - exponent))
    return f"closest single term: t^{power:g} ({label})"


def body_to_start(pose: ChainedPose) -> np.ndarray:
    """IMU attitude at ``pose`` in the start IMU frame, from a color-frame pose."""
    rotation_c2i = COLOR_TO_IMU[:3, :3]
    return rotation_c2i @ pose.rotation.T @ rotation_c2i.T


def interval_forces(
    accel_ns: np.ndarray,
    force: np.ndarray,
    stamps_ns: np.ndarray,
) -> np.ndarray:
    """Mean specific force over each ``[stamps[k], stamps[k+1])`` interval."""
    times = np.asarray(accel_ns, dtype=np.float64)
    stamps = np.asarray(stamps_ns, dtype=np.float64)
    cumulative = np.vstack([np.zeros(3), np.cumsum(force, axis=0)])
    left = np.searchsorted(times, stamps[:-1], side="left")
    right = np.searchsorted(times, stamps[1:], side="left")
    counts = (right - left).astype(np.float64)
    sums = cumulative[right] - cumulative[left]
    midpoints = 0.5 * (stamps[:-1] + stamps[1:])
    out = np.empty((len(stamps) - 1, 3))
    for axis in range(3):
        fallback = np.interp(midpoints, times, force[:, axis])
        out[:, axis] = np.where(counts > 0, sums[:, axis] / np.maximum(counts, 1.0), fallback)
    return out


def frame_rate_centers(
    attitudes: list[np.ndarray],
    forces: np.ndarray,
    stamps_ns: np.ndarray,
    gravity: np.ndarray,
    velocity: np.ndarray,
) -> np.ndarray:
    """Camera centres in the start color frame from a frame-rate strapdown.

    ``attitudes[k]`` is the IMU attitude at frame ``k`` in the start IMU frame
    and ``forces[k]`` the bias-corrected mean specific force over interval
    ``k``. Only the attitude source differs between two calls, so comparing
    them isolates the effect of attitude error on position.
    """
    rotation_c2i = COLOR_TO_IMU[:3, :3]
    lever = COLOR_TO_IMU[:3, 3]
    position = np.zeros(3)
    v = np.asarray(velocity, dtype=np.float64).copy()
    centers = [np.zeros(3)]
    for k in range(len(forces)):
        dt = (float(stamps_ns[k + 1]) - float(stamps_ns[k])) / 1e9
        attitude = 0.5 * (attitudes[k] + attitudes[k + 1])
        acceleration = attitude @ forces[k] + gravity
        position = position + v * dt + 0.5 * acceleration * dt * dt
        v = v + acceleration * dt
        camera = position + attitudes[k + 1] @ lever - lever
        centers.append(rotation_c2i.T @ camera)
    return np.asarray(centers)


def calibrated_gravity(
    attitudes: list[np.ndarray],
    stamps_ns: np.ndarray,
    streams: ImuStreams,
    state: InitialState,
) -> np.ndarray:
    """Start-frame gravity that makes ``attitudes`` agree with the quiet-window force.

    Gravity is measured in the body frame of the quiet window. It is carried by
    the bias-corrected gyro to the nearest chain frame only (zero distance when
    the window lies inside the chain), then mapped with that frame's attitude,
    so each attitude source is calibrated against the same measurement.
    """
    nearest = int(np.argmin(np.abs(np.asarray(stamps_ns, dtype=np.float64) - state.quiet_mid_ns)))
    frame_from_quiet = gyro_rotation(
        streams.gyro_ns.astype(np.float64),
        streams.gyro - state.gyro_bias,
        float(stamps_ns[nearest]),
        state.quiet_mid_ns,
    )
    return attitudes[nearest] @ frame_from_quiet @ state.gravity_quiet


def tilt_error_deg(
    gyro_attitude: np.ndarray, visual_attitude: np.ndarray, gravity: np.ndarray
) -> float:
    """Angle between the gravity directions the two attitudes put in the body frame."""
    a = gyro_attitude.T @ gravity
    b = visual_attitude.T @ gravity
    cosine = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
    return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))


def _imu_steps(
    table: AlignmentTable,
    integrated: list[tuple[np.ndarray, np.ndarray]],
    frames: list[Frame],
    streams: ImuStreams,
    start_index: int,
) -> list[RelativeStep]:
    steps: list[RelativeStep] = []
    for offset, pair in enumerate(table.pairs[start_index:]):
        left = frames[start_index + offset]
        right = frames[start_index + offset + 1]
        rotation: np.ndarray | None = None
        translation: np.ndarray | None = None
        if _coverage(streams, left.global_timestamp_ns, right.global_timestamp_ns):
            rotation, translation = motion_imu_to_color(*integrated[offset])
        steps.append(
            RelativeStep(pair.frame_a, pair.frame_b, pair.t0_ns, pair.t1_ns, rotation, translation)
        )
    return steps


def _visual_steps(table: AlignmentTable, start_index: int) -> list[RelativeStep]:
    return [
        RelativeStep(
            pair.frame_a,
            pair.frame_b,
            pair.t0_ns,
            pair.t1_ns,
            pair.visual_rotation,
            pair.visual_translation,
        )
        for pair in table.pairs[start_index:]
    ]


def prepare_chains(
    dataset: Path,
    v0_window_s: float = 0.2,
    reference: BiasReference | None = None,
    gravity_carry: str = "gyro",
    min_rest_s: float = MIN_REST_S,
) -> DriftChains:
    """Integrate the unfitted IMU and chain SIFT RGB-D over the same frames."""
    table = ensure_alignment(dataset)
    frames = read_frames(dataset / "rgb_timestamps.csv")
    streams = load_streams(dataset)
    start_index = first_common_start(table, frames, streams)
    if start_index is None:
        raise FeatureError(
            f"{dataset.name} has no interval with both a SIFT RGB-D pose and IMU coverage."
        )
    start_ns = frames[start_index].global_timestamp_ns
    visual_chain = chain_poses(_visual_steps(table, start_index))
    if len(visual_chain) < 3:
        raise FeatureError(f"{dataset.name} has too few chained visual poses to compare.")
    quiet = quiet_window(streams, start_ns, min_rest_s)
    state = initial_state(
        streams, quiet, start_ns, visual_chain, v0_window_s, reference, gravity_carry
    )
    # Only integrate as far as the visual chain reaches.
    last = start_index + len(visual_chain)
    stamps = np.asarray(
        [frame.global_timestamp_ns for frame in frames[start_index:last]], dtype=np.float64
    )
    integrated = reintegrate(
        streams.gyro_ns.astype(np.float64),
        streams.gyro,
        streams.accel_ns.astype(np.float64),
        streams.accel,
        stamps,
        state.gravity,
        state.accel_bias,
        state.gyro_bias,
        state.velocity_imu,
    )
    imu_chain = chain_poses(_imu_steps(table, integrated, frames, streams, start_index))
    count = min(len(imu_chain), len(visual_chain))
    if count < 3:
        raise FeatureError(f"{dataset.name} has too few common IMU/visual frames to compare.")
    return DriftChains(
        start_ns, streams, quiet, state, imu_chain[:count], visual_chain[:count], reference
    )


def _chain_direct_map(dataset: Path) -> dict[int, tuple[int, float]]:
    """Map the existing drift-check frame number to (step, error_px)."""
    path = dataset / "drift_check.csv"
    if not path.is_file():
        return {}
    mapped: dict[int, tuple[int, float]] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            text = row.get("error_median_px") or ""
            if row.get("direct_ok") != "1" or not text:
                continue
            mapped[int(row["frame"])] = (int(row["step"]), float(text))
    return mapped


def _chain_direct_slope(dataset: Path) -> float | None:
    pairs = [(step, error) for step, error in _chain_direct_map(dataset).values() if error > 0]
    if len(pairs) < 3:
        return None
    steps = np.asarray([float(step) for step, _ in pairs])
    errors = np.asarray([error for _, error in pairs])
    return float(np.polyfit(np.log(steps), np.log(errors), 1)[0])


def _ablation_note(final_gyro: float, final_visual: float) -> str:
    if final_gyro <= 0:
        return "no error to attribute"
    ratio = final_visual / final_gyro
    if ratio <= 0.5:
        return "most drift is gravity leaked through gyro attitude error"
    if ratio < 1.0:
        return "gyro attitude error explains part of the drift; the rest is specific-force error"
    return (
        "the visual attitude does not reduce the error: drift is in the specific force or "
        "initial state, or the visual rotation itself drifts"
    )


AXIS_COLORS = {"x": "#c44e52", "y": "#55a868", "z": "#4c72b0"}


def log_so3(rotation: np.ndarray) -> np.ndarray:
    """Rotation vector (radians) of a rotation matrix."""
    matrix = np.asarray(rotation, dtype=np.float64)
    cosine = max(-1.0, min(1.0, (float(np.trace(matrix)) - 1.0) / 2.0))
    angle = math.acos(cosine)
    skew = np.array(
        [matrix[2, 1] - matrix[1, 2], matrix[0, 2] - matrix[2, 0], matrix[1, 0] - matrix[0, 1]]
    )
    if angle < 1e-9:
        return 0.5 * skew
    return angle / (2.0 * math.sin(angle)) * skew


def _pyplot() -> Any:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("PNG skipped: matplotlib is not installed in this Python")
        return None
    return plt


def _column(rows: list[dict[str, object]], key: str) -> np.ndarray:
    return np.asarray([float(row[key]) for row in rows])


def _plot_detection(
    path: Path,
    recording: str,
    rows: list[dict[str, object]],
    horizon_m: float,
    onset_t: float | None,
) -> None:
    """Three panels against time: position, orientation, detected drift.

    1. Camera-centre position per axis, RGB-D solid and IMU dashed.
    2. Camera orientation per axis (rotation vector from the start camera),
       RGB-D solid and IMU dashed.
    3. Detected drift: position error with the noise-model threshold, the fixed
       horizon, and the onset; rotation error on the right axis.
    """
    plt = _pyplot()
    if plt is None:
        return
    t = _column(rows, "t_s")
    fig, axes = plt.subplots(3, 1, figsize=(11, 11), sharex=True)

    def mark_onset(ax: Any) -> None:
        if onset_t is not None:
            ax.axvline(onset_t, color="black", lw=1, ls="--", alpha=0.8)

    ax = axes[0]
    for axis, color in AXIS_COLORS.items():
        ax.plot(t, _column(rows, f"rgbd_{axis}_m"), "-", lw=1.5, color=color, label=f"RGB-D {axis}")
        ax.plot(t, _column(rows, f"imu_{axis}_m"), "--", lw=1.2, color=color, label=f"IMU {axis}")
    mark_onset(ax)
    ax.set_ylabel("GrassVIO world position (m)")
    ax.set_title(f"{recording}: IMU vs RGB-D pose and detected drift")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8, ncol=3, loc="upper left")

    ax = axes[1]
    for axis, color in AXIS_COLORS.items():
        ax.plot(
            t,
            _column(rows, f"rgbd_rot_{axis}_deg"),
            "-",
            lw=1.5,
            color=color,
            label=f"RGB-D {axis}",
        )
        ax.plot(
            t, _column(rows, f"imu_rot_{axis}_deg"), "--", lw=1.2, color=color, label=f"IMU {axis}"
        )
    mark_onset(ax)
    ax.set_ylabel("World rotation vector (deg)")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8, ncol=3, loc="upper left")

    ax = axes[2]
    error = np.maximum(_column(rows, "position_error_m"), 1e-6)
    ax.semilogy(t, error, "-", lw=1.6, color="black", label="position drift |IMU − RGB-D|")
    ax.semilogy(
        t,
        _column(rows, "threshold_m"),
        "--",
        lw=1.1,
        color="#c44e52",
        label="noise-model threshold",
    )
    ax.axhline(horizon_m, color="#777777", ls=":", lw=1, label=f"horizon {horizon_m:g} m")
    if onset_t is not None:
        ax.axvline(onset_t, color="black", lw=1, ls="--", alpha=0.8, label=f"onset {onset_t:.2f} s")
    ax.set_ylabel("position drift (m)")
    ax.set_xlabel("time from common start (s)")
    ax.grid(True, which="both", alpha=0.25)
    right = ax.twinx()
    right.plot(
        t, _column(rows, "rotation_error_deg"), "-", lw=1.1, color="#4c72b0", label="rotation drift"
    )
    right.set_ylabel("rotation drift (deg)", color="#4c72b0")
    right.tick_params(axis="y", colors="#4c72b0")
    lines = ax.get_legend_handles_labels()
    more = right.get_legend_handles_labels()
    ax.legend(lines[0] + more[0], lines[1] + more[1], fontsize=8, loc="upper left")

    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")


def analyze(dataset: Path, args: DriftArgs) -> dict[str, object]:
    if not 0.0 < args.confidence < 1.0:
        raise ValueError("--confidence must be in (0, 1)")
    if args.min_confirm_frames < 1:
        raise ValueError("--min-confirm-frames must be >= 1")
    if args.floor_m < 0 or args.horizon_m < 0:
        raise ValueError("--floor-m and --horizon-m must be >= 0")
    if args.v0_window_s <= 0:
        raise ValueError("--v0-window-s must be > 0")
    chains = prepare_chains(
        dataset, args.v0_window_s, args.reference, args.gravity_carry, args.min_rest_s
    )
    imu_chain = chains.imu_chain
    visual_chain = chains.visual_chain
    state = chains.state
    count = len(visual_chain)

    t = np.asarray([(pose.timestamp_ns - chains.start_ns) / 1e9 for pose in visual_chain])
    steps = np.arange(count, dtype=np.float64)
    imu_centers = np.asarray([pose.center_m for pose in imu_chain])
    visual_centers = np.asarray([pose.center_m for pose in visual_chain])
    error_vectors = imu_centers - visual_centers
    errors = np.linalg.norm(error_vectors, axis=1)

    frame_dt = float(np.median(np.diff(t)))
    model = noise_model(
        chains.quiet,
        state,
        visual_step_sigma(visual_centers),
        frame_dt,
        chains.start_ns,
        chains.reference,
    )
    k = math.sqrt(float(chi2.ppf(args.confidence, 3)))
    sigma = model.sigma(t, steps)
    thresholds = np.maximum(args.floor_m, k * sigma)
    onset = detect_onset(errors, thresholds, args.min_confirm_frames)
    horizon = detect_onset(errors, args.horizon_m, args.min_confirm_frames)

    # Attitude ablation: identical specific force and quiet-window gravity
    # measurement; only the attitude source (and so the calibrated gravity) differs.
    chain_stamps = np.asarray([pose.timestamp_ns for pose in visual_chain], dtype=np.float64)
    forces = interval_forces(
        chains.streams.accel_ns, chains.streams.accel - state.accel_bias, chain_stamps
    )
    gyro_attitude = [body_to_start(pose) for pose in imu_chain]
    visual_attitude = [body_to_start(pose) for pose in visual_chain]
    gyro_frame_rate = frame_rate_centers(
        gyro_attitude,
        forces,
        chain_stamps,
        calibrated_gravity(gyro_attitude, chain_stamps, chains.streams, state),
        state.velocity_imu,
    )
    visual_frame_rate = frame_rate_centers(
        visual_attitude,
        forces,
        chain_stamps,
        calibrated_gravity(visual_attitude, chain_stamps, chains.streams, state),
        state.velocity_imu,
    )
    error_gyro_att = np.linalg.norm(gyro_frame_rate - visual_centers, axis=1)
    error_visual_att = np.linalg.norm(visual_frame_rate - visual_centers, axis=1)
    tilts = np.asarray(
        [
            tilt_error_deg(g, v, state.gravity)
            for g, v in zip(gyro_attitude, visual_attitude, strict=True)
        ]
    )

    drift_map = _chain_direct_map(dataset)
    transform, frame_meta = source_frame(
        dataset,
        {pose.frame: (pose.timestamp_ns, pose.center_m, pose.rotation.T) for pose in visual_chain},
    )
    imu_world, visual_world = map(transform.apply, (imu_centers, visual_centers))
    world_errors = error_vectors @ transform.rotation.T
    frame_meta["display_start_camera_to_world"] = (
        transform.rotation @ visual_chain[0].rotation.T
    ).tolist()
    frame_meta["rotation_components"] = "world rotation vector in degrees relative to common start"
    rows: list[dict[str, object]] = []
    for index, (imu_pose, visual_pose) in enumerate(zip(imu_chain, visual_chain, strict=True)):
        mapped = drift_map.get(visual_pose.frame)
        relative = visual_pose.rotation.T @ imu_pose.rotation
        rotation_vector = transform.rotation @ np.degrees(log_so3(relative))
        # Orientation of each source: camera axes at this frame in the start
        # camera, as a rotation vector (P_cam = R P_start, so R.T maps back).
        imu_orientation = transform.rotation @ np.degrees(log_so3(imu_pose.rotation.T))
        rgbd_orientation = transform.rotation @ np.degrees(log_so3(visual_pose.rotation.T))
        rows.append(
            {
                "timestamp_ns": visual_pose.timestamp_ns,
                "t_s": float(t[index]),
                "frame": visual_pose.frame,
                "imu_x_m": float(imu_world[index, 0]),
                "imu_y_m": float(imu_world[index, 1]),
                "imu_z_m": float(imu_world[index, 2]),
                "rgbd_x_m": float(visual_world[index, 0]),
                "rgbd_y_m": float(visual_world[index, 1]),
                "rgbd_z_m": float(visual_world[index, 2]),
                "position_error_m": float(errors[index]),
                "sigma_m": float(sigma[index]),
                "threshold_m": float(thresholds[index]),
                "z_score": float(errors[index] / sigma[index]) if sigma[index] > 0 else "",
                "exceeds_threshold": int(errors[index] > thresholds[index]),
                "drift_status": (
                    "drifting" if onset is not None and index >= onset else "within_noise"
                ),
                "error_x_m": float(world_errors[index, 0]),
                "error_y_m": float(world_errors[index, 1]),
                "error_z_m": float(world_errors[index, 2]),
                "rotation_error_deg": rotation_angle_deg(relative),
                "rotation_error_x_deg": float(rotation_vector[0]),
                "rotation_error_y_deg": float(rotation_vector[1]),
                "rotation_error_z_deg": float(rotation_vector[2]),
                "imu_rot_x_deg": float(imu_orientation[0]),
                "imu_rot_y_deg": float(imu_orientation[1]),
                "imu_rot_z_deg": float(imu_orientation[2]),
                "rgbd_rot_x_deg": float(rgbd_orientation[0]),
                "rgbd_rot_y_deg": float(rgbd_orientation[1]),
                "rgbd_rot_z_deg": float(rgbd_orientation[2]),
                "tilt_error_deg": float(tilts[index]),
                "error_gyro_attitude_frame_rate_m": float(error_gyro_att[index]),
                "error_visual_attitude_frame_rate_m": float(error_visual_att[index]),
                "chain_direct_step": mapped[0] if mapped else "",
                "chain_direct_error_px": mapped[1] if mapped else "",
            }
        )

    args.out.mkdir(parents=True, exist_ok=True)
    csv_path = args.out / "drift_detection.csv"
    world_names = {
        f"{source}_{axis}_m": f"{source}_world_{axis}_m"
        for source in ("imu", "rgbd")
        for axis in "xyz"
    }
    fields = [world_names.get(key, key) for key in CSV_FIELDS]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=[*fields, "coordinate_frame"])
        writer.writeheader()
        writer.writerows(
            {
                **{world_names.get(key, key): value for key, value in row.items()},
                "coordinate_frame": frame_meta["format"],
            }
            for row in rows
        )
    (args.out / "world_frame.json").write_text(json.dumps(frame_meta, indent=2) + "\n")

    onset_row = rows[onset] if onset is not None else None
    horizon_row = rows[horizon] if horizon is not None else None
    exponent = growth_exponent(t, errors, args.floor_m)
    final_gyro = float(error_gyro_att[-1])
    final_visual = float(error_visual_att[-1])
    integrator_gap = float(np.max(np.linalg.norm(gyro_frame_rate - imu_centers, axis=1)))
    # The swap assumes the visual attitude is the better one. If the two disagree
    # in tilt at the calibration instant by more than the gyro can drift there,
    # the visual rotation itself has drifted and the ablation measures VO error.
    calibration_index = int(np.argmin(np.abs(chain_stamps - state.quiet_mid_ns)))
    calibration_tilt = float(tilts[calibration_index])
    calibration_tilt_bound = math.degrees(
        k * model.gyro_bias_sigma * float(t[calibration_index])
        + k * model.gyro_density * math.sqrt(max(float(t[calibration_index]), 0.0))
    )
    reasons: list[str] = []
    if integrator_gap >= ABLATION_MAX_INTEGRATOR_GAP * max(final_gyro, 1e-9):
        reasons.append("frame-rate integrator departs from the full integrator")
    if calibration_tilt > max(calibration_tilt_bound, ABLATION_MIN_TILT_DEG):
        reasons.append(
            f"visual and gyro tilt differ by {calibration_tilt:.2f} deg at the calibration "
            f"instant, beyond the gyro bound {calibration_tilt_bound:.2f} deg: the visual "
            "rotation has drifted"
        )
    ablation_reason = "; ".join(reasons)
    quiet = chains.quiet
    summary: dict[str, object] = {
        "recording": dataset.name,
        "method": "imu-strapdown-vs-sift-rgbd-noise-envelope",
        "legend": LEGEND,
        "coordinate_frame": frame_meta["format"],
        "start_frame": visual_chain[0].frame,
        "common_frames": count,
        "duration_s": float(t[-1]),
        "confidence": args.confidence,
        "k_sigma": k,
        "floor_m": args.floor_m,
        "min_confirm_frames": args.min_confirm_frames,
        "onset_timestamp_ns": onset_row["timestamp_ns"] if onset_row else None,
        "onset_t_s": onset_row["t_s"] if onset_row else None,
        "onset_frame": onset_row["frame"] if onset_row else None,
        "onset_position_error_m": onset_row["position_error_m"] if onset_row else None,
        "onset_threshold_m": onset_row["threshold_m"] if onset_row else None,
        "onset_z_score": onset_row["z_score"] if onset_row else None,
        "onset_z_margin": (
            float(onset_row["z_score"]) / k if onset_row and onset_row["z_score"] != "" else None
        ),
        "horizon_m": args.horizon_m,
        "horizon_timestamp_ns": horizon_row["timestamp_ns"] if horizon_row else None,
        "horizon_t_s": horizon_row["t_s"] if horizon_row else None,
        "horizon_frame": horizon_row["frame"] if horizon_row else None,
        "max_position_error_m": float(errors.max()),
        "max_z_score": float(np.max(errors / np.maximum(sigma, 1e-12))),
        "max_rotation_error_deg": float(max(float(row["rotation_error_deg"]) for row in rows)),
        "max_tilt_error_deg": float(tilts.max()),
        "initial_state": {
            "quiet_window_start_t_s": (quiet.start_ns - chains.start_ns) / 1e9,
            "quiet_window_static": quiet.static,
            "starts_at_rest": state.at_rest,
            "rest_period_s": quiet.duration_s if quiet.static else None,
            "gravity_carry": state.gravity_carry,
            "quiet_gyro_mean_deg_s": math.degrees(quiet.gyro_mean_norm),
            "quiet_accel_axis_std_m_s2": [float(v) for v in quiet.accel_sigma],
            "quiet_gyro_axis_std_rad_s": [float(v) for v in quiet.gyro_sigma],
            "gravity_rotation_to_start_deg": state.gravity_rotation_deg,
            "gravity_imu_m_s2": [float(v) for v in state.gravity],
            "gyro_bias_rad_s": [float(v) for v in state.gyro_bias],
            "gyro_bias_source": state.gyro_bias_source,
            "accel_offset_m_s2": [float(v) for v in state.accel_bias],
            "initial_velocity_color_m_s": [float(v) for v in state.velocity_color],
            "initial_velocity_frames": state.velocity_frames,
            "window_motion_removed_m_s2": (
                None if state.window_motion is None else [float(v) for v in state.window_motion]
            ),
            "window_motion_sigma_m_s2": (
                state.window_motion_sigma if math.isfinite(state.window_motion_sigma) else None
            ),
        },
        "noise_model": {
            "source": model.source,
            "accel_density_m_s2_rt_hz": model.accel_density,
            "gyro_density_rad_s_rt_hz": model.gyro_density,
            "accel_offset_sigma_m_s2": model.accel_offset_sigma,
            "gyro_bias_sigma_rad_s": model.gyro_bias_sigma,
            "initial_velocity_sigma_m_s": model.velocity_sigma,
            "visual_step_sigma_m": model.visual_step_sigma,
            "calibration_t_s": model.calibration_t_s,
            "bias_reference_spread_rad_s": (
                chains.reference.gyro_bias_spread if chains.reference else None
            ),
        },
        "growth": {
            "loglog_exponent": exponent,
            "interpretation": interpret_exponent(exponent),
            **growth_fit(t, world_errors),
        },
        "attitude_ablation": {
            "final_error_gyro_attitude_m": final_gyro,
            "final_error_visual_attitude_m": final_visual,
            "attitude_share": (
                float(min(1.0, max(0.0, 1.0 - final_visual / final_gyro)))
                if final_gyro > 0
                else None
            ),
            "frame_rate_vs_full_integrator_max_m": integrator_gap,
            "tilt_at_calibration_deg": calibration_tilt,
            "gyro_tilt_bound_at_calibration_deg": calibration_tilt_bound,
            "valid": ablation_reason == "",
            "invalid_reason": ablation_reason or None,
            "interpretation": _ablation_note(final_gyro, final_visual),
        },
        "chain_direct_slope": _chain_direct_slope(dataset),
    }
    summary_path = args.out / "drift_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    _plot_detection(
        args.out / "drift_detection.png",
        dataset.name,
        rows,
        args.horizon_m,
        float(onset_row["t_s"]) if onset_row else None,
    )
    # The rotation panel now lives in drift_detection.png.
    (args.out / "drift_rotation.png").unlink(missing_ok=True)
    print(f"wrote {csv_path}")
    print(f"wrote {summary_path}")
    if onset_row is not None:
        print(
            f"drift onset: frame {onset_row['frame']} at {onset_row['t_s']:.3f} s "
            f"(error {onset_row['position_error_m']:.4f} m > "
            f"threshold {onset_row['threshold_m']:.4f} m)"
        )
    else:
        print("drift onset: none (error stays within the noise envelope)")
    return summary


# --------------------------------------------------------------------------- raw


def contiguous_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Start/end pairs for each contiguous True block in ``mask``."""
    flags = np.concatenate([[False], np.asarray(mask, dtype=bool), [False]])
    edges = np.flatnonzero(np.diff(flags.astype(np.int8)))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2], strict=True)]


def static_intervals(streams: ImuStreams, min_static_s: float) -> list[tuple[int, int]]:
    """``(start_ns, end_ns)`` of still periods at least ``min_static_s`` long.

    A gyro sample is still when ``|omega|`` is below ``STATIC_GYRO_RAD_S`` and
    the nearest accelerometer magnitude is within ``STATIC_ACCEL_TOL_M_S2`` of
    the median magnitude over gyro-still samples (robust to a scale offset).
    """
    if streams.gyro_ns.size < 2 or streams.accel_ns.size < 2:
        return []
    accel_norm = np.linalg.norm(streams.accel, axis=1)
    nearest = np.clip(np.searchsorted(streams.accel_ns, streams.gyro_ns), 1, len(accel_norm) - 1)
    left_gap = np.abs(streams.accel_ns[nearest - 1] - streams.gyro_ns)
    right_gap = np.abs(streams.accel_ns[nearest] - streams.gyro_ns)
    accel_at_gyro = accel_norm[np.where(left_gap <= right_gap, nearest - 1, nearest)]
    gyro_still = np.linalg.norm(streams.gyro, axis=1) < STATIC_GYRO_RAD_S
    if not gyro_still.any():
        return []
    reference = float(np.median(accel_at_gyro[gyro_still]))
    still = gyro_still & (np.abs(accel_at_gyro - reference) < STATIC_ACCEL_TOL_M_S2)
    intervals: list[tuple[int, int]] = []
    for start, end in contiguous_runs(still):
        t0 = int(streams.gyro_ns[start])
        t1 = int(streams.gyro_ns[end - 1])
        if (t1 - t0) / 1e9 >= min_static_s:
            intervals.append((t0, t1))
    return intervals


def block_statistics(
    stamps_ns: np.ndarray,
    values: np.ndarray,
    block_s: float,
) -> tuple[float, float, int]:
    """``(median, standard error of the mean, samples)`` from block means.

    Averaging into ``block_s`` blocks first keeps the standard error honest when
    neighbouring samples are correlated.
    """
    data = np.asarray(values, dtype=np.float64)
    if data.size == 0:
        return math.nan, math.nan, 0
    stamps = np.asarray(stamps_ns, dtype=np.int64)
    blocks = (stamps - stamps[0]) // max(1, int(block_s * 1e9))
    means = np.asarray([data[blocks == b].mean() for b in np.unique(blocks)])
    if means.size >= 2:
        standard_error = float(means.std(ddof=1) / math.sqrt(means.size))
    else:
        standard_error = _robust_sigma(data) / math.sqrt(data.size)
    return float(np.median(data)), standard_error, int(data.size)


def bias_shift_events(
    signals: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]],
    intervals: list[tuple[int, int]],
    origin_ns: int,
    block_s: float,
    shift_z: float,
    jump: dict[str, float],
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Test each signal for a level change between consecutive static intervals.

    Returns ``(events, per-interval table)``. An event's bracket is the moving
    gap between the two intervals, where the shift happened.
    """
    stats: dict[tuple[str, str], list[tuple[float, float, int]]] = {}
    for key, (stamps, values) in signals.items():
        per_interval: list[tuple[float, float, int]] = []
        for t0, t1 in intervals:
            mask = (stamps >= t0) & (stamps <= t1)
            per_interval.append(block_statistics(stamps[mask], values[mask], block_s))
        stats[key] = per_interval
    table: list[dict[str, object]] = []
    for index, (t0, t1) in enumerate(intervals):
        entry: dict[str, object] = {
            "start_t_s": (t0 - origin_ns) / 1e9,
            "end_t_s": (t1 - origin_ns) / 1e9,
            "duration_s": (t1 - t0) / 1e9,
        }
        for (stream, axis), per_interval in stats.items():
            entry[f"{stream}_{axis}_median"] = per_interval[index][0]
        table.append(entry)
    events: list[dict[str, object]] = []
    for (stream, axis), per_interval in stats.items():
        for index in range(1, len(intervals)):
            before, before_se, before_n = per_interval[index - 1]
            after, after_se, after_n = per_interval[index]
            if before_n == 0 or after_n == 0:
                continue
            delta = after - before
            standard_error = math.hypot(before_se, after_se)
            z = abs(delta) / standard_error if standard_error > 0 else math.inf
            if z <= shift_z or abs(delta) <= jump[stream]:
                continue
            events.append(
                {
                    "timestamp_ns": intervals[index][0],
                    "t_s": (intervals[index][0] - origin_ns) / 1e9,
                    "stream": stream,
                    "axis": axis,
                    "anomaly_type": "bias_shift",
                    "value": after,
                    "reference": before,
                    "residual": delta,
                    "z_score": z,
                    "threshold": jump[stream],
                    "bracket_start_t_s": (intervals[index - 1][1] - origin_ns) / 1e9,
                    "bracket_end_t_s": (intervals[index][0] - origin_ns) / 1e9,
                    "isolated": "",
                    "coincident": "",
                }
            )
    return events, table


def _running_median(values: np.ndarray, width: int) -> np.ndarray:
    padded = np.pad(values, width // 2, mode="edge")
    return np.median(np.lib.stride_tricks.sliding_window_view(padded, width), axis=1)


def spike_candidates(
    values: np.ndarray,
    spike_sigma: float,
    floor: float,
) -> list[tuple[int, float, float, bool]]:
    """``(index, median, residual, isolated)`` for samples far from a 7-sample median.

    The scale is the robust spread of all residuals. A candidate is isolated
    when both neighbours stay within ``ISOLATION_RATIO`` of its residual, i.e.
    the excursion is one sample wide.
    """
    data = np.asarray(values, dtype=np.float64)
    if data.size < SPIKE_MEDIAN_SAMPLES:
        return []
    median = _running_median(data, SPIKE_MEDIAN_SAMPLES)
    residual = data - median
    scale = max(_robust_sigma(residual), 1e-12)
    magnitude = np.abs(residual)
    flagged = np.flatnonzero((magnitude > spike_sigma * scale) & (magnitude > floor))
    out: list[tuple[int, float, float, bool]] = []
    for index in flagged:
        i = int(index)
        neighbours = [magnitude[j] for j in (i - 1, i + 1) if 0 <= j < data.size]
        isolated = all(n < ISOLATION_RATIO * magnitude[i] for n in neighbours)
        out.append((i, float(median[i]), float(residual[i]), isolated))
    return out


def spike_events(
    streams: ImuStreams,
    origin_ns: int,
    spike_sigma: float,
    coincidence_ms: float,
) -> list[dict[str, object]]:
    """Classify median-residual spikes as single-sample glitches or motion impulses."""
    data = {
        "gyro": (streams.gyro_ns, streams.gyro),
        "accel": (streams.accel_ns, streams.accel),
    }
    found: dict[str, list[tuple[str, int, float, float, float, bool]]] = {"gyro": [], "accel": []}
    for stream, (stamps, values) in data.items():
        for axis_index, axis in enumerate("xyz"):
            for index, median, residual, isolated in spike_candidates(
                values[:, axis_index], spike_sigma, SPIKE_FLOOR[stream]
            ):
                found[stream].append(
                    (
                        axis,
                        int(stamps[index]),
                        float(values[index, axis_index]),
                        median,
                        residual,
                        isolated,
                    )
                )
    window_ns = coincidence_ms * 1e6
    events: list[dict[str, object]] = []
    for stream, other in (("gyro", "accel"), ("accel", "gyro")):
        other_times = np.asarray(sorted(item[1] for item in found[other]), dtype=np.int64)
        for axis, stamp, value, median, residual, isolated in found[stream]:
            coincident = False
            if other_times.size:
                position = int(np.searchsorted(other_times, stamp))
                coincident = any(
                    0 <= j < other_times.size and abs(int(other_times[j]) - stamp) <= window_ns
                    for j in (position - 1, position)
                )
            events.append(
                {
                    "timestamp_ns": stamp,
                    "t_s": (stamp - origin_ns) / 1e9,
                    "stream": stream,
                    "axis": axis,
                    "anomaly_type": "glitch" if isolated and not coincident else "motion_impulse",
                    "value": value,
                    "reference": median,
                    "residual": residual,
                    "z_score": "",
                    "threshold": spike_sigma,
                    "bracket_start_t_s": "",
                    "bracket_end_t_s": "",
                    "isolated": int(isolated),
                    "coincident": int(coincident),
                }
            )
    return events


def _plot_raw(
    path: Path,
    recording: str,
    streams: ImuStreams,
    origin_ns: int,
    intervals: list[tuple[int, int]],
    events: list[dict[str, object]],
) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("PNG skipped: matplotlib is not installed in this Python")
        return
    gyro_t = (streams.gyro_ns - origin_ns) / 1e9
    accel_t = (streams.accel_ns - origin_ns) / 1e9
    panels = (
        ("gyro", "x", gyro_t, streams.gyro[:, 0], "rad/s"),
        ("gyro", "y", gyro_t, streams.gyro[:, 1], "rad/s"),
        ("gyro", "z", gyro_t, streams.gyro[:, 2], "rad/s"),
        ("accel", "norm", accel_t, np.linalg.norm(streams.accel, axis=1), "m/s^2"),
    )
    fig, axes = plt.subplots(2, 2, figsize=(13, 7))
    for ax, (stream, axis, times, values, unit) in zip(axes.ravel(), panels, strict=True):
        ax.plot(times, values, "-", lw=0.5, color="#4c72b0")
        for t0, t1 in intervals:
            ax.axvspan((t0 - origin_ns) / 1e9, (t1 - origin_ns) / 1e9, color="#55a868", alpha=0.12)
        for event in events:
            if event["stream"] != stream:
                continue
            kind = event["anomaly_type"]
            if kind == "bias_shift":
                if event["axis"] == axis:
                    ax.axvspan(
                        float(event["bracket_start_t_s"]),
                        float(event["bracket_end_t_s"]),
                        color="#c44e52",
                        alpha=0.25,
                    )
                continue
            if axis != "norm" and event["axis"] != axis:
                continue
            event_t = float(event["t_s"])
            y = (
                float(event["value"])
                if axis != "norm"
                else float(np.interp(event_t, times, values))
            )
            if kind == "glitch":
                ax.plot(event_t, y, "x", ms=6, color="#c44e52")
            else:
                ax.plot(event_t, y, ".", ms=4, color="#e69f00")
        ax.set_title(f"{stream} {axis}")
        ax.set_ylabel(unit)
    for ax in axes[1]:
        ax.set_xlabel("time from first IMU sample (s)")
    fig.suptitle(
        f"{recording}: static (green), bias shift (red band), glitch (red x), "
        "motion impulse (orange)"
    )
    plt.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")


def analyze_raw(dataset: Path, args: RawArgs) -> dict[str, object]:
    if args.min_static_s <= 0 or args.block_s <= 0:
        raise ValueError("--raw-min-static-s and --raw-block-s must be > 0")
    if args.spike_sigma <= 0 or args.shift_z <= 0:
        raise ValueError("--raw-spike-sigma and --raw-shift-z must be > 0")
    if args.gyro_jump_rad_s < 0 or args.accel_jump_m_s2 < 0 or args.coincidence_ms < 0:
        raise ValueError("jump thresholds and --raw-coincidence-ms must be >= 0")
    streams = load_streams(dataset)
    if streams.gyro_ns.size == 0 or streams.accel_ns.size == 0:
        raise FeatureError(f"{dataset.name} has an empty gyro or accelerometer stream")
    # One time origin for both streams, so event times line up across them.
    origin_ns = int(min(streams.gyro_ns[0], streams.accel_ns[0]))
    intervals = static_intervals(streams, args.min_static_s)
    signals: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {
        ("gyro", axis): (streams.gyro_ns, streams.gyro[:, index])
        for index, axis in enumerate("xyz")
    }
    signals[("accel", "norm")] = (streams.accel_ns, np.linalg.norm(streams.accel, axis=1))
    shifts, interval_table = bias_shift_events(
        signals,
        intervals,
        origin_ns,
        args.block_s,
        args.shift_z,
        {"gyro": args.gyro_jump_rad_s, "accel": args.accel_jump_m_s2},
    )
    spikes = spike_events(streams, origin_ns, args.spike_sigma, args.coincidence_ms)
    events = sorted(
        shifts + spikes,
        key=lambda event: (int(event["timestamp_ns"]), str(event["stream"]), str(event["axis"])),
    )

    def _count(stream: str, kind: str) -> int:
        return sum(e["stream"] == stream and e["anomaly_type"] == kind for e in events)

    counts = {
        "static_intervals": len(intervals),
        "gyro_bias_shifts": _count("gyro", "bias_shift"),
        "accel_bias_shifts": _count("accel", "bias_shift"),
        "gyro_glitches": _count("gyro", "glitch"),
        "accel_glitches": _count("accel", "glitch"),
        "gyro_motion_impulses": _count("gyro", "motion_impulse"),
        "accel_motion_impulses": _count("accel", "motion_impulse"),
    }
    observable = len(intervals) >= 2
    args.out.mkdir(parents=True, exist_ok=True)
    csv_path = args.out / "raw_anomalies.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=RAW_CSV_FIELDS)
        writer.writeheader()
        writer.writerows(events)
    summary: dict[str, object] = {
        "recording": dataset.name,
        "method": "static-interval-bias-test-and-median-spike-screen",
        "min_static_s": args.min_static_s,
        "block_s": args.block_s,
        "shift_z": args.shift_z,
        "gyro_jump_rad_s": args.gyro_jump_rad_s,
        "accel_jump_m_s2": args.accel_jump_m_s2,
        "spike_sigma": args.spike_sigma,
        "coincidence_ms": args.coincidence_ms,
        "bias_observable": observable,
        "bias_note": (
            "bias shifts tested between consecutive static intervals"
            if observable
            else "fewer than two static intervals: bias shifts are not observable from raw IMU"
        ),
        "counts": counts,
        "static_interval_table": interval_table,
        "events": events,
    }
    summary_path = args.out / "raw_anomaly_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    _plot_raw(
        args.out / "raw_anomaly_plot.png", dataset.name, streams, origin_ns, intervals, events
    )
    print(f"wrote {csv_path}")
    print(f"wrote {summary_path}")
    print("raw anomalies: " + ", ".join(f"{key}={value}" for key, value in counts.items()))
    return summary


# --------------------------------------------------------------------------- CLI


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Detect when unaided IMU dead-reckoning departs from the SIFT RGB-D "
            "trajectory beyond its noise model, or screen the raw IMU for bias "
            "shifts and glitches."
        )
    )
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--bag", action="append", default=None)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--input", type=Path, default=None)
    parser.add_argument("dataset", nargs="?", type=Path)
    parser.add_argument("--source", type=Path, default=REPO / "out/extract")
    parser.add_argument("--out", type=Path, default=REPO / "out" / "analysis" / "imu" / "drift")
    parser.add_argument(
        "--mode",
        choices=("trajectory", "raw"),
        default="trajectory",
        help="trajectory compares IMU dead-reckoning to RGB-D; raw screens IMU samples.",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.997,
        help="chi(3) confidence of the noise-model threshold",
    )
    parser.add_argument(
        "--min-confirm-frames",
        type=int,
        default=15,
        help=(
            "consecutive frames above the threshold (about 0.5 s at 30 fps); integrated "
            "errors are strongly autocorrelated, so a few frames add little evidence"
        ),
    )
    parser.add_argument(
        "--floor-m", type=float, default=0.005, help="smallest error treated as detectable"
    )
    parser.add_argument(
        "--horizon-m", type=float, default=0.03, help="fixed error defining the usable horizon"
    )
    parser.add_argument("--v0-window-s", type=float, default=0.2)
    parser.add_argument(
        "--min-rest-s",
        type=float,
        default=MIN_REST_S,
        help="shortest rest period used for static initialisation",
    )
    parser.add_argument(
        "--gravity-carry",
        choices=("gyro", "rgbd"),
        default="gyro",
        help=(
            "when the recording does not start at rest, carry gravity from the rest "
            "period to the start with the gyro (default) or the RGB-D attitude; on the "
            "2026-11-06 session the RGB-D rotation drifts more than the gyro over seconds"
        ),
    )
    parser.add_argument(
        "--bias-from",
        type=Path,
        action="append",
        default=None,
        help=(
            "extracted recording with a still period from the same session; its gyro bias "
            "and noise are used when a recording has no still window (repeatable)"
        ),
    )
    parser.add_argument("--raw-min-static-s", type=float, default=0.5)
    parser.add_argument("--raw-block-s", type=float, default=0.1)
    parser.add_argument("--raw-shift-z", type=float, default=5.0)
    parser.add_argument("--gyro-jump-rad-s", type=float, default=0.005)
    parser.add_argument("--accel-jump-m-s2", type=float, default=0.02)
    parser.add_argument("--raw-spike-sigma", type=float, default=8.0)
    parser.add_argument("--raw-coincidence-ms", type=float, default=15.0)
    return parser.parse_args(sys.argv[1:] if argv is None else argv)


def _datasets(
    given: Path | None,
    bags: list[str] | None,
    run_all: bool,
    source: Path,
) -> list[Path]:
    if run_all and (bags or given is not None):
        raise ValueError("Use either --all or one recording.")
    if given is not None:
        if not (given / "rgb_timestamps.csv").is_file():
            raise FileNotFoundError(f"No RGB timestamps in {given}")
        return [given]
    if run_all:
        names = extract_ids(source)
        if not names:
            raise FileNotFoundError(f"No extracts in {source}")
        return [source / name for name in names]
    if not bags:
        return []
    return [ensure_extract(bag, source, REPO / "data") for bag in bags]


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.list:
        for name in extract_ids(args.source):
            print(name)
        return 0
    try:
        datasets = _datasets(args.dataset or args.input, args.bag, args.all, args.source)
    except (FeatureError, FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if not datasets:
        print(
            "No recording selected. Use --list, --bag ID, --all, or --input DIR.",
            file=sys.stderr,
        )
        return 2
    reference = bias_reference(list(args.bias_from)) if args.bias_from else None
    if args.bias_from and reference is None:
        print("warning: no --bias-from recording has a still quiet window", file=sys.stderr)
    default_out = REPO / "out" / "analysis" / "imu" / "drift"
    for dataset in datasets:
        output = (
            args.out / dataset.name if len(datasets) > 1 or args.out == default_out else args.out
        )
        try:
            if args.mode == "raw":
                analyze_raw(
                    dataset,
                    RawArgs(
                        dataset,
                        output,
                        args.raw_min_static_s,
                        args.raw_block_s,
                        args.raw_shift_z,
                        args.gyro_jump_rad_s,
                        args.accel_jump_m_s2,
                        args.raw_spike_sigma,
                        args.raw_coincidence_ms,
                    ),
                )
            else:
                analyze(
                    dataset,
                    DriftArgs(
                        dataset,
                        output,
                        args.confidence,
                        args.min_confirm_frames,
                        args.floor_m,
                        args.horizon_m,
                        args.v0_window_s,
                        reference,
                        args.gravity_carry,
                        args.min_rest_s,
                    ),
                )
        except (OSError, FeatureError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
