# Determining Inter-Frame Motion from IMU (overview 1.2.4)

This document explains how to recover the relative motion `Ri10, ti10` from IMU
measurements over `[t0, t1]`, and documents the `src/imu` package and
`grassvio-tools/imu-integration-filtering/imu_fusion.py`.

## 1. Goal and inputs/outputs

Inputs:

- gyroscope angular velocity `omega_k` (rad/s) with timestamp `t_k`
- accelerometer specific force `f_k` (m/s^2) with timestamp `t_k`
- frame interval boundaries `t0, t1` (ns)

Outputs:

- `R10`: rotation from frame 0 to frame 1
- `t10`: position of the frame-0 origin expressed in frame 1

The convention matches vision (1.2.3):

```text
P1 = R10 P0 + t10
```

`t10` is expressed in the ending frame. This is the same convention used by
`relative_transform` in `simulate/transform.py`.

## 2. Frames

- world: `X` right, `Y` forward, `Z` up, ground at `Z = 0`
- gravity: `g_w = [0, 0, -9.80665]` (down)
- camera (color optical): `x` right, `y` down, `z` forward
- IMU frame: differs from the camera by the static extrinsic `COLOR_TO_IMU`

The accelerometer measures specific force `f`, related to true acceleration `a`
by:

```text
f_b = R_wb^T (a_w - g_w)
```

At rest `f_b` is the reaction to gravity: magnitude 9.80665 m/s^2, pointing
"up".

## 3. Rotation: gyroscope integration

Accumulate a rotation vector over the interval and map it to a matrix with
Rodrigues' formula:

```text
Delta_theta = sum_k omega_k * dt_k

R0k = Exp([Delta_theta]x)
```

`R0k` maps the body axes at time `k` into the start axes. That is the rotation
applied to a specific-force sample before gravity is added. `_exp_so3` in
`src/imu/basic/method.py` implements the exponential.

The vision convention is the opposite direction. A point at rest satisfies
`P1 = R10 P0 + t10`, so the exported rotation is the transpose:

```text
R10 = R0n^T
```

`n` is the end of the interval. `R10` and `R0n` have the same angle and
opposite rotation vectors.

## 4. Translation: gravity compensation + double integration

First estimate gravity `g0` in the initial body frame (frame 0), then:

```text
a0_k = R0k f_k + g0          # rotate specific force into frame 0, add gravity
v_k  = v_{k-1} + a0_k dt_k
p_k  = p_{k-1} + 0.5 (v_{k-1} + v_k) dt_k   # trapezoidal
```

`R0k` rotates vectors from frame `k` back to frame 0, propagated from the
gyroscope in Section 3. Convert the displacement to the relative-transform
convention:

```text
t10 = -R10 p_n
    = -R0n^T p_n
```

`n` is the last accelerometer sample in the interval. `Basic` keeps attitude,
velocity, and position state across consecutive frame pairs: the first pair of
a sequence starts at `v_0 = 0`, `p_0 = 0`, and every following pair carries
velocity over from the previous one, so the translation includes the carried
`v * T` term. The state resets whenever the new `t0` is not the previous
pair's `t1`. Gravity and the gyro/accelerometer biases are estimated once per
sequence (at the first pair) from the static window below.

When the recent 0.5 s window is detected as static (mean angular velocity below
about 1 deg/s, a quiet accelerometer, and gravity-like specific force), `Basic`
applies a zero-velocity update: it refreshes the gyro and accelerometer biases
from that window and resets the carried velocity, so stationary stretches do
not accumulate phantom translation from residual bias.

The carried velocity can also be seeded at the sequence start with `--v0`
(color frame, m/s); estimate it from the first visual pair(s) with
`scripts/estimate_initial_velocity.py`. When several static periods are
observed at sufficiently different attitudes (at least about 3 deg apart),
`Basic` fits the sequence-frame gravity direction and the accelerometer bias
jointly by least squares, which also absorbs the accelerometer scale into the
gravity magnitude.

The camera-center displacement in the start frame is `-R10^T t10`, which
equals `p_n`. A real-clip translation comparison is agreement with this Basic
estimate, not with an independent speed measurement.

## 5. Gravity initialization

`R_wb0` is not directly observable, but roll/pitch come from the mean of a
static accelerometer window. At rest, with accelerometer bias `b_a`:

```text
f_b = -g0 + b_a
```

`Basic` initializes once per sequence. It prefers the 0.5 s window before the
first frame. When that window is empty (on these recordings the IMU stream
often starts a few tens of milliseconds after the first RGB frame on the global
clock), it falls back to the quietest 1 s window of the whole stream and accepts
that window only when its mean angular velocity is below 3 deg/s; otherwise the
biases default to zero and gravity to the z axis. From the chosen window it
estimates three things in one shot:

- gyroscope bias `b_g` as the window's mean angular velocity;
- body-frame gravity `g0` as the window's mean specific force normalized to
  9.80665 m/s^2 (the magnitude is known; only the direction is estimated, so
  the bias is not absorbed into gravity);
- accelerometer bias `b_a` as the residual between the observed mean specific
  force and `-g0`.

The biases are subtracted before integration. A single static observation
cannot separate the horizontal accelerometer bias from the gravity direction;
`Basic` assigns that ambiguity to gravity, which is harmless for the motion
estimate. Yaw is unobservable and gyroscope integration still drifts.

## 6. Extrinsics and lever arm

On the real D455f the IMU is offset from the camera optical center by about
3 cm. If vision (1.2.3) works in the color frame, the IMU result must be
transformed with the extrinsics. Let `R_CI`, `t_CI` be the rotation and
translation from IMU to color (`t_CI` is the IMU origin expressed in the color
frame):

```text
R_cam = R_CI R10 R_CI^T
t_cam = R_CI t10 + (I - R_cam) t_CI
```

For this repo's calibration (`COLOR -> GYRO/ACCEL`), the `IMU_TO_COLOR`
translation is about `[-0.0288, -0.0073, -0.0158]` m. `src/imu/calibration.py`
provides `imu_to_color` and `motion_imu_to_color`.

## 7. The src/imu package

```text
src/imu/
  interface.py    ImuMotionMethod abstract base class
  types.py        ImuReading / ImuMotionResult
  registry.py     METHODS registry + imu_motion_method()
  errors.py       ImuError
  calibration.py  COLOR_TO_IMU / IMU_TO_COLOR / conversion helpers
  io.py           reads the CSVs produced by extract_bag
  basic/method.py reference implementation Basic
  main.py         CLI logic
```

CLI usage (the dataset is an `extract_bag` output directory containing
`rgb_timestamps.csv`, `gyro.csv`, `accel.csv`):

```text
python -m imu <dataset> --method basic --out imu_motion.csv
python -m imu <dataset> --method basic --v0 VX VY VZ --out imu_motion.csv
```

Each output row is one frame pair: `pair_index`, `t0_ns`, `t1_ns`,
`r10_00..r10_22`, `t10_x/y/z`, `duration_s`, `gyro_samples`, `accel_samples`.

Note: the current `Basic` result is in the IMU frame. It has not been converted
to the color frame yet; apply `motion_imu_to_color` before feeding step 1.2.5.

Timestamps prefer `global_timestamp_ns` (the RealSense global clock), then
`header_stamp_ns`, then `timestamp_ns`. `extract_bag`'s `metadata.json` also
says to align sensors with `global_timestamp_ns`.

To add a method: subclass `ImuMotionMethod`, place it in `src/imu/<name>/`, and
register it in `registry.py`.

## 8. imu_fusion.py help

Location: `grassvio-tools/imu-integration-filtering/imu_fusion.py`. This is a
prototype/exploration script that reads `.db3` files directly; it is not part of
the formal VO pipeline.

Per take it does four things:

1. Noise assessment: per-axis standard deviation of the demeaned
   accelerometer, plus the implied distance noise from double integration.
2. Visual distance: ORB matches between neighboring RGB frames, back-projected
   to 3D with depth and the color intrinsics; median 3D displacement of valid
   matches (meters).
3. IMU distance: accelerometer demeaned by the whole-take mean (a rough
   gravity+bias removal), double integrated over each frame interval, magnitude
   (meters); each interval starts at zero velocity.
4. Kalman filter: 1-D per-pair filter; the IMU distance drives the prediction
   and the visual distance is the measurement.

Usage:

```text
python3 imu_fusion.py --out results.json \
    --pairs-out per_pair_distances.csv \
    --accel-out accel_filtered.csv
```

Options:

- `--out`: per-take summary metrics, default `results.json`
- `--pairs-out`: per-frame-pair visual/IMU/fused distances (mm), default
  `per_pair_distances.csv`
- `--accel-out`: per-sample raw and filtered accelerations, default
  `accel_filtered.csv`

Note: `BAGS` and `BAG_DIR` at the top of the script hard-code four takes under
`~/workspace/browser_downloads/sess-876766658`; edit them before running. It
depends on `grassvio-tools/bag-exploration/explore_bag.py` and imports
`match_method` from the installed `features` package (`PYTHONPATH=src` or an
installed grassvio).

Limitations: it uses only the accelerometer, ignores the gyroscope, does not
rotate by attitude or correct the gravity direction, and outputs a scalar
distance rather than `R, t`. Use `src/imu` for the proper `R10, t10` estimate.

## 9. Alignment checklist with vision (1.2.3)

1. **Frame**: vision is in the color optical frame, raw IMU is in the IMU
   frame. Transform to a common frame with `motion_imu_to_color` (or the
   equivalent extrinsic).
2. **Relative-transform convention**: both sides use `P1 = R10 P0 + t10`, with
   `t10` in frame 1.
3. **Time window**: the same `[t0, t1]` for each frame pair, aligned with
   `global_timestamp_ns`.
4. **Scale**: vision is metric thanks to depth, and IMU integration is metric;
   they agree. A monocular 2D-2D (essential matrix) path would need separate
   scale recovery.
5. **Lever arm**: the IMU is ~3 cm from the camera optical center; pure rotation
   moves the IMU while the camera optical center stays put. Apply the Section 6
   correction.
6. **Depth-color alignment**: when vision back-projects `P0, P1` from depth,
   align with `DEPTH_TO_COLOR` to the color frame first, matching the IMU's
   color frame.
7. **Uncertainty**: step 1.2.5 needs per-pair noise/covariance. Vision can use
   the spread (MAD) of matched 3D displacements; IMU can use accelerometer and
   gyroscope noise/covariances. The two must use a consistent weighting.
8. **Bias**: `Basic` estimates gyro and accelerometer bias from the static
   window and subtracts them before integration. Bias that drifts over time is
   not tracked (that needs the VIO back end); vision has no such concept.

