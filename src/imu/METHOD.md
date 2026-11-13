# IMU Motion Estimation: Current Method

This document is the consolidated description of the IMU part of GrassVIO as it
stands now. Math details live in [`IMU_MOTION.md`](IMU_MOTION.md); this file is
about what the code actually does and why.

## 1. What the IMU part provides

1. **Per-sequence inter-frame motion** `(R10, t10)` from the gyroscope and
   accelerometer -- the `Basic` method in `src/imu/basic/`.
2. **Visual-inertial alignment** -- a batch initialization that fits the
   gravity direction, biases, and initial velocity against the visual per-pair
   poses, in `src/imu/align.py`.

Conventions: `P1 = R10 P0 + t10`, with `t10` in the ending frame and in meters.
The IMU output is in the IMU frame; convert to the color frame with
`motion_imu_to_color` from `src/imu/calibration.py` before comparing with
vision. All streams are aligned with `global_timestamp_ns`.

## 2. `Basic` (src/imu/basic/method.py)

### Initialization (once per sequence, at the first pair)

- Prefer the 0.5 s window before the first frame.
- When that window is empty (the IMU usually starts a few tens of ms after the
  first RGB frame), fall back to the **quietest 1 s window of the whole
  stream**, accepted only when its mean angular velocity is below 3 deg/s.
- Otherwise the biases default to zero and gravity to the z axis.

From the chosen window, estimate three things at once:

- gyroscope bias: mean angular velocity of the window;
- body-frame gravity: the window's mean specific force, direction only,
  normalized to the known magnitude 9.80665 m/s^2;
- accelerometer bias: the residual between that mean specific force and
  `-gravity`.

### Rotation

Trapezoidal integration of the bias-corrected gyroscope over `[t0, t1]`, with
sample-and-hold at the interval edges, then Rodrigues' formula
`R10 = Exp(DeltaTheta)`.

### Translation

Attitude, velocity, and position **carry across consecutive frame pairs** (no
zero-velocity reset per pair). For each pair:

```text
a0_k = R0k (f_k - b_a) + g_local   # rotate into frame 0, remove bias, add gravity
v_k  = v_{k-1} + a0_k dt
p_k  = p_{k-1} + 0.5 (v_{k-1} + v_k) dt
t10  = -R10 p_n
```

The pair-local state is transported back into the sequence frame and the
initial velocity can be seeded with `--v0 VX VY VZ` (color frame, m/s). The
state resets whenever the new `t0` is not the previous pair's `t1`.

### Zero-velocity update (ZUPT)

When the recent 0.5 s window looks static (mean angular velocity below about
1.15 deg/s, a quiet accelerometer, gravity-like specific force), the biases are
refreshed from that window and the carried velocity is reset to zero, so
stationary stretches do not accumulate phantom translation.

### Multi-static-period calibration

When two or more static periods are observed at attitudes differing by at
least 3 degrees, a joint least-squares fit solves the sequence-frame gravity
direction and the accelerometer bias from the rest observations
`f_k = -R_k^T g + b_a`. This also absorbs the accelerometer scale into the
gravity magnitude. With nearly identical attitudes the system is degenerate and
the single-window update is used instead.

### Command line

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m imu <dataset> --method basic --out imu_motion.csv
.\.venv\Scripts\python.exe -m imu <dataset> --method basic --v0 VX VY VZ --out imu_motion.csv
```

## 3. Visual-inertial alignment (src/imu/align.py)

### Why it is needed

On handheld recordings that never stand still, the gravity direction, the
accelerometer bias, the initial velocity, and the gyroscope bias are
**unobservable from IMU data alone**. A few-degree gravity-direction error
becomes a constant acceleration error of `g * sin(theta)` (measured
0.17--0.67 m/s^2 on our clips), which double-integrates into 2--19 m of
endpoint drift and 17--73 mm of per-pair translation error. No per-pair
adjustment can remove that; the initialization must come from the visual side.

### What it does

Levenberg-Marquardt over `x = (g_dir, b_a, b_g, v0)` minimizing, over the whole
sequence, the per-pair residuals between the re-integrated IMU motion and the
visual (SIFT RGB-D) motion:

```text
r_rot = log(R_pred^T R_vo)          (color frame)
r_t   = t_pred - t_vo               (color frame)
```

plus soft priors toward the initial guess and a `|g| = 9.80665` constraint. The
initial guess is the Section 2 initialization, with `b_g = 0` whenever the
quietest window is still rotating faster than 3 deg/s, and
`v0 = first SIFT translation / T`.

After convergence the sequence is re-integrated and written as
`imu_motion_aligned.csv`.

```powershell
python scripts\align_imu_to_visual.py --dataset dataset\<stem>
```

### Results (per-pair translation residual vs SIFT)

| Recording | Residual x/y/z (mm) | Endpoint drift before -> after |
|---|---|---|
| 20260926_155419 (Fig. 6) | 0.4 / 0.3 / 0.2 | -- |
| 20260926_102608b | 0.0 / 0.0 / 0.0 | -- |
| 20260926_153825 | 0.1 / 0.1 / 0.2 | -- |
| 20260926_155614 | 0.2 / 0.3 / 0.1 | -- |
| 20261030_174745 | 0.1 / 0.1 / 0.1 | 15.98 -> 0.098 m |
| 20260926_102631c | 0.0 / 0.1 / 0.0 | 2.13 -> 0.011 m |
| 20261007_080033 | 1.1 / 0.3 / 0.3 | 18.70 -> 0.090 m |

## 4. What is reliable, and what is not

- **Rotation** is trustworthy without any alignment: IMU vs SIFT rotation
  residual is 0.001--0.008 deg on every tested recording.
- **Per-pair translation** is only trustworthy after either (a) a genuinely
  static start, which makes `v0 = 0` true and the gravity estimate clean, or
  (b) the visual-inertial alignment above.
- **Short, rotation-dominated clips** (e.g. 20260926_155419 with 55 pairs, or
  20261026_172642 with 5 pairs) leave the alignment parameters weakly
  observable: the residual can still be small but the fitted parameters are not
  physical. Use the curves, not the parameters, for such clips.
- **Trajectory-level drift** (residual yaw drift of 2--15 deg, ~0.1 m endpoint
  error after alignment) needs loop closure / pose-graph optimization, which is
  the Week 7 back end.

## 5. What data we still need

1. Clips that start with 3--5 s of genuine stillness (makes `v0 = 0` true).
2. Known straight-line motion with a stop at the end.
3. Closed loops (start = end) with a visible marker.
4. A pure in-place pan, plus fast and slow variants.

## 6. File inventory

- `src/imu/basic/method.py` -- `Basic`, carried-state strapdown with bias/ZUPT.
- `src/imu/align.py` -- batch visual-inertial alignment.
- `src/imu/calibration.py` -- extrinsics and frame conversion.
- `src/imu/main.py` -- `python -m imu` CLI (`--v0`).
- `scripts/align_imu_to_visual.py` -- alignment runner + comparison figure.
- `scripts/estimate_initial_velocity.py` -- `v0` from the first SIFT pairs.
- `scripts/imu_endpoint_drift.py` -- chained-trajectory endpoint drift check.
- `scripts/imu_translation_fix_demo.py` -- Basic-vs-SIFT translation figure.
- `scripts/make_recording_review.py` -- per-recording review image + previews.
