# GrassVIO Simulator Guide

This document explains how the GrassVIO simulator works and how to use it to
generate lawn imagery, depth, and IMU data with known ground truth.

## 1. Purpose

Starting from an extracted real RGB frame, the simulator synthesizes new
viewpoints under known six-degree-of-freedom poses and produces:

- synthetic RGB frames
- synthetic planar depth maps
- simulated gyro / accel data
- per-frame ground-truth motion `R10`, `t10`, and homography `H`

This ground-truth data is used to evaluate feature detection and matching

## 2. How It Works

### 2.1 Coordinate Conventions

- World frame: X right, Y forward, Z up; the ground is `Z = 0`.
- Camera frame: the OpenCV convention, x right, y down, z forward along the
  optical axis.
- Zero-angle means the camera looks straight down, which corresponds to
  `R_WC_DOWN = diag(1, -1, -1)`.
- Rotation composition order is `Rz(yaw) @ Ry(pitch) @ Rx(roll)`.
- Translations use the world frame `[TXw, TYw, TZw]`; rotations use the local
  camera axes `[Rxc, Ryc, Rzc]`.

### 2.2 Planar Model

The lawn is assumed to be a perfectly planar, perfectly static ground plane.
In the camera-0 coordinate frame it is written as:

```text
n0^T P0 + d0 = 0
```

Given two camera poses `(C0, R_wc0)` and `(C1, R_wc1)`, we can compute:

- the relative transform `P1 = R10 P0 + t10`
- the plane-induced homography `H = K (R10 - t10 n0^T / d0) K^-1`

The homography is stored unnormalized. Its third row encodes the depth ratio:
`H[2, :] @ [u, v, 1]^T = Z1 / Z0` for the ground point seen at pixel `(u, v)`.

`cv2.warpPerspective` is then used to warp the source frame to the new
viewpoint.

### 2.3 Depth Synthesis

For each pixel `(u, v)`, the ray direction is `K^-1 [u, v, 1]^T`. Substituting
this into the plane equation `n_c^T P_c + d_c = 0` of the current camera pose
gives the optical-axis depth:

```text
Z = -d_c / (n_c^T K^-1 [u, v, 1]^T)
```

Two depth maps are produced per frame:

- geometry depth: valid for every pixel whose ray intersects the ground plane,
  independent of the RGB warp.
- RGB-supported depth: the geometry depth masked to pixels whose warped RGB
  actually sampled inside the source image (the coverage mask).

Depth is saved as mono16 in millimeters (`DEPTH_SCALE = 0.001`). Invalid
pixels are stored as 0, and a `valid_mask` image marks the RGB-supported
pixels.

### 2.4 IMU Synthesis

- Gyro: `R10` is decomposed with Rodrigues into a rotation vector, then divided
  by the frame interval `imu_dt`, giving a constant angular velocity in rad/s.
- Accelerometer: the two frames are assumed to move at constant velocity, so
  the specific force contains only gravity expressed in the camera frame:
  `r_wc0^T @ [0, 0, 9.80665]`, in m/s^2.
- The IMU frame is currently assumed to be aligned with the camera frame.

## 3. Input

The simulator requires an extracted dataset with this layout:

```text
out/source/<name>/
├── rgb/
│   └── 000000.png
├── depth/
│   └── 000000.png
├── rgb_timestamps.csv
├── depth_timestamps.csv
├── gyro.csv
├── accel.csv
└── metadata.json
```

This layout is produced by `python -m extract_bag data/<bag>.db3`, which writes
`out/source/<bag>/` by default. Older extracts under `dataset/<bag>/` have the same
layout and can be passed explicitly. The simulator only reads `rgb_timestamps.csv`
and the real frames in `rgb/` as texture sources.

Camera intrinsics and sensor extrinsics come from the D455f calibration in `src/simulate/camera.py`.

## 4. Usage

Activate the virtual environment and extract data first (if not already
extracted):

```powershell
.\.venv\Scripts\Activate.ps1
python -m extract_bag data\20261007_080033.db3
```

Then run the simulator. The simplest invocation:

```powershell
python -m simulate out\source\20261007_080033 --frame 0 --out out\simulation\sim_test
```

Generate a batch with random perturbations:

```powershell
python -m simulate out\source\20261007_080033 `
  --frame 88 `
  --out out\simulation\sim_test `
  --height 1.0 `
  --samples 20 `
  --sigma-xyz 0.02 0.02 0.03 `
  --sigma-rpy 3 3 3 `
  --seed 1 `
  --preview
```

### Arguments

| Argument | Default | Description |
| --- | --- | --- |
| `dataset` | required | Extracted dataset directory |
| `--out` | required | Output directory for the simulation |
| `--frame` | `0` | Index of the real RGB frame used as texture |
| `--height` | `1.0` | Camera height in meters |
| `--initial-rpy` | `0 0 0` | Source frame attitude RX RY RZ |
| `--samples` | `1` | Number of simulated frames (excluding the source copy) |
| `--motion-xyz` | `0.05 0.03 0.10` | Base translation DX DY DZ in meters |
| `--motion-rpy` | `5 10 20` | Base rotation RX RY RZ in degrees |
| `--sigma-xyz` | `0 0 0` | Translation noise standard deviation |
| `--sigma-rpy` | `0 0 0` | Rotation noise standard deviation |
| `--seed` | `0` | Random seed |
| `--imu-dt` | `1/30` | Frame interval in seconds |
| `--gyro-rate` | `200` | Gyro sample rate in Hz |
| `--accel-rate` | `100` | Accelerometer sample rate in Hz |
| `--preview` | off | Write a side-by-side preview of real and simulated frames |

## 5. Output

Output directory layout:

```text
out/simulation/sim_test/
├── rgb/                          # synthetic RGB frames
│   ├── 000000.png                # copy of the source frame
│   └── 000001.png                # simulated frame
├── depth/                        # RGB-supported depth (mono16 mm, 0 invalid)
├── geometry_depth/               # geometry-only depth (mono16 mm, 0 invalid)
├── valid_mask/                   # 8-bit masks, 255 where depth is valid
├── rgb_timestamps.csv
├── depth_timestamps.csv
├── gyro.csv
├── accel.csv
├── simulation_ground_truth.json  # ground truth
└── preview.png                   # only with --preview
```

`simulation_ground_truth.json` is an array whose elements look like:

```json
{
  "index": 1,
  "source": false,
  "motion_xyz": [0.05, 0.03, 0.10],
  "motion_rpy": [5.0, 10.0, 20.0],
  "c_w": [0.05, 0.03, 1.10],
  "r_wc": [ ... 9 values ... ],
  "r10": [ ... 9 values ... ],
  "t10": [ ... 3 values ... ],
  "homography": [ ... 9 values ... ]
}
```

All matrices are flattened in row-major order.
The homography is unnormalized, so its third row preserves the physical depth
ratio `Z1 / Z0`; normalizing by `H[2, 2]` would discard that scale.

## 6. Consuming the Simulation with Existing Tools

The simulator output uses the same layout as the extractor, so it can be fed
directly to the feature-matching preview command:

```powershell
python -m features out\simulation\sim_test --method orb --a 0 --b 1
python -m features out\simulation\sim_test --method sift --a 0 --b 1
```

The resulting match previews are written under `out/feature/match/sim_test/`;
pass `--output` to choose another folder.

To score every pair against the ground truth, pass an explicit result path so the
scores sit with the other feature results:

```powershell
python -m features.simulator out\simulation\sim_test --output out\feature\sim_test\results.csv
```

Without `--output`, the scores are written inside the batch at
`out/simulation/sim_test/features/simulator/`.

## 7. Testing

Automatic simulator verification lives in `tests/simulator_tests/`:

```powershell
python -m unittest discover -s tests\simulator_tests -v
```

The tests cover:

- the homography maps ground points to the correct pixels
- the homography's third row encodes the depth ratio `Z1 / Z0`
- planar depth at the image center equals the camera height
- warp output keeps the expected shape
- the coverage mask marks exactly the pixels sampled from the source image
- RGB-supported depth is zeroed outside the coverage mask
- a static camera reads zero gyro and gravity-only acceleration
- the gyro matches the known rotation

Static checks:

```powershell
python -m ruff check src
python -m ruff format src
python -m pyright src/simulate
```

## 8. Current Limitations and Next Steps

Current limitations:

- The IMU frame is assumed to be aligned with the camera; the D455f
  depth→IMU extrinsics are not applied yet.
- The accelerometer uses a constant-velocity assumption and therefore contains
  only gravity.
- Each frame's IMU segment represents "source → that frame" rather than a
  chained multi-frame trajectory.
- The lawn is assumed to be perfectly planar and static, with no wind-driven
  non-rigid motion.
- Depth is synthesized from the planar model rather than warped from real
  depth images; geometry and RGB-supported depth are both written, but the
  plane has no grass-blade height variation.
- Timestamps are simplified to `index * 33.33 ms`.

Planned next steps:

- Generate chained multi-frame trajectories.
- Apply real IMU extrinsics and add noise and bias.
- Support warping real depth images as the source.
- Add wind-driven non-rigid lawn motion.
- Turn the downstream matcher closure check into an automated test.
