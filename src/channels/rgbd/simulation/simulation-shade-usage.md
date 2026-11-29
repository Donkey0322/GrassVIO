# Photometric Shade Simulation Usage

This guide explains how to generate planar GrassVIO simulations with controlled
intensity and cast-shadow changes. The experiment design and decision rules are
in [docs/simulation-shade-plan.md](../../../../docs/simulation-shade-plan.md).

## What the Tool Does

The original simulator:

1. reads one real extracted RGB frame;
2. warps it to a known second camera pose;
3. renders planar depth, geometry depth, valid masks, IMU, and motion ground
   truth.

The photometric stage runs after the RGB warp. It can change the simulated
target frame with:

- a global multiplicative gain;
- an additive intensity offset;
- a gamma/tone-curve change;
- a static or moving elliptical cast shadow;
- a soft or hard shadow boundary.

The source frame, camera pose, homography, depth, IMU, and valid mask are not
changed by the photometric stage.

## Prepare an Extract

The simulator needs an extracted recording with `rgb/` and
`rgb_timestamps.csv`. For example:

```powershell
python -m extract data\20261119_074041.db3
```

If the extract already exists under `out/extract/20261119_074041`, it can be
used directly.

## Generate One Simulation

The following command uses frame 200 as the source, applies a soft shadow that
moves between simulated frames, and writes a preview:

```powershell
python -m scripts.analysis.rgbd.simulate_motion `
  out\extract\20261119_074041 `
  --out out\simulation\shade-example `
  --frame 200 `
  --samples 2 `
  --motion-xyz 0.03 0.02 0.05 `
  --motion-rpy 2 3 4 `
  --shadow-gain 0.65 `
  --shadow-center 0.35 0.45 `
  --shadow-radius 0.35 0.40 `
  --shadow-softness 0.20 `
  --shadow-drift 0.04 0.01 `
  --preview
```

The output contains the unchanged source frame plus two simulated target
frames. Each target has the same camera motion and a shadow centre offset by
the requested drift.

## Photometric Arguments

| Argument | Default | Meaning |
|---|---:|---|
| `--intensity-gain` | `1.0` | Multiplies all channels after gamma. Values below 1 darken the target; values above 1 brighten it. |
| `--intensity-offset` | `0.0` | Adds an offset in 8-bit intensity levels. `10` means roughly 10 grey levels. |
| `--gamma` | `1.0` | Tone-curve exponent before gain and shadow. Values below 1 lift midtones; values above 1 darken them. |
| `--shadow-gain` | `1.0` | Intensity multiplier inside the shadow. `1.0` disables the shadow; `0.65` keeps 65% of the local intensity. Must be in `[0, 1]`. |
| `--shadow-center X Y` | `0.5 0.5` | Shadow centre normalised by image width and height. `(0, 0)` is top-left; `(1, 1)` is bottom-right. |
| `--shadow-radius RX RY` | `0.25 0.25` | Ellipse radii as fractions of image width and height. |
| `--shadow-softness` | `0.08` | Width of the radial transition in normalised ellipse distance. Use `0` for a hard boundary. |
| `--shadow-drift DX DY` | `0 0` | Shadow-centre movement per simulated sample. The first simulated target uses the original centre. |

The transform order is:

```text
normalised gamma
-> global gain and local shadow gain
-> additive intensity offset
-> clipping and 8-bit quantisation
```

This is a controlled appearance perturbation, not a calibrated radiometric
camera model.

## Common Presets

### No Photometric Change

Omit all photometric arguments. The simulated RGB is the original geometric
warp.

```powershell
python -m scripts.analysis.rgbd.simulate_motion `
  out\extract\20261119_074041 `
  --out out\simulation\shade-identity `
  --frame 200 --preview
```

### Global Exposure Change

```powershell
python -m scripts.analysis.rgbd.simulate_motion `
  out\extract\20261119_074041 `
  --out out\simulation\shade-global `
  --frame 200 `
  --intensity-gain 0.80 `
  --intensity-offset 12 `
  --gamma 1.10 `
  --preview
```

### Soft Cloud Shadow

```powershell
python -m scripts.analysis.rgbd.simulate_motion `
  out\extract\20261119_074041 `
  --out out\simulation\shade-soft `
  --frame 200 --samples 2 `
  --shadow-gain 0.65 `
  --shadow-center 0.35 0.45 `
  --shadow-radius 0.35 0.40 `
  --shadow-softness 0.20 `
  --shadow-drift 0.04 0.01 `
  --preview
```

### Hard Shadow Boundary

```powershell
python -m scripts.analysis.rgbd.simulate_motion `
  out\extract\20261119_074041 `
  --out out\simulation\shade-hard `
  --frame 200 `
  --shadow-gain 0.55 `
  --shadow-center 0.28 0.50 `
  --shadow-radius 0.32 0.55 `
  --shadow-softness 0 `
  --preview
```

A hard boundary is an intentionally difficult case. It is useful for checking
whether corner detectors attach to the shadow edge instead of grass texture.

## Generate a Motion Batch

Use the lower-level batch generator when the same photometric condition should
be applied to many source frames or to the existing one-axis motion sweep:

```powershell
python -m channels.rgbd.simulation.camera_motion `
  out\extract\20261119_074041 `
  --out out\simulation\shade-sweep `
  --count 20 `
  --shadow-gain 0.70 `
  --shadow-center 0.40 0.45 `
  --shadow-radius 0.30 0.40 `
  --shadow-softness 0.15
```

Without `--combined`, this writes the existing roll, pitch, yaw, X, Y, and Z
motion batches. Add `--combined` to write only the common combined motion.

## Preview Files

With `--preview`, `simulate-motion` writes:

```text
<out>/preview.png
```

The first tile is the unmodified real source frame. Later tiles are the
photometrically perturbed simulated targets.

Black regions introduced by the geometric warp are outside the valid mask and
are not recoloured by the photometric transform.

## Output Layout

```text
<out>/
  rgb/                           # source and simulated target RGB
  depth/                         # planar RGB-supported depth
  geometry_depth/                # planar depth for the full camera view
  valid_mask/                    # 255 where RGB has valid source pixels
  rgb_timestamps.csv
  depth_timestamps.csv
  gyro.csv
  accel.csv
  simulation_ground_truth.json
  simulate_args.json             # exact command and parsed arguments
  preview.png                    # only with --preview
```

For source frames, `simulation_ground_truth.json` stores:

```json
"photometric": null
```

For simulated targets, it stores the effective settings:

```json
"photometric": {
  "gain": 0.65,
  "offset_8bit": 0.0,
  "gamma": 1.0,
  "shadow_gain": 0.65,
  "shadow_center": [0.39, 0.46],
  "shadow_radius": [0.35, 0.40],
  "shadow_softness": 0.20,
  "shadow_drift": [0.04, 0.01]
}
```

## Evaluate a Simulation

The output keeps the simulator manifest format, so it can be scored with the
existing feature evaluator:

```powershell
python -m channels.rgbd.method.evaluate `
  out\simulation\shade-example `
  --output out\analysis\rgbd\method\shade-example\results.csv
```

This scores ORB, SIFT, HOG, and BFM and writes the result table, match audit,
summary, and analysis files beside `results.csv`.

## Practical Notes

- Use `--samples 1` for a single source-target pair.
- Use multiple samples and `--shadow-drift` only when testing temporal
  consistency; a static shadow is often a cleaner first experiment.
- `--shadow-gain 0` makes the shadow black after clipping and is usually
  unrealistic.
- Values that clip at 0 or 255 cannot be recovered by an affine illumination
  model. Keep some saturated cases deliberately to test that failure mode.
- The simulator models a rigid planar lawn. It does not model leaf
  deformation, leaf transmission, true three-dimensional shadows, or cloud
  haze.
- The current photometric stage does not yet implement RGB colour-temperature
  shift, additive haze, or a physically calibrated camera response.
