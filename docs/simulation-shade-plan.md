# Cloud-Induced Intensity Change and Visual Reliability

Operating instructions and argument reference:
[simulation-shade-usage.md](../src/channels/rgbd/simulation/simulation-shade-usage.md).

## Objective

Determine whether cloud-induced illumination changes destabilise visual
detection independently of camera motion or vegetation deformation. The
simulator supplies controlled causal tests. Real recordings with moving cast
shadows supply external validation.

## Experimental Hypotheses

1. A local intensity change can alter keypoint selection, repeatability, and
   descriptor matching even when the physical scene does not move.
2. A single global brightness correction is insufficient when the illumination
   field is spatially non-uniform.
3. A per-patch affine model, estimated as `I_target(x) = gain * I_source(x) +
   offset`, explains more photometric change than a global model.
4. A shadow-invariant image can improve keypoint repeatability but may lose
   useful colour information and can fail at hard shadow boundaries.
5. Appearance inconsistency should not be interpreted as landmark motion until
   the observed change has been compared with a local photometric model.

## Data Roles

### Simulated data: causal attribution and method selection

The existing simulator uses a real source frame, planar depth, and a known
camera pose. Photometric perturbations are applied only after the geometric
warp. The homography, depth, valid mask, and motion ground truth remain
unchanged.

The simulated study should include:

1. Identity perturbation.
2. Global gain and offset.
3. Gamma or tone-curve change.
4. Smooth cloud shadow with a soft ellipse boundary.
5. Hard shadow boundary crossing a local descriptor patch.
6. Optional colour-temperature shift or additive haze in a later phase.
7. Shadow positions moving between samples.

For each perturbation and frame, compare:

- raw target image;
- global affine correction;
- per-patch affine correction;
- shadow-invariant image;
- current reliability score and a photometric-residual-aware variant.

### Real stationary recordings: isolate visual detection

These recordings contain no camera translation or rotation and are therefore
used to test detection and tracking under illumination change:

- `20261106_084741`, frames 40--68: a diagonal shadow boundary moves across
  the lawn.
- `20261106_085611`, frames 47--357: a shadow repeatedly sweeps the lower-left
  region.
- `20261106_084852`, frames 12--41: global brightness changes, likely from
  auto exposure.

Record the number of stable tracks, keypoint repeatability, raw and normalised
descriptor distances, false movement of static tracks, and reliability
false-rejection rate.

### Real moving recordings: end-to-end validation

Use only reviewed, non-blurred ranges:

- `20261106_085422`, frames 0--294 and 337--410.
- `20261106_085453`, frames 30--174, 206--288, and 299--392.
- Stable-light recordings provide the no-illumination controls.

These recordings test the combined effect of camera motion and moving cast
shadows. The primary pose reference is the gyroscope rotation. Also report PnP
inliers, RANSAC success, depth reprojection error, and trajectory consistency.
Do not claim a translation improvement without an independent translation
reference.

The current review labels describe canopy, operator, or object shadows. They
are real cast-shadow validation, not proof about cloud illumination. A final
cloud claim requires recording the same route during alternating cloud shadow
and direct sunlight.

## Method Variants

### Global affine

Estimate one `gain` and `offset` for the whole image after geometric alignment.
This is the baseline for auto exposure and broad overcast changes.

### Per-patch affine

For each tracked point or local support region, robustly estimate

```text
I_target(w(x)) = gain_p * I_source(x) + offset_p
```

after excluding saturated pixels and geometric outliers. Report the affine
parameters and the residual left after compensation. This is the primary method
inspired by Kim et al.

### Shadow-invariant image

Construct an approximately shadow-invariant grayscale image from RGB before
feature detection. Compare its repeatability with the original grayscale
detector, keeping the same subsequent matching pipeline. This is a separate
detector-input experiment, not a drop-in correction to whichever image the
current descriptor already receives.

### Photometric-aware reliability

Do not feed raw descriptor distance directly into the reliability score. First
subtract the local affine explanation, then use:

- normalised appearance residual;
- residual concentrated near a photometric boundary;
- depth continuity;
- geometric residual and neighbourhood consistency.

An intensity change fully explained by the local affine model must not by
itself lower reliability. A boundary that leaves unexplained residual and
creates a coherent moving track is a stronger reason to down-weight the
observation.

## Metrics

### Simulation

- detected keypoints per image;
- repeatability and correct-match retention;
- mutual-nearest-neighbour precision;
- selected-match precision;
- PnP inliers and success rate;
- rotation and translation error;
- runtime.

### Real stationary data

- static-track survival;
- displacement of static tracks;
- descriptor distance before and after photometric compensation;
- false tracks attached to a moving shadow boundary;
- reliability false rejection on static grass and rigid objects.

### Real moving data

- rotation error against the gyroscope;
- PnP inlier count and RANSAC success;
- depth and reprojection consistency;
- trajectory consistency;
- real wind-track rejection and static-track retention.

## Decision Rules

A photometric method should enter the main visual frontend only when it:

1. preserves stable-light keypoint retention and pose accuracy;
2. improves repeatability or matching under global and local intensity change;
3. reduces shadow-boundary pseudo-motion;
4. does not reject static tracks during a stationary-shadow pass;
5. improves either gyro-relative rotation or PnP inlier support on moving
   recordings;
6. does not remove the current score's ability to reject verified wind motion.

Report paired per-recording differences and confidence intervals. Fit
thresholds or reliability weights on a recording-level training split and
validate on held-out recordings.

## Implementation Phases

1. Add a deterministic photometric stage to the simulator: global gain, offset,
   gamma, soft or hard elliptical shadow, shadow drift, valid-mask handling, and
   parameter metadata.
2. Score the existing ORB, SIFT, HOG, and BFM frontends under the photometric
   scenarios.
3. Establish raw, global-affine, and per-patch-affine baselines.
4. Add photometric residual diagnostics to reliability without changing its
   weights.
5. Compare the shadow-invariant detector input.
6. Tune only on a recording-level training split.
7. Validate on the reviewed stationary and moving-shadow recordings.

## Phase 1 Usage

The photometric stage is implemented for both `simulate-motion` and the
one-axis batch generator. It is applied after geometric warping and only to
pixels covered by valid source imagery. Shadow centre, radius, softness, and
drift are normalised image coordinates; offset is measured in 8-bit levels.

Example:

```bash
python -m scripts.analysis.rgbd.simulate_motion \
  out/extract/20261106_084741 \
  --out out/simulation/shade-example \
  --frame 40 --samples 2 \
  --intensity-gain 0.9 --intensity-offset 2 --gamma 1.05 \
  --shadow-gain 0.6 \
  --shadow-center 0.4 0.5 \
  --shadow-radius 0.25 0.3 \
  --shadow-softness 0.08 \
  --shadow-drift 0.03 0.01 \
  --preview
```

The effective photometric parameters are recorded in
`simulate_args.json` and in each simulated-frame entry of
`simulation_ground_truth.json`.

## Current Limitation

The simulator models the lawn as a rigid plane. It tests illumination-induced
detection failure, not vegetation deformation or thin 3D shading. Real
recordings remain necessary for combined wind, shadow, depth, saturation,
auto-exposure, and viewpoint effects.
