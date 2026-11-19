# Reliability weight tuning implementation plan

Prepared from the working repository `/Users/liyunchen/Desktop/GrassVIO` on 2026-11-18.
Reviewed revision `8c4fa1b`. The working tree was clean at inspection.
This document specifies proposed implementation. The tuning experiment has yet to be implemented.

## 1. Goal and the decision this experiment will make

Search reliability weight combinations, retain the highest-scoring 90% of scorable feature matches, estimate the camera pose again, and compare the estimate against known synthetic camera motion.

The selected configuration should preserve pose-estimation success and reduce rotation and position errors on recordings held out from candidate search. A valid outcome is that the current weights, residual-only filtering, or retaining every match performs best.

The first implementation tunes the two spatial weights used by the deployed SIFT filtering path. It produces a configuration that this same path can load for subsequent real-video comparisons.

## 2. Findings from the current code

| Existing component | Current behavior | Use in this implementation |
|---|---|---|
| `src/channels/rgbd/reliability/scoring.py` | Six-cue sigmoid fusion with fixed module constants | Add an immutable weight configuration and preserve current defaults |
| `src/channels/rgbd/reliability/matches.py` | Scores descriptor matches using spatial innovation and neighborhood spread; four remaining cues are set to 1 | Main tuning and deployment path |
| `src/channels/rgbd/reliability/tracking.py` | Lucas–Kanade tracks with persistent IDs | Existing full-history validation remains available |
| `src/channels/rgbd/pose/pnp.py` | EPnP-RANSAC, 2 px threshold, followed by iterative PnP refinement | Reuse for every candidate and baseline |
| `src/channels/rgbd/trajectory/odometry.py` | SIFT/ORB matching, ratio-tested candidates, optional filtering, pose accumulation | Add weight-file propagation to its filtering path |
| `scripts/analysis/visual_inertial/wind_trajectory.py` | Computes four filtering controls from the same SIFT candidate set | Accept the selected weight file for the later real-data comparison |
| `src/channels/rgbd/simulation/render.py` | Known-pose planar RGB and optical-axis depth rendering | Reuse rendering geometry |
| `src/channels/rgbd/simulation/loop_route.py` | Calibrated rendering of unaligned depth and pose truth | Reuse depth rendering; the new experiment uses short open motion sequences |
| `src/channels/rgbd/simulation/deformation.py` | Three fixed-camera images with a local image deformation | Reuse the displacement formulation through a parameterized extension |
| `scripts/analysis/rgbd/reliability/wind_bias.py` | Changes the predicted camera rotation while keeping images and tracks fixed | Reuse its experimental principle of a controlled prediction error |
| `scripts/analysis/rgbd/reliability/validate.py` | Audits correspondence truth and identifies tracking errors | Reuse its correspondence-audit approach |
| `data/experiments/sources.csv` | Lists three source textures for `wind_bias` | Initial configurable source pool |

The six current weights are spatial 2.5, deformation 2.0, temporal 1.5, persistence 2.5, depth 0.6, and appearance 1.5. The baseline logit is 2.2. Neighborhood radius is 80 px, minimum other neighbors is 4, and the cue decay scales are 4 px.

The descriptor-pair scorer holds temporal, persistence, depth, and appearance cues at 1. Their penalties are therefore zero for every scorable candidate. Changing their weights cannot improve this filtering experiment. Multi-frame tracking exposes additional cues, but introducing those cues into SIFT filtering requires a separate temporal correspondence design.

The fused model currently penalizes spatial innovation and neighborhood spread. The raw residual is a separate baseline score, `exp(-residual_px / 4)`.

### Small feasibility check already run

I reused the existing three-frame fixed-camera deformation, matched its second and third images with SIFT, applied Lowe ratio 0.8, used synthetic color-aligned depth of 1 m, and estimated poses with PnP at seed 11. Both filtering controls retained 90% of the same scorable candidate set. True camera rotation and translation were zero.

The following are translation-vector errors in millimeters. This check establishes feasibility of evaluating actual descriptor matches and PnP using the existing modules.

| Source texture | Correct prediction, residual / current spatial | Prediction with 1° camera-x error, residual / current spatial |
|---|---|---|
| `20260926_102608b`, frame 20 | 0.661 / 0.761 | 1.063 / 0.753 |
| `20260926_155419`, frame 20 | 0.606 / 0.654 | 1.033 / 0.499 |
| `20261007_075947`, frame 30 | 0.159 / 0.179 | 1.185 / 0.339 |

These are preliminary fixed-camera checks. The planned experiment adds known camera motion and uses held-out source recordings.

## 3. Search space

For the deployed two-frame scorer, use

\[
R_i=\sigma\left(2.2-w_s(1-s_i)-w_d(1-d_i)\right).
\]

With fixed top-90% selection, sigmoid is monotonic. A common positive scaling of both weights and a change of baseline preserve their mathematical ordering. The useful search variable is their relative contribution.

Fix `w_s + w_d = 4.5` and search

\[
w_s=4.5\alpha,\qquad w_d=4.5(1-\alpha).
\]

Use alpha values `0.00, 0.05, ..., 1.00`, plus the exact current ratio `5/9`. This gives 22 configurations and includes the current weights `(2.5, 2.0)`. Alpha 0 and 1 test each spatial cue individually.

Preserve the other four weights, baseline, neighborhood settings, preprocessing, feature detector, and PnP parameters in this experiment. Save them in the configuration snapshot so every result has a complete specification.

Retain fraction stays at 0.90 throughout selection. Threshold and retain-fraction tuning can subsequently reuse the frozen selected weights and a separately declared validation protocol.

## 4. Synthetic data with independent camera truth

### Source selection and data splits

Add tracked configuration `data/experiments/reliability_tuning.json`. Read source recording/frame choices from `data/experiments/sources.csv` using the existing `source_rows()` helper. Store explicit recording-level split assignments in the new configuration.

The initial three-source assignment is a proposed default that the implementation must print in `--list` and copy into each output manifest.

| Split | Recording | Source frame |
|---|---|---|
| Train | `20260926_102608b` | 20 |
| Validation | `20260926_155419` | 20 |
| Test | `20261007_075947` | 30 |

All derived images, wind seeds, and camera paths from a recording belong to that recording's split. Validate disjoint recording IDs. Additional textures can be added through configuration.

Three recordings provide an initial experiment with limited coverage. Report the number of distinct source recordings beside every aggregate. Many derived images from one recording share the same source texture.

At inspection all three extracts exist under `out/extract/`. The corresponding bag files are absent from `data/`. Reuse valid extracts through the existing loader. Rebuilding from an empty `out/` requires those bags. `--list` should report source availability and missing paths before computation.

### Camera motion

Use a plane at height 1 m with the existing 640×480 color calibration. Generate five-frame sequences at the existing synthetic frame interval. Every frame is rendered from its absolute known pose and the original texture.

Initial motion profiles, expressed as increments per frame, are

| Profile | World translation | Camera Euler-angle increments |
|---|---|---|
| Stationary | `(0, 0, 0)` m | `(0, 0, 0)`° |
| Translation | `(0.008, 0, 0)` m | `(0, 0, 0)`° |
| Rotation | `(0, 0, 0)` m | `(0.2, 0.1, 0.3)`° |
| Combined | `(0.008, -0.004, 0)` m | `(0.2, 0.1, 0.3)`° |

Compute relative transforms from the absolute poses using `relative_transform()`. Save full-precision matrices and centers. The Euler values define the rendered poses; relative matrix multiplication defines the evaluation truth.

### Local vegetation deformation

Add `src/channels/rgbd/simulation/wind_motion.py` to compose material deformation and camera motion. Reuse the current sinusoidal field and planar renderer through small public helpers where needed.

Define deformation in the reference ground-texture coordinates so the same material region moves across camera views. Apply it before the camera homography. Use a smooth, compactly supported mask with an exactly static exterior. A mask defined in fixed output-image coordinates would move the vegetation region with the camera.

Initial wind profiles are

| Profile | Component amplitude | Spatial wavelength | Approximate affected area |
|---|---|---|---|
| None | 0 px | unused | 0% |
| Mild nonrigid | 1.5 px | 96 px | 35% |
| Strong nonrigid | 6 px | 64 px | 50% |
| Coherent patch | 6 px | spatially uniform interior | 60% |

Use a continuous sinusoidal time envelope with an eight-frame period. Seeds vary mask position, motion direction, and spatial phase. Store the realized field parameters. Give the deformation mapping a verified inverse in its supported parameter range and mark points outside valid support explicitly.

The coherent patch tests the known limitation that a large locally consistent moving region can receive a high neighborhood score.

Keep the ground plane geometry consistent with its depth. The deformation represents tangential material motion on the plane. Render depth-camera optical-axis depth using `render_unaligned_depth_mm()`, then use the existing color-depth alignment once in the estimator. Preserve invalid borders through a common valid mask.

This experiment measures a controlled planar deformation model. Its result supports further testing on real vegetation.

### Correspondence truth and border handling

Let `H_t` map reference-plane pixels into camera image t. Define the inverse deformation sampler `F_t(y) = y - d_t(y)`, as in the existing remap implementation, and let `W_t = F_t^-1`.

For a candidate source pixel `p_a`, calculate its material coordinate `q = F_a(H_a^-1 p_a)`. Its expected destination is `p_b* = H_b W_b(q)`, using homogeneous division at each homography application.

Use these coordinates only for diagnostics after scoring and pose estimation. Record correspondence error, source material-region label, and motion relative to the static-camera prediction. A match can be both on moving material and incorrectly matched.

Apply the same declared visibility mask and border margin to every candidate method before filtering. Base this mask on image support and camera visibility. Dynamic labels and true correspondence error belong to the evaluator.

### Camera-motion prediction used by the reliability scorer

Provide a controlled `PredictedMotion` to the existing scoring API. For each true adjacent pose, set `R_pred = DeltaR @ R_true` and `t_pred = t_true`. Test prediction-error magnitudes `0, 0.25, 0.5, 1.0` degrees. Seeds determine a signed rotation axis, held fixed for every candidate within that condition.

The images and true camera pose remain identical across prediction-error conditions. The exact-prediction condition is an ideal reference. The biased conditions measure sensitivity to camera-prediction error. The sequence generator supplies these predictions as explicit synthetic sensor inputs; the estimator itself never reads the evaluation truth tables.

This first experiment fixes prediction translation error at zero. Record that limitation in the report. Initial speed and gravity fitting are outside this controlled input definition.

### Bounded initial size

With four motion profiles, four wind profiles, two simulation seeds `11, 22`, and five frames, each source produces 32 short sequences and 128 image pairs. Four prediction conditions produce 512 score/pose cases per source, or 1,536 across the three splits.

A smoke profile uses three frames and a reduced scenario list while retaining distinct train, validation, and test recordings. Write its profile name into the selected configuration and every report.

## 5. Fair evaluation loop

1. Generate each image/depth sequence once and save the input manifest.
2. Compute SIFT matches once per image pair through the current registry. Apply mutual matching and Lowe ratio 0.8, exactly as the current VO candidate path does.
3. Use `select_matches(...).ratio_kept`. Its optional homography-selected subset is a different candidate set and is unused by current VO.
4. Compute depth samples, residual vectors, spatial innovation, and neighborhood spread once per pair and prediction condition. Cache these raw cues separately from fused scores.
5. Recompute only fusion and selection for each weight configuration. Scorability must be independent of candidate weights.
6. Retain `ceil(0.90 * N - 1e-9)` scorable matches. Retain all unscorable matches and preserve their original order, following `filter_scored_matches()`.
7. Estimate a fresh pose from the selected matches with the existing PnP function. Reset the OpenCV RANSAC seed consistently for each declared trial. Use process workers for parallel execution if needed because the OpenCV RNG is process-global.
8. Compare the returned pose to synthetic truth and save a row for every scheduled trial, including failures.

Save these controls alongside every candidate

- `off`, which retains the complete common candidate set.
- `residual`, which ranks the raw residual on the same scorable set and retains the same count.
- `spatial_default`, which uses `(2.5, 2.0)`.
- `random`, which retains the same count with selection seeds `11, 22, 33`.

Use PnP seeds `11, 22` for candidates and controls. Distinguish simulation seed, random-selection seed, and PnP seed in the tables. Evaluate `off` once per unique image pair and PnP seed because prediction bias has no effect on it.

Identical kept-index lists can reuse the same PnP result for the same inputs and PnP seed. Record the cache reference. Candidate identity alone is insufficient as a cache key.

## 6. What counts as better

### Primary per-pair measurements

For the convention `P_b = R_ba @ P_a + t_ba`, compute

\[
e_R = \operatorname{angle}(\hat R R_{gt}^{T}),\qquad
e_C = \| -\hat R^T\hat t - (-R_{gt}^Tt_{gt}) \|_2.
\]

Use `rotation_angle_deg()` for the matrix difference. Save the existing signed translation-vector error from `pose_error()` as an additional metric. Position error compares complete camera-center vectors in the source frame.

Also save status, candidate/scorable/unscorable counts, actual retained fraction, inlier count, valid-depth count, reprojection error, dynamic-match retention, correctly matched dynamic retention, static correct-match retention, and rejected mismatches. Denominators for every rate must be explicit.

A PnP failure or nonfinite pose contributes a failure row with empty pose/error fields. Track success over all attempted pairs. For direct error deltas, include a paired-success table and its coverage.

### Deterministic selection rule

Declare the following engineering choices in the tracked configuration before running.

1. A weight configuration is eligible only when its total pose-failure count is no higher than `off` on the selection split. Apply the same condition to its no-wind subgroup.
2. For ranking, define the successful-pair loss `L = 0.5 * (e_R / 0.1 degrees + e_C / 0.005 m)`. Give a failed attempt loss 10. These constants are normalization and failure-cost choices for this first controlled experiment.
3. Average repeated PnP trials within a case, then average image pairs within each scenario, then average scenario groups with equal weight. Keep wind profile, motion profile, and prediction-bias groups explicit. Additional cached rows must not change a group's influence.
4. Rank eligible candidates by that aggregate loss. Break effectively equal losses, within a configured `1e-6`, by the distance of alpha from the current `5/9`, then by alpha.
5. Print rotation, position, and success separately, including median and p95, so the combined loss can be assessed. Include per-bias and no-wind tables and a worst-group loss.

Search all 22 combinations on train. Forward the best five eligible candidates to validation, and include the exact current weights as a reference even when they miss the shortlist. Choose once on validation. Run the chosen candidate, current default, and controls on test. Test results never change the selected weights.

If every filtered candidate loses success against `off`, export the current weights with `selection_status = no_eligible_candidate` and include a failed-selection explanation. If the selected candidate performs worse than a baseline on test, report the measured comparison directly. Completing the experiment and demonstrating an improvement are separate outcomes.

### Sequence-level performance

For the selected weights, current weights, and controls, accumulate each short sequence against its known trajectory using `T_ba @ T_a0`. Report position RMSE, endpoint position error, and rotation error in the first camera frame. Stop a chain at the first failed pair and report reached-frame coverage. Every scheduled adjacent pair can still be evaluated independently for the per-pair table.

Use identical initial poses, units, and coordinate systems. Plot those metric trajectories with equal axis scales. Pose truth already specifies their alignment.

## 7. Implementation layout and API changes

| File | Planned change |
|---|---|
| `src/channels/rgbd/reliability/scoring.py` | Add a frozen `ReliabilityWeights` record and current-default instance; accept optional weights in fusion and landmark scoring |
| `src/channels/rgbd/reliability/config.py` | Read/write the small versioned weight artifact, validate finite nonnegative weights and the supported model kind |
| `src/channels/rgbd/reliability/matches.py` | Expose reusable match-cue computation and fusion of stored cues; preserve current `score_match_pairs()` behavior with omitted weights |
| `src/channels/rgbd/simulation/wind_motion.py` | Known-camera-motion and local-deformation sequence generation, validity masks, and correspondence mapping |
| `src/channels/rgbd/simulation/deformation.py` | Small parameterized deformation helpers needed by the new generator, preserving existing defaults |
| `scripts/analysis/rgbd/reliability/tune.py` | CLI, configuration validation, data generation, candidate search, locked selection, evaluation tables, and report |
| `scripts/plot/reliability_tuning.py` | Read stored numeric outputs and draw candidate loss, rotation/position errors, controls, and selected short trajectories |
| `src/channels/rgbd/trajectory/odometry.py` | Accept and propagate the optional weight artifact into spatial filtering and record it in settings |
| `scripts/analysis/visual_inertial/wind_trajectory.py` | Accept the same artifact for subsequent real-video filtering comparisons |
| `data/experiments/reliability_tuning.json` | Sources, splits, scenarios, search grid, seeds, fixed parameters, and selection rule |
| `pyproject.toml` and `README.md` | Add two Poe tasks and show both Poe and `python -m` usage |

Pass immutable weight records explicitly through function arguments. Source-level utilities belong under `src/channels`; analysis modules call those utilities. Keep plots under `scripts/plot` and make analysis write data and reports. Plotting reads saved results.

The selected JSON artifact includes `schema_version`, `model = spatial_pair`, six weights, baseline, fixed cue scales, radius, retain fraction, selected alpha, split/config/input hashes, source revision, and selection status. Its model field explains why four weights were held fixed.

Current callers that omit a weight file must retain their current numerical results. The existing full-history scorer may accept the same explicit weight object through its API, while the tuning artifact describes the two-frame selection experiment that produced it.

## 8. Outputs, reproducibility, and execution

Use these default output locations

```text
out/simulation/rgbd/reliability_tuning/<run_id>/<case_id>/
    dataset/
    truth/

out/analysis/rgbd/reliability/tuning/<run_id>/
    config.json
    manifest.json
    cases.csv
    candidate_weights.csv
    matches/<image_pair_id>.npz
    cues/<pair_prediction_id>.npz
    trials.csv
    selection.csv
    summary.csv
    subgroup_summary.csv
    trajectories.csv
    selected_weights.json
    report.md

out/plots/reliability_tuning/<run_id>/
    weight_search.png
    pose_errors.png
    subgroup_errors.png
    trajectories.png
```

`trials.csv` must identify split, source recording/frame, scene, pair, prediction bias, simulation seed, PnP seed, method, weight ID, and selection seed where applicable. Store full float precision in reusable data files.

Fingerprint source image bytes, ordered timestamps, calibration, simulation parameters, matching settings, cue settings, prediction values, code version, weight values, retain fraction, and PnP seed at the layer where each matters. Write cached artifacts atomically. A changed input must invalidate the affected layers. Resume only fully completed trials with matching identities.

A fresh run after deleting `out/` needs the tracked configuration and source bags or explicit extracts. Generated CSVs and prior evidence PNGs are optional regression references.

Proposed commands after implementation are

```bash
# Inspect configured sources, split membership, and source availability.
python -m scripts.analysis.rgbd.reliability.tune --list

# Exercise the complete workflow on a small profile.
python -m scripts.analysis.rgbd.reliability.tune --profile smoke

# Run the configured experiment and export the selected weights.
python -m scripts.analysis.rgbd.reliability.tune \
  --config data/experiments/reliability_tuning.json --jobs 2

# Replot data from a particular run.
python -m scripts.plot.reliability_tuning \
  --input out/analysis/rgbd/reliability/tuning/<run_id> \
  --out out/plots/reliability_tuning/<run_id>

# Apply the frozen artifact to a later real-video comparison.
poe wind-trajectory --bag 20261106_085224 \
  --weights out/analysis/rgbd/reliability/tuning/<run_id>/selected_weights.json \
  --out out/analysis/visual_inertial/wind_trajectory/tuned
```

Add `poe reliability-tune` and `poe plot-reliability-tuning` as direct aliases to the corresponding modules. The tune command should also accept `--out`, `--simulation-out`, `--source-root`, `--data`, and `--force` using existing repository conventions. Print the resolved paths and run ID.

## 9. Tests and acceptance

Mirror the module structure under `tests/` and add tests for the following behaviors.

- Default explicit weights reproduce current scores, selection IDs, and existing regression results.
- Alpha changes alter a deliberately conflicting pair of cues; common positive weight scaling preserves selected IDs in the supported range.
- Invalid/nonfinite weights fail clearly. The fixed-fraction rounding, tie order, and unscorable-match policy remain consistent across controls.
- Zero wind reproduces known planar correspondences. A zero-motion/zero-wind scene has identity truth. A moving-camera static-material scene obeys its exact relative transform.
- The forward and inverse material maps agree, the mask exterior stays static, and invalid borders have explicit visibility states.
- Unaligned depth follows the existing millimeter-to-meter and color-alignment convention.
- Every candidate uses the same descriptor matches, scorable set, prediction, and PnP trial seeds. Reweighting does not invoke feature matching again.
- Recording-level split overlap is rejected. Test losses cannot change candidate selection.
- Failed poses contribute the declared failure outcome. A candidate that succeeds on fewer pairs cannot win by dropping its failures from an error average.
- Changing source bytes, timestamps, weights, or simulation settings invalidates the appropriate cache and preserves valid unrelated caches.
- Replotting leaves numeric outputs unchanged and invokes no simulator or estimator.
- An empty-output smoke run builds inputs, searches, selects, evaluates held-out data, and writes a usable selected artifact. Repeating it reuses completed work.
- Passing the artifact through the real VO/wind entry point produces the same selected IDs as direct scoring on the same cached pair.

Run the repository unittest suite, Ruff check and format check, and strict Pyright after implementation. Keep code, comments, CLI text, and reports in English.

Acceptance requires a reproducible experiment and a truthful result. Save the outcome even when tuning provides no improvement.

## 10. Real-data confirmation after weights are frozen

Use the existing fixed-camera wind validation to display the single verified moving-leaf correspondence and same-frame static comparisons. Treat its small sample size explicitly in the report.

For moving-camera wind recordings, load segments from the existing label tables and compare the frozen weights against off/default/residual/random with the same input matches and declared retain fraction. Labels are existing project annotations and may include AI-generated judgments; record their provenance.

Compare success, retained match statistics, and raw-gyroscope rotation consistency. Save trajectories for visual comparison. A full-sequence visual-inertial reference fitted to SIFT measures agreement after fitting, so label that dependency in any displayed comparison. Use synthetic pose truth for the primary accuracy claim and weight selection.

## 11. Order of implementation

1. Add explicit weights and reusable match cues, then establish default-output regression parity.
2. Build the combined camera/deformation generator and verify its geometry, depth, visibility, and material correspondences.
3. Implement common candidates, baselines, trial seeds, pose metrics, and failure accounting.
4. Implement the configured 22-candidate search, recording split, deterministic selection, and selected-weight artifact.
5. Add output caching, resume behavior, the smoke profile, and commands.
6. Add plot-only consumers, weight-file propagation into VO/wind, and README examples.
7. Run the complete configured experiment, publish all measured comparisons, and preserve held-out results.

The implementer can complete these steps autonomously. They should report source/config paths, exact commands, measured results, and any deviation from this plan. Tuning temporal, persistence, depth, or appearance weights requires a follow-up experiment in which those cues vary and affect the intended estimator.
