# Reliability Filtering on Known Closed Camera Routes
## Implementation and Experimental Plan

### Goal

Build a reproducible closed-route RGB-D benchmark that can answer three different questions:

1. Does reliability filtering improve the estimated motion at each adjacent frame pair?
2. Does it improve the complete accumulated trajectory and the return to the true starting pose?
3. When it fails, is the bottleneck candidate matching, feature selection, depth/geometry, or the pose estimator's chosen consensus?

A successful implementation produces trustworthy positive or negative answers. It must not choose only favorable wind conditions, force an estimated path to close, or change truth to make the selector look effective.

Keep two primary figure types. Both compare exactly three series: Ground truth, RGB-D VO — Unfiltered, and RGB-D VO — Reliability filtered. Diagnostic baselines and oracle results belong in separate tables/figures.

This is a closed-route **odometry evaluation**. It does not implement a loop-closure detector, relocalization, endpoint anchoring, or pose-graph optimization.

---

## 1. Inspected repository and lessons from the previous experiment

Repository: /Users/liyunchen/Desktop/GrassVIO
Branch at inspection: feat/reliability-weight-tuning
HEAD at inspection: 6fbb78de0cede02cf9ad60a1bbfb27904ddf4756

There are uncommitted and untracked trajectory-evaluation changes. Preserve them. Do not reset, delete earlier outputs, commit, push, or switch branches without a separate request.

Existing reusable components:

| Component | Existing location | Required use |
| --- | --- | --- |
| Exact, near, and open planar routes | src/channels/rgbd/simulation/loop_route.py | Keep legacy definitions unchanged; use as sanity controls |
| Arbitrary camera views and common rendering | src/channels/rgbd/simulation/sequence.py | Generalize a public renderer accepting CameraViews and a realized wind field |
| Material deformation and known correspondences | src/channels/rgbd/simulation/wind_motion.py | Reuse and extend temporal control safely |
| Geometry and rotation-angle utilities | src/channels/geometry.py | Reuse conventions and stable angle computation |
| Reliability pair scoring and filtering | src/channels/rgbd/reliability/matches.py | Share the production mathematics |
| Frozen weights | data/experiments/reliability_trajectory_weights.json | Reuse unchanged, content-hashed |
| PnP-RANSAC and inlier indices | src/channels/rgbd/pose/pnp.py | Reuse, including original candidate-index mapping |
| Strict adjacent accumulation and metrics | src/channels/rgbd/trajectory/evaluation.py | Extend with RMSE/RPE/loop-return metrics |
| Current orchestration | scripts/analysis/rgbd/reliability/trajectory.py | Extract small reusable operations; do not copy its full CLI |
| Current CSV-only plotting | scripts/plot/reliability_trajectory.py | Reuse small drawing helpers and the corrected retention selection/color scales |

The earlier experiment was useful as a negative development result, but a closed path alone will not repair these limitations:

- A top-90% selector always deletes some scorable matches, including in a static scene.
- A large coherent moving patch can have high local consistency and therefore a high fused score.
- In a checked coherent example, about 63% of candidates moved. Even ideal removal of 10% of all candidates, all moving, would leave about (0.63-0.10)/0.90 = 59% moving candidates. Actual removal can be smaller because unscorable matches remain.
- PnP success means that a pose was returned, not that it was accurate.
- Periodic vegetation errors can partly cancel. A good endpoint can coexist with a poor intermediate trajectory.
- The existing selection path activates only spatial and deformation cues. Temporal, persistence, depth, and appearance cues remain neutral at 1.
- The previous development textures have already been inspected repeatedly. They cannot become a new held-out test by renaming the experiment.

The new design directly tests these limitations rather than merely generating a longer version of the same figure.

## 2. Scope and implementation boundaries

Implement:

- Known closed camera routes with known pose at every frame.
- Unsynchronized, independently seeded wind timing.
- Paired unfiltered/filtered estimation with shared matches.
- Clean-static diagnostic selection using synthetic correspondence truth.
- Residual-only and budget-matched random controls.
- Development-only selection of a filtering policy, with weights fixed.
- Frozen-policy confirmation on additional texture recordings.
- Single-lap and longer multi-lap evaluations.
- Readable frame-by-frame plots and full-path plots.
- Diagnostic evidence showing which material points are retained and used as RANSAC inliers.

Do not:

- Integrate real IMU measurements or fit an IMU path to SIFT.
- Add full temporal tracking or claim all six reliability cues were tested.
- Retune scoring weights in this task.
- Introduce a new monolithic experiment controller or project wrapper.
- Add hand-drawn or generative-AI result figures.
- Require the selected method to win as a condition of completing the work.
- Treat solver failure as zero motion or force a return to the start.

## 3. Input data and separation of development from confirmation

### 3.1 Tracked configuration

Add data/experiments/reliability_loop.json. Store routes, timing, wind parameters, sources, seed sets, prior-error conditions, policy candidates, engineering tolerances, presentation choices, and version IDs here.

Use a named experiment in data/experiments/sources.csv, with recording IDs only in tracked data/configuration. Do not hardcode a video in estimator or plot code.

The source is one RGB texture per recording. Actual recording camera motion or wind labels do not become synthetic motion truth.

### 3.2 Development sources

Use the already examined textures:

- 20260926_102608b, frame 20
- 20260926_155419, frame 20
- 20261007_075947, frame 30

These are explicitly development data.

### 3.3 Proposed confirmation sources

The following extracted source images exist at inspection and are not in the current reliability_tuning/reliability_trajectory source lists:

- 20260926_102631c, frame 20
- 20260926_102737a, frame 20
- 20260926_153825, frame 20

Before estimating any confirmation pose:

1. Confirm that these images were not used for weight/policy selection.
2. Inspect only source-image usability: correct size, readable texture, no extraction corruption.
3. Write the assignment, hashes, and selection rule to the tracked manifest.
4. Note that different recordings may show similar scenes; recording separation alone does not guarantee independent scene content.

Do not replace a confirmation source because its measured performance is inconvenient. If an image is technically unusable, record the exclusion before running pose evaluation and choose a replacement by a deterministic documented rule.

### 3.4 Frozen weights

Reuse the validated tracked artifact:

data/experiments/reliability_trajectory_weights.json

Current values: spatial 2.25, deformation 2.25, temporal 1.5, persistence 2.5, depth 0.6, appearance 1.5, baseline 2.2, radius 80 px, scales 4 px, minimum neighbors 4.

Record the artifact hash and preserve its provenance. The old validation-selected weights did not win overall on the previous test. This new experiment must not imply otherwise.

An empty out/ must be rebuildable from the bags or extracts plus tracked configuration, weights, and source manifests. Missing inputs must produce specific path/frame errors.

## 4. Camera routes

### 4.1 Primary route: smooth closed circle with changing orientation

Use a plane at world Z=0 and the existing downward-looking color camera at height 1 m.

Default: 121 frames at 33,333,333 ns intervals, 120 steps, about 4 seconds.

For frame k, let s = k/120 and u = 10s^3 - 15s^4 + 6s^5. Let theta = 2*pi*u.

World camera center:

C_w(k) = [0.10*sin(theta), 0.10*(1-cos(theta)), 1.0] m

Camera Euler parameters, interpreted through existing camera_pose_world():

- roll = 1.5*sin(2*theta) degrees
- pitch = 1.0*sin(theta) degrees
- yaw = 12.0*sin(theta) degrees

This route:

- returns to the original position and orientation;
- has zero analytic progress velocity at the endpoints;
- has changing per-frame translation and rotation, so the primary truth curves are informative;
- does not require the camera to point along the route tangent.

Do not add arbitrary variation merely to disguise a flat truth curve. The square control below legitimately has zero rotation.

A geometry-only preflight already checked this proposal using the existing renderer with no wind:

- 121 frames;
- sampled path length about 0.628157 m;
- minimum valid image fraction about 0.744414;
- endpoint center residual about 2.45e-17 m;
- endpoint rotation-matrix difference about 5.13e-17.

These are geometry checks, not accuracy results. Recheck the full configured wind/support cases.

### 4.2 Square control

Add a configurable 0.12 m square with 30 steps per side, 121 frames, fixed camera orientation, and exact return. Per-step displacement is 4 mm on each side.

Use it as a transparent, simpler control. Its true rotation is zero. Do not rewrite the old 15-steps-per-side route constants.

Report the corner direction changes explicitly. The primary smooth route is used for the principal performance evaluation.

### 4.3 Non-return controls

Retain exact/near/open sanity checks with independent truth:

- Exact return: zero terminal displacement and orientation difference.
- Near return: known nonzero terminal position and orientation, such as 2 cm and 2 degrees.
- Open route: known nonzero terminal displacement, such as 0.20 m.

These controls ensure that a successful registration or a visually similar frame is not silently converted into a closed path.

Do not modify the last estimated pose using the expected endpoint.

### 4.4 Longer evaluation

After freezing the policy, run a three-lap version of the primary route: 361 frames, 360 steps, about 12 seconds.

Continue the same estimated chain and the same wind time through every lap. Do not reset the pose or deformation clock at frames 120 or 240.

Record return errors at frames 120, 240, and 360. This exposes accumulation and cancellation that a single endpoint can hide.

## 5. Rendering and material truth

Every frame must be rendered from the original texture, its known absolute camera pose, and the current material deformation. Never recursively warp the previous rendered frame.

Render raw depth-camera optical-axis depth in uint16 millimeters, with depth_units = 0.001 m/count. Align once into the color frame before PnP and share the aligned array across branches.

Keep the same support masks in every method. Masks may remove rendering borders or unsupported source regions; they must not identify moving points for the actual selectors.

Require minimum valid image coverage 0.60. A configuration violating coverage is invalid and must produce an explicit diagnostic. Do not truncate a route or drop difficult frames to pass the check.

Save full precision absolute CameraViews, relative transforms, intrinsics, extrinsics, depth units, timestamps, realized wind parameters, support masks, and coverage.

### 5.1 Validate the generator before interpreting the model

Use independent mathematical fixtures to check:

- the absolute truth route and composed relative truth agree;
- pure rotation does not translate the true camera center;
- signs, axes, units, and multiplication order are correct;
- raw depth backprojects and reprojects consistently with the color camera;
- valid material points round-trip through the warp and its inverse;
- the field does not fold in the sampled support.

For deformation, sample the mapping Jacobian and numerical inverse round-trip. Require no detected fold and an inverse round-trip error below 1e-3 px on converged interior test points. Report unsupported/inverse-failed points separately.

A generator-validity failure is not evidence that reliability failed.

### 5.2 Known correspondence labels

For a source pixel, compute its true material destination and the destination under camera motion alone.

Label:

- dynamic when the additional pairwise material displacement exceeds 0.5 px;
- correspondence-correct when the observed target is within 1 px of the known material target;
- static-correct when both static and correspondence-correct;
- mismatched, invisible, and truth-unavailable as separate categories.

Also report sensitivity at a 3 px correspondence tolerance for comparison with old tuning. Do not pick the tolerance after seeing which method wins.

Truth labels are diagnostic. They must not alter the actual selectors' candidates, cues, or PnP inputs.

## 6. Wind conditions and timing

### 6.1 Controlled spatial conditions

Keep deformation amplitude and temporal distribution the same when comparing local versus coherent motion.

Default amplitude: 6 reference-texture pixels.
Local spatial wavelength: 96 reference-texture pixels.
Coherent outer decay rim: 64 pixels.

Core conditions:

1. none
2. local_low_area: nominal support fraction 0.35
3. local_high_area: nominal support fraction 0.65
4. coherent_low_area: nominal support fraction 0.35
5. coherent_high_area: nominal support fraction 0.65

These are nominal image support settings, not promises about the number of dynamic matches. Record actual support clipped to the image, actual dynamic candidate fraction per pair, and its per-sequence distribution.

A broad support may clip the image. Preserve and report the actual coverage; do not call nominal support the measured visible area.

For paired spatial conditions, derive matching field placement/direction/timing from the same independent seed policy. Changing coherence should not also silently change timing.

### 6.2 Avoid synchronized return artifacts

The previous field used an 8-frame sine starting at zero. A closed path whose length matches that cycle can accidentally return the wind to the same state.

For this experiment:

- choose wind period deterministically from a preregistered range such as 0.29-0.73 seconds using the field seed;
- choose a separate temporal phase uniformly in [0, 2*pi);
- use e(t) = sin(2*pi*t/period_s + temporal_phase);
- evaluate t from the saved timestamps;
- continue t across all laps;
- do not round periods to an integer frame count or synchronize them with route length.

The existing field.phase is a spatial phase. Do not reuse it accidentally as the new temporal phase.

The camera may return to the same pose while the deformed image differs. That is expected. Closed-route truth refers to camera pose, not pixel equality.

Implement backward-compatible defaults for existing callers, preserving their old period and zero temporal phase. Update loaders that currently cast period_frames to int if they handle the new experiment. Version the new serialization and cache identities.

## 7. Motion prediction supplied to scoring

The experiment uses synthetic auxiliary motion predictions, not a fitted real IMU trajectory.

Evaluate prescribed rotation errors 0, 0.5, and 1.0 degrees, with deterministic axes. All selectors that use a prediction must receive the same one.

Express errors in physical camera motion consistently:

1. R_pred = DeltaR @ R_gt.
2. dC_gt,a = -R_gt.T @ t_gt.
3. dC_pred,a = dC_gt,a for the core experiment.
4. t_pred = -R_pred @ dC_pred,a.

This holds predicted camera-center displacement exact while varying rotation. It is a new controlled-prior definition and must have a new version ID. The old experiment used t_pred = t_gt; do not silently claim both definitions are the same.

An optional separate sensitivity configuration can add a declared displacement-vector error, for example 1 mm. It must not be mixed into the core results without a labeled subgroup.

A zero-error prior is ideal information for aided selection. It does not make the PnP estimate equal truth: PnP still uses image matches and depth. Report this auxiliary-information assumption prominently.

Do not supply the predicted or true pose as a PnP initial solution or an endpoint constraint.

## 8. Methods and fair comparison

Detect and match SIFT once per image pair. Apply the existing matching/Lowe policy once. All ordinary methods share the same resulting ordered candidates, source depth, calibration, and pose settings.

Reuse the production scorer and estimate_pose(), including 2 px PnP-RANSAC and the existing refinement. Reset the PnP RNG to the same configured seed immediately before each solve, with process isolation for parallel execution.

Methods:

| Method | Role |
| --- | --- |
| unfiltered | All common candidates, standard PnP-RANSAC |
| fused_top90 | Frozen original reliability policy; mandatory reference |
| fused_selected | Development-selected policy, frozen before confirmation |
| residual_matched_budget | Rank by raw residual, retain exactly the same scorable count as the compared fused policy |
| random_matched_budget | Three reproducible random selections at the same scorable count |
| oracle_static_correct | Diagnostic only: use known static, correctly matched candidates |

Keep unscorable matches under the current policy in ordinary methods. For every method, record how many points are unscorable and the actual total fraction kept.

For score-cutoff policies, residual/random controls match the **actual** retained scorable count for each pair. Do not compare methods that silently use different deletion budgets.

Use random-selection seeds [11, 22, 33] and PnP seeds [11, 22]. Derive stable per-pair random seeds from explicit IDs, not Python's process-randomized hash().

### 8.1 Oracle diagnostic

The oracle uses truth labels only in this separately named branch. It is not deployable, not part of policy fitting, and not a strict mathematical lower bound on error.

It asks: can this same PnP/depth pipeline estimate the camera accurately when supplied clean static correspondences?

If fewer than six valid-depth clean-static candidates exist, mark oracle unavailable. Report their spatial distribution/occupied grid bins; do not manufacture points or quietly substitute a different route.

If needed, use a separate exact-correspondence geometry fixture to distinguish a solver/geometry issue from a failure to obtain enough clean image matches.

### 8.2 Diagnose RANSAC, not only final scores

Save every candidate with its original index, coordinates, truth labels, scores, selection decision, source-depth validity, and inlier decision for every compared method.

Map PnP inlier_indices through the selected subset back to the original candidate indices.

Report:

- dynamic fraction before filtering;
- dynamic fraction after filtering;
- fraction of correct static matches retained;
- mismatched fraction before/after;
- dynamic fraction among PnP inliers;
- inlier rate = inliers / selected candidates with valid source depth;
- median reprojection error;
- spatial coverage of selected candidates and inliers.

A high inlier rate alone must not be described as accurate motion.

## 9. Filtering-policy search, with weights fixed

The old top-90% policy remains a mandatory reference. Search on development sources only.

Candidate ranked policies: keep top 95%, 90%, 80%, 70%, or 50% of scorable candidates.

Candidate absolute policies: retain scorable candidates with fused score >= 0.50, 0.60, 0.70, 0.80, or 0.85.

These are different policy families. Store policy_kind and policy_parameter explicitly. A score threshold 0.80 is not 80% retention.

Keep unscorable matches under the existing ordinary policy, and allow a solve to fail if the selected set is insufficient. Do not fall back to unfiltered without recording that as a different method.

The absolute family is included to test whether forced deletion harms otherwise good static points. Its calibration depends on the frozen baseline/weights; do not reuse the same score cutoff for residual-only.

No weight tuning, cue-scale tuning, or hand-edited source masks are allowed in this search.

### 9.1 Preregistered selection rule

Use a position/rotation/endpoint objective, equally averaged across development textures and configured physical conditions:

J = 0.50 * position_RMSE/0.005
  + 0.25 * orientation_RMS_deg/0.1
  + 0.25 * terminal_position_error/0.005

Use a declared failure penalty, for example J=20 for incomplete trajectories. Failed runs remain in selection and reporting.

Eligibility requires:

- no worse completion than unfiltered;
- in each no-wind development condition, position RMSE no more than unfiltered + 0.5 mm and orientation RMS no more than unfiltered + 0.02 degrees;
- finite, valid estimates on the required comparison cases.

Treat these as engineering guardrails for this synthetic scale, not universal accuracy standards. Freeze their values before running selection.

Include unfiltered as an eligible operating-policy control. If no filtering policy improves the objective while satisfying the guardrails, record selection_status = no_supported_filtering_policy. Do not force a winner.

Break numerical ties in favor of less intervention/greater measured retention, then a deterministic policy ID.

Write policy_selection.json containing all eligible/ineligible candidates, development metrics, reasons, configuration/source/weight hashes, and the frozen choice before evaluating confirmation accuracy.

### 9.2 Confirmation

Run the frozen choice, the old top-90% reference, and the matched-budget residual/random controls on the reserved confirmation textures.

Do not use confirmation results to choose another threshold or source. If results remain negative, finish with that result and the diagnostic explanation.

If the selected operating policy is unfiltered, show the top-90% reference as the experimental filtering branch and explicitly state that no filtering policy was recommended. Do not label an identical unfiltered copy as a successful filter.

## 10. Metrics: accurate steps, accurate route, and correct return

All paths use the known first camera frame and meter scale. Do not fit any transform, scale, endpoint offset, or time warp.

Relative pose:
P_b = R_ba @ P_a + t_ba

Camera-center step in camera a:
dC_a = -R_ba.T @ t_ba

Accumulation:
T_b0 = T_ba @ T_a0

Accumulated center:
C_b^0 = -R_b0.T @ t_b0

Ground truth must be computed independently from absolute CameraViews, with composed truth only as a consistency check.

### 10.1 Per-pair and short-window errors

Save raw rotation matrices, translation, and signed camera-center displacement vectors.

Report:

- angle(R_est @ R_gt.T);
- norm(dC_est - dC_gt);
- displayed angle(R_est) and norm(dC_est);
- relative pose errors over fixed windows of 1, 5, and 15 frames when a continuous estimate exists.

Magnitude agreement alone does not establish axis/sign agreement. Do not compute accuracy as just the difference of plotted magnitudes.

### 10.2 Complete route

Primary position metric: RMSE of norm(C_est,k - C_gt,k) over scheduled, continuously reached frames after frame 0, with no fitted alignment.

Also report:

- position median, p95, and maximum;
- orientation RMS, median, and p95;
- terminal position error and terminal orientation error;
- estimated traveled distance versus true traveled distance;
- return errors at every lap boundary;
- adjacent-pair success, continuous-path completion, and last continuously reached frame.

Position median remains a descriptive statistic, not the sole new outcome definition.

### 10.3 Outcome definitions

Use separate explicit fields:

- position_improved: paired position RMSE is lower beyond tolerance;
- orientation_improved: orientation RMS is lower;
- endpoint_improved: terminal position error is lower;
- complete: scheduled endpoint reached;
- accurate_within_engineering_tolerance: all preregistered tolerances met.

Do not collapse disagreement into one ambiguous improved label. If position improves but orientation or endpoint degrades, report the tradeoff.

Suggested fixed engineering tolerances for this controlled benchmark:

- position RMSE <= 5 mm;
- orientation RMS <= 0.1 degree;
- terminal position error <= 5 mm;
- terminal orientation error <= 0.1 degree;
- complete path required.

These thresholds distinguish "less wrong" from "accurate enough under this declared test." They do not validate real-world accuracy.

A closed estimated endpoint does not imply a correct path. Near/open controls must retain their true nonzero endpoints.

### 10.4 Failures and aggregation

A failed adjacent step breaks the accumulated path from that frame onward. Do not bridge, restart, interpolate, or zero-fill. Later independent pair solves may still be logged.

Do not let a short failed prefix compete against a full trajectory as a lower-error success. Report common-prefix diagnostics separately and keep failures in whole-experiment outcomes.

Average metrics per route/texture/field realization before aggregating. Copies of unfiltered results across prior-error conditions are not independent data.

Report each confirmation recording separately and disclose the small number of independent textures. Repeated field/PnP seeds do not turn three textures into hundreds of independent scenes.

Any uncertainty interval must cluster by source recording; with only three confirmation sources, label broad/generalization claims as limited.

## 11. Diagnostic interpretation and decision rules

Use these observations to guide conclusions:

| Observation | Supported interpretation / next action |
| --- | --- |
| No-wind estimates fail engineering checks | Investigate renderer, matching, depth, calibration, pose convention, or planar conditioning before blaming reliability |
| No-wind ordinary estimates are good; clean-static oracle is good in wind; fused is bad | Selection is the bottleneck; inspect ranking and retained/inlier labels |
| Oracle is good and residual outperforms fused | Neighborhood fusion has not added useful information under that condition |
| Fused and random behave similarly | Deletion alone may explain the effect |
| Coherent moving points remain highly scored and dominate inliers | Evidence of the neighborhood model's coherent-motion ambiguity |
| Endpoint is close but intermediate RMSE is large | Cancellation, not successful trajectory recovery |
| More deletion removes static support and raises failures | Overaggressive policy / poor remaining spatial distribution |
| Even the oracle is inaccurate with enough distributed clean-static matches | Investigate pose/depth/geometry rather than tune the selector blindly |
| No policy passes development guardrails | Keep unfiltered as the operating choice; report unsupported filtering |

Produce concrete per-pair evidence for any causal explanation. A proposed mechanism without retained/inlier evidence must be labeled a hypothesis.

If this model remains ineffective on coherent motion, record that limitation. A residual gate, a full temporal tracker, or multi-motion estimation would be a separate model change, not a hidden addition to this benchmark.

## 12. Figures and explainable examples

### 12.1 Mandatory frame-by-frame figure

motion_comparison.png and .svg:

- left: adjacent rotation magnitude in degrees;
- right: adjacent camera-center displacement in millimeters;
- exactly truth, unfiltered, and the explicitly named filtering policy;
- horizontal axis elapsed seconds, with an optional correctly mapped frame-pair secondary axis;
- primary y axes include zero;
- readable labels, grid, sparse markers, and a legend outside data where possible.

For a narrow range such as translation near 8 mm, an explicitly labeled zoom inset is allowed. Never rely on a cropped scale without indicating it.

The smooth loop has changing true increments. The square control has true zero rotation and piecewise constant displacement; explain that explicitly.

Optional motion_errors.png/.svg uses full-matrix/full-vector errors, not just magnitude differences. Label zero as perfect error.

### 12.2 Mandatory complete-path figure

trajectory_comparison.png and .svg:

- ground-plane x-y in the first downward-looking camera frame;
- three curves on the same metric axes, equal scale;
- start/end markers and direction arrows at fixed progress points;
- true return and each estimated return visible;
- a second panel may show x-z height drift, with explicit "true camera height is constant" annotation.

Do not independently rescale the estimates or connect the last point to the start. A missing segment remains missing.

Provide per-frame position-error versus time as an optional diagnostic when an apparently good loop endpoint masks intermediate errors.

### 12.3 Diagnostic plots and video

For chosen development and confirmation examples, generate:

- a short preview.mp4 of the actual rendered RGB sequence;
- a truth-route animation or moving camera-position marker, generated from saved truth;
- match/inlier overlays showing static-correct, dynamic, mismatched, and unknown candidates;
- separate before-selection, after-selection, and PnP-inlier counts;
- score distributions by known material/correspondence class;
- policy summary plots with comparable axes and correctly centered shared color scales.

These are code-generated evidence from saved data. Store overlays/videos separately from the two primary charts.

### 12.4 Case selection and titles

Use a gallery that is understandable without parsing long IDs:

- reference no-wind case;
- typical local-wind case;
- typical coherent-wind case;
- declared best and worst cases by a specified metric.

Choose typical cases by median unfiltered difficulty within the subgroup, not by a favorable filtered improvement. If examples are selected after evaluation as best/worst, label that selection explicitly and retain all-case summaries.

Titles should show route, wind, prior error, and policy in readable form. Put long hashes/seeds/source paths in captions or metadata. Print 90%, not 0.90000000000000002.

Keep the default policy and selected policy in different case directories, each with three curves. Never put multiple orange filtering policies into one primary comparison panel.

Plotting reads saved tables only and never rerenders, rematches, scores, or solves poses.

## 13. Implementation architecture

Suggested focused additions:

- data/experiments/reliability_loop.json
- src/channels/rgbd/simulation/closed_routes.py
- extensions to simulation/sequence.py accepting an explicit route and field
- backward-compatible temporal-field extensions owned by simulation/
- src/channels/rgbd/reliability/selection.py for explicit ranked/score policies, if a separate module clarifies ownership
- extensions to trajectory/evaluation.py for RMSE/RPE/return metrics
- scripts/analysis/rgbd/reliability/loop.py
- scripts/plot/reliability_loop.py
- mirrored tests under tests/channels/... and tests/scripts/...

Keep geometry, scoring, matching, and PnP implementations shared. Extract narrow public helpers where the current analysis script embeds reusable logic. Do not import dozens of private analysis helpers or copy a 2,000-line experiment script.

Do not modify the production IMU convention or depth alignment to make this benchmark pass.

Keep the old open-route experiment and old synthetic-loop defaults numerically unchanged. Use new output/cache versions for any new route, temporal field, prior definition, policy family, or metric.

All project code, comments, reports, CLI text, and plots must be English and omit project-member names.

## 14. Outputs and reproducibility

Suggested layout:

out/simulation/rgbd/reliability_loop/<simulation_id>/<sequence_id>/
  dataset/rgb/
  dataset/depth/
  dataset/valid/
  dataset/rgb_timestamps.csv
  dataset/depth_timestamps.csv
  dataset/metadata.json
  truth/absolute_poses.csv
  truth/relative_poses.csv
  truth/material_field.json
  truth/coverage.csv
  input.json

out/analysis/rgbd/reliability/loop/<run_id>/
  inputs.json
  config.resolved.json
  weights.frozen.json
  sources.frozen.csv
  policy_selection.json
  cases.csv
  pairs.csv
  trajectories.csv
  match_diagnostics.csv
  inlier_diagnostics.csv
  summary.csv
  subgroup_summary.csv
  policy_comparison.csv
  calibration_checks.json
  failures.csv
  report.md
  commands.txt

out/plots/reliability_loop/<run_id>/
  index.md
  cases/<readable_case_id>/motion_comparison.png
  cases/<readable_case_id>/trajectory_comparison.png
  diagnostics/
  previews/

Use a structured/indexed format such as per-sequence compressed tables for huge match-level diagnostics if necessary. Do not keep every image/match from the whole experiment in RAM.

Cache identities must include all effective inputs:

- texture bytes and full source assignment;
- explicit CameraViews, timestamps, intrinsics, extrinsics, depth units;
- actual wind parameters, temporal phase/period, spatial field and renderer versions;
- observed candidate coordinates/order and matching settings;
- depth and prior matrices for cues;
- weights/baseline/scales and selection policy;
- retained candidate IDs, PnP settings/seed for solved poses;
- truth, failure flags, and metric versions for accumulated summaries.

A source revision plus "dirty" status is insufficient. Store hashes of relevant worktree source contents and resolved constants.

Changing a wind amplitude, calibration, or temporal period must not reuse an old rendered sequence under the same unchecked name. Reuse matches/poses when actual inputs and selected indices match, independent of the analysis profile label.

Summaries must contain only the current scheduled cases. Write atomic files/checkpoints and record failed jobs explicitly.

## 15. Execution profiles, cost control, and checkpoints

Long runs are authorized by the user's request. Efficiency should come from reusing identical work, not from skipping difficult cases.

Profiles:

1. smoke: one development texture, short primary loop, no wind plus one local and one coherent condition, one field/PnP seed, fixed top90. Wiring only; not policy selection.
2. calibration: full-length no-wind primary/square/non-return controls and mathematical fixtures.
3. diagnostic: development texture subset, full primary loop, all core wind types, fixed top90 and top70, residual/random/oracle, at least two temporal realizations.
4. development: all three development textures, full primary loop, all five wind conditions, field seeds [11,22,33], prior errors [0,0.5,1], PnP seeds [11,22], fused policy candidates.
5. confirmation: all three reserved textures with frozen policy and matched-budget baselines; also retain original top90 as an explicit reference.
6. long_run: three-lap routes on confirmation sources, same frozen settings and wind clock continued through all laps.
7. full: execute the above in dependency order and print exact output paths, without exposing a stage-number-based CLI.

Run calibration before expensive interpretation. If its geometry/accuracy checks fail, write diagnostics and mark dependent conclusions blocked rather than spending hours on an invalid benchmark. Do not alter tolerances to force the checks through.

An oracle availability limitation is reported as such; it does not automatically invalidate an entire wind condition.

During development policy search, solve only unfiltered and the fused candidates. Compute residual/random controls for the fixed diagnostic and frozen confirmation comparisons rather than repeating them for every candidate.

Before running, --dry-run must print:

- independent source counts;
- physical sequences, frames, distinct image pairs;
- prior/policy/PnP repeats;
- an upper bound on pose solves and estimated disk use;
- which work can be reused.

For scale, three sources x five winds x three field seeds = 45 single-lap sequences, or 5,400 distinct adjacent pairs at 121 frames. Ten candidate policies x three prior conditions x two PnP seeds imply up to 324,000 filtered solves before identical-subset deduplication, plus 10,800 unfiltered solves. Report that explicitly.

Use measured smoke/calibration timings for a rough runtime estimate. Do not promise a fixed completion time before measuring.

Checkpoint after each physical sequence or smaller safe batch. Resume completed content-addressed tasks after interruption; do not silently rerun everything or treat partial output as a complete report.

## 16. Acceptance and tests

Meaningful tests must cover:

1. Exact return of primary/square truth; nonzero near/open truth.
2. Noncommuting rotation/translation composition, signed steps, and camera centers.
3. Independent absolute truth versus accumulated relative truth.
4. Multi-lap accumulation without resets at returns.
5. Wind clock continuity, fractional periods, independent temporal phase, and negative half-cycles.
6. Material forward/inverse consistency, no sampled fold, and visibility handling.
7. Color/depth calibration and exactly-once alignment.
8. Actual selectors never consume truth labels; the oracle branch is explicit.
9. Original candidate-index mapping through selection and PnP inliers.
10. Residual/random budgets match each compared fused policy.
11. Score threshold and retention fraction are different policies.
12. All-keep selection equals unfiltered exactly.
13. A failed step breaks accumulation, remains missing, and does not benefit a completion metric.
14. A path returning to its start while wandering far in between is not labeled accurate by endpoint alone.
15. A known wrong rotation with the same magnitude fails the full-matrix error test.
16. Policy selection cannot read confirmation metrics; sources/choice are frozen first.
17. A fresh empty output tree works from tracked inputs and extracts/bags.
18. Changed field/calibration/source/policy/seed/timestamp inputs invalidate the correct cache layers.
19. Resume and summary scheduling reject stale cases.
20. Plots have the intended three named series, correct units, comparable scales, missing-data gaps, readable titles, and coordinates equal to saved data.

Run the repository checks:

    python -m unittest discover -s tests -t .
    ruff check src scripts tests preview
    ruff format --check src scripts tests preview
    pyright
    git diff --check

Also run regressions for the existing open-route smoke and old synthetic-loop controls. Preserve old analysis tables and outputs read-only.

Acceptance requires:

- a valid benchmark and independently checked numerical pipeline;
- actual diagnostic/development/confirmation runs or an explicit blocker with evidence;
- both mandatory plot types from real saved outputs;
- all scheduled successes/failures and negative cases reported;
- no claim of improvement unless supported by the frozen confirmation comparison.

The filtering method is allowed to fail. Implementation correctness and method effectiveness are separate acceptance items.

## 17. Proposed commands after implementation

These are targets; they do not exist until implemented.

    python -m scripts.analysis.rgbd.reliability.loop --list
    python -m scripts.analysis.rgbd.reliability.loop --profile full --dry-run
    python -m scripts.analysis.rgbd.reliability.loop --profile smoke --jobs 2
    python -m scripts.analysis.rgbd.reliability.loop --profile full --jobs 4

Allow independent reruns:

    python -m scripts.analysis.rgbd.reliability.loop --profile calibration --jobs 2
    python -m scripts.analysis.rgbd.reliability.loop --profile diagnostic --jobs 4
    python -m scripts.analysis.rgbd.reliability.loop --profile development --jobs 4
    python -m scripts.analysis.rgbd.reliability.loop --profile confirmation --selection <policy_selection.json> --jobs 4
    python -m scripts.analysis.rgbd.reliability.loop --profile long_run --selection <policy_selection.json> --jobs 4

Drawing:

    python -m scripts.plot.reliability_loop --input <analysis-directory>
    python -m scripts.plot.reliability_loop --input <analysis-directory> --list
    python -m scripts.plot.reliability_loop --input <analysis-directory> --case <case-id>

Add direct Poe aliases:

- reliability-loop
- plot-reliability-loop

Support --config, --sources, --weights, --source-root, --data, --simulation-root, --out, --jobs, --force, --resume, and --dry-run with clear ownership. Frozen confirmation must require the matching selection artifact.

## 18. Final report requirements

Answer in this order:

1. Did the simulation, depth, correspondence, and truth checks pass?
2. Can clean static matches recover the correct camera path?
3. Which policy, if any, was supported by development data?
4. On reserved textures, are steps, complete paths, and loop returns more accurate?
5. Is the effect better than residual-only and budget-matched random removal?
6. What happens when coherent moving points dominate?
7. What changes over three laps?
8. What is still unproven about real grass/IMU recordings?

Include absolute errors as well as changes. Use explicit names: position_RMSE, orientation_RMS, terminal_error, completion, and accurate_within_tolerance. Do not use "successful" as shorthand for accurate.

Present one effective example and one failure example if both exist, selected by declared rules, alongside complete subgroup summaries.

State that these are planar texture-deformation simulations, not a physical 3D model of grass. If no policy generalizes, preserve that result and identify the supported bottleneck instead of selecting a more favorable plot.

## 19. Cursor handoff

Read this plan and inspect the current worktree. Implement the benchmark using existing simulation, scoring, PnP, and geometry code, preserving prior experiments and uncommitted changes.

Work in the listed dependency order: tracked inputs and route truth, calibration checks, paired diagnostic estimation including the oracle/inlier evidence, development-only policy selection, frozen confirmation, longer loops, and CSV-only plots.

Run the planned experiments with resumable checkpoints. Long runtime is acceptable. Do not stop after tests or a smoke result and claim the main experiment is complete. If a validity gate fails, provide a concrete diagnosis and mark dependent results blocked; do not force an improvement.

Produce both primary three-series figures, rendered-sequence previews, diagnostic evidence, clear English reports, and copyable Python/Poe commands. Do not commit or push.

