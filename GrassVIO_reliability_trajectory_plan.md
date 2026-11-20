# Synthetic Ground-Truth Evaluation of Reliability-Filtered RGB-D Trajectories

## 1. Purpose and decisions

Implement an evaluation, not another weight search. Determine whether the frozen reliability selector improves camera-motion estimates and their accumulated trajectory on synthetic wind sequences with known camera poses.

Deliver two primary figure types. Every panel that compares estimates must contain these same three series:

1. **Ground truth**
2. **RGB-D VO — Unfiltered**
3. **RGB-D VO — Reliability filtered**

The primary comparison uses SIFT, frozen weights, and retention 0.90. A separate retention experiment compares 1.00, 0.95, 0.90, 0.80, and 0.70. These mean deleting 0%, 5%, 10%, 20%, and 30% of **scorable** matches. Unscorable matches remain present under the existing selection policy.

Do not use real-recording IMU trajectories, fit IMU parameters, run loop detection, require a return to the start, or change the scoring formula in this task. Synthetic camera poses supply the reference.

The result may show improvement, no improvement, or degradation. Implement and report every scheduled condition without choosing favorable cases afterward.

## 2. Repository inspection and verified current state

Inspected repository: /Users/liyunchen/Desktop/GrassVIO
Current branch: feat/reliability-weight-tuning
Inspected HEAD: 8b4673fe4063b0af3ef189c0c19cbdc0e6798ac4

There are uncommitted tuning changes and untracked implementation files. Preserve them. This plan does not authorize committing, pushing, deleting old experiments, switching to main, or resetting the working tree. Reinspect current code before implementation because the worktree can change.

Relevant existing modules:

| Module | Existing functionality | How to use it |
| --- | --- | --- |
| src/channels/geometry.py | relative_transform, compose_pose, camera_center, rotation_angle_deg, full-precision formatting | Use these conventions and helpers |
| src/channels/rgbd/simulation/wind_motion.py | MotionProfile, WindProfile, WindField, sequence_views, render_view, known material correspondence, biased prediction | Reuse the renderer and deformation definitions |
| src/channels/rgbd/simulation/loop_route.py | CameraView, depth-camera depth rendering | Reuse CameraView and render_unaligned_depth_mm; the experiment is not a loop test |
| src/channels/rgbd/simulation/files.py | Image/timestamp writers; 33,333,333 ns frame interval | Reuse |
| src/channels/rgbd/reliability/matches.py | match_cues, fuse_match_cues, filter_scored_matches, kept_scorable_count | Use one candidate list for both branches |
| src/channels/rgbd/reliability/config.py | Versioned WeightArtifact and validation | Load a frozen artifact |
| src/channels/rgbd/pose/pnp.py | estimate_pose; PnP-RANSAC with 2 px threshold | Keep the estimator unchanged |
| src/channels/rgbd/trajectory/odometry.py | Production VO and chain_frames | Reuse geometry; do not invoke its default IMU-dependent selector or its bridge behavior |
| scripts/analysis/rgbd/reliability/tune.py | Five-frame simulation, cached SIFT/cues/poses, truth labeling, chaining, selection bookkeeping | Reuse focused public helpers after extracting them when needed; do not run a search |
| scripts/plot/reliability_tuning.py | Plots old search tables | Leave existing outputs intact; its plot is not the requested three-series comparison |
| src/extract/recording.py | ensure_extract | Extract missing source images from local bags |

Important integration facts:

- Production estimate_between() currently obtains selection predictions from recording IMU. The new simulator must explicitly provide a synthetic motion prediction instead. Calling production run() on a synthetic directory without IMU would leave filtering inactive.
- Production chain_frames() can retry from the last successful frame and bridge a gap. The new primary evaluation must use adjacent pairs only and must not bridge.
- tune.py already writes five-frame trajectories, but those are too short for the requested path evaluation and are not a substitute for the new longer experiment.
- Current pair fusion sets temporal, persistence, depth, and appearance cues to 1.0. Only spatial and deformation weights affect this selector. Label it as a two-frame reliability selector in reports.
- The source scene is a textured plane with tangential texture deformation. It does not simulate full 3D grass geometry, occlusion, sensor noise, or real IMU errors.

A geometry-only preflight rendered 33 frames with simulation seed 11 and none/strong/coherent wind. Minimum valid image fractions were approximately:

| Motion | Minimum valid fraction |
| --- | ---: |
| stationary | 0.942 |
| translation | 0.795 |
| rotation | 0.781 |
| combined | 0.701 |

These are support checks, not pose-performance results. Validate all generated sequences again during implementation.

## 3. Freeze inputs so an empty out/ is reproducible

### 3.1 Sources

Add a named experiment, reliability_trajectory, to data/experiments/sources.csv:

| Recording | Source frame | Role |
| --- | ---: | --- |
| 20260926_102608b | 20 | texture |
| 20260926_155419 | 20 | texture |
| 20261007_075947 | 30 | texture |

Resolve these rows through configuration. Do not put recording IDs into estimator or plotting code. Accept an explicit alternative source table/configuration.

These three textures have already been used and inspected during weight tuning. This experiment is a **development evaluation on reused source textures**, not a new untouched test set. Do not label it a new held-out test. If later work selects a retention rate from these results, confirm it on additional source recordings chosen before seeing their evaluation results.

### 3.2 Weights

Freeze the current version-2 full-search artifact:

out/analysis/rgbd/reliability/tuning/full-034c60438dee/selected_weights.json

Copy its complete validated content into a tracked input:

data/experiments/reliability_trajectory_weights.json

Add a small provenance note in the experiment config or adjacent documentation: original run ID, validation-selected alpha 0.5, and the fact that the prior held-out test did not demonstrate overall improvement.

Frozen values:

- spatial: 2.25
- deformation: 2.25
- temporal: 1.5
- persistence: 2.5
- depth: 0.6
- appearance: 1.5
- baseline: 2.2
- residual/spatial/deformation/temporal scales: 4.0 px
- radius: 80 px
- minimum neighbors: 4
- original retention: 0.90

Keep the existing artifact schema. Record evaluation retention separately when the retention sweep overrides it; do not rewrite the artifact to imply that a new value was tuned.

The default run must not depend on a file under out/. An explicit --weights alternative is allowed and must change the run identity. Never silently fall back to different weights.

### 3.3 Configuration and profiles

Add data/experiments/reliability_trajectory.json. Store all experiment choices here:

- source experiment/table
- weights path
- frame count and interval
- camera motion definitions
- wind profiles and parameters
- simulation and PnP seeds
- prediction biases and axis-generation policy
- primary retention and retention-sweep values
- validity border and minimum coverage
- plotting defaults
- metric definitions/version

Use paths relative to the repository or configuration file consistently and document resolution.

Profiles:

| Profile | Frames | Motions | Winds | Biases (deg) | Seeds | Purpose |
| --- | ---: | --- | --- | --- | --- | --- |
| smoke | 9 | stationary, gentle_arc | none, strong, coherent | 0, 1 | simulation 11, PnP 11 | End-to-end wiring and one complete wind cycle |
| main | 33 | stationary, translation, rotation, combined, gentle_arc | none, strong, coherent | 0, 0.25, 0.5, 1 | simulation 11, PnP 11 | Main three-series comparison |
| retention | 33 | Same as main | Same as main | Same as main | Same as main | Reuse main inputs, add retention comparisons |

Smoke uses the first source in the configured source table. Main/retention use all configured sources. A --bag filter selects matching texture recordings without changing source definitions.

Main retains only 0.90. Retention evaluates [1.00, 0.95, 0.90, 0.80, 0.70]. Optional additional seeds can be supplied in configuration; do not expand the default runtime without reporting the planned work.

With three sources and the main profile above, there are 45 rendered sequences, 1,440 distinct adjacent image pairs, and 180 sequence/bias/PnP cases. At one PnP seed, there are at most 1,440 unfiltered solves and 5,760 filtered solves before identical-subset deduplication. A full retention sweep has at most 24,480 solves total including the reusable unfiltered solves. Print counts with --dry-run; do not promise runtime before measuring smoke.

## 4. Synthetic sequences and ground truth

### 4.1 Camera trajectories

Reuse the existing per-frame motion profiles unchanged:

- stationary: no camera motion
- translation: world displacement (0.008, 0, 0) m per frame
- rotation: Euler increments (0.2, 0.1, 0.3) degrees per frame
- combined: displacement (0.008, -0.004, 0) m and the same Euler increments per frame

Add a configurable gentle_arc profile as an open curved-path example. It is useful for seeing complete-path differences; it is not a closed-loop test.

For frame k among N frames, s = k/(N-1), theta = s*pi/4:

- world camera center = (0.25*sin(theta), 0.25*(1-cos(theta)), 1.0) m
- camera Euler parameters = (0, 0, 8*s) degrees
- construct camera orientation with existing camera_pose_world()

Expose parameters such as radius, arc angle, and yaw span in configuration. Do not change the meanings of existing motion profiles or old simulation cache identities.

All frames are independently rendered from the same reference texture and their absolute known camera pose. Never generate a long sequence by repeatedly warping the previous rendered image.

### 4.2 Wind

Reuse the corrected signed-envelope implementation:

- none: zero deformation
- strong: existing local nonrigid wind, amplitude 6 px, wavelength 64 px, nominal support fraction 0.50
- coherent: existing common-direction interior, amplitude 6 px, nominal support fraction 0.60, 64 px outer decay rim

Use period 8 frames. Nine frames cover one full period; 33 cover four periods. The negative half-cycle must move in the opposite direction rather than being clipped or rejected.

Keep the deformation anchored in reference material coordinates while the camera moves. Camera motion must not move the material support independently.

Record both nominal support and the actual fraction of matched points with additional pairwise material motion exceeding 0.5 px. These are different quantities.

### 4.3 Depth and validity

Render depth with render_unaligned_depth_mm(). Depth is depth-camera optical-axis depth, uint16 millimeter counts, with depth_units = 0.001 m/count.

Align that depth into the color frame once per source frame, then share the aligned array between branches. Use the existing depth alignment and PnP units.

Use the same rendered validity mask for candidate eligibility in both branches. A mask may exclude synthetic borders or regions without source support. It must not encode which points are moving, correctly matched, or desirable.

Write per-frame coverage to a table. Require finite poses and minimum valid image coverage 0.60 for the scheduled profiles. A geometry/configuration violation is an explicit error; do not quietly shorten a route or skip a difficult sequence. Pose estimation failure is an experimental outcome, not a geometry error.

### 4.4 Truth versus auxiliary prediction

Store known absolute and relative camera poses under truth/. Estimators must never receive the correct matched destination, material-motion label, or a truth-filtered subset.

The reliability selector requires a camera-motion prediction. For this controlled experiment, generate it with the existing rule:

R_pred = DeltaR(bias) @ R_gt
t_pred = t_gt

Use deterministic bias axes and record them. The auxiliary prediction comes from known synthetic motion plus a prescribed rotation error. Zero bias is an ideal prediction condition; translation prediction error remains zero.

State this clearly in reports. It evaluates filtering under controlled prediction quality and is not an evaluation of an independent IMU system.

Place generated predictions in a separate estimator-facing predictions table. The pose solver itself receives only observed matches, measured synthetic depth, and camera intrinsics. Truth correspondence annotations are used after selection for diagnostics.

## 5. Fair paired estimation

For every adjacent pair a -> b:

1. Read RGB images and common support masks.
2. Detect/match SIFT once; apply the existing matching and Lowe-ratio policy once.
3. Preserve this candidate list and original candidate ordering.
4. Align source depth once.
5. Compute cues once per prescribed prediction condition.
6. Solve the unfiltered candidate set.
7. Score with the frozen weights, retain the configured fraction of scorable matches, keep all unscorable matches, and solve that subset.

Reuse estimate_pose() with the same 2 px RANSAC threshold, minimum point count, refinement, and units in both branches. Do not preselect candidates using ground-truth motion labels or correspondence errors.

Set the PnP random seed immediately before each solve. Both branches use the same configured seed. If solving in parallel, use worker processes or another isolation mechanism that avoids racing OpenCV's global RNG.

If both branches keep exactly the same indices, reuse the exact same solve result. In particular, retention 1.00 must produce the same raw pose, derived metrics, and trajectory as unfiltered, including in failure cases.

Unfiltered results do not depend on auxiliary prediction bias or retention. Reuse them across those cases. A score-only setting change must not force rerendering or rematching.

Save candidate count, valid-source-depth count, scorable/unscorable count, kept count, actual total retention, inlier count/rate, and reprojection diagnostics.

The primary three-series charts contain only the two estimated methods plus truth. Additional residual/random baselines can be added later as a separate experiment; they are not required for this implementation.

## 6. Coordinate conventions, accumulation, and failure policy

### 6.1 Relative pose

Use:

P_b = R_ba @ P_a + t_ba

Translation t_ba is in meters in camera b coordinates. The camera-center displacement in frame a is:

dC_a = -R_ba.T @ t_ba

Do not add raw t vectors to make a trajectory.

### 6.2 Accumulated pose

Initialize frame 0 to identity rotation and zero translation. Accumulate:

T_b0 = T_ba @ T_a0

Equivalently:

R_b0 = R_ba @ R_a0
t_b0 = R_ba @ t_a0 + t_ba

Camera center in the first camera frame:

C_b^0 = -R_b0.T @ t_b0

Ground truth must be obtained directly from known absolute CameraViews relative to view 0. It may also be accumulated as an independent consistency check, but the evaluator must not rely solely on the same accumulator to create both truth and estimates.

All three paths share the first camera frame and the same metric scale by construction. No endpoint anchoring, scale fitting, Procrustes/Umeyama alignment, orientation fitting, or reference-path fitting is allowed.

### 6.3 Failures

Attempt only adjacent pairs. Save an explicit failure row if PnP cannot solve.

Continue computing later independent adjacent pairs for the frame-by-frame table, but once a method has a missing step, its accumulated path is unavailable from that point onward. Do not bridge, restart, interpolate, or fill a failed step with zero.

Keep truth and the other method's available path visible through their actual lengths. State the failed frame and last continuously reached frame. Report both per-pair success and continuous-trajectory completion.

## 7. Required figures

All text, comments, legend entries, and report text in the implemented project must be English. Use fixed colors/styles across plots:

- Ground truth: black dashed, circle markers
- RGB-D VO — Unfiltered: blue, square markers
- RGB-D VO — Reliability filtered: orange, triangle markers

Use three series even when they overlap. Choose line widths, alpha, and sparse markers so overlapping lines remain recognizable. A genuinely zero stationary reference is valid; a missing estimate must be a gap, never zero.

Each figure identifies source texture/frame, sequence ID, motion, wind, frame count, prediction bias, PnP seed, frozen weights/weight fingerprint, and retention.

### 7.1 Figure A: frame-by-frame motion

File: motion_comparison.png and motion_comparison.svg

One row, two panels, exactly three compared series per panel:

| Panel | Quantity | Unit |
| --- | --- | --- |
| Left | angle(R_ba), the magnitude of rotation between adjacent frames | degrees |
| Right | norm(-R_ba.T @ t_ba), the camera-center displacement between adjacent frames | millimeters |

Horizontal axis: frame pair index, with a label explaining that index k means k -> k+1. Also save pair start/end timestamps and elapsed seconds; an optional correctly mapped secondary time axis is acceptable.

Both plotted quantities are **per-pair increments**, not cumulative position, speed, or cumulative orientation. Do not plot norm(C_k) against single-step RGB-D displacement.

Truth comes from each pair's known relative transform. Estimated values come from their own saved relative transforms.

Use a common y scale for the same quantity in the panels being directly compared, grids, readable legends, and nonclipped labels. A constant truth increment may legitimately be a horizontal line.

Magnitude curves alone hide sign/axis errors. Therefore the numeric evaluation must also compare full rotation matrices and displacement vectors, as specified below.

### 7.2 Figure B: complete trajectory

File: trajectory_comparison.png and trajectory_comparison.svg

Show the complete camera-center path, with the same three series.

Use two projections by default:

1. Camera x-y: ground-plane projection for this downward-looking synthetic camera.
2. Camera x-z: height/vertical-plane projection.

Use equal meters-per-pixel within each panel, all paths on the same axes, labeled meters, grid, and start/end markers. The first-camera z axis points along the viewing direction; do not label x-z as the ground plane for this simulator.

A stationary or pure-rotation truth path collapses to one camera-center location. Show its marker and retain the estimate's drift; do not invent a nonzero reference line to make the figure look populated.

An optional 3D view may be added, but is not required. Do not replace the common-scale comparison with independently normalized panels.

### 7.3 Presentation case selection

Do not automatically plot only the best improvement. The analysis writes all cases to a manifest.

For default presentation figures, select deterministically from configuration:

- all configured source textures
- gentle_arc
- none, strong, coherent wind
- biases 0 and 1 degrees
- first configured simulation/PnP seed
- retention 0.90

This produces 18 case pairs of figures for the default three sources. --case selects a manifest case; --all-cases explicitly requests the full figure set. An optional list of best/middle/worst cases may supplement, but must use a declared metric and show how cases were chosen.

Plots must read saved tables only. Regenerating plots must not invoke rendering, matching, scoring, PnP, or integration.

## 8. Accuracy metrics and interpretation

Compute metrics from full-precision saved values. Use stable small-angle rotation_angle_deg(), not clipped arccos alone.

### 8.1 Per-pair metrics

For each successfully estimated pair:

- rotation discrepancy: angle(R_est @ R_gt.T), degrees
- camera-center displacement vector error: norm(dC_est - dC_gt), meters
- plotted rotation magnitude: angle(R_est), degrees
- plotted displacement magnitude: norm(dC_est), meters

Do not use the absolute difference of magnitudes as the main position/rotation accuracy metric.

Report median and p95 errors, success count/attempt count, and reasons for failed pairs.

### 8.2 Accumulated trajectory metrics

For a continuously reached frame k:

- position error: norm(C_est,k^0 - C_gt,k^0), meters
- orientation discrepancy: angle(R_est,k0 @ R_gt,k0.T), degrees
- position RMSE over reached frames
- position median and p95
- orientation median and p95
- end position/orientation errors, only when the scheduled final frame is reached

Call the RMSE "position RMSE in the known first-camera frame." If calling it ATE, explicitly state that no fitted alignment is applied.

Report each method's own continuous prefix and a **common continuous prefix** used for paired comparison. Exclude frame 0 from summary accuracy distributions so the forced zero-origin sample does not improve scores artificially. Include it in path plots.

Completion is part of performance. A lower error obtained by failing early is not a win. If a method does not reach the scheduled last frame, its scheduled-end error is unavailable, not the last available error.

### 8.3 Aggregation

Compute metrics per sequence/condition before summarizing across textures, simulation seeds, and PnP seeds. Keep wind type and prediction bias separated in subgroup tables.

Do not treat copied unfiltered results at four bias settings as four independent observations. Report unique sequences and unique pair counts. For overall summaries, average equally across configured physical conditions instead of allowing match counts or duplicated baseline rows to determine weights.

Report paired differences filtered minus unfiltered. Negative error differences indicate improvement. Include wins/ties/losses across complete matched cases with an explicit small numerical tie tolerance.

Do not claim one winner if position, orientation, and completion disagree. Report the tradeoff directly. This task does not introduce a newly optimized composite loss or pick weights.

## 9. Retention experiment: the "threshold" comparison

The requested threshold comparison should first vary the **retention fraction**, consistent with the existing pipeline. It is not yet a fixed sigmoid cutoff such as reliability < 0.5.

- Main result remains the prespecified 0.90 retention.
- Sweep [1.00, 0.95, 0.90, 0.80, 0.70] using the same frozen weights.
- Keep the same source images, candidate matches, depth, auxiliary prediction, PnP seeds, and pose settings at each retention.
- Record exact selected index lists, because ceil rounding and unscorable matches affect actual deletion.
- Keep all unscorable matches under the existing policy.
- Retention 1.00 is an exact unfiltered sanity check.
- Never optimize the weights separately for every retention in this task.

Write retention_summary.csv with the per-pair/trajectory metrics above, completion, actual fraction kept, and delta versus unfiltered.

Add retention_comparison.png/svg as an auxiliary summary heatmap or table-style figure showing error change and completion by retention, separated by wind and bias. Keep the two primary figure types at three series; a requested retention value gets its own pair of primary figures.

These previously examined textures are development data. A retention selected by these results is a candidate for future confirmation, not a demonstrated held-out improvement.

Do not add an absolute-score threshold mode now. That would mix score calibration, baseline, and penalty scaling with the ranked-selection question and requires a separate design.

## 10. Implementation layout and public interfaces

Use existing package ownership. Do not create a new top-level project wrapper, shared package, experiment mega-controller, or IMU dependency.

Suggested additions:

| Path | Responsibility |
| --- | --- |
| data/experiments/reliability_trajectory.json | Configurable profiles and sources |
| data/experiments/reliability_trajectory_weights.json | Frozen tracked weight artifact |
| src/channels/rgbd/simulation/sequence.py | Reusable sequence serialization from CameraViews and WindField, extracted if needed |
| src/channels/rgbd/trajectory/evaluation.py | Strict adjacent-pair accumulation and independent truth-based metrics |
| scripts/analysis/rgbd/reliability/trajectory.py | Orchestrate simulation, paired estimation, tables, and reports |
| scripts/plot/reliability_trajectory.py | Read saved tables, produce the requested plots |
| tests/channels/rgbd/simulation/test_sequence.py | New serialization/arc/cycle tests as needed |
| tests/channels/rgbd/trajectory/test_evaluation.py | Geometry and failure semantics |
| tests/scripts/analysis/test_reliability_trajectory.py | Scheduling, cache, cold-start, selection |
| tests/scripts/plot/test_reliability_trajectory.py | Plot semantics and data-only drawing |

If a compact generic pair-solving helper is needed by tune.py and this script, put it in the owning RGB-D package with a typed public interface. Keep configuration, search selection, and CLI logic out of src.

Do not import a long list of private tune.py helpers into the new script. Extract only genuinely reusable operations and preserve existing tuning results. A small compatibility wrapper in tune.py is acceptable when needed for existing callers/tests.

Avoid adding public classes purely to wrap one function. Use small typed dataclasses for SequenceSpec, PairResult, TrajectoryEvaluation, or equivalent records when they clarify data contracts.

The existing production odometry CLI need not change. This controlled evaluator may call match_cues/fuse_match_cues/filter_scored_matches/estimate_pose directly. It must share those mathematical implementations with production.

## 11. Files, outputs, caches, and commands

Default output layout:

out/
  simulation/rgbd/reliability_trajectory/<simulation_id>/<sequence_id>/
    dataset/rgb/
    dataset/depth/
    dataset/valid/
    dataset/rgb_timestamps.csv
    dataset/depth_timestamps.csv
    dataset/metadata.json
    truth/poses.csv
    truth/relative_poses.csv
    truth/field.json
    truth/coverage.csv
  analysis/rgbd/reliability/trajectory/<run_id>/
    config.resolved.json
    weights.frozen.json
    inputs.json
    cases.csv
    pairs.csv
    trajectories.csv
    summary.csv
    subgroup_summary.csv
    retention_summary.csv
    report.md
    commands.txt
    cache/
  plots/reliability_trajectory/<run_id>/
    index.md
    <case_id>/motion_comparison.png
    <case_id>/motion_comparison.svg
    <case_id>/trajectory_comparison.png
    <case_id>/trajectory_comparison.svg
    retention_comparison.png
    retention_comparison.svg

Nested dataset/ above is a generated dataset inside out/simulation, not a repository-root dataset/ output.

Analysis writes numeric tables/reports; plotting is an explicit second command. Analysis prints the resolved run ID, output locations, and exact plotting command.

### 11.1 Tables

Store full-precision rotation matrices and translations, not only rounded magnitudes.

- cases.csv: case ID, source/frame, geometry/deformation IDs, motion/wind, seeds, bias/axis, retention, weights hash, frame count, output/input paths.
- pairs.csv: one row per case/method/adjacent pair, frame_a/frame_b/timestamps/time, raw relative R/t, step center dx/dy/dz, displayed magnitudes, truth values/errors, selection/inlier diagnostics, success/reason.
- trajectories.csv: one row per case/method/frame, timestamp, cumulative R/t and center x/y/z, truth pose, reached flag and full-vector/full-matrix errors.
- summary.csv: per-case paired summary, each method's completion and common-prefix metrics.
- subgroup_summary.csv: source/motion/wind/bias subgroups and unique counts.
- retention_summary.csv: per-retention accuracy/completion and actual retention.
- inputs.json: hashes, generator/metric versions, calibration, source file bytes, config, frozen weights, seed policy, source revision and relevant worktree source hashes.

Use consistent method identifiers such as ground_truth, unfiltered, filtered. A single explicit ground-truth series per case must be available to the plotter, regardless of whether stored once or via truth columns.

### 11.2 Cache correctness

Identify caches by everything that can affect that layer:

- rendering: texture bytes, CameraViews, intrinsics/extrinsics, image shape, depth units, timestamps, wind parameters/seed/full signed envelope, validity/border, renderer version
- matching: both rendered image contents, eligibility masks, feature/matching settings
- cues: candidate coordinates/order, aligned depth, predicted R/t, radius/scales/min-neighbors and algorithm version
- pose: retained index list, candidate coordinates/order, depth/intrinsics, PnP threshold/settings/seed and solver version
- accumulation/evaluation: complete pair IDs/timestamps/poses/failures, truth poses, metrics version
- summaries: current configured schedule only

Use exact case IDs and timestamp identities. Reject stale partial schedules instead of combining prior seeds/biases/retentions. A new --out must cold-start without reading other out/ results.

Prefer content-addressed simulation/match/cue caches so main and retention profiles can reuse identical work. Reuse policy must not mutate old tuning outputs. Write atomically so interruption cannot leave a successful-looking cache.

### 11.3 Proposed commands after implementation

These commands are design targets; they do not exist until implemented.

List sources and planned conditions:

    python -m scripts.analysis.rgbd.reliability.trajectory --list
    python -m scripts.analysis.rgbd.reliability.trajectory --profile main --dry-run

Smoke:

    python -m scripts.analysis.rgbd.reliability.trajectory --profile smoke
    python -m scripts.plot.reliability_trajectory --input <printed-smoke-analysis-directory>

Main evaluation:

    python -m scripts.analysis.rgbd.reliability.trajectory --profile main --jobs 2
    python -m scripts.plot.reliability_trajectory --input <printed-main-analysis-directory>

Retention diagnostic:

    python -m scripts.analysis.rgbd.reliability.trajectory --profile retention --jobs 2
    python -m scripts.plot.reliability_trajectory --input <printed-retention-analysis-directory>

Selected case or retention:

    python -m scripts.plot.reliability_trajectory --input <analysis-directory> --list
    python -m scripts.plot.reliability_trajectory --input <analysis-directory> --case <case_id>
    python -m scripts.plot.reliability_trajectory --input <retention-analysis-directory> --retain-fraction 0.8

Add Poe aliases that call those modules directly:

- reliability-trajectory
- plot-reliability-trajectory

Accept --config, --sources, --weights, --bag, --out, --simulation-root, --source-root, --data, --jobs, and --force where relevant. --out is the explicit analysis directory; when omitted choose a deterministic run-specific directory. The plotter derives its default plot directory from the saved manifest and accepts --out.

Specify --source-root and --data paths independently of --out. Error messages for absent source imagery must name the required recording/frame and missing bag path.

## 12. Meaningful tests and acceptance

### Geometry and temporal behavior

1. Known noncommuting rotations plus translations produce analytically known centers. Reversed multiplication, raw-t accumulation, transpose/sign errors must fail.
2. Direct absolute-view ground truth agrees with composed truth, independently of estimated poses.
3. Pure rotation keeps the true camera center fixed. Stationary keeps all truth increments zero.
4. Gentle arc matches the declared endpoints and is open; it is not forced closed.
5. Nine/33-frame wind sequences include the signed negative half-cycle, return to the same envelope phase, and retain known correspondence consistency.
6. A deliberately wrong rotation with the same unsigned angle must be detected by matrix-based error despite overlapping magnitude curves.
7. Synthetic raw depth is aligned once. The test should detect a meaningful coordinate error from incorrect or repeated alignment.

### Pairing, selection, and failures

8. Both branches use the same candidate ordering and depth. Retention 1.00 exactly equals unfiltered.
9. Weights/retention change selection without changing candidates; unscorable matches retain the existing treatment.
10. No dynamic/ground-truth correctness label participates in candidate pruning, scoring, or PnP inputs.
11. Missing pair k -> k+1 breaks accumulation afterward, while later independent pair results remain recorded. No zero-fill, bridge, or reset occurs.
12. Common-prefix summaries explicitly exclude unavailable frames; early failure cannot produce a complete final-frame metric.

### Caches and plotting

13. Changing weights, retention, bias, seed, source, frame count, or timestamps invalidates only appropriate caches and produces a current-schedule-only summary.
14. Cold-start smoke in an empty temporary output tree uses only tracked configs/weights and source extracts/bags.
15. Both main figures contain exactly the three intended data series, correct coordinates/units, and readable legends, including overlapping and missing-series cases.
16. Plot data matches saved CSV-derived values numerically. Test semantic series/coordinates rather than brittle raster screenshots.
17. Plotting succeeds from saved tables when renderer/matcher/solver are patched to fail if called, and source CSV hashes/mtimes remain unchanged.

### Required checks

Run:

    python -m unittest discover -s tests -t .
    ruff check src scripts tests preview
    ruff format --check src scripts tests preview
    pyright
    git diff --check

Measure actual smoke runtime. Run the main profile before claiming trajectory performance; run retention before claiming a preferred deletion fraction.

Inspect the generated figures visually. Report actual frame counts, unique cases, success/completion, frozen artifact hash, and numeric improvements/degradations. No performance improvement is required to pass implementation acceptance.

If extracting simulation helpers alters tune.py, rerun smoke tuning and compare unchanged scheduled rows/selection against a clean pre-refactor fixture. Preserve the old full-search directory read-only.

## 13. Execution order and handoff

Implement in this order:

1. Freeze tracked inputs and resolved configuration; implement --list and --dry-run.
2. Extract minimal renderer/serialization helpers and add gentle_arc. Verify coverage and signed wind cycles.
3. Implement paired estimation and strict accumulation with independent truth metrics.
4. Write all numeric outputs and cache identities.
5. Implement the two required three-series plots.
6. Run cold-start smoke, visual checks, and quality checks.
7. Run main; write an English report without selecting favorable cases.
8. Add/run retention using the same cache layers, then plot its diagnostic summary.

This is one trajectory-evaluation task with an optional, separately runnable retention diagnostic. Do not restart weight tuning or introduce real IMU alignment into it.

A concise Cursor handoff:

"Read this plan and inspect the current worktree. Implement the synthetic ground-truth reliability trajectory evaluation in the listed order, preserving the uncommitted tuning work. Use the shared RGB-D renderer, scorer, PnP, and geometry implementations. Freeze the validated weights in tracked data. Produce the two specified three-series figures, then the separate retention comparison. Run smoke, main, the defined checks, and report measured results. Do not commit or push. Mark any unrun profile explicitly."

## 14. Plain-language interpretation for the final report

The experiment asks:

"On the same rendered video with known camera movement and simulated wind, does removing low-reliability matches produce more accurate steps and a more accurate accumulated path?"

The first figure shows how much the camera moves **between each adjacent pair**. The second shows where those estimated steps take the camera **over the whole sequence**.

Ground truth is the camera movement used to render the images. It is not an IMU estimate, the path from unfiltered SIFT, or a target curve fitted to the estimated trajectory.

The retention diagnostic asks how aggressively to remove low-ranked matches while keeping the weights fixed. It must not be described as proof that a chosen retention will generalize to real wind videos.

