# GrassVIO

GrassVIO is a vegetation-aware visual front end for visual–inertial odometry. It studies which
image landmarks remain trustworthy on grass; it does not implement a new VIO estimator.

The current implementation:

- extracts timestamped RGB, stereo depth, gyroscope, and accelerometer data from RealSense bags
- generates controlled planar camera motion with known geometry
- compares ORB, SIFT, HOG, and BFM on identical frame pairs
- estimates two-frame RGB-D pose from each method's matches
- writes figures, CSV files, and analysis text for the feature study

The pipeline stops at evidence: figures, tables, and `analysis.md`. A report can then be written
from those products without rerunning the experiment. The current local report is
`out/feature/report.md`; like the rest of `out/`, it is ignored by Git.

Run `grassvio-help` after `sh scripts/bootstrap_venv.sh`. Each command has its own `--help`.
`python preview` plays a recording. The older `python -m ...` entry points still run the same functions.

| Command | Question | Open |
|---|---|---|
| `python preview` | What does this recording, or one labeled segment, look like? | `out/previews/<recording>/` |
| `grassvio-extract` | What are the RGB, depth, IMU, calibration, and timestamps? | `out/source/<recording>/` |
| `grassvio-rgb-match` | Which points pass Lowe's ratio test between two frames? | `out/feature/match/<recording>/` |
| `grassvio-rgb-benchmark` | Which descriptor still matches under controlled motion? | `out/feature/combined/analysis.md` |
| `grassvio-rgbd-pose` | What is the per-pair RGB-D pose? | `out/feature/rgbd_pose/<recording>/pairs.csv` |
| `grassvio-reliability-score` | What score does each tracked point get? | `out/feature/reliability/<recording>/` |
| `grassvio-reliability-validate` | Does the score separate wind-moved points when the camera is fixed? | `out/feature/reliability_validation/report.md` |
| `grassvio-imu-pair` | What inter-frame motion does Basic estimate with carried velocity? | `out/feature/imu_pair/<recording>/` |
| `grassvio-imu-trajectory` | What does continuous IMU integration give, and is position available? | `out/feature/imu_trajectory/<recording>/` |
| `grassvio-rgbd-compare-imu` | On a reviewed moving clip with no visible wind, how do RGB-D and IMU differ? | `out/feature/motion_carried/` |
| `grassvio-trajectory-vo` | Where does chained RGB-D VO put the camera? | `out/feature/loop_vo/<recording>/` |
| `grassvio-loop-pair` | What is the direct pose between a labeled revisit and its start? | `out/feature/loop_pair/<recording>/` |
| `grassvio-loop-drift` | How far does accumulated VO drift at the revisit and the last frame? | `out/feature/loop_drift/report.md` |
| `grassvio-wind-trajectory` | How does feature selection change the path with and without visible wind? | `out/feature/wind_trajectory/report.md` |
| `grassvio-simulate-motion` | What does a known planar motion look like? | the directory passed to `--out` |
| `grassvio-simulate-loop` | Does VO separate an exact return, a near return, and an open path? | `out/feature/loop_drift/synthetic/comparison.csv` |
| `grassvio-plot-matches` | Redraw saved matches. | next to `--input` |
| `grassvio-plot-motion` | Redraw rotation and translation from `pairs.csv`. | next to `--input` |
| `grassvio-plot-trajectory` | Redraw a loop or wind path from saved tables. | next to `--input` |
| `grassvio-plot-reliability` | Redraw a saved score table. | next to `--input` |

## Quick start

Python 3.11 or newer is required. Run every command from the repository root. Put the raw
RealSense recordings in `data/` as `data/<recording id>.db3`; they stay on your machine and are
never committed.

```bash
sh scripts/bootstrap_venv.sh
```

**1. Extract one recording** (optionally with an MP4 inside the extract):

```bash
grassvio-extract --bag 20260926_102608b
```

This writes `out/source/20260926_102608b/`. Add `--preview` to also write `preview.mp4` there.
To watch the recording without treating that file as the study preview, use `python preview`.

**2. Feature smoke test on one recording with a few frames:**

```bash
grassvio-rgb-benchmark --bag 20260926_102608b --frames 3
```

This runs extraction (if needed), simulation, scoring, and both reports for that recording only,
in about half a minute. The reports go to `out/feature/single/20260926_102608b/`, separate from
the full study, and the command prints the exact paths when it finishes.

**3. Full feature study over every `data/*.db3`:**

```bash
grassvio-rgb-benchmark --all
```

The full study writes `out/feature/axis/analysis.md`, `out/feature/combined/analysis.md`, and
`out/feature/figures/`. Add `--jobs 4` to limit parallel workers (the default is one per CPU).
`.venv/bin/python -m features.study --help` lists every input, default output, and reuse rule.

## Data flow

```text
data/<bag>.db3                        raw recording (local only)
   │  extract_bag
   ▼
out/source/<bag>/                     rgb/, depth/, *_timestamps.csv, gyro.csv, accel.csv,
   │                                  metadata.json, preview.mp4 (only with --preview)
   │  features.study: simulate
   ▼
out/simulation/axis/<bag>/<motion>/   one-axis simulated pairs + simulation_ground_truth.json
out/simulation/combined/<bag>/        shared six-DoF motion + simulation_ground_truth.json
   │  features.study: score ORB, SIFT, HOG, BFM; then summarize
   ▼
out/feature/
├── axis/        batches/<bag>/<motion>/results.csv, trials.csv, axis_summary.csv, analysis.md
├── combined/    batches/<bag>/results.csv, per_source_frame.csv, recordings_summary.csv, analysis.md
├── figures/     final SVG figures
├── logs/        extraction logs
└── report.md    optional, written by hand from the evidence above

data/recording_labels/                hand-written CSV labels and notes, committed to Git
```

A `--bag <id>` run reuses `out/source/<id>/` but writes its simulations to
`out/simulation/single/<id>/` and its scores, reports, figures, and logs to
`out/feature/single/<id>/`. Its reports only contain that recording, and it never touches the
full-study folders. Other tools write under `out/feature/<tool>/` by default (see
**Individual tools**).

### Reuse and `--force`

`features.study` keeps finished work and redoes only what is missing or out of date:

- **Extraction** is reused when `out/source/<bag>/rgb_timestamps.csv` exists. `--force` does
  not re-extract; to re-extract one recording, run `extract_bag` on it again, which replaces its
  frames, timestamp tables, and metadata in place.
- **Simulations** are reused only when they were built from the same source frames that
  `--frames` selects now. Changing `--frames` rebuilds them and drops their old scores.
- **Scores** are reused when `results.csv` is newer than its simulation.
- **Reports and figures** are always rewritten from the selected recordings only.
- **`--force`** rebuilds the simulations and scores of the selected recordings (all of them, or
  only `--bag`), then rewrites the reports.

Do not delete `data/`. Deleting `out/` is never required.

### Older `dataset/` extracts

Nothing writes `dataset/` by default any more. Older extracts there have the same layout as
`out/source/<bag>/` and can be read by passing the folder explicitly:

```bash
.venv/bin/python -m features.study --bag 20260926_102608b --frames 3 --extracts dataset
.venv/bin/python -m simulate dataset/20260926_102608b --out out/simulation/example_sim
EXTRACTS=dataset sh scripts/run_axis_sweep.sh 30 20260926_102608b
```

With `--extracts dataset`, a recording that is not yet extracted there is extracted into
`dataset/<bag>/`, because you chose that folder. `--out DIR` moves `source/`, `simulation/`, and
`feature/` to another root, for example a scratch folder for a clean test run, and `--data DIR`
reads recordings from another folder.

### What goes into Git

Commit code, tests, documentation, `report/` sources, and `data/recording_labels/` (CSV labels
and their notes). Do not commit `data/*.db3`, anything under `out/` (extracts, previews,
simulations, scores, figures, logs), or an old `dataset/`; `.gitignore` already excludes them.

## Loop drift

This experiment measures how far frame-to-frame RGB-D VO drifts on the loop recordings. Each
recording is chained from its first to its last frame with `features.loop_vo` (SIFT,
`--reliability off`, `--stride 1`). The labelled revisit frame and the last frame are then read
from that one trajectory as a camera-center distance and relative rotation from frame 0:

| Recording | Compared frames | Label |
|---|---|---|
| `20261026_172644` | 0→654, 0→697 (last) | reviewed visual return to the start |
| `20261030_174818` | 0→552, 0→632 (last) | assumed loop; frame 552 shows the start area |
| `20261030_174702` | 0→959 (last) | assumed loop; return to the start not located |

The frames are checked against `data/recording_labels/revisits.csv` on every run. Missing
extracts are made with `extract_bag` into `out/source/<bag>/`.

Eligible recordings come from `data/recording_labels/revisits.csv`: a reviewed return to the
start, and every `assumed_loop`. A reviewed mid-route revisit is measured on its own and is not
treated as a return to the start. An unlocated assumed loop keeps a last-frame comparison.
Changing a frame number in that file changes the evaluation; the recording ids are not listed
in Python.

```bash
grassvio-loop-drift --list
grassvio-loop-drift --bag 20261026_172644
grassvio-loop-drift --all
# Opt-in IMU position overlay. A reviewed stationary start is still preferred.
# This writes under out/feature/loop_drift/assumed_zero_velocity/ and leaves the
# default report unchanged.
.venv/bin/python -m features.loop_drift --assume-zero-initial-velocity
# Synthetic exact / near / open routes. The texture frame is data/experiments/sources.csv.
grassvio-simulate-loop --out out/feature/loop_drift/synthetic
```

`--bag` can be repeated. Its summary is written to `out/feature/loop_drift/selected/` and lists
only those recordings. `--out` overrides that path. With no `--bag` or `--all`, an interactive
terminal shows a numbered menu; any other terminal prints the flags and exits.

Outputs in `out/feature/loop_drift/`:

- `report.md`: readable comparison, with real recordings and synthetic routes reported separately
- `summary.csv`: one row per compared frame (distance, rotation, localized frames, last success,
  failures, and bridged steps); a frame without a pose is marked `unavailable`
- `synthetic_summary.csv`: synthetic start-to-end pose against ground truth
- `<recording>/`: the `loop_vo` outputs (`trajectory.csv`, `attempts.csv`, `summary.txt`,
  `trajectory.svg`), `trajectory_marked.svg` with the start, revisit, and last frame marked,
  and `orientation.svg` comparing RGB-D rotation with the gyroscope

These recordings start already moving and have no reviewed stationary interval, so the report
says `position_overlay_available = false` and does not write `trajectory_comparison.svg`.
`trajectory_marked.svg` is the RGB-D path. `orientation.svg` is rotation versus time.
A reviewed stationary interval before motion adds `trajectory_comparison.svg`: the IMU
position and the RGB-D path in the same first camera frame, with no fitted alignment.

`--assume-zero-initial-velocity` is the opt-in path for a recording with no reviewed
stationary start. It sets IMU velocity to zero once, at the earliest RGB timestamp covered
by both the gyroscope and the accelerometer, and carries that velocity forward. Gyro bias
stays zero. Gravity is the mean specific force over the next 0.5 s, and the report labels
that estimate as a heuristic because the camera may already be moving. The position gap is
the distance between the two estimates under those assumptions, not a ground-truth error.
The run is written separately:

- `out/feature/loop_drift/assumed_zero_velocity/report.md`
- `out/feature/loop_drift/assumed_zero_velocity/<recording>/trajectory_comparison.svg`
- `out/feature/loop_drift/assumed_zero_velocity/<recording>/imu_position.csv`

The overlay legend is `RGB-D VO` and `IMU estimate (assumed zero initial velocity)`, with
the start, labeled revisit, and last frame marked. `orientation.svg` stays rotation versus
time. `--all` and `--bag` still select the recordings. `--bag` writes under
`assumed_zero_velocity/selected/` unless `--out` is set.

Redraw the closed-loop overview from those saved tables. This does not rerun VO or the IMU
integral. The left panel draws RGB-D VO and the IMU estimate in one equal-scale x–z view and
marks the IMU end. The right panel is the same RGB-D path, with the common start, the labeled
revisit, and the last frame. The footer is the 3D position difference at the labeled revisit,
from the x, y, and z values of that frame. If either path has no coordinate there, the footer
says `unavailable`. Without IMU positions the RGB-D panel is still written, and the figure
states why the IMU path is missing.

```bash
grassvio-plot-trajectory --loop-overview \
  --input out/feature/loop_drift/assumed_zero_velocity/<recording>
```

The figure is `<recording>/trajectory_overview.png` next to the input, or under `--out`.
`--labels` selects `revisits.csv` the same way as the other trajectory figures. Omitting
`--loop-overview` keeps the existing SVG redraw.

`--initial-velocity zero` is the same initialization as `--assume-zero-initial-velocity`.
`--initial-velocity rgbd` estimates one SIFT velocity on the first RGB frame covered by
both gyro and accelerometer and the next RGB frame, then carries that velocity. A failed
pose is reported and is not replaced by zero. Pass `--compare-with` to draw both IMU paths
with the shared RGB-D trajectory:

```bash
grassvio-plot-trajectory --loop-overview \
  --input out/feature/loop_drift/assumed_zero_velocity/<recording> \
  --compare-with out/feature/loop_drift/rgbd_initial_velocity/<recording> \
  --out out/feature/loop_drift/velocity_comparison
```

A trajectory is reused when its `vo_settings.json` matches; `--force` reruns VO, and `--bag ID`
limits the run to one recording. Real recordings have no exact ground truth: the report gives
estimated poses relative to the start, not errors. `assumed_loop` labels stay labeled as
assumptions.

## Julius visual-inertial alignment

With neither `--initial-velocity` flag, `scripts/carried_motion_comparison.py` and
`python -m features.loop_drift` read one shared alignment. Julius fits initial velocity,
gravity, and accelerometer and gyroscope bias to the whole-sequence SIFT RGB-D poses, then
re-integrates. Each IMU relative pose is converted into the RGB camera frame once. Rows are
paired by the RGB interval's start and end timestamps. A frame the IMU does not cover is
left blank. The plotted gap is agreement after that alignment. Reliability scoring keeps
its own IMU reference. `--initial-velocity zero` and `--initial-velocity rgbd` stay explicit
older experiments.

The shared table is `out/feature/imu_aligned/<recording>/aligned_pairs.csv`. A table whose
`integration` column is not `r10_transpose_vseq` is fitted again. The same SIFT poses are
kept. If the table is missing, the command writes it. The same fit can be run directly:

```bash
.venv/bin/python scripts/align_imu_to_visual.py \
  --dataset out/source/20260926_155419 \
  --out out/feature/imu_aligned/20260926_155419
```

Per-frame comparison for `20260926_155419`. One row per descriptor. The left column is the
rotation of that frame pair in degrees. The right column is the camera-center displacement
of that same pair in millimetres. The IMU legend is `IMU aligned to SIFT RGB-D`.

```bash
.venv/bin/python scripts/carried_motion_comparison.py \
  --recording 20260926_155419 \
  --out out/feature/motion_aligned_155419_fixed
```

Figure: `out/feature/motion_aligned_155419_fixed/20260926_155419_0_54.png`.
Table: `out/feature/motion_aligned_155419_fixed/pairs.csv`.
The previous figure remains at `out/feature/motion_aligned_155419/20260926_155419_0_54.png`.

Loop trajectory for `20261026_172644`. The aligned per-frame poses are accumulated into
camera centers in the camera frame of the first common frame. The left panel draws both
paths at one scale. The right panel zooms the RGB-D path. Only the start and the last
frame are marked.

```bash
.venv/bin/python -m features.loop_drift \
  --bag 20261026_172644 \
  --out out/feature/loop_aligned_172644_fixed

.venv/bin/python scripts/plot_trajectory.py --aligned-overview \
  --input out/feature/loop_aligned_172644_fixed/20261026_172644 \
  --out out/feature/loop_aligned_172644_fixed
```

Figure: `out/feature/loop_aligned_172644_fixed/trajectory_aligned.png`.
Centers: `out/feature/loop_aligned_172644_fixed/20261026_172644/aligned_centers.csv`.
The previous figure remains at `out/feature/loop_aligned_172644/trajectory_aligned.png`.

## Wind reliability validation

This check asks whether the landmark reliability score separates wind-moved points from still
ones when the camera is fixed. The formula, weights, and tracking settings are the existing ones.
Three scores are compared on the same points: `residual_only`, the fused score with the temporal
term set to 1, and the full `reliability`.

```bash
# About 2 seconds; reruns features.wind_bias and rebuilds every table below
grassvio-reliability-validate
```

Inputs, all tracked except the raw bags:

- `data/experiments/sources.csv`: simulation source recordings and frame numbers
- `data/<recording>.db3`: extracted into `out/source/` when the frames are missing
- `data/recording_labels/wind_point_review.csv`: which points are scored, and the human review
  (same part or not, tracking status, exclusion reason)

If `out/feature/reliability/real_wind/<recording>/scores.csv` is missing, the command tracks
those reviewed corners with `follow_corners`, scores them, and writes the table before the
comparison. An older local table, when one is still present, is used only to check that L03
and the static points still match.

Outputs in `out/feature/reliability_validation/`:

- `report.md`: simulation tables, real cases, and answers to the three validation questions
- `simulation_comparison.csv`: per recording, bias (0°, 0.25°, 0.5°, 1°), and score: initial,
  lost, and scorable tracks per region, tracks that followed the known warp, still points kept,
  deformed points rejected, and which terms actually varied
- `simulation_points.csv`: every third-frame track with its known warped position and three scores
- `real_points.csv`: one row per reviewed point and frame pair; a score without valid depth is
  `missing`, and a candidate that failed the same-part review is `not_scored`
- `simulation/wind_bias/`: the regenerated `features.wind_bias` tables; the report states whether
  they match `out/feature/reliability/wind_motion_bias/` byte for byte
- `real/evidence/`: zoomed source/target crops for each moving candidate (local only)

Simulation labels come from the warped region, not from tracking error or scores. Rejection is
counted among tracks that reached the third frame; tracking survival is reported separately.

## Moving-camera wind trajectory

This compares four selections of the same SIFT matches on reviewed walking intervals with visible
wind and with no visible wind. `off` keeps every match that passed the ratio test. `spatial` is
the existing two-frame neighborhood score (neighborhood innovation and spread; temporal, persistence,
depth, and appearance stay at 1) and keeps the top 90% of scorable matches. `residual` ranks the
same scorable matches by pixel residual and keeps the same count. `random` draws that count from
the same set. Each selection re-estimates the pose. The per-pair `basic` IMU prediction used for
scoring is not the evaluation reference.

Eligible segments come from `data/recording_labels/segments.csv`: reviewed
`moving` / `handheld_walk` rows labeled `visible_wind` or `no_visible_wind`, in stable or
uncertain light. Stable and uncertain light are separate. A continuous run that contains both
wind labels is one combined chain; a run with only one label is still reported. Gaps that are
not eligible stay out of the chain and are not colored. `--list` prints the current frame
ranges. Adding a reviewed row changes that list without editing Python.

```bash
grassvio-wind-trajectory --list
grassvio-wind-trajectory --bag 20261106_085224
grassvio-wind-trajectory --all
# Opt-in IMU position overlay, one figure per recording. The default report is left in place.
.venv/bin/python -m features.wind_trajectory --assume-zero-initial-velocity
```

`--bag` can be repeated. Its report is written to `out/feature/wind_trajectory/selected/` and
contains only the selected recordings. `--out` overrides that path. With no `--bag` or `--all`,
an interactive terminal shows a numbered menu; any other terminal prints the flags and exits.

The plotted RGB-D path uses `off`. The two colors are labeled portions of that one chain.
These takes have no reviewed stationary start, so the report says
`position_overlay_available = false`. `trajectory_portions.svg` is the RGB-D path only, and
`orientation.svg` is rotation versus time. A reviewed stationary interval before the take
writes `trajectory_comparison.svg` with the IMU position and both RGB-D portions, carrying
velocity in from rest and without resetting the origin at the wind boundary. Handheld
near-still is not treated as zero velocity.

`--assume-zero-initial-velocity` draws that overlay when no reviewed stationary interval
exists. Velocity is zero only at the first RGB timestamp with gyro and accelerometer
coverage, then integrated through the whole recording. A later take, including frames 123
and 230 of `20261106_085301`, keeps that velocity; it is not reset at the clip or at a
wind boundary. The figure is re-expressed in the first common camera frame. No rotation,
translation, or scale is fit to the RGB-D path. Each recording is a separate figure. The
legend is `IMU estimate (assumed zero initial velocity)`, `RGB-D VO — Visible wind`, and
`RGB-D VO — No visible wind` when both labels are present. Unclassified intervals stay
uncolored. `orientation.svg` remains rotation versus time. Results are written separately:

- `out/feature/wind_trajectory/assumed_zero_velocity/report.md`
- `out/feature/wind_trajectory/assumed_zero_velocity/<recording>/trajectory_comparison.svg`
- `out/feature/wind_trajectory/assumed_zero_velocity/<recording>/imu_position.csv`

A custom clip still takes an explicit stationary interval:

```bash
.venv/bin/python -m features.wind_trajectory \
  --dataset out/source/<recording> --out out/feature/wind_trajectory/<name> \
  --start-frame N --end-frame M \
  --stationary-start-frame A --stationary-end-frame B
```

Outputs in `out/feature/wind_trajectory/`:

- `report.md`: stable-light and uncertain-light takes reported separately
- `<recording>_<start>_<end>/trajectory.csv`, `steps.csv`, `summary.csv`, `notes.txt`
- `trajectory_portions.svg`, `orientation.svg`, `orientation.csv`, `overlay.txt`
- `trajectory_comparison.svg` only when `position_overlay_available = true`

## Full run

Run the pieces you need. There is no central runner.

```bash
grassvio-rgb-benchmark --all
grassvio-simulate-loop
grassvio-loop-drift --all
grassvio-reliability-validate --all
grassvio-wind-trajectory --all
```

Required inputs are the bags in `data/*.db3`, the label tables in `data/recording_labels/`, and
`data/experiments/sources.csv`. Results are written under `out/`. A missing bag, a missing label
file, or a label row with a non-integer frame stops that command with the path and the row.
`grassvio-help` lists every command. Plot commands read the tables those commands already wrote.

## Experiment

The current reports in `out/feature/` were produced from fifteen grass recordings; a new full run
uses every recording in `data/`. Thirty evenly spaced source frames from
each recording are paired with simulated views of a rigid plane. The simulator writes the exact
homography, camera rotation, translation, and planar depth, so all four methods are tested against
the same answer. A match is correct when it is within 3 px of its homography position.

There are two complementary experiments:

1. **One axis at a time:** roll, pitch, yaw, x, y, and z, each at three magnitudes. This ranks
   which camera motions are difficult.
2. **Combined motion:** every recording receives the same translation `(0.05, 0.03, 0.10) m` and
   rotation `(5, 10, 20) deg`. Bag gyro divides the recordings into a camera that was still or
   moving when the source images were captured. This compares takes; it cannot rank axes.

Match selection is shared across methods: mutual nearest neighbours, Lowe ratio 0.8, then
homography RANSAC at 3 px. Two-frame pose uses source planar depth, EPnP-RANSAC at 2 px with at
least 6 inliers, and iterative refinement. It is a two-view result, not a trajectory, and the
solver does not use IMU.

### Descriptor settings

The current run is a comparison at fixed starting settings, not a parameter search:

- **ORB:** OpenCV defaults (`ORB_create()`), including at most 500 points.
- **SIFT:** OpenCV defaults (`SIFT_create()`), with no explicit point cap.
- **HOG:** at most 500 Shi-Tomasi corners, a 32×32 patch, 8×8 cells, and 9 orientation bins.
- **BFM:** the same corners and patch as HOG, using Bessel–Fourier magnitudes through order 5.

BFM order and the shared Lowe threshold are important follow-up experiments. Changing a shared
selection threshold for only one method would no longer be the same operating-point comparison.

## Current findings

- **SIFT is the most stable baseline.** It returns a pose in every tested cell, with typical
  rotation error around 0.01° in the combined-motion experiment.
- **BFM is conditional.** It remains strong under in-plane yaw, but at `z = 0.2 m` its precision
  falls to 0.306 and pose success to 0.80. Order 5 is only one operating point.
- **ORB usually returns a pose, but with larger error.** Its match precision is 0.104 lower on
  moving-camera recordings than on still-camera recordings.
- **HOG handles large roll and pitch but fails on large yaw.** At yaw 20° it retains essentially
  no selected correct matches and pose success is 0.
- **Planar x/y translation is generally easiest.** Large out-of-plane rotation, HOG yaw, and BFM
  scale change are the main stress cases.

These findings are conditional. The simulation treats grass as a rigid plane; wind and other
non-rigid vegetation motion are absent. Still and moving groups contain different recordings, so
scene content is confounded with camera motion. Frame-bootstrap intervals do not capture the
uncertainty of filming a different lawn.

Detailed results:

- `out/feature/report.md`: readable feature-comparison report
- `out/feature/axis/analysis.md`: complete one-axis tables and conclusions
- `out/feature/combined/analysis.md`: moving-versus-still analysis
- `out/feature/figures/`: final figures

## Data extraction and timestamps

The main pipeline extracts each bag to `out/source/<bag>/`. The extractor reads rosbag2 `topics`
and `messages` and decodes CDR directly; ROS 2 and a sibling `metadata.yaml` are not required.
Required streams are RGB, depth, gyro, and accel.

Extraction preserves the original samples. It does not resample, interpolate, pair, or drop
frames. RGB is written as lossless PNG and depth as lossless 16-bit grayscale PNG. Depth in
metres is `pixel * depth_units`; for the current recordings `depth_units` is 0.001.

Timestamp columns have different meanings:

- `timestamp_ns`: rosbag message time, preserved exactly
- `header_stamp_ns`: ROS message-header time
- `global_timestamp`: original RealSense global-time text in milliseconds
- `global_timestamp_ns`: integer conversion of global time; use this to align sensors
- `system_time`: RealSense host-clock text
- `metadata`: complete per-frame RealSense metadata

Do not align sensors by image index. The extractor prints nearest-sample timing offsets only as
diagnostics.

To inspect one bag independently:

```bash
grassvio-extract data/20260926_102608b.db3 --preview
```

The default output is `out/source/<bag>/`; pass `--output DIR` to write elsewhere.
`--preview` requires the bootstrapped environment so `ffmpeg` is available. The video is for
inspection only; it does not replace the PNG files and timestamp tables.

## Source guide

- `src/extract_bag/`: lossless RealSense rosbag2 extraction
- `src/simulate/`: planar camera simulation and ground-truth geometry
- `src/features/{orb,sift,hog,bfm}/`: descriptor implementations
- `src/features/selection.py`: Lowe-ratio and homography-RANSAC selection
- `src/features/vo.py`: depth back-projection, EPnP-RANSAC, refinement, and pose error
- `src/features/simulator.py`: one-batch match and pose scoring
- `src/features/transport.py`: one-axis aggregation
- `src/features/recordings.py`: combined-motion and gyro analysis
- `src/features/study.py`: parallel end-to-end entry point
- `src/features/loop_vo.py`: frame-to-frame RGB-D VO chained into one trajectory
- `src/features/loop_drift.py`: loop-recording drift report built on `loop_vo`
- `src/features/wind_bias.py`: wind simulation rescored under a wrong camera prediction
- `src/features/wind_trajectory.py`: reliability selections against one IMU reference on walking clips
- `src/features/reliability_validation.py`: wind reliability check (simulation and real points)
- `src/features/progress.py`: terminal progress display
- `src/simulate/simulator.md`: simulator coordinate frames and batch format

## Individual tools

The main study command is recommended. The following commands are useful for small experiments.
They read an extract such as `out/source/<bag>/` (or an older `dataset/<bag>/`) and never write
into it.

Run the controlled 2-D affine benchmark (writes `out/feature/synthetic/<bag>/`, or `--output`):

```bash
.venv/bin/python -m features.synthetic out/source/20260926_102608b
```

Draw ORB matches between two frames (writes `out/feature/match/<bag>/`, or `--output`):

```bash
.venv/bin/python -m features out/source/20260926_102608b --method orb --a 0 --b 10
```

Generate and score one custom six-DoF simulation batch:

```bash
.venv/bin/python -m simulate out/source/20260926_102608b \
  --out out/simulation/example_sim \
  --frame 0 \
  --height 1.0 \
  --samples 6 \
  --motion-xyz 0.05 0.03 0.00 \
  --motion-rpy 0 0 0 \
  --sigma-xyz 0.02 0.02 0.03 \
  --sigma-rpy 3 3 5 \
  --seed 1
.venv/bin/python -m features.simulator out/simulation/example_sim \
  --output out/feature/example_sim/results.csv
```

Without `--output`, `features.simulator` writes its scores inside the batch at
`<batch>/features/simulator/`.

Standalone experiment scripts. Both take `[frames per recording] [bag ...]`, default to every
bag in `data/`, extract missing recordings to `out/source/<bag>/`, and accept
`EXTRACTS=dataset` to read older extracts:

```bash
# One-axis sweep: out/simulation/axis_sweep/ and out/feature/axis_sweep/analysis.md
sh scripts/run_axis_sweep.sh 30
# Shared combined motion: out/simulation/recordings/ and out/feature/recordings/analysis.md
sh scripts/run_recording_study.sh 30
```

For a quick check, pass a small frame count and one bag, for example
`sh scripts/run_axis_sweep.sh 2 20261026_172642`. Each script's report covers every bag already in
its simulation folder, and `run_recording_study.sh` keeps existing batches, so delete
`out/simulation/recordings/<bag>` before rerunning a bag with a different frame count. These
folders are separate from those of `features.study`.

## Development

Bootstrap and activate the environment:

```bash
sh scripts/bootstrap_venv.sh
source .venv/bin/activate
```

The script installs the project in editable mode plus Ruff and Pyright, which registers the
`grassvio-*` commands in `.venv/bin`. In Cursor, select `.venv/bin/python` as the workspace
interpreter. Ruff uses a 100-character line length and Pyright runs in strict mode.

Easy Complete 2.6 completes a command name from the login-shell `PATH`, and loads flag specs
only from its application bundle. Activating `.venv` in the current terminal does not add it
to that login `PATH`. `grassvio-help --completions` writes specs in the bundle's format to
`completions/easy-complete/`. See that folder's README for the install limit.

Before handing off a code change:

```bash
ruff check src tests
ruff format --check src tests
pyright
python -m unittest discover
```
