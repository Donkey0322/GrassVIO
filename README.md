# GrassVIO

GrassVIO estimates which visual landmarks to trust in vegetation. It does not replace a VIO
estimator. Descriptors are ORB, SIFT, HOG, and Bessel–Fourier moments (BFM). Recordings come
from an Intel RealSense D455f (RGB, stereo depth, IMU).

Findings and citations live in `report/`. This file is the command and layout reference.
Results under `out/` are local and are not committed.

## Layout

```text
src/extract/                 bag extraction; no resampling or pairing
src/channels/rgbd/           descriptors, pose, simulation, reliability, trajectory
src/channels/imu/            IMU IO, integration, and alignment fit
src/channels/openvins/       OpenVINS data, calibration, and config adapter
src/channels/trajectory/     shared visual/OpenVINS trajectory tables
src/channels/sfm/            image-only multiview reconstruction
src/channels/geometry.py     shared pose geometry
src/channels/calibration.py  stored D455f matrices
scripts/analysis/            numeric studies
scripts/plot/                redraw saved tables
scripts/dev/                 preview and frame samples
scripts/visualization/       synchronized offline video and motion viewer
preview                      `python preview` entry
```

Scripts call channels. Channels call extract. `channels.imu` does not import `channels.rgbd`.
Plot modules redraw saved tables and do not extract, fit, or estimate a pose on import.

## Setup

```bash
sh scripts/dev/bootstrap_venv.sh
source .venv/bin/activate
```

The environment is editable and includes Poe, Ruff, and Pyright. In Cursor, select
`.venv/bin/python`. Python 3.11 or newer is required.

Every task is `poe <task>` or the same `python -m` module. Extra arguments are forwarded.

| Poe task | Module | Default output |
|---|---|---|
| `extract` | `extract` | `out/extract/<recording>/` |
| `preview` | `scripts.dev.preview` | terminal; `python preview` is the same entry |
| `visualize` | `scripts.visualization.app` | local browser app at `http://127.0.0.1:8765/` |
| `rgbd-benchmark` | `scripts.analysis.rgbd.method.benchmark` | `out/simulation/rgbd/`, `out/analysis/rgbd/method/`, `out/plots/benchmark/` |
| `rgbd-match` | `scripts.analysis.rgbd.method.match` | `out/analysis/rgbd/method/match/<recording>/` |
| `rgbd-pose` | `scripts.analysis.rgbd.pose` | `out/analysis/rgbd/pose/<recording>/` |
| `rgbd-trajectory` | `scripts.analysis.rgbd.trajectory.odometry` | `out/analysis/rgbd/trajectory/odometry/<recording>/` |
| `revisit-pose` | `scripts.analysis.rgbd.trajectory.revisit_pose` | beside the dataset, or `--out` |
| `loop` | `scripts.analysis.rgbd.trajectory.loop` | `out/analysis/rgbd/trajectory/loop/` (RGB-D only) |
| `synthetic-loop` | `scripts.analysis.rgbd.trajectory.synthetic_loop` | `out/analysis/rgbd/trajectory/synthetic_loop/` |
| `reliability-score` | `scripts.analysis.rgbd.reliability.score` | `out/analysis/rgbd/reliability/<recording>/` |
| `reliability-validate` | `scripts.analysis.rgbd.reliability.validate` | `out/analysis/rgbd/reliability/validation/` |
| `reliability-tune` | `scripts.analysis.rgbd.reliability.tune` | `out/analysis/rgbd/reliability/tuning/<run>/` |
| `reliability-trajectory` | `scripts.analysis.rgbd.reliability.trajectory` | `out/analysis/rgbd/reliability/trajectory/<run>/` |
| `imu-pairs` | `scripts.analysis.imu.pairs` | `out/analysis/imu/pairs/<recording>/` |
| `imu-trajectory` | `scripts.analysis.imu.trajectory` | `out/analysis/imu/trajectory/<recording>/` |
| `imu-drift` | `scripts.analysis.imu.drift` | `out/analysis/imu/drift/<recording>/` |
| `align` | `scripts.analysis.visual_inertial.align` | `out/analysis/visual_inertial/alignment/<recording>/` |
| `compare-motion` | `scripts.analysis.visual_inertial.compare_pairs` | `out/analysis/visual_inertial/compare_pairs/<run>/` |
| `compare-trajectories` | `scripts.analysis.visual_inertial.compare_trajectories` | `out/analysis/visual_inertial/compare_trajectories/` |
| `motion-comparison` | `scripts.analysis.visual_inertial.motion_comparison` | the directory passed to `--out` |
| `wind-trajectory` | `scripts.analysis.visual_inertial.wind_trajectory` | `out/analysis/visual_inertial/wind_trajectory/` |
| `real-wind-comparison` | `scripts.analysis.visual_inertial.real_wind_comparison` | `out/analysis/visual_inertial/real_wind_comparison/<recording>/<run>/` |
| `simulate-motion` | `scripts.analysis.rgbd.simulate_motion` | the directory passed to `--out` |
| `openvins-export` | `scripts.analysis.openvins.export` | `out/openvins/<recording>/` |
| `openvins-replay` | `scripts.analysis.openvins.replay` | ROS 2 topics; no file output |
| `openvins-record` | `scripts.analysis.openvins.record` | `out/analysis/openvins/<recording>/runtime/` |
| `openvins-visual` | `scripts.analysis.openvins.visual_trajectory` | `out/analysis/openvins/<recording>/visual/` |
| `openvins-filter-visual` | `scripts.analysis.openvins.visual_mask` | `out/openvins/<recording>_grassvio-<mode>/` |
| `openvins-compare` | `scripts.analysis.openvins.compare` | comparison directory passed to `--out` |
| `plot-matches` | `scripts.plot.matches` | beside `--input`, or `--out` |
| `plot-benchmark` | `scripts.plot.benchmark` | `--out` |
| `plot-motion` | `scripts.plot.motion` | beside `--input`, or `--out` |
| `plot-trajectory` | `scripts.plot.trajectory` | beside `--input`, or `--out` |
| `plot-real-wind-comparison` | `scripts.plot.real_wind_comparison` | `out/plots/visual_inertial/real_wind_comparison/<recording>/<run>/` |
| `plot-reliability` | `scripts.plot.reliability` | beside `--input`, or `--out` |
| `plot-reliability-tuning` | `scripts.plot.reliability_tuning` | `--out` |
| `plot-reliability-trajectory` | `scripts.plot.reliability_trajectory` | `--out` |
| `plot-alignment` | `scripts.plot.alignment` | beside the alignment table, or `--out` |
| `plot-openvins` | `scripts.plot.openvins` | `<comparison>/figures/` |
| `plot-openvins-effect` | `scripts.plot.openvins_effect` | `<filtered comparison>/effect_figures/` |
| `plot-openvins-aggregate` | `scripts.plot.openvins_aggregate` | `out/analysis/openvins/aggregate_all/` |

`poe test`, `poe lint`, and `poe typecheck` run the unit tests, Ruff, and Pyright.

The OpenVINS baseline adapter is described in
[`integrations/openvins/README.md`](integrations/openvins/README.md). It merges the separate
gyro and accelerometer topics, generates a mono camera-plus-IMU configuration, and replays the
recording through ROS 2. Camera-IMU calibration is fixed for the first reliability ablation.
The current X/Y/Z comparison uses OpenVINS only for translation compensation. Rotation remains
the existing GrassVIO visual-inertial result; OpenVINS rotation compensation is not used.

`reliability-tune` searches the two spatial weights of the two-frame SIFT filter on
synthetic planar motion. Train ranks the grid, validation chooses once, and the test
split is reported after that choice. `--profile smoke` uses the smaller scenario list
in `data/experiments/reliability_tuning.json`.

```bash
poe reliability-tune --list
poe reliability-tune --profile smoke
poe reliability-trajectory --profile smoke
poe plot-reliability-trajectory --input out/analysis/rgbd/reliability/trajectory/<run_id> --out out/plots/reliability_trajectory/<run_id>
poe reliability-tune --config data/experiments/reliability_tuning.json --jobs 2
poe plot-reliability-tuning --input out/analysis/rgbd/reliability/tuning/<run_id> --out out/plots/reliability_tuning/<run_id>
python -m scripts.analysis.rgbd.reliability.tune --profile smoke
python -m scripts.plot.reliability_tuning --input out/analysis/rgbd/reliability/tuning/<run_id> --out out/plots/reliability_tuning/<run_id>
poe wind-trajectory --bag 20261106_085224 --weights out/analysis/rgbd/reliability/tuning/<run_id>/selected_weights.json --out out/analysis/visual_inertial/wind_trajectory/tuned
python -m scripts.analysis.rgbd.reliability.trajectory --profile smoke
python -m scripts.plot.reliability_trajectory --input out/analysis/rgbd/reliability/trajectory/<run_id> --out out/plots/reliability_trajectory/<run_id>
```

`reliability-trajectory` compares ground truth, unfiltered RGB-D VO, and reliability-filtered
RGB-D VO on synthetic wind sequences with known camera motion. Weights stay frozen.
`--profile main` retains 90% of scorable matches. `--profile retention` repeats 100%, 95%,
90%, 80%, and 70% without searching new weights. The plot command only reads the tables.

`reliability-loop` repeats that three-series comparison on known closed routes. Development
textures choose a filtering policy. Confirmation textures are held out from that choice.
`--profile full` runs calibration, diagnostics, development, confirmation, and three laps.

```bash
poe reliability-loop --profile full --dry-run
poe reliability-loop --profile full --jobs 4
poe plot-reliability-loop --input out/analysis/rgbd/reliability/loop/full/confirmation --out out/plots/reliability_loop/confirmation
```

`loop` writes the RGB-D trajectory and the labeled-return report. It finishes when gyro or
accel is absent. `compare-trajectories` reuses that trajectory when `vo_settings.json` matches,
fits visual-inertial alignment, and writes `aligned_centers.csv`. `imu-trajectory` reuses the
same `aligned_pairs.csv` and writes `out/analysis/imu/trajectory/<recording>/trajectory.csv`.

## Output tree

`--out` changes the root. The default root is `out/`.

```text
out/extract/<recording>/
out/simulation/rgbd/<scenario>/<recording>/
out/analysis/rgbd/{method,pose,reliability,trajectory}/<run>/
out/analysis/imu/{pairs,trajectory}/<run>/
out/analysis/visual_inertial/{alignment,compare_pairs,compare_trajectories,wind_trajectory}/<run>/
out/analysis/sfm/<recording>/   reconstruction, world export, and comparison
out/openvins/<recording>/
out/analysis/openvins/<recording>/{runtime,visual}/
out/plots/<producer>/<run>/
out/dev/previews/<recording>/
```

A one-bag benchmark writes `out/simulation/rgbd/single/<id>/` and
`out/analysis/rgbd/method/single/<id>/`, and copies figures to `out/plots/benchmark/single/<id>/`.
Score tables stay at `<batch>/features/simulator/results.csv`.

## Quick start

```bash
poe extract data/20260926_102608b.db3
poe rgbd-benchmark --bag 20260926_102608b --frames 3
```

Poe forwards the arguments after the task name:

```bash
poe extract data/20260926_102608b.db3
python -m scripts.analysis.rgbd.method.benchmark --bag 20260926_102608b --frames 3
```

Extraction keeps every sample. It does not resample, pair, or drop frames. RGB is lossless PNG
and depth is lossless 16-bit PNG. Depth in metres is `pixel * depth_units` (0.001 on these
recordings). Align sensors with `global_timestamp_ns`, not with row index.

An extract is reused when `rgb_timestamps.csv` exists. A simulation is reused when its ground
truth uses the same source frames. A score is reused when `results.csv` is newer than that
simulation. `--force` rebuilds simulations and scores and leaves the extract in place.

## Synchronized visualization

`visualize` opens one local browser page with four channels: the extracted preview video,
translation X/Y/Z, rotation X/Y/Z, and a fusion-consistency diagnostic. The video is the
playback clock; the three motion channels and their current values update with it.

```bash
poe visualize --dataset dataset/20261119_074200
```

The viewer is offline. It reads the existing preview MP4 and the merged
`drift_axes_openvins.csv`. It never opens a DB3 bag and does not rerun pose estimation.
Translation compensation uses OpenVINS from the analyzed merged table. Rotation compensation
uses the existing GrassVIO visual-inertial rotation, so no OpenVINS rotation is mixed into that
channel. Use `--tracks` and `--preview` to override auto-discovery, or `--no-browser` to print
the URL without opening a browser.

Legacy OpenCV `mp4v` previews are not decodable by common browsers. On first use the app writes
a one-time H.264 cache under `out/visualization/cache/<recording>/`; later launches reuse it.
If the merged OpenVINS table does not exist yet, create it from the analyzed tables with:

```bash
python -m scripts.analysis.openvins.plot_compensated_axes \
  --dataset dataset/20261119_074200
```

## Pose and IMU

Two-frame pose uses `P_b = R_ba @ P_a + t_ba`. The camera center is `-R.T @ t`. A trajectory
chains `T_ba @ T_a0`. IMU integration is `trapezoid_so3_rest_init`: the gyro is integrated with
the trapezoid rule (interval edges interpolated) and composed on SO(3), and each accelerometer
segment adds `v dt + ½ a dt²`. Extrinsics are applied once.
PnP uses a 2 px RANSAC threshold. Homography verification uses 3 px. Those thresholds stay
separate.

`channels/calibration.py` keeps both stored matrices. `COLOR_TO_IMU` is the matrix recorded for
the color camera. The other is `DEPTH_TO_IMU @ inv(DEPTH_TO_COLOR)`. Their rotations match.
Their translations differ by at most about 0.12 mm.

Reliability modes are `off`, `residual`, `spatial`, and `random`.
Synthetic loop routes are `exact`, `near`, and `open`.

`imu-trajectory`, `compare-trajectories`, and `compare-motion` use that whole-sequence
alignment. `loop` stays RGB-D. The per-pair IMU estimator still accepts `--v0`.

## SfM

Image-only multiview reconstruction lives in `src/channels/sfm/`. It follows
`hvsr-uw/grassvio-tools` `multiview-and-inertial-validation` at
`060ba9e56c0a0b40c3110431a84036e1846895eb` (keyframe parallax check, temporal
SIFT tracks, triangulation, PnP, robust bundle adjustment, and adaptive retry).
Depth and IMU do not enter that fit. One median scale comes from registered
depth at the first camera. The scale is applied once to pose translations and
landmarks together, and only when its relative median absolute deviation is
below 0.15. There is no LICENSE file in that commit; the module docstrings and
`reconstruction.json` keep the repository, branch, and commit.

The ordinary schedule is every 25 RGB frames, plus the last frame and, when a
sidecar is available, that recording's anchor. Adaptive retry is a separate
five-frame window around views the ordinary pass left unregistered. It is not
evidence that the 25-frame setting handled the same motion.

```bash
poe sfm-reconstruct -- --dataset out/extract/<recording> --out out/analysis/sfm/<recording>
poe sfm-batch -- --extract-root out/extract --recordings <id> <id> --out out/analysis/sfm
poe sfm-import -- --dataset out/extract/<recording> --sfm reconstruction.json \
  --world-frame world_frame.json --comparison world_trajectory.csv \
  --out out/analysis/sfm/<recording>/world
```

`--bag recording.db3` extracts with the existing bag reader when
`out/extract/<id>/rgb_timestamps.csv` is absent. A matching sidecar is used from
`--world-frame` or, when that recording id matches, from
`out/analysis/visual_inertial/dual_imu/<id>/world_frame.json` or
`out/presentation/world_frame/<id>/world_frame.json`. The comparison CSV is
`--comparison` or the sidecar's sibling `world_trajectory.csv`.

`internal/reconstruction.json` holds camera-to-world poses in the SfM frame.
`internal/structure.npz` and `internal/structure.ply` are the sparse cloud in
that same frame. `internal/diagnostics.json` stores consecutive-pair parallax,
reserved-track reprojection, and held-out depth. `internal/map/` is the
registered-depth map when the scale is usable; empty bins are pixels without
depth. Cache hits require the same timestamp tables, calibration, and config.

When the scale is usable and the sidecar anchor was registered, `world/`
contains `sfm_world.csv`, `world_frame.json`, `structure_world.ply`, and, when
a comparison trajectory exists, the exact `(frame, timestamp_ns)` overlay.
The alignment frame is excluded from scored differences. SfM stays labeled
sparse. The fitted IMU remains RGB-D assisted. The same rigid transform is
applied to the cloud and to registered-depth samples. A missing scale or a
missing anchor leaves the SfM-frame reconstruction in place and records the
blocked output in `status.json`.

## IMU drift

`imu-drift` dead-reckons the IMU from the first frame with a SIFT RGB-D pose, without fitting it
to the visual sequence, and compares camera centres with the RGB-D chain.

- Static initialisation (`channels/imu/strapdown.py`): gyro bias, gravity, and accelerometer
  offset come from the whole rest period, not a fixed window. A rest period is where a 0.2 s
  window has gyro spread below 0.008 rad/s and accelerometer spread below 0.1 m/s²; the period
  at the start wins, else the longest one, else the quietest 1 s window (its visual mean
  acceleration removed). The same rule initialises `basic`, `align`, and `imu-drift`.
- Starting at rest: the rest axes are the start axes and the initial velocity is zero.
  Not starting at rest: the initial velocity is the regression slope of the first 0.2 s of RGB-D
  camera centres, and gravity is carried from the rest period to the start with the gyro.
  `--gravity-carry rgbd` uses the RGB-D attitude instead; on the 2026-11-06 session that was
  worse on 6 of 7 such recordings, because the RGB-D rotation drifts more than the gyro.
- Onset: the first frame where the error exceeds `max(--floor-m, k·σ(t))` for
  `--min-confirm-frames` frames. `σ(t)` is the per-axis noise envelope (initial velocity, VRW,
  accelerometer offset, gyro bias and ARW anchored at the calibration time, visual step noise),
  and `k = sqrt(χ²₃⁻¹(--confidence))`. A fixed `--horizon-m` crossing is reported separately as
  the usable dead-reckoning horizon.
- Diagnostics: growth exponent and a `v t + a t²/2 + j t³/6` fit; an attitude ablation that
  integrates the same specific force with the visual attitude (`attitude_share` is the error it
  removes, i.e. gravity leaked by gyro attitude error).
- Recordings without a still window should borrow the session bias with `--bias-from`:

```bash
python -m scripts.analysis.imu.drift --input dataset/20261106_085422 \
  --bias-from dataset/20261106_084852 --bias-from dataset/20261106_085611
python -m scripts.analysis.imu.drift --mode raw --input dataset/20261106_085422
```

`--mode raw` tests gyro bias per axis and accelerometer magnitude between consecutive still
intervals (z-test on 0.1 s block means), and splits median-residual spikes into single-sample
`glitch` and wider or cross-stream `motion_impulse` events.

`scripts.analysis.imu.drift_axes` draws six panels: translation X/Y/Z in the top row and
rotation X/Y/Z in the bottom row. Every panel overlays raw IMU, compensated IMU, and visual
SIFT RGB-D motion. It also writes the drift before/after compensation, the full numeric table,
and a method report:

```bash
python -m scripts.analysis.imu.drift_axes dataset/20261007_075947
python -m scripts.analysis.imu.drift_axes dataset/20261007_075947 \
  --out out/analysis/imu/drift_axes/20261007_075947
```

The compensation fit estimates gravity, accelerometer bias, gyroscope bias, and initial
velocity from the SIFT RGB-D relative poses, then re-integrates the strapdown. It can remove
IMU-specific systematic drift but not drift shared with the visual reference. The fit uses the
full visual sequence, so post-fit agreement is a compensation diagnostic rather than an
independent held-out accuracy measurement.

## Experiment

Thirty evenly spaced source frames from each recording are paired with simulated views of a
rigid plane. Ground truth is the simulator homography, so every descriptor is scored on the
same answer. A match is correct when it is within 3 px of that position.

1. One axis at a time: roll, pitch, yaw, x, y, and z, each at three magnitudes.
2. Combined motion: translation `(0.05, 0.03, 0.10) m` and rotation `(5, 10, 20) deg` on every
   recording. Bag gyro labels the source take as still or moving. That comparison does not rank
   axes.

Match selection is shared: mutual nearest neighbours, Lowe ratio 0.8, then homography RANSAC at
3 px. Pose uses source planar depth and EPnP-RANSAC at 2 px with at least 6 inliers.

- ORB: OpenCV defaults, at most 500 points.
- SIFT: OpenCV defaults, no explicit point cap.
- HOG: at most 500 Shi-Tomasi corners, a 32×32 patch, 8×8 cells, 9 orientation bins.
- BFM: the same corners and patch, Bessel–Fourier magnitudes through order 5.

## Current findings

- SIFT is the most stable baseline. It returns a pose in every tested cell, with typical
  rotation error around 0.01° in the combined-motion experiment.
- BFM is conditional. It remains strong under in-plane yaw, but at `z = 0.2 m` its precision
  falls to 0.306 and pose success to 0.80. Order 5 is one operating point.
- ORB usually returns a pose, with larger error. Its match precision is 0.104 lower on
  moving-camera recordings than on still-camera recordings.
- HOG handles large roll and pitch and fails on large yaw. At yaw 20° pose success is 0.
- Planar x/y translation is the easier motion. Large out-of-plane rotation, HOG yaw, and BFM
  scale change are the stress cases.

The simulation treats grass as a rigid plane. Wind is a separate reliability study. Still and
moving groups contain different recordings, so scene content is mixed with camera motion.
The written reports are under `report/`.

## Loop recordings

Frame-to-frame RGB-D VO is chained from the first frame to the last (SIFT, reliability `off`,
stride 1). The labeled revisit and the last frame are read from that trajectory.

| Recording | Compared frames | Label |
|---|---|---|
| `20261026_172644` | 0→654, 0→697 (last) | reviewed visual return to the start |
| `20261030_174818` | 0→552, 0→632 (last) | assumed loop; frame 552 shows the start area |
| `20261030_174702` | 0→959 (last) | assumed loop; return to the start not located |

Frames come from `data/recording_labels/revisits.csv`. A missing bag is extracted into
`out/extract/<recording>/`.

```bash
python -m scripts.analysis.rgbd.trajectory.loop --list
python -m scripts.analysis.rgbd.trajectory.loop --bag 20261026_172644
python -m scripts.analysis.rgbd.trajectory.synthetic_loop
```

## What is committed

Commit code, tests, documentation, `report/` sources, and `data/recording_labels/`. Do not
commit `data/*.db3` or anything under `out/`.

## Figure notes

Trajectory CSVs and spatial figures use GrassVIO world for recordings and simulation
world for synthetic runs. The frame definitions, data contracts, and reproduction
commands are in [World and camera frames](docs/world_camera_frames.md).

In the local output tree, the SIFT and ORB-SLAM3 comparison figures and paired CSVs are
under `out/presentation/orbslam3_sift_overlap/`. For the full f2–900 SIFT curve in the
073137 comparison, use `20261119_073137/sift_world.csv` and its sibling
`world_frame.json`. The standalone odometry run for that recording ends at f734.


Figures keep the title, axis labels, units, legend, and short objective markers such as
frame numbers, `n=`, `Unavailable`, and `Threshold = x.xx px`. The notes below are not drawn.

`IMU (RGB-D fitted)` is an offline fit to SIFT RGB-D poses. It is not ground truth.
`IMU (v0 = 0 m/s)` starts at zero velocity. In GrassVIO world, Z is up,
the origin is on the estimated ground under the anchor camera, and X follows its horizontal heading. The detail view draws
RGB-D VO and the fitted IMU; the main world figure includes the zero-velocity IMU.

On a real-wind trajectory, thick line segments are the reviewed wind frames. The wind-segment
plot uses the same world axes and shows displacement from each curve’s first common wind frame.
Agreement between the fitted IMU and RGB-D is not an independent accuracy check. The same
limit applies to the full-sequence compensation fit described under IMU drift.

Simulation path panels keep equal metre scale. A constant camera height is a property of the
rendered world, and the x-z panel is not a zoom. On the square control, true rotation is zero
and side displacement is piecewise constant. A case whose saved `selection_status` is
`no_supported_filtering_policy` remains a reference in the case table; that status is not a
figure title. Joint-search recording grids use one shared scale inside each recording.
Position-difference heatmaps use filtered minus unfiltered position median, in millimetres;
negative means the filtered path is closer to ground truth.

Residual-gate histograms sum counts. Seeds 11 and 22 use opposite injection directions.
Marked dots are the shared residual threshold. A corruption example shows the original RGB
frame; each arrow is a coordinate offset, not a new image. If a match table has no inlier
column, the preview draws every saved match. OpenVINS traces start after initialization,
while raw IMU and visual traces cover the recording. OpenVINS compensates translation only;
rotation stays the GrassVIO visual-inertial fit, and OpenVINS rotation compensation is not
used. Ranking bars are OpenVINS-to-visual alignment RMSE. Diagnostic sample counts stay in
the tables, with `n=` on the chart when a bar needs it. Trajectory last-frame distances,
initialization, and labeled-revisit gaps are printed by the trajectory CLI.

## Checks

```bash
poe test
poe lint
poe typecheck
ruff format --check src scripts tests preview
git diff --check
```
