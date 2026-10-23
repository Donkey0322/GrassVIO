# GrassVIO

Vegetation-aware visual front end for visual-inertial odometry. The current code extracts a RealSense rosbag into timestamped RGB, depth, gyroscope, and accelerometer files.

Simulator usage and the 6-DoF data format: [src/simulate/simulator.md](src/simulate/simulator.md).

## Current feature study

The current study evaluates ORB, SIFT, HOG, and BFM on 15 grass recordings. Each real RGB frame
is paired with a planar simulated view whose homography, camera rotation, translation, and depth
are known. A match is correct when it is within 3 px of the homography ground truth. The same
Lowe-ratio selection, RANSAC, and two-frame PnP VO evaluation are used for every descriptor.

### Conclusions

- SIFT is the most stable overall baseline. Its typical two-frame VO error on the shared
  combined-motion study is about 0.01 degrees and 0.4 mm.
- BFM often gives more accurate VO than ORB, but it is not universally better. Its main failure
  is scale change: at z = 0.2 m its match precision is 0.31 and VO succeeds on 80% of trials.
- ORB returns a pose reliably, but loses more precision on moving-camera recordings
  (moving minus still: -0.105) and has larger VO error than SIFT or BFM.
- HOG handles large roll and pitch well, but fails on large yaw. At yaw = 20 degrees its
  precision is 0.61 and its VO success rate is 0%.
- Planar x/y translation is generally easiest. Large rotation, yaw for HOG, and z translation
  for BFM are the important stress cases.

These are conditional findings, not a claim that one descriptor is always best. The simulation
treats grass as a rigid plane, the moving and still groups contain different takes, and the VO
result is a two-frame estimate rather than a complete VIO trajectory. The next research step is
to combine appearance, depth, IMU residual, and temporal persistence into a landmark-reliability
score.

### Data flow

```text
data/<bag>.db3
  -> extract_bag
  -> dataset/<bag>/{rgb,depth,timestamps,gyro,accel}
  -> simulate.sweep
  -> known source/sim pairs + valid_mask + geometry_depth + ground-truth motion
  -> ORB / SIFT / HOG / BFM matching
  -> Lowe ratio 0.8
  -> homography RANSAC (match evaluation) and PnP-RANSAC (two-frame VO)
  -> compare matches and pose with simulator ground truth
  -> aggregate CSV, SVG, and analysis.md reports
```

`extract_bag` preserves original timestamps and lossless 16-bit depth. It does not resample,
interpolate, pair, or drop sensor samples. The simulator uses real RGB frames but applies known
camera motion, allowing all four descriptors to be tested against the same answer.

### Reproduce the studies

From a bootstrapped repository:

```bash
# One axis at a time: roll, pitch, yaw, x, y, and z at three magnitudes.
# Defaults to 30 source frames from every bag in data/.
sh scripts/run_axis_sweep.sh

# Combined motion (all six degrees of freedom at once): still versus moving recordings.
sh scripts/run_recording_study.sh 30

# Both studies, with a progress bar, from the bags through the figures and analysis text.
# Existing files under out/ are kept. --force rebuilds simulations and scores.
# out/source, out/simulation, out/feature, and out/feature/figures.
.venv/bin/python -m features.study
```

Both scripts start from `data/*.db3`, extract missing recordings, generate the simulation
batches, run all four feature methods, estimate VO, and write the final reports. Generated
datasets and reports are ignored by git.

### File guide

- `src/extract_bag/`: rosbag2 decoding and lossless sensor extraction without ROS 2.
- `src/simulate/`: planar camera simulation and one-axis/combined-motion batch generation.
- `src/features/{orb,sift,hog,bfm}/`: the four feature methods.
- `src/features/selection.py`: Lowe-ratio and homography-RANSAC match selection.
- `src/features/vo.py`: depth back-projection, EPnP-RANSAC, iterative refinement, and pose error.
- `src/features/simulator.py`: scores one simulation batch against known ground truth.
- `src/features/transport.py`: aggregates the one-axis motion sweep.
- `src/features/recordings.py`: joins combined-motion scores with bag gyro and compares recordings.
- `scripts/run_axis_sweep.sh`: complete one-axis study pipeline. Writes `dataset/`.
- `scripts/run_recording_study.sh`: complete combined-motion recording study pipeline. Writes `dataset/`.
- `out/source/<bag>/`: extracted RGB, depth, and IMU from `python -m features.study`.
- `out/simulation/axis/` and `out/simulation/combined/`: simulated frames from that command.
- `out/feature/axis/analysis.md`: one-axis conclusions and tables from that command.
- `out/feature/combined/analysis.md`: moving-versus-still conclusions and tables.
- `out/feature/figures/`: the figures from that command.

## Development

Python 3.11 or newer. From the repo root:

```bash
sh scripts/bootstrap_venv.sh
source .venv/bin/activate
```

That creates `.venv`, installs this project in editable mode (`pip install -e .` via `requirements-dev.txt`), installs Ruff and Pyright, and links `ffmpeg` onto the virtual environment `PATH`. `ffmpeg` is only used by `--preview`.

In Cursor, choose the workspace interpreter `.venv/bin/python`. The recommended extensions are Python (`ms-python.python`) and Ruff (`charliermarsh.ruff`). After installing them, reload the window so format-on-save picks up the workspace settings.

| Path | Role |
| --- | --- |
| `src/extract_bag/` | Extractor package. Run it with `python3 -m extract_bag`. |
| `scripts/` | Environment setup and end-to-end study scripts. |
| `data/` | Local recordings. `data/.gitkeep` keeps the folder in git. `*.db3` is ignored. |
| `dataset/` | Extractor output. Ignored. |
| `pyproject.toml` | Package metadata, Ruff, and Pyright. |
| `.vscode/settings.json` | Workspace interpreter, Ruff format-on-save, Pyright strict. |

Ruff is the formatter and linter (line length 100). Pyright runs in strict mode. This workspace leaves Flake8 disabled and uses Ruff for both jobs. Before handing off a change:

```bash
ruff check src
ruff format src
pyright
```

The extractor reads `topics` and `messages` from the bag and decodes CDR itself, so a ROS 2 install and a sibling `metadata.yaml` are unnecessary. Stream topics are chosen from message type, topic name, and, for images, pixel encoding.

## Run

```bash
python3 -m extract_bag data/20260926_102608b.db3
```

The default output directory is `dataset/<bag stem>/`. Pass `--output` to choose another directory.

Required streams are RGB, depth, gyro, and accel. If one is missing, or if more than one topic matches it, the script stops and names the candidates. Per-frame metadata is optional. A missing metadata topic leaves the global-time columns empty and prints a warning.

Re-running replaces only the extractor's own products:

- `rgb/<digits>.png` and `depth/<digits>.png`
- `rgb_timestamps.csv`, `depth_timestamps.csv`, `gyro.csv`, `accel.csv`
- `metadata.json`
- `preview.mp4`, which is removed even when `--preview` is not passed

Any other file in the output directory is left alone. If a run fails halfway, run it again; a partial directory should not be used.

## Output

```text
dataset/20260926_102608b/
├── rgb/                    # lossless RGB PNG
├── depth/                  # lossless 16-bit grayscale PNG
├── rgb_timestamps.csv
├── depth_timestamps.csv
├── gyro.csv                # rad/s
├── accel.csv               # m/s^2
└── metadata.json
```

RGB PNGs are standard RGB. A `bgr8` source is swapped to RGB; this recording is `rgb8`, so the bytes are unchanged. Depth PNGs are 16-bit grayscale. PNG stores those samples big-endian, and the values are the original `mono16` pixels, including zeros. They are not scaled and not converted to 8-bit.

Depth in meters is `pixel * depth_units`. For this recording `depth_units` is `0.001`, under `streams.depth.depth_units` in `metadata.json`.

Gyroscope columns are `angular_velocity_x/y/z` in rad/s. Accelerometer columns are `linear_acceleration_x/y/z` in m/s^2. Orientation is not available (`orientation_covariance[0] = -1`). On this recording the accelerometer magnitude is about one g, which matches those units.

## Timestamps

Each CSV has more than one clock. Do not mix them.

| Column                | Meaning                                                                                                                                                            |
| --------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `timestamp_ns`        | rosbag2 `messages.timestamp`, integer nanoseconds. Relative bag clock, not Unix time. Copied exactly.                                                              |
| `header_stamp_ns`     | `sensor_msgs/Header` stamp in nanoseconds. In this recording it equals `timestamp_ns` for every RGB, depth, gyro, and accel sample.                                |
| `global_timestamp`    | RealSense metadata field `timestamp`, original millisecond text. This recording uses the Global Time domain. Keep it as text; a binary float does not preserve it. |
| `global_timestamp_ns` | That same value converted to integer nanoseconds. Use this to align RGB, depth, gyro, and accel.                                                                   |
| `system_time`         | RealSense host clock, original text.                                                                                                                               |
| `metadata`            | Full per-frame metadata string. `Frame Timestamp` is the device clock in microseconds for the same capture events as `global_timestamp`.                           |

`timestamp_ns` is the right column to preserve the bag. It is a poor cross-sensor capture clock in this recording: image bag times are biased by several milliseconds, and IMU bag times arrive in bursts instead of the steady 200 Hz gyro / 100 Hz accel sensor period. `global_timestamp_ns` follows the sensor clock.

The extractor prints nearest-sample offsets between RGB and the other streams on both clocks. Those numbers are diagnostics. Nothing is paired by filename, dropped, reordered, or interpolated. On this recording the same RGB and depth index happens to be the same hardware frame, about 33 µs apart in global time, but index pairing is not a rule for the next recording.

## Preview video

```bash
python3 -m extract_bag data/20260926_102608b.db3 --preview
```

Activate `.venv` first so `ffmpeg` is on `PATH`. The file is `preview.mp4` in the output directory. It plays the RGB PNGs at the nominal stream rate for inspection. It is not a substitute for `rgb/` and the timestamp CSV.

## Synthetic feature benchmark

Evaluate ORB, SIFT, HOG, and BFM against known 2-D translations and rotations:

```bash
python3 -m features.synthetic dataset/20260926_102706d
```

By default the command evenly samples the first, middle, and last RGB frames. Use `--sample 5`
for five frames, or repeat `--frame` to choose exact indices. It creates transformed images from
each real RGB frame, then evaluates every method against the exact affine transform used to make
each image. A match within 3 pixels of its ground-truth position is correct; change this with
`--tolerance`.

Results are written under `dataset/<recording>/features/synthetic/frame_<index>/`:

- `results.csv`: detection repeatability, retention, match precision, pixel error, descriptor
  ratio, RANSAC selection, and runtime.
- `matches.csv`: every match with best/second-best distance, ratio, margin, ground-truth pixel
  error, correct/incorrect label, and whether selection kept it.
- `match_precision.svg`: correct-match fraction for all transformations.
- `selected_match_precision.svg`: correct-match fraction after ratio and RANSAC selection.
- `feature_retention.svg`: fraction of visible source detections found again.
- `images/`: the generated translation and rotation trials.

When several frames are used, their combined CSV and mean charts are under
`features/synthetic/summary/`.

This is a controlled 2-D benchmark. It does not estimate or claim the real camera motion in the
recorded sequence. A later depth benchmark will use camera intrinsics, depth, and a known 3-D
transform.

Generate known 6-DoF viewpoints with the planar simulator, then score the four methods
against the written homography. The local report batch used this exact generate command:

```bash
python3 -m simulate dataset/20260926_102706d \
  --out dataset/sim_102706d_frame0 \
  --frame 0 \
  --height 1.0 \
  --samples 6 \
  --motion-xyz 0.05 0.03 0.00 \
  --motion-rpy 0 0 0 \
  --sigma-xyz 0.02 0.02 0.03 \
  --sigma-rpy 3 3 5 \
  --seed 1 \
  --preview
python3 -m features.simulator dataset/sim_102706d_frame0
```

Cite those flags in the report. Mean motion is a small translation; the rotation on each pair
comes from `--sigma-rpy`. `--seed 1` makes the six viewpoints repeatable. The simulator also
writes `simulate_args.json` next to the images.

`python3 -m features.simulator` reads a batch's `simulation_ground_truth.json`: it pairs the
source copy with every later simulated image and uses the stored `homography`, `r10`, and `t10`.
Camera `K` comes from `src/simulate/camera.py`. A match is correct at 3 px versus that
homography; selection is Lowe ratio 0.8 then RANSAC at 3 px.

Results are written under `features/simulator/`:

- `run.json`: evaluate settings plus the generate command when `simulate_args.json` is present
- `analysis.md`: report-ready tables, commands, and observations
- `results.csv`: per-pair motion, retention, precision, selected precision, descriptor
  ratio/margin, and runtime
- `summary.csv`: one pooled row per method
- `ratio_precision_recall.csv`: Lowe-ratio sweep
- `results_matches.csv`: every match with descriptor ratio, ground-truth pixel error, and whether
  selection kept it
- charts of precision, retention, and error versus rotation, translation, and image-center shift

The same run also does two-frame visual odometry with the steps of Jinming's
`rgbd_odometry.py`: Lowe-ratio matches back-project through the source frame's `depth/` image
(bilinear, all four neighbours valid), EPnP-RANSAC (2 px, 3000 iterations) and an iterative
refine solve the camera motion, and the simulated frame's `depth/` gives a 3D consistency check.
The columns `vo_inliers`, `vo_reprojection_px`, `vo_depth_check_m`, `vo_rotation_error_deg`,
`vo_direction_error_deg`, and `vo_translation_error_m` compare that pose with the stored `r10` and
`t10`. A method with fewer than 6 PnP inliers has no pose, and that counts as a failure. This is
two-view odometry, not a trajectory, and it has no IMU.

### Recordings that share one motion

`scripts/run_recording_study.sh` builds one source/sim pair per real frame for every bag in
`data/`, using one shared commanded motion (`xyz` 0.05 0.03 0.1 m, `rpy` 5 10 20 deg), so the
commanded motion cannot rank batches. What differs is how the real camera moved while the bag was
recorded. `features.recordings` joins the scores with the bag gyro (aligned on
`global_timestamp_ns`) and compares still versus moving recordings:

```bash
sh scripts/run_recording_study.sh
```

The script extracts any missing bag, writes each batch under `dataset/recordings/<bag>/`, scores
them, and runs `python3 -m features.recordings dataset/recordings --extracts dataset --output
dataset/recordings/study`. Pass a frame count and bag names to score a subset, for example
`sh scripts/run_recording_study.sh 30 20260926_155555`.

Those folders also carry `valid_mask/` (255 where the warp has pixels), `depth/` (planar mm,
0 where invalid), and `geometry_depth/` (plane depth for every pixel). Scoring uses only `rgb/`,
the source `depth/`, and the JSON.

### Rebuilding the batch layout and one-axis sweeps locally

`python3 -m simulate.sweep` writes the same folder layout as the imported batches (interleaved
source/sim frames, `source_frame`, `valid_mask/`, `depth/`, `geometry_depth/`). With `--combined`
it applies the one shared motion to every real frame; checked on frame 0 of `20261007_080033`, the
RGB, valid mask, and source depth are byte-identical and the sim depth differs by at most 1 mm on a
handful of pixels (rounding). The stored homography is the same up to a scale factor.

```bash
python3 -m simulate.sweep dataset/20261007_080033 --out dataset/combined_local --count 100000 --combined
```

Without `--combined` it applies one axis at a time (roll, pitch, yaw, X, Y, Z at three sizes each) to
evenly spaced frames, and `features.transport` scores all of those batches and compares the axes:

```bash
sh scripts/run_axis_sweep.sh            # 30 frames x every bag x 18 motions
```
