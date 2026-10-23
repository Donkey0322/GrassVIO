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
`out/feature/report.md`; like the rest of `out/`, it is ignored by git.

## Quick start

Python 3.11 or newer is required.

```bash
sh scripts/bootstrap_venv.sh
.venv/bin/python -m features.study
```

The study finds every `data/*.db3` recording, runs the full pipeline with a progress bar, and
keeps completed work. Extraction, simulation, and scoring run in parallel; `--jobs` controls how
many jobs run at once and defaults to the number of CPUs.

Useful options:

```bash
# Use four workers.
.venv/bin/python -m features.study --jobs 4

# Use 10 evenly spaced frames per recording for a faster smoke test.
.venv/bin/python -m features.study --frames 10

# Rebuild simulations and feature scores. Existing source extraction is kept.
.venv/bin/python -m features.study --force
```

To rebuild everything, delete `out/` and run the command again. Do not delete `data/`.

## Output layout

All generated products from the main pipeline live under `out/`:

```text
out/
├── source/<bag>/                   # extracted RGB, depth, timestamps, gyro, accel
├── simulation/
│   ├── axis/<bag>/<motion>/        # one-axis simulated frame pairs
│   └── combined/<bag>/             # shared six-DoF motion
└── feature/
    ├── axis/
    │   ├── batches/                # per-bag, per-motion scores
    │   ├── analysis.md
    │   ├── axis_summary.csv
    │   └── trials.csv
    ├── combined/
    │   ├── batches/                # per-recording scores
    │   ├── analysis.md
    │   ├── recordings_summary.csv
    │   └── per_source_frame.csv
    ├── figures/                    # final SVG figures
    ├── logs/
    └── report.md                   # optional, manually written from the generated evidence
```

The pipeline never needs `dataset/`. That directory belongs to older standalone commands and
scripts described under **Individual tools**.

## Experiment

Fifteen grass recordings are used in the current run. Thirty evenly spaced source frames from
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
.venv/bin/python -m extract_bag data/20260926_102608b.db3 \
  --output out/source/20260926_102608b \
  --preview
```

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
- `src/features/progress.py`: terminal progress display
- `src/simulate/simulator.md`: simulator coordinate frames and batch format

## Individual tools

The main study command is recommended. The following commands are useful for small experiments.
Their defaults still use `dataset/`, which is also ignored by git.

Extract one bag using the extractor's legacy default output:

```bash
.venv/bin/python -m extract_bag data/20260926_102608b.db3
```

Run the controlled 2-D affine benchmark:

```bash
.venv/bin/python -m features.synthetic dataset/20260926_102608b
```

Generate and score one custom six-DoF simulation batch:

```bash
.venv/bin/python -m simulate dataset/20260926_102608b \
  --out dataset/example_sim \
  --frame 0 \
  --height 1.0 \
  --samples 6 \
  --motion-xyz 0.05 0.03 0.00 \
  --motion-rpy 0 0 0 \
  --sigma-xyz 0.02 0.02 0.03 \
  --sigma-rpy 3 3 5 \
  --seed 1
.venv/bin/python -m features.simulator dataset/example_sim
```

Legacy complete scripts:

```bash
sh scripts/run_axis_sweep.sh
sh scripts/run_recording_study.sh 30
```

Those scripts write under `dataset/`; they are separate from the `out/` layout.

## Development

Bootstrap and activate the environment:

```bash
sh scripts/bootstrap_venv.sh
source .venv/bin/activate
```

The script installs the project in editable mode plus Ruff and Pyright. In Cursor, select
`.venv/bin/python` as the workspace interpreter. Ruff uses a 100-character line length and
Pyright runs in strict mode.

Before handing off a code change:

```bash
ruff check src tests
ruff format --check src tests
pyright
python -m unittest discover
```
