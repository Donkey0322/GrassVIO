# OpenVINS adapter

The adapter keeps GrassVIO as the reliability front end and uses OpenVINS only as the
visual-inertial estimator. It prepares one existing GrassVIO extract without resampling
camera frames.

This first branch establishes the reproducible baseline. It does not yet feed `R_i` into the
OpenVINS update. The next integration step is to score OpenVINS' own active KLT IDs and expose
either a per-frame mask or a per-feature measurement covariance.

## What it produces

- `imu.csv`: one IMU timeline made from the separate RealSense gyro and accelerometer topics.
- `images.csv`: color-frame timestamps and paths used by the replay node.
- `config/estimator_config.yaml`: mono color-camera OpenVINS configuration.
- `config/kalibr_imucam_chain.yaml`: camera intrinsics and camera-from-IMU extrinsics.
- `config/kalibr_imu_chain.yaml`: IMU model and placeholder noise densities.
- `manifest.json`: source, time origin, merge policy, calibration, and warnings.

The output timestamps start at the earliest retained IMU or camera sample. This keeps ROS
message timestamps non-negative while preserving the relative RealSense global clock.

## Prepare a recording

First create the normal extract:

```bash
poe extract --bag 20260926_102706d
poe openvins-export --input out/extract/20260926_102706d
```

The second command writes `out/openvins/20260926_102706d/`. Gyro and accelerometer samples
are merged on the union of their common timestamps. The default policy interpolates the
missing vector; `--imu-policy nearest` is available for an ablation.

Before quantitative evaluation, replace the placeholder IMU noise densities with Allan
measurements for the actual D455f. The color metadata reports
`Inverse Brown Conrady`; the generated config uses OpenVINS `radtan`. Validate that choice
with a calibrated target or explicit undistortion. Online camera intrinsics, extrinsics,
and time offset are disabled so the first comparison isolates GrassVIO.

## Run OpenVINS

The repository includes a reproducible ROS 2 Humble image with OpenVINS pinned to commit
`6948812`. Build and enter it from PowerShell:

```powershell
docker build `
  -f integrations/openvins/Dockerfile `
  -t grassvio-openvins:humble `
  integrations/openvins
.\integrations\openvins\docker_run.ps1
```

Inside the container:

```bash
/workspace/grassvio/integrations/openvins/run_trajectory.sh \
  /workspace/grassvio/out/openvins/20260926_102706d
```

The same run can be started from PowerShell without entering the container:

```powershell
.\integrations\openvins\run_trajectory.ps1 `
  -Dataset out/openvins/20260926_102706d
```

Alternatively, use a machine or WSL distribution with a supported ROS 2 installation and an
OpenVINS build.
Start the subscriber:

```bash
ros2 launch ov_msckf subscribe.launch.py \
  config_path:=/absolute/path/to/out/openvins/20260926_102706d/config/estimator_config.yaml \
  use_stereo:=false \
  max_cameras:=1
```

Then replay from a second shell that has `rclpy`, `sensor_msgs`, OpenCV, and this project
installed:

```bash
poe openvins-replay out/openvins/20260926_102706d
```

The replay node publishes `/camera/color/image_raw` and `/camera/imu`. It waits briefly for
the OpenVINS subscriber, then follows the recorded timing. The estimated pose topic is
`/ov_msckf/poseimu`.

## Build backend trajectories

Run these commands in parallel after OpenVINS and the replay node are running:

```bash
poe openvins-record out/openvins/20260926_102706d
poe openvins-visual --dataset out/extract/20260926_102706d
```

`openvins-record` subscribes to `/ov_msckf/poseimu`, writes the native IMU trajectory, converts
the IMU pose to the color-camera frame with `COLOR_TO_IMU`, and writes a TUM file. Stop it with
Ctrl-C after the replay finishes. `openvins-visual` runs the established SIFT RGB-D backend and
writes the same common camera trajectory schema.

The common CSV stores:

- the body origin in meters;
- a quaternion in ROS order;
- the complete world-from-body rotation matrix;
- an absolute RealSense timestamp and the nearest color-frame index.

This means later visualization code does not need to know whether a point came from RGB-D
odometry or OpenVINS.

Align the two backends without plotting:

```bash
poe openvins-compare \
  --openvins out/analysis/openvins/20260926_102706d/runtime \
  --visual out/analysis/openvins/20260926_102706d/visual \
  --out out/analysis/openvins/20260926_102706d/comparison
```

The comparison keeps the rigid SE(3) fit, its pairs, and its RMSE. A reference-camera visual
trajectory is an intermediate: the public files are `visual_grassvio_world.csv`,
`openvins_grassvio_world.csv`, `openvins_time_matches_grassvio_world.csv`, and
`world_frame.json` in the comparison directory. The fit itself stays under `internal/` with
the historical root filenames as a read adapter. Those adapter tables are the visual
reference-camera basis and do not declare GrassVIO world. If both inputs are already
`grassvio-world-frame-v1` and their sidecars name the same anchor, the command reuses that
frame instead of registering again. Pass `--dataset` when the visual directory has no
`trajectory_metadata.json`.

`scripts.analysis.openvins.export_component_csvs` writes the twelve component tables in that
same world, plus `component_anchor.json` and `component_world_frame.json`. The gravity
exporter reads the anchor file or, if it is absent, the legacy component CSV. Its
`gravity_unit_vector.csv` stays in the RGB camera at that anchor.

Generate the trajectory and diagnostic images:

```bash
poe plot-openvins \
  --comparison out/analysis/openvins/20260926_102706d/comparison
```

To evaluate GrassVIO's `spatial` SIFT filter inside OpenVINS:

```bash
poe openvins-filter-visual \
  --extract out/openvins_smoke/20260926_102706d \
  --dataset out/openvins/20260926_102706d
.\integrations\openvins\run_trajectory.ps1 `
  -Dataset out/openvins/20260926_102706d_grassvio-spatial
```

The derived dataset blacks out circular regions around the 10% lowest-ranked scorable
SIFT matches. OpenVINS still runs its own KLT tracker, but rejects texture in those
regions. This is a visual-front-end bridge, not yet a per-feature covariance update.

The current test used a gentler `--keep-fraction 0.98 --radius-px 8` because the default
10% rejection at 20 px starved dynamic initialization. Generate the baseline/filtered
comparison image with:

```bash
poe plot-openvins-effect \
  --baseline-comparison out/analysis/openvins/20260926_102706d/comparison \
  --filtered-comparison out/analysis/openvins/20260926_102706d_grassvio-spatial-soft/comparison \
  --visual out/analysis/openvins/20260926_102706d/visual/visual_camera_trajectory.csv \
  --filtered-dataset out/openvins/20260926_102706d_grassvio-spatial-soft \
  --extract out/openvins_smoke/20260926_102706d
```

For the full-set ranking and aggregate view:

```bash
poe plot-openvins-aggregate \
  --dataset-root out/extract \
  --openvins-root out/analysis/openvins \
  --out out/analysis/openvins/aggregate_all
```

The aggregate reads each recording's GrassVIO-world `drift_axes.csv` and the matching
`out/analysis/openvins/<recording>/runtime/openvins_camera_trajectory.csv`. It ranks
recordings by OpenVINS-to-visual alignment RMSE, writes five evenly spaced individual
best-to-worst figures, and aggregates median/IQR error curves. A recording without the
world drift table or the runtime camera CSV is not a substitute for another recording.

## First comparison

Run the same exported recording with GrassVIO reliability `off`, `residual`, `spatial`, and
`spatiotemporal`. Keep OpenVINS calibration fixed between runs. GrassVIO scores must refer
to the same KLT tracks used by OpenVINS; filtering an independently detected SIFT track set
would confound the front end with the back end.
