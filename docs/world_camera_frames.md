# Trajectory coordinate frames

Real recordings export absolute trajectories in GrassVIO world. Synthetic runs export absolute trajectories in the simulator's native world. The default applies to spatial CSVs, XY/XZ figures, SVGs, and the joint-search and prior-robustness demo videos.

## GrassVIO world frame

The reference camera has a recorded RGB frame number and global timestamp. World +Z points up against gravity, +X follows the horizontal projection of the reference camera's optical axis, and +Y completes a right-handed basis. The origin is on the estimated ground under that camera. World XY is the top view and XZ is a side view.

The reference RGB camera uses OpenCV axes. A camera center in the reference basis maps by `C_world = R_world_from_reference @ C_reference + t_world_from_reference`. The reference center is `[0, 0, h]`. The anchor depth inliers estimate the grass-top plane and `h` includes the documented grass-height assumption, 0.10 m by default. A separately initialized series uses its saved position and rotation at the same physical camera to register it before plotting. Displacements and rotations use the world axes. A displacement plot may set the first sample to zero and labels the result as displacement.

The sidecar records the anchor, ground estimate, and gravity provenance. For `073137` gravity comes from a stationary interval. For `085224`, `074125`, and the f1 comparison on `172644`, the gravity used for publication depends on a same-recording RGB-D/IMU fit. The plotted RGB-D and IMU agreement is a method comparison. The two GrassVIO recordings in the ORB-SLAM3 comparison have no independent ground truth.

## Simulation world frame

The simulator camera pose at the estimated path's reference frame supplies the rotation and translation from Camera-0 to native world. The sequence's own `truth/poses.csv` supplies the metric scale, absolute positions, and ground-truth orientation. The public case tables verify the sequence identity, source pose hash and frame support. When the stage already exports world coordinates, the redraw verifies existing truth and uses the coordinates directly.

## CSV and metadata

- Public position fields are `world_x_m`, `world_y_m`, and `world_z_m`. A shared table identifies each series with `source` or the table's method identifier. Frames and nanosecond timestamps use the original recording clock or the sequence-relative simulation clock.
- `coordinate_frame` identifies `grassvio-world-frame-v1` or `grassvio-simulation-world-frame-v1`. The accompanying `world_frame.json` or `*.world_frame.json` records the reference, units, provenance and transform. When present, `world_from_camera_r00` through `world_from_camera_r22` map vectors from a sample's camera to world.
- The solver reads reference-camera poses from `internal/reference_camera_poses.csv`. Alignment tables, relative PnP steps, raw OpenVINS and ORB-SLAM3 exports, and simulator checkpoints retain their original measurement conventions. Independent ORB-SLAM3 tracker poses are diagnostic because map resets can change the coordinate system.
- Scalar distances, position RMSE, rotation magnitudes, residuals, retention and frozen weight decisions can be reused across a shared rigid frame change. An unverified physical reference raises an error at the world export boundary.

## Reproduce the recorded outputs

Run from the repository root. Set `PYTHONPATH=src` and use the existing `.venv`. The examples write reruns under a separate output root.

```sh
export PYTHONPATH=src
dst=out/verification/world-frame-rerun
rgbd=out/analysis/rgbd/trajectory
vi=out/analysis/visual_inertial
rel=out/analysis/rgbd/reliability

.venv/bin/python -m scripts.analysis.rgbd.trajectory.odometry \
  --dataset out/extract/20261119_073137 --frames 5 --out "$dst/odometry"

.venv/bin/python -m scripts.plot.trajectory --loop-overview \
  --input "$rgbd/odometry/20261119_073137" --out "$dst/odometry-overview"

.venv/bin/python -m scripts.analysis.rgbd.trajectory.loop \
  --bag 20261026_172644 --out "$dst/loop"

.venv/bin/python -m scripts.plot.trajectory --aligned-overview \
  --input "$vi/compare_trajectories/selected/20261026_172644" --out "$dst/aligned"

.venv/bin/python -m scripts.analysis.visual_inertial.wind_trajectory \
  --bag 20261106_085224 --out "$dst/wind"

.venv/bin/python -m scripts.plot.dual_imu \
  --input "$vi/dual_imu/20261119_073137" --out "$dst/dual-imu"

.venv/bin/python -m scripts.plot.real_wind_comparison \
  --input "$vi/real_wind_comparison/20261106_085224/sobol-0074-guard-106137a8275a" \
  --out "$dst/real-wind-policy"

.venv/bin/python -m scripts.analysis.imu.trajectory --bag 20261026_172644 \
  --out "$dst/imu"

.venv/bin/python -m scripts.analysis.imu.drift --input out/extract/20261026_172644 \
  --out "$dst/drift"

.venv/bin/python -m scripts.analysis.imu.drift_axes --input out/extract/20261026_172644 \
  --out "$dst/drift-axes"

.venv/bin/python -m scripts.analysis.orbslam3.compare_sift --out "$dst/sift-vs-orb"
```

For saved odometry poses, `scripts.analysis.world_frame_migration odometry --input RUN --dataset RECORDING --out STAGE` stages the canonical CSV and SVG without running the pose estimator. The same command with `aligned` stages a saved f1-aligned comparison.

The standalone `073137` odometry run stops at f734. The published SIFT vs. ORB-SLAM3 overlay uses the f2–900 SIFT series from the dual-IMU run and the final ORB-SLAM3 camera trajectory. The `085224` overlay uses the f2–523 unfiltered SIFT series from the recorded wind comparison and the final ORB-SLAM3 camera trajectory. It marks the reviewed wind interval f95–209. Both overlays register at f2 with a rigid metric transform. The CSV and sidecar for each are under `out/presentation/orbslam3_sift_overlap/<recording>/`.

`scripts.analysis.openvins.compare` publishes `visual_grassvio_world.csv`, `openvins_grassvio_world.csv`, `openvins_time_matches_grassvio_world.csv`, and `world_frame.json`. The rigid fit remains the reference-camera intermediate under `internal/` unless both inputs already carry matching GrassVIO world sidecars. `export_component_csvs` writes world displacement and world rotation-vector components, with `component_anchor.json` and `component_world_frame.json`. `gravity_unit_vector.csv` remains the RGB-camera measurement at that anchor. The plotters `scripts.plot.openvins` and `scripts.plot.openvins_effect` read the published world tables when those files are present and still accept the older unlabeled match table. Recorded verification requires the runtime camera CSV, the visual trajectory or per-frame GrassVIO components, and the recording anchor. This checkout verifies the geometry with fixtures when those recordings are absent.

## Reproduce the simulated outputs

FFmpeg is required for the demo videos.

```sh
.venv/bin/python -m scripts.analysis.rgbd.trajectory.synthetic_loop --out "$dst/synthetic"

.venv/bin/python -m scripts.plot.reliability_joint_search \
  --stage "$rel/joint_search/joint-8b97b9a71985/full" --recording 20260926_102608b \
  --out "$dst/joint"

.venv/bin/python -m scripts.plot.reliability_prior_robustness \
  --stage "$rel/prior_robustness/prior-62a45e7f009b/repair" --recording 20260926_102608b \
  --out "$dst/prior"

.venv/bin/python -m scripts.plot.reliability_loop \
  --input "$rel/loop/calibration-26067fa64193" --out "$dst/reliability-loop" \
  --case 20260926_102608b_f000020_primary_none_s11_n121_b0.00_p11_oracle-static-correct

.venv/bin/python -m scripts.plot.reliability_trajectory \
  --input "$rel/trajectory/main-7472b7199eb3" --out "$dst/reliability-trajectory" \
  --case 20260926_102608b_f000020_gentle_arc_none_s11_n33_b0.00_p11_r0.90

.venv/bin/python -m scripts.plot.reliability_ablation \
  --input "$rel/ablation/ablation-02c3a99f478a" --out "$dst/ablation"

.venv/bin/python -m scripts.plot.reliability_corruption \
  --input "$rel/corruption/corruption-356a8e0bf746" --out "$dst/corruption"

.venv/bin/python -m scripts.plot.reliability_tuning \
  --input "$rel/tuning/full-034c60438dee" --out "$dst/tuning"
```

The mixed-wind run writes world coordinates for both estimated and true centers in each `frames.csv`. The balanced-wind result tables contain scalar trajectory scores and keep the frozen candidates, weighting, policies and run settings.
