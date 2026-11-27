# Trajectory plot coordinate frames

## GrassVIO world frame

The reference RGB camera is called camera 0 in the transform. Its frame number in the original recording can be different. A saved frame number and nanosecond timestamp identify the same camera in the trajectory, gravity estimate, and RGB frame table.

The camera uses the OpenCV axes (right, down, optical forward). World (+Z) points up, (+X) follows the reference optical axis projected onto the horizontal plane, and (+Y) points left. The resulting basis is right-handed. The origin is on the estimated ground under the reference camera. World XY is the top view and XZ is a side view.

A camera center in the anchor frame maps to (C_w = R_{wc} C_a + t_{wc}). The anchor maps to ([0, 0, h]), with (h = Z_c g_{a,z} + d_w). Here (Z_c) is the optical depth to the grass-top plane, (g_{a,z}) is the forward component of unit down, and (d_w) is the assumed grass height (0.1 m by default). At that depth the optical ray meets the grass-top plane at world (Z = d_w). Each recording has its own local origin and heading.

The depth estimator projects valid SIFT depths at the anchor onto gravity, takes the median height of plane inliers, and converts that height to optical depth. The reports record the matched depth frame, inlier count, and height assumption. `--grass-depth-m` supplies an explicit optical depth in meters. A missing anchor, an undefined horizontal heading, or an optical axis that does not intersect the grass in front prevents a verified ground transform.

The gravity in the saved dual-IMU manifest is from a rest window containing the anchor. The real-wind run uses fitted gravity transported to the anchor and requires `--allow-fitted-gravity`. Its gravity estimate depends on RGB-D. The OpenVINS gravity export uses resting accelerometer measurements and transports the direction with gyro rates corrected by the bias from the GrassVIO alignment. New gravity exports record the alignment file that supplied the bias.

The legacy gravity-aligned frame has an origin at the camera and uses the projected camera right axis to set yaw. Its `world_*` columns have a different meaning. The redraw tools prefer stored anchor-camera XYZ and can invert a verified legacy rotation when those columns are absent. A v1 sidecar states the transform, source files, gravity provenance, frame support, and position checks.

## Simulator world frame

The saved first camera pose in the sequence's `truth/poses.csv` maps all Camera-0 centers back to native simulator world coordinates using (C_s = R_{s0} C_0 + C_{s0}). The simulator pose supplies heading and origin. The source recording frame identifies the texture used by the sequence.

The reliability plots validate sequence identity and check saved truth against the pose table. Default historical joint and prior stages are resolved using the saved command, experiment route, hashed texture assignment, and saved clean cue frame support. For the corruption stage, the cached RGB and depth digest must also agree with the saved checkpoint. The simulation sidecars record the first pose, source table, pose hash, support, and rigid invariants. The derived CSV adds explicit `sim_world_*` columns and retains its Camera-0 inputs. The joint and prior demos use those same transformed positions for their static figures and video.

## Checked-in plot entry points

| Entry point | World mode and local inputs | Legacy labels and missing evidence |
| --- | --- | --- |
| `scripts.plot.dual_imu` | `--frame grassvio-world` uses the saved manifest and trajectory for `20261119_073137`. The eight-panel motion plot uses `pairs_dual.csv` as before. | `legacy` uses the gravity-aligned camera-origin frame. |
| `scripts.plot.real_wind_comparison` | `--frame grassvio-world --allow-fitted-gravity` uses the saved `20261106_085224` result. The full plot is absolute. The wind plot shows displacement from each curve's position at the first common wind frame using the same world axes. | `legacy` labels the camera fallback or legacy gravity transform from its metadata. |
| `scripts.plot.trajectory` | `--frame grassvio-world --world-frame PATH` accepts a v1 sidecar. Plain loop/odometry and the visual-only loop overview require a saved RGB-D pose at the anchor. Wind requires saved settings and a verifiable shared start-camera origin. Aligned overview requires its declared coordinate camera to match the verified anchor. | Unverified paths use Reference-camera XZ/XY. Loop overviews and loop SVGs with an IMU overlay require evidence that the saved positions use the same source pose before they can be converted. |
| `scripts.analysis.rgbd.trajectory.{loop,odometry}`, `scripts.analysis.visual_inertial.{wind_trajectory,tables}` | Save their established coordinates. Redraw compatible spatial tables with `scripts.plot.trajectory`. The shared SVG writer accepts a frame specification for already converted points. | Reference-camera XZ/XY, with existing start, end, revisit and bridge marks. |
| `scripts.plot.{openvins,openvins_effect}` | `--frame grassvio-world --dataset PATH --out PATH` uses one saved visual anchor pose for all curves. The original alignment, time pairing and scalar errors are used. | Visual-aligned XY/XZ. This checkout lacks the real comparison/runtime tables and anchor gravity export. The fixture test exercises both plot commands with a non-origin anchor. |
| `scripts.analysis.world_frame` | Converts an independent OpenVINS runtime trajectory using its own anchor pose. It retains the PR #18 defaults and accepts `--source-trajectory PATH` for one recording. `--plot` adds a separate SVG. | Needs the runtime CSV and `gravity_unit_vector.csv`. A visual-aligned comparison is handled by the plotting commands above. |
| `scripts.analysis.openvins.{plot_compensated_axes,plot_two_record_comparison}`, `scripts.analysis.imu.{drift,drift_axes}` | Component and relative rotation diagnostics use their original definitions. OpenVINS translation and GrassVIO rotation still come from their original sources. | Reference or start-camera axes, including the reference-camera XZ panel. |
| `scripts.plot.reliability_{joint_search,prior_robustness,trajectory,loop,ablation,corruption}` | `--frame simulation-world` uses saved sequence poses. Pass `--simulation-root` for a relocated pose store. | `legacy` uses Camera-0 XY/XZ. An explicit world request fails when sequence identity, pose or frame support cannot be verified. |
| Relative motion, pixel residuals, reliability scores, OpenVINS aggregate metrics, viewer, and `report/fig` | Use their original measurements and figures. | Frame labels apply only to spatial positions. |

In this checkout, the `073137` standalone odometry table has a matching f2 pose and was redrawn in world coordinates as an SVG with a side-view PNG overview. This standalone table ends at f734. Its f900 revisit remains unlocalized. The `073711` and `074125` odometry redraws lack verified ground metadata and use Reference-camera XZ/XY. The `172644` aligned overview uses its declared f1 reference camera and has no verified ground transform. No saved legacy wind `comparison_settings.json` with positioned trajectories was found in the analysis tree.

## Reproduce the figures

Run from the repository root with the existing Python environment. These commands read saved results and write to a separate presentation directory. FFmpeg is required for the two demo videos.

```sh
export PYTHONPATH=src
fig=out/presentation/world_frame
vi=out/analysis/visual_inertial
rel=out/analysis/rgbd/reliability

.venv/bin/python -m scripts.plot.dual_imu \
  --input "$vi/dual_imu/20261119_073137" --out "$fig/20261119_073137" \
  --frame grassvio-world

.venv/bin/python -m scripts.plot.real_wind_comparison \
  --input "$vi/real_wind_comparison/20261106_085224/sobol-0074-guard-106137a8275a" \
  --out "$fig/20261106_085224" --frame grassvio-world --allow-fitted-gravity

.venv/bin/python -m scripts.plot.trajectory \
  --input out/analysis/rgbd/trajectory/odometry/20261119_073137 --out "$fig/odometry" \
  --frame grassvio-world --world-frame "$fig/20261119_073137/world_frame.json"

.venv/bin/python -m scripts.plot.trajectory --loop-overview \
  --input out/analysis/rgbd/trajectory/odometry/20261119_073137 --out "$fig/odometry" \
  --frame grassvio-world --world-frame "$fig/20261119_073137/world_frame.json"

.venv/bin/python -m scripts.plot.reliability_joint_search \
  --stage "$rel/joint_search/joint-8b97b9a71985/full" --out "$fig/joint" \
  --frame simulation-world

.venv/bin/python -m scripts.plot.reliability_prior_robustness \
  --stage "$rel/prior_robustness/prior-62a45e7f009b/repair" --recording 20260926_102608b \
  --out "$fig/prior" --frame simulation-world

.venv/bin/python -m scripts.plot.reliability_loop \
  --input "$rel/loop/calibration-26067fa64193" --out "$fig/reliability_loop" \
  --case 20260926_102608b_f000020_primary_none_s11_n121_b0.00_p11_oracle-static-correct \
  --frame simulation-world

.venv/bin/python -m scripts.plot.reliability_trajectory \
  --input "$rel/trajectory/main-7472b7199eb3" --out "$fig/reliability_trajectory" \
  --case 20260926_102608b_f000020_gentle_arc_none_s11_n33_b0.00_p11_r0.90 \
  --frame simulation-world

.venv/bin/python -m scripts.plot.reliability_ablation \
  --input "$rel/ablation/ablation-02c3a99f478a" --out "$fig/reliability_ablation" \
  --frame simulation-world

.venv/bin/python -m scripts.plot.reliability_corruption \
  --input "$rel/corruption/corruption-356a8e0bf746" --out "$fig/reliability_corruption" \
  --frame simulation-world

.venv/bin/python -m scripts.plot.trajectory \
  --input out/analysis/rgbd/trajectory/odometry --out "$fig/reference_camera/odometry"

.venv/bin/python -m scripts.plot.trajectory --aligned-overview \
  --input "$vi/compare_trajectories/selected/20261026_172644" \
  --out "$fig/reference_camera/aligned"

.venv/bin/python -m scripts.plot.trajectory --loop-overview \
  --input out/analysis/rgbd/trajectory/odometry/20261119_073137 \
  --out "$fig/reference_camera/loop_overview"
```

If saved OpenVINS inputs are available, point the commands at the component recording, comparison directories, and pose CSVs. `--image-root` can locate the RGB and depth stream if it is separate from the recording folder.

```sh
.venv/bin/python -m scripts.plot.openvins \
  --comparison "$baseline_comparison" --visual "$visual_csv" \
  --dataset "$recording_dir" --out "$fig/openvins" --frame grassvio-world

.venv/bin/python -m scripts.plot.openvins_effect \
  --baseline-comparison "$baseline_comparison" --filtered-comparison "$filtered_comparison" \
  --visual "$visual_csv" --dataset "$recording_dir" \
  --out "$fig/openvins_effect" --frame grassvio-world

.venv/bin/python -m scripts.analysis.world_frame "$recording_dir" \
  --source-trajectory "$openvins_runtime_csv" --out-root "$fig/openvins_independent" --plot

.venv/bin/python -m unittest tests.channels.test_camera_world \
  tests.channels.trajectory.test_gravity_frame tests.scripts.analysis.test_world_frame_plots
```
