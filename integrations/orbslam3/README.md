# ORB-SLAM3 RGB-D baseline

The feeder uses the [official ORB-SLAM3 v1.0 release](https://github.com/UZ-SLAMLab/ORB_SLAM3/tree/0df83dde1c85c7ab91a0d47de7a29685d046f637) (`0df83dde1c85c7ab91a0d47de7a29685d046f637`, GPLv3). The Linux container pins the Ubuntu 22.04 image digest and Pangolin commit. It compiles the main library with limited optimization and one compiler job by default to bound memory use. Its build shim selects C++17, preserves the pre-C++17 effect of incrementing the upstream boolean GBA flag, and exposes pose availability, map ID, applied resets, and a worker shutdown wait. It keeps the upstream tracker, mapping, loop closing, and vocabulary. The feeder passes `System::RGBD`, disables the viewer, and supplies no inertial measurements.

## Build and prepare

Run from the GrassVIO root. Docker Desktop on ARM64 can use the native Linux ARM64 image. Build logs, third-party source, exported inputs, and runs can all stay under the ignored `out/` directory.

```sh
export PYTHONPATH=src
cache=out/orbslam3/cache
inputs=out/orbslam3/inputs
runs=out/analysis/orbslam3
mkdir -p "$cache" "$inputs" "$runs/setup"

docker build --progress=plain -t grassvio-orbslam3:0df83dd integrations/orbslam3 \
  >"$runs/setup/build.log" 2>&1

git init "$cache/ORB_SLAM3"
git -C "$cache/ORB_SLAM3" fetch --depth=1 https://github.com/UZ-SLAMLab/ORB_SLAM3.git \
  0df83dde1c85c7ab91a0d47de7a29685d046f637
git -C "$cache/ORB_SLAM3" checkout --detach FETCH_HEAD

curl -fL https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_xyz.tgz \
  -o "$cache/rgbd_dataset_freiburg1_xyz.tgz"
tar -xzf "$cache/rgbd_dataset_freiburg1_xyz.tgz" -C "$cache"

.venv/bin/python -m scripts.analysis.orbslam3.export "$cache/rgbd_dataset_freiburg1_xyz" \
  --tum-settings "$cache/ORB_SLAM3/Examples/RGB-D/TUM1.yaml" --out "$inputs/freiburg1_xyz"
for recording in 20261119_073137 20261106_085224; do
  .venv/bin/python -m scripts.analysis.orbslam3.export "out/extract/$recording" \
    --out "$inputs/rectified/$recording"
done
```

The [TUM RGB-D control](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/download) uses the pinned TUM1 calibration and raw registered depth at 5000 counts/m. Association is greedy one-to-one by absolute time difference with a 20 ms bound. The feeder sends RGB channel order when the YAML specifies RGB. The two D455F recordings use the saved global timestamps, GrassVIO's nearest-depth pairing with a 40 ms bound, and its depth-to-color alignment.

The D455F export checks its device, the stream metadata, and the extrinsics against the repo calibration. GrassVIO's RGB-depth projector uses its stored focal lengths and applies the recorded coefficients as a projection polynomial. The exporter undoes that existing polynomial on the projected RGB pixel grid using one sampling map for both streams and writes a pinhole configuration. This is an approximation to the device RGB geometry. The two recordings' metadata focal lengths differ slightly from the stored calibration. The original RealSense inverse coefficients are kept out of the ORB-SLAM3 configuration. RGB uses bilinear sampling and depth uses nearest-neighbor sampling. Invalid depth stays zero. Positive samples that cannot be represented as uint16 millimeters become zero and are counted. The exported scale is 1000 counts/m. ORB-SLAM3's RGB-D pseudo-stereo baseline uses the recorded stereo imager baseline, 0.094951523 m. The nominal frame rate is 30 Hz for both recordings.

Each export directory contains the standard four-column `associations.txt`, the runner feed, the input and skip ledger `frame_mapping.csv`, calibration, manifest, and sampled RGB/depth overlays. Both association times use the first source RGB timestamp as a common origin, with integer nanoseconds subtracted before formatting. All export and run commands expect new output directories.

## Run the control, then GrassVIO

```sh
run_id=rgbd-v1
.venv/bin/python -m scripts.analysis.orbslam3.run --input "$inputs/freiburg1_xyz" \
  --out "$runs/freiburg1_xyz/${run_id}-smoke" --limit 30
.venv/bin/python -m scripts.analysis.orbslam3.run --input "$inputs/freiburg1_xyz" \
  --out "$runs/freiburg1_xyz/$run_id"
for recording in 20261119_073137 20261106_085224; do
  .venv/bin/python -m scripts.analysis.orbslam3.run --input "$inputs/rectified/$recording" \
    --out "$runs/$recording/$run_id" --control "$runs/freiburg1_xyz/$run_id"
done
```

The runner checks the control's pinned calibration hash and requires a completed full control with `OK` tracking before it runs a grass recording with the same image. It paces frames by RGB timestamps without dropping late inputs, uses one OpenCV thread, and keeps both upstream mapping workers. Output includes the exact Docker invocation, camera settings hash, software versions, vocabulary hash, original console log, raw tracker CSV, and the upstream camera/keyframe TUM files. The TUM output uses the upstream exporter's map support and time precision. The coverage denominators and submitted states come from the frame mapping and tracker CSV. Final pose coverage is reported separately.

The trajectory plots use the tracking-time camera-to-map transform `Twc = inverse(Tcw)`. Lines break at missing frames, unsuccessful states, active map changes, and applied map resets. The active map ID is an observation at tracking time. Explicit new map IDs are also collected from the upstream console log without assigning a detection time. The reset counter is incremented when the tracker applies the reset. The reporter records explicit loop detections from the console. Loop correction timing is unavailable. A reviewed revisit distance in the final TUM is reported when both endpoints have poses and the run has a single observed map generation. Recovery means an observed transition back to `OK` on continuous source support.

The two grass clips have no trajectory ground truth. The four wind labels are read from the repository's segment annotations, and the revisit marks come from the repository's manual review. Coverage describes tracking in these recordings. Exposure, speed, and texture also differ between segments.

```sh
.venv/bin/python -m scripts.analysis.orbslam3.report --input "$inputs/rectified/20261106_085224" \
  --run "$runs/20261106_085224/$run_id"
.venv/bin/python -m unittest tests.scripts.analysis.test_orbslam3_rgbd
```
