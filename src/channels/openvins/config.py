"""Generate an OpenVINS mono camera-plus-IMU configuration."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np

from channels.calibration import COLOR, COLOR_TO_IMU
from channels.openvins.types import CameraCalibration
from extract.metadata import parse_kv

DEFAULT_IMU_TOPIC = "/camera/imu"
DEFAULT_IMAGE_TOPIC = "/camera/color/image_raw"

# Placeholders from OpenVINS' public D455 example. Replace them with Allan
# deviation values measured for the actual IMU before quantitative evaluation.
DEFAULT_ACCEL_NOISE_DENSITY = 0.00207649074
DEFAULT_ACCEL_RANDOM_WALK = 0.00041327852
DEFAULT_GYRO_NOISE_DENSITY = 0.00020544166
DEFAULT_GYRO_RANDOM_WALK = 0.00001110622


def camera_calibration(static_values: Mapping[str, str]) -> CameraCalibration:
    """Read the color camera metadata, falling back to stored intrinsics."""
    candidates = (
        "/device_0/sensor_1/Color_0/camera_info",
        "/device_0/sensor_1/Color_0/info",
    )
    for topic in candidates:
        raw = static_values.get(topic)
        fields = parse_kv(raw) if raw else None
        if not fields:
            continue
        try:
            width = int(fields.get("width", ""))
            height = int(fields.get("height", ""))
            fx = float(fields.get("fx", ""))
            fy = float(fields.get("fy", ""))
            cx = float(fields.get("ppx", fields.get("cx", "")))
            cy = float(fields.get("ppy", fields.get("cy", "")))
        except ValueError:
            continue
        if min(width, height, fx, fy) <= 0:
            continue
        coeff_text = fields.get("coeffs", "")
        try:
            coeffs = tuple(float(value) for value in coeff_text.split(",") if value.strip())
        except ValueError:
            continue
        model = fields.get("model", "unknown")
        warning = (
            "RealSense reports an inverse distortion model; OpenVINS radtan uses "
            "the forward model. Recalibrate or undistort if trajectory bias is visible."
            if model.lower().startswith("inverse")
            else ""
        )
        return CameraCalibration(
            width=width,
            height=height,
            fx=fx,
            fy=fy,
            cx=cx,
            cy=cy,
            distortion_coeffs=coeffs,
            source_model=model,
            source=topic,
            warnings=(warning,) if warning else (),
        )
    warning = "Color camera_info was unavailable; using stored ideal pinhole intrinsics."
    return CameraCalibration(
        width=COLOR.width,
        height=COLOR.height,
        fx=COLOR.fx,
        fy=COLOR.fy,
        cx=COLOR.cx,
        cy=COLOR.cy,
        distortion_coeffs=(),
        source_model="pinhole",
        source="channels.calibration.COLOR",
        warnings=(warning,),
    )


def write_openvins_configs(
    directory: Path,
    calibration: CameraCalibration,
    *,
    image_topic: str = DEFAULT_IMAGE_TOPIC,
    imu_topic: str = DEFAULT_IMU_TOPIC,
    imu_rate_hz: float = 200.0,
    try_zupt: bool = False,
    dynamic_init: bool = True,
    dynamic_min_deg: float = 10.0,
    camera_imu_timeshift_s: float = 0.0,
) -> tuple[Path, Path, Path]:
    """Write estimator, camera, and IMU YAML files."""
    directory.mkdir(parents=True, exist_ok=True)
    estimator = directory / "estimator_config.yaml"
    camera = directory / "kalibr_imucam_chain.yaml"
    imu = directory / "kalibr_imu_chain.yaml"
    estimator.write_text(
        _estimator_yaml(
            camera.name,
            imu.name,
            try_zupt=try_zupt,
            dynamic_init=dynamic_init,
            dynamic_min_deg=dynamic_min_deg,
        ),
        encoding="utf-8",
    )
    camera.write_text(
        _camera_yaml(
            calibration,
            image_topic,
            camera_imu_timeshift_s,
        ),
        encoding="utf-8",
    )
    imu.write_text(_imu_yaml(imu_topic, imu_rate_hz), encoding="utf-8")
    return estimator, camera, imu


def t_cam_imu() -> np.ndarray:
    """Return OpenVINS' camera-from-IMU transform.

    ``channels.calibration.COLOR_TO_IMU`` stores IMU-from-camera. OpenVINS'
    Kalibr key ``T_cam_imu`` uses the opposite direction.
    """
    return np.linalg.inv(COLOR_TO_IMU)


def _estimator_yaml(
    camera_config: str,
    imu_config: str,
    *,
    try_zupt: bool,
    dynamic_init: bool,
    dynamic_min_deg: float,
) -> str:
    boolean = "true" if try_zupt else "false"
    dynamic_boolean = "true" if dynamic_init else "false"
    return f"""%YAML:1.0

verbosity: "INFO"
use_fej: true
integration: "rk4"
use_stereo: false
max_cameras: 1

# Keep calibration fixed for the first GrassVIO ablation.
calib_cam_extrinsics: false
calib_cam_intrinsics: false
calib_cam_timeoffset: false
calib_imu_intrinsics: false
calib_imu_g_sensitivity: false

max_clones: 11
max_slam: 50
max_slam_in_update: 25
max_msckf_in_update: 40
dt_slam_delay: 1
gravity_mag: 9.81
feat_rep_msckf: "GLOBAL_3D"
feat_rep_slam: "ANCHORED_MSCKF_INVERSE_DEPTH"
feat_rep_aruco: "ANCHORED_MSCKF_INVERSE_DEPTH"

try_zupt: {boolean}
zupt_chi2_multipler: 0
zupt_max_velocity: 0.1
zupt_noise_multiplier: 10
zupt_max_disparity: 0.5
zupt_only_at_beginning: false

init_window_time: 2.0
init_imu_thresh: 1.5
init_max_disparity: 10.0
init_max_features: 50
init_dyn_use: {dynamic_boolean}
init_dyn_mle_opt_calib: false
init_dyn_mle_max_iter: 50
init_dyn_mle_max_time: 0.05
init_dyn_mle_max_threads: 2
init_dyn_num_pose: 6
init_dyn_min_deg: {dynamic_min_deg:.6g}
init_dyn_inflation_ori: 10
init_dyn_inflation_vel: 100
init_dyn_inflation_bg: 10
init_dyn_inflation_ba: 100
init_dyn_min_rec_cond: 1e-12
init_dyn_bias_g: [ 0.0, 0.0, 0.0 ]
init_dyn_bias_a: [ 0.0, 0.0, 0.0 ]

record_timing_information: false
record_timing_filepath: "/tmp/grassvio_timing.txt"
save_total_state: false
filepath_est: "/tmp/grassvio_estimate.txt"
filepath_std: "/tmp/grassvio_estimate_std.txt"
filepath_gt: "/tmp/grassvio_groundtruth.txt"

use_klt: true
num_pts: 200
fast_threshold: 30
grid_x: 5
grid_y: 5
min_px_dist: 15
knn_ratio: 0.70
track_frequency: 31.0
downsample_cameras: false
num_opencv_threads: 1
histogram_method: "HISTOGRAM"

use_aruco: false
num_aruco: 1024
downsize_aruco: true

up_msckf_sigma_px: 1
up_msckf_chi2_multipler: 1
up_slam_sigma_px: 1
up_slam_chi2_multipler: 1
up_aruco_sigma_px: 1
up_aruco_chi2_multipler: 1

use_mask: false
relative_config_imu: "{imu_config}"
relative_config_imucam: "{camera_config}"
"""


def _camera_yaml(
    calibration: CameraCalibration,
    image_topic: str,
    timeshift: float,
) -> str:
    distortion = list(calibration.distortion_coeffs) or [0.0, 0.0, 0.0, 0.0, 0.0]
    coeff_text = ", ".join(format(value, ".17g") for value in distortion)
    intrinsics = ", ".join(
        format(value, ".17g")
        for value in (calibration.fx, calibration.fy, calibration.cx, calibration.cy)
    )
    matrix = _yaml_matrix(t_cam_imu())
    return f"""%YAML:1.0

cam0:
  T_cam_imu:
{matrix}
  cam_overlaps: []
  camera_model: pinhole
  distortion_coeffs: [{coeff_text}]
  distortion_model: radtan
  intrinsics: [{intrinsics}]
  resolution: [{calibration.width}, {calibration.height}]
  rostopic: "{image_topic}"
  timeshift_cam_imu: {timeshift:.17g}
"""


def _imu_yaml(imu_topic: str, rate_hz: float) -> str:
    identity = _yaml_matrix(np.eye(4), indent=4)
    zero = _yaml_matrix(np.zeros((3, 3)), indent=4)
    identity3 = _yaml_matrix(np.eye(3), indent=4)
    return f"""%YAML:1.0

imu0:
  T_i_b:
{identity}
  accelerometer_noise_density: {DEFAULT_ACCEL_NOISE_DENSITY:.17g}
  accelerometer_random_walk: {DEFAULT_ACCEL_RANDOM_WALK:.17g}
  gyroscope_noise_density: {DEFAULT_GYRO_NOISE_DENSITY:.17g}
  gyroscope_random_walk: {DEFAULT_GYRO_RANDOM_WALK:.17g}
  rostopic: "{imu_topic}"
  time_offset: 0.0
  update_rate: {rate_hz:.6g}
  model: "kalibr"
  Tw:
{identity3}
  R_IMUtoGYRO:
{identity3}
  Ta:
{identity3}
  R_IMUtoACC:
{identity3}
  Tg:
{zero}
"""


def _yaml_matrix(matrix: np.ndarray, *, indent: int = 4) -> str:
    if matrix.ndim != 2:
        raise ValueError("camera and IMU transforms must be matrices")
    prefix = " " * indent
    rows = [
        prefix + "- [" + ", ".join(format(float(value), ".17g") for value in row) + "]"
        for row in matrix
    ]
    return "\n".join(rows)
