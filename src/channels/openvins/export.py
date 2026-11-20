"""Export one GrassVIO extract into an OpenVINS-ready replay dataset."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from channels.openvins.config import (
    DEFAULT_IMAGE_TOPIC,
    DEFAULT_IMU_TOPIC,
    camera_calibration,
    write_openvins_configs,
)
from channels.openvins.io import (
    ImuPolicy,
    OpenVinsDataError,
    load_calibrations,
    load_camera_frames,
    load_timed_vectors,
    merge_imu,
    write_image_csv,
    write_imu_csv,
)
from channels.openvins.types import MergedImu
from extract.repo import repo_root


@dataclass(frozen=True)
class ExportSummary:
    """Paths and counts produced by one export."""

    output: Path
    manifest: Path
    estimator_config: Path
    image_count: int
    imu_count: int
    imu_rate_hz: float
    time_origin_ns: int
    warnings: tuple[str, ...]


def export_recording(
    extract: Path,
    output: Path,
    *,
    imu_policy: ImuPolicy = "linear",
    image_topic: str = DEFAULT_IMAGE_TOPIC,
    imu_topic: str = DEFAULT_IMU_TOPIC,
    try_zupt: bool = False,
    dynamic_init: bool = True,
    dynamic_min_deg: float = 10.0,
    camera_imu_timeshift_s: float = 0.0,
) -> ExportSummary:
    """Convert an existing extract without resampling images."""
    extract = extract.resolve()
    output = output.resolve()
    if not extract.is_dir():
        raise OpenVinsDataError(f"extract directory does not exist: {extract}")
    if output == extract:
        raise OpenVinsDataError("OpenVINS output cannot overwrite the source extract")
    frames = load_camera_frames(extract)
    gyro = load_timed_vectors(
        extract / "gyro.csv",
        ("angular_velocity_x", "angular_velocity_y", "angular_velocity_z"),
    )
    accel = load_timed_vectors(
        extract / "accel.csv",
        ("linear_acceleration_x", "linear_acceleration_y", "linear_acceleration_z"),
    )
    imu = merge_imu(gyro, accel, policy=imu_policy)
    calibration = camera_calibration(load_calibrations(extract))
    origin_ns = min(frames[0].timestamp_ns, imu[0].timestamp_ns)
    warnings = [
        *calibration.warnings,
        (
            "Gyro and accelerometer were recorded as separate topics and merged "
            f"with the {imu_policy} policy."
        ),
        (
            "IMU noise densities are OpenVINS D455 placeholders, not Allan "
            "measurements from this device."
        ),
        "OpenVINS online calibration is disabled for the first reliability ablation.",
    ]

    output.mkdir(parents=True, exist_ok=True)
    image_csv = output / "images.csv"
    imu_csv = output / "imu.csv"
    write_image_csv(image_csv, frames, origin_ns, path_root=repo_root())
    write_imu_csv(imu_csv, imu, origin_ns)
    estimator, camera_yaml, imu_yaml = write_openvins_configs(
        output / "config",
        calibration,
        image_topic=image_topic,
        imu_topic=imu_topic,
        imu_rate_hz=_rate_hz(imu),
        try_zupt=try_zupt,
        dynamic_init=dynamic_init,
        dynamic_min_deg=dynamic_min_deg,
        camera_imu_timeshift_s=camera_imu_timeshift_s,
    )
    manifest = output / "manifest.json"
    payload = {
        "format": "grassvio-openvins-v1",
        "source_extract": str(extract),
        "time_origin_ns": origin_ns,
        "time_note": "CSV timestamps are seconds relative to time_origin_ns.",
        "image_path_root": str(repo_root()),
        "image_path_mode": "repository-relative when possible",
        "camera": {
            "frames": len(frames),
            "table": image_csv.name,
            "topic": image_topic,
            "calibration": asdict(calibration),
        },
        "imu": {
            "samples": len(imu),
            "table": imu_csv.name,
            "topic": imu_topic,
            "merge_policy": imu_policy,
            "rate_hz": _rate_hz(imu),
        },
        "config": {
            "estimator": str(estimator),
            "camera": str(camera_yaml),
            "imu": str(imu_yaml),
            "try_zupt": try_zupt,
            "dynamic_init": dynamic_init,
            "dynamic_min_deg": dynamic_min_deg,
            "camera_imu_timeshift_s": camera_imu_timeshift_s,
        },
        "warnings": warnings,
    }
    manifest.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return ExportSummary(
        output=output,
        manifest=manifest,
        estimator_config=estimator,
        image_count=len(frames),
        imu_count=len(imu),
        imu_rate_hz=_rate_hz(imu),
        time_origin_ns=origin_ns,
        warnings=tuple(warnings),
    )


def _rate_hz(samples: Sequence[MergedImu]) -> float:
    if len(samples) < 2:
        return 0.0
    duration_ns = samples[-1].timestamp_ns - samples[0].timestamp_ns
    if duration_ns <= 0:
        return 0.0
    return (len(samples) - 1) * 1_000_000_000 / duration_ns
