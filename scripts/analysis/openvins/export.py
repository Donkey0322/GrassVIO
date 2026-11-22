"""Command-line OpenVINS dataset export."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from channels.openvins.export import export_recording
from channels.openvins.io import OpenVinsDataError
from extract.repo import repo_root

REPO = repo_root()


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Convert one GrassVIO extract into OpenVINS configuration, a merged IMU "
            "table, and an image replay table."
        )
    )
    parser.add_argument(
        "--input",
        dest="input",
        required=True,
        type=Path,
        help="Extract directory containing rgb_timestamps.csv, gyro.csv, and accel.csv",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output directory. Default: out/openvins/<recording>",
    )
    parser.add_argument(
        "--imu-policy",
        choices=("linear", "nearest"),
        default="linear",
        help="How to fill the missing vector after merging gyro and accelerometer",
    )
    parser.add_argument(
        "--image-topic",
        default="/camera/color/image_raw",
        help="OpenVINS color image topic",
    )
    parser.add_argument(
        "--imu-topic",
        default="/camera/imu",
        help="OpenVINS combined IMU topic",
    )
    parser.add_argument(
        "--camera-imu-timeshift",
        type=float,
        default=0.0,
        help="Camera timestamp plus this value equals IMU time, in seconds",
    )
    parser.add_argument(
        "--zupt",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable OpenVINS zero-velocity updates",
    )
    parser.add_argument(
        "--dynamic-init",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable OpenVINS moving-platform initialization",
    )
    parser.add_argument(
        "--dynamic-min-deg",
        type=float,
        default=10.0,
        help="Minimum rotation change for OpenVINS dynamic initialization",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    extract = args.input.resolve()
    output = (args.out or REPO / "out" / "openvins" / extract.name).resolve()
    try:
        summary = export_recording(
            extract,
            output,
            imu_policy=args.imu_policy,
            image_topic=args.image_topic,
            imu_topic=args.imu_topic,
            try_zupt=args.zupt,
            dynamic_init=args.dynamic_init,
            dynamic_min_deg=args.dynamic_min_deg,
            camera_imu_timeshift_s=args.camera_imu_timeshift,
        )
    except OpenVinsDataError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"OpenVINS dataset: {summary.output}")
    print(
        f"frames: {summary.image_count}    IMU: {summary.imu_count} @ {summary.imu_rate_hz:.2f} Hz"
    )
    print(f"config: {summary.estimator_config}")
    print(f"manifest: {summary.manifest}")
    for warning in summary.warnings:
        print(f"warning: {warning}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
