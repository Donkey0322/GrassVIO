"""Record OpenVINS pose topics into the common trajectory format."""

from __future__ import annotations

import argparse
import importlib
import json
import sys
import time
from pathlib import Path
from typing import Any

from channels.openvins.trajectory import (
    OpenVinsTrajectoryError,
    camera_trajectory_point,
    image_timestamps_ns,
    imu_trajectory_point,
    manifest_time_origin_ns,
    nearest_frame,
)
from channels.trajectory.io import write_trajectory, write_tum
from channels.trajectory.types import TrajectoryPoint
from extract.repo import repo_root

REPO = repo_root()


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Record /ov_msckf/poseimu or odomimu and write OpenVINS IMU and camera "
            "trajectories in the common backend format."
        )
    )
    parser.add_argument(
        "dataset",
        type=Path,
        help="OpenVINS replay dataset containing manifest.json and images.csv",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output directory. Default: out/analysis/openvins/<recording>/runtime",
    )
    parser.add_argument("--pose-topic", default="/ov_msckf/poseimu")
    parser.add_argument(
        "--message-type",
        choices=("pose", "odometry"),
        default="pose",
        help="pose=PoseWithCovarianceStamped, odometry=nav_msgs/Odometry",
    )
    parser.add_argument(
        "--global-timestamps",
        action="store_true",
        help="Use header stamps unchanged instead of adding manifest time_origin_ns",
    )
    parser.add_argument(
        "--max-frame-gap-ms",
        type=float,
        default=50.0,
        help="Nearest image-frame association tolerance",
    )
    parser.add_argument(
        "--duration-s",
        type=float,
        default=0.0,
        help="Stop after this many seconds; 0 waits for Ctrl-C",
    )
    return parser.parse_args(argv)


def absolute_timestamp(
    seconds: int,
    nanoseconds: int,
    *,
    time_origin_ns: int,
    use_global: bool,
) -> int:
    stamp = int(seconds) * 1_000_000_000 + int(nanoseconds)
    return stamp if use_global else stamp + time_origin_ns


def _pose_fields(
    message: Any,
) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
    pose = message.pose.pose
    position = (
        float(pose.position.x),
        float(pose.position.y),
        float(pose.position.z),
    )
    orientation = (
        float(pose.orientation.x),
        float(pose.orientation.y),
        float(pose.orientation.z),
        float(pose.orientation.w),
    )
    return position, orientation


def record(
    dataset: Path,
    output: Path,
    *,
    pose_topic: str,
    message_type: str,
    use_global_timestamps: bool,
    max_frame_gap_ns: int,
    duration_s: float,
) -> int:
    try:
        rclpy = importlib.import_module("rclpy")
        node_module = importlib.import_module("rclpy.node")
        geometry_module = importlib.import_module("geometry_msgs.msg")
        nav_module = importlib.import_module("nav_msgs.msg")
        qos_module = importlib.import_module("rclpy.qos")
    except ImportError as error:
        raise OpenVinsTrajectoryError(
            "ROS 2 Python packages are unavailable. Source a ROS 2 environment "
            "before running openvins-record."
        ) from error
    origin = manifest_time_origin_ns(dataset)
    image_times = image_timestamps_ns(dataset)
    imu_points: list[TrajectoryPoint] = []
    camera_points: list[TrajectoryPoint] = []
    last_timestamp = -1

    rclpy.init(args=[])
    node: Any = node_module.Node("grassvio_openvins_trajectory_recorder")
    message_class: Any = (
        geometry_module.PoseWithCovarianceStamped if message_type == "pose" else nav_module.Odometry
    )

    def callback(message: Any) -> None:
        nonlocal last_timestamp
        stamp = absolute_timestamp(
            message.header.stamp.sec,
            message.header.stamp.nanosec,
            time_origin_ns=origin,
            use_global=use_global_timestamps,
        )
        if stamp <= last_timestamp:
            return
        last_timestamp = stamp
        frame = nearest_frame(stamp, image_times, max_frame_gap_ns)
        position, orientation = _pose_fields(message)
        imu_points.append(imu_trajectory_point(stamp, position, orientation, frame=frame))
        camera_points.append(camera_trajectory_point(stamp, position, orientation, frame=frame))

    subscription: Any = node.create_subscription(
        message_class,
        pose_topic,
        callback,
        qos_module.QoSProfile(depth=10),
    )
    del subscription
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.1)
            if duration_s > 0 and time.monotonic() - started >= duration_s:
                break
            if not imu_points:
                node.get_logger().info(
                    f"waiting for OpenVINS poses on {pose_topic}",
                    throttle_duration_sec=2.0,
                )
    except KeyboardInterrupt:
        pass
    except Exception as error:
        if type(error).__name__ != "ExternalShutdownException":
            raise
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    if not imu_points:
        raise OpenVinsTrajectoryError(f"no OpenVINS poses received on {pose_topic}")
    imu_path = output / "openvins_imu_trajectory.csv"
    camera_path = output / "openvins_camera_trajectory.csv"
    tum_path = output / "openvins_camera_trajectory.tum"
    write_trajectory(imu_path, imu_points)
    write_trajectory(camera_path, camera_points)
    write_tum(tum_path, camera_points, origin)
    metadata = {
        "format": "grassvio-trajectory-v1",
        "backend": "openvins",
        "source_dataset": str(dataset),
        "pose_topic": pose_topic,
        "message_type": message_type,
        "time_origin_ns": origin,
        "timestamp_mode": "global" if use_global_timestamps else "replay_relative",
        "imu_points": len(imu_points),
        "camera_points": len(camera_points),
        "camera_from_imu": "channels.calibration.COLOR_TO_IMU",
        "imu_trajectory": str(imu_path),
        "camera_trajectory": str(camera_path),
        "camera_tum": str(tum_path),
    }
    (output / "trajectory_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"OpenVINS poses: {len(camera_points)}")
    print(f"camera trajectory: {camera_path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    dataset = args.dataset.resolve()
    output = (
        args.out or REPO / "out" / "analysis" / "openvins" / dataset.name / "runtime"
    ).resolve()
    try:
        return record(
            dataset,
            output,
            pose_topic=args.pose_topic,
            message_type=args.message_type,
            use_global_timestamps=args.global_timestamps,
            max_frame_gap_ns=round(args.max_frame_gap_ms * 1_000_000),
            duration_s=max(0.0, args.duration_s),
        )
    except (OpenVinsTrajectoryError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
