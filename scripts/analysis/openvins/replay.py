"""Publish an exported GrassVIO recording to OpenVINS through ROS 2."""

from __future__ import annotations

import argparse
import csv
import importlib
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2

from channels.openvins.io import OpenVinsDataError
from extract.repo import repo_root

REPO = repo_root()


@dataclass(frozen=True)
class ReplayImu:
    timestamp_ns: int
    angular_velocity: tuple[float, float, float]
    linear_acceleration: tuple[float, float, float]


@dataclass(frozen=True)
class ReplayEvent:
    """One camera or IMU event; IMU sorts first at equal timestamps."""

    timestamp_ns: int
    imu: ReplayImu | None = None
    image: Path | None = None

    @property
    def order(self) -> int:
        return 0 if self.imu is not None else 1


def load_replay_events(dataset: Path, *, path_root: Path | None = None) -> list[ReplayEvent]:
    """Load the two generated tables and put their messages on one timeline."""
    imu_path = dataset / "imu.csv"
    image_path = dataset / "images.csv"
    if not imu_path.is_file() or not image_path.is_file():
        raise OpenVinsDataError(f"expected imu.csv and images.csv in {dataset}")
    events: list[ReplayEvent] = []
    with imu_path.open(newline="", encoding="utf-8") as handle:
        for line_number, row in enumerate(csv.DictReader(handle), start=2):
            try:
                stamp = int(row["timestamp_ns"])
                gyro = tuple(float(row[f"angular_velocity_{axis}"]) for axis in ("x", "y", "z"))
                accel = tuple(float(row[f"linear_acceleration_{axis}"]) for axis in ("x", "y", "z"))
            except (KeyError, ValueError) as error:
                raise OpenVinsDataError(f"{imu_path}:{line_number}: invalid IMU row") from error
            if len(gyro) != 3 or len(accel) != 3:
                raise AssertionError("three-axis vectors must have three values")
            events.append(
                ReplayEvent(
                    stamp,
                    imu=ReplayImu(
                        stamp,
                        (float(gyro[0]), float(gyro[1]), float(gyro[2])),
                        (float(accel[0]), float(accel[1]), float(accel[2])),
                    ),
                )
            )
    with image_path.open(newline="", encoding="utf-8") as handle:
        for line_number, row in enumerate(csv.DictReader(handle), start=2):
            try:
                stamp = int(row["timestamp_ns"])
                path = Path(row["path"])
            except (KeyError, ValueError) as error:
                raise OpenVinsDataError(f"{image_path}:{line_number}: invalid image row") from error
            if not path.is_absolute():
                path = ((path_root or dataset) / path).resolve()
            if not path.is_file():
                raise OpenVinsDataError(f"missing image: {path}")
            events.append(ReplayEvent(stamp, image=path))
    if not events:
        raise OpenVinsDataError(f"no replay events in {dataset}")
    events.sort(key=lambda event: (event.timestamp_ns, event.order))
    if any(event.timestamp_ns < 0 for event in events):
        raise OpenVinsDataError("replay timestamps must be non-negative")
    return events


def split_timestamp(timestamp_ns: int) -> tuple[int, int]:
    """Split non-negative integer nanoseconds into ROS seconds and nanoseconds."""
    if timestamp_ns < 0:
        raise ValueError("ROS header timestamps cannot be negative")
    return divmod(timestamp_ns, 1_000_000_000)


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Replay an exported GrassVIO dataset to OpenVINS over ROS 2."
    )
    parser.add_argument(
        "dataset",
        type=Path,
        help="Directory produced by openvins-export (contains imu.csv and images.csv)",
    )
    parser.add_argument(
        "--image-topic",
        default="/camera/color/image_raw",
        help="Image topic subscribed by OpenVINS",
    )
    parser.add_argument(
        "--imu-topic",
        default="/camera/imu",
        help="Combined IMU topic subscribed by OpenVINS",
    )
    parser.add_argument("--speed", type=float, default=1.0, help="Replay rate multiplier")
    parser.add_argument(
        "--subscriber-wait-s",
        type=float,
        default=2.0,
        help="Wait this long for an OpenVINS subscriber before publishing",
    )
    parser.add_argument(
        "--linger-s",
        type=float,
        default=1.0,
        help="Keep the node alive after the last message",
    )
    parser.add_argument(
        "--camera-frame",
        default="camera_color_optical_frame",
        help="Image header frame_id",
    )
    parser.add_argument(
        "--imu-frame",
        default="camera_imu_frame",
        help="IMU header frame_id",
    )
    parser.add_argument(
        "--path-root",
        type=Path,
        default=REPO,
        help="Root used to resolve repository-relative image paths",
    )
    return parser.parse_args(argv)


def replay(
    events: list[ReplayEvent],
    *,
    image_topic: str,
    imu_topic: str,
    speed: float,
    subscriber_wait_s: float,
    linger_s: float,
    camera_frame: str,
    imu_frame: str,
) -> int:
    """Publish prepared messages with wall-clock timing."""
    if speed <= 0:
        raise ValueError("speed must be positive")
    try:
        rclpy = importlib.import_module("rclpy")
        node_module = importlib.import_module("rclpy.node")
        image_module = importlib.import_module("sensor_msgs.msg")
        qos_module = importlib.import_module("rclpy.qos")
    except ImportError as error:
        raise OpenVinsDataError(
            "ROS 2 Python packages are unavailable. Source a ROS 2 environment "
            "before running openvins-replay."
        ) from error
    rclpy.init(args=[])
    node: Any = node_module.Node("grassvio_openvins_replay")
    # OpenVINS image_transport subscriptions request reliable delivery.
    qos: Any = qos_module.QoSProfile(depth=10)
    image_type: Any = image_module.Image
    imu_type: Any = image_module.Imu
    image_publisher: Any = node.create_publisher(image_type, image_topic, qos)
    imu_publisher: Any = node.create_publisher(imu_type, imu_topic, qos)
    wait_deadline = time.monotonic() + max(0.0, subscriber_wait_s)
    try:
        while (
            time.monotonic() < wait_deadline
            and image_publisher.get_subscription_count() == 0
            and imu_publisher.get_subscription_count() == 0
            and rclpy.ok()
        ):
            rclpy.spin_once(node, timeout_sec=0.05)
        start_ns = events[0].timestamp_ns
        started = time.monotonic()
        for event in events:
            target = (event.timestamp_ns - start_ns) / 1_000_000_000 / speed
            while rclpy.ok():
                remaining = target - (time.monotonic() - started)
                if remaining <= 0:
                    break
                rclpy.spin_once(node, timeout_sec=min(0.02, remaining))
            if not rclpy.ok():
                break
            if event.imu is not None:
                imu_publisher.publish(_imu_message(imu_type, event.imu, imu_frame))
            elif event.image is not None:
                image = cv2.imread(str(event.image), cv2.IMREAD_COLOR)
                if image is None:
                    node.get_logger().warning(f"could not read {event.image}")
                    continue
                image_publisher.publish(
                    _image_message(image_type, event.timestamp_ns, image, camera_frame)
                )
        linger_deadline = time.monotonic() + max(0.0, linger_s)
        while time.monotonic() < linger_deadline and rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.05)
    except KeyboardInterrupt:
        return 0
    finally:
        node.destroy_node()
        rclpy.shutdown()
    return 0


def _stamp(message: Any, timestamp_ns: int) -> None:
    seconds, nanoseconds = split_timestamp(timestamp_ns)
    message.header.stamp.sec = seconds
    message.header.stamp.nanosec = nanoseconds


def _imu_message(message_type: Any, sample: ReplayImu, frame_id: str) -> Any:
    message: Any = message_type()
    _stamp(message, sample.timestamp_ns)
    message.header.frame_id = frame_id
    message.angular_velocity.x = sample.angular_velocity[0]
    message.angular_velocity.y = sample.angular_velocity[1]
    message.angular_velocity.z = sample.angular_velocity[2]
    message.linear_acceleration.x = sample.linear_acceleration[0]
    message.linear_acceleration.y = sample.linear_acceleration[1]
    message.linear_acceleration.z = sample.linear_acceleration[2]
    message.orientation_covariance[0] = -1.0
    for index in range(3):
        message.angular_velocity_covariance[index * 4] = 1e-6
        message.linear_acceleration_covariance[index * 4] = 1e-3
    return message


def _image_message(
    message_type: Any,
    timestamp_ns: int,
    image: Any,
    frame_id: str,
) -> Any:
    message: Any = message_type()
    _stamp(message, timestamp_ns)
    message.header.frame_id = frame_id
    message.height = int(image.shape[0])
    message.width = int(image.shape[1])
    message.encoding = "bgr8"
    message.is_bigendian = 0
    message.step = int(image.shape[1]) * 3
    message.data = image.tobytes()
    return message


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    dataset = args.dataset.resolve()
    try:
        events = load_replay_events(dataset, path_root=args.path_root.resolve())
        return replay(
            events,
            image_topic=args.image_topic,
            imu_topic=args.imu_topic,
            speed=args.speed,
            subscriber_wait_s=args.subscriber_wait_s,
            linger_s=args.linger_s,
            camera_frame=args.camera_frame,
            imu_frame=args.imu_frame,
        )
    except (OpenVinsDataError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
