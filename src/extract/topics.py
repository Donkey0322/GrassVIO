"""Find the RGB, depth, gyro, and accel topics in a bag."""

from __future__ import annotations

import sqlite3
import struct

from extract.bag import IMAGE_TYPE, IMU_TYPE, as_bytes, fetch_rows
from extract.cdr import STRING_TYPE, BagError, decode_image
from extract.types import StaticValue, Topic

COLOR_ENCODINGS = ("rgb8", "bgr8")
DEPTH_ENCODINGS = ("mono16", "16UC1")


def select_one(matched: list[Topic], role: str, candidates: list[Topic]) -> Topic:
    if len(matched) == 1:
        return matched[0]
    if not matched:
        names = [f"{topic['name']} ({topic['type']}, n={topic['count']})" for topic in candidates]
        listing = "\n  ".join(names) if names else "(no messages of that type)"
        raise BagError(f"Could not find a {role} stream.\nCandidates:\n  {listing}")
    names = "\n  ".join(topic["name"] for topic in matched)
    raise BagError(f"Found multiple {role} streams. Refusing to guess:\n  {names}")


def peek_image_encoding(connection: sqlite3.Connection, topic: Topic) -> str | None:
    rows = fetch_rows(
        connection,
        "SELECT data FROM messages WHERE topic_id=? ORDER BY timestamp, id LIMIT 1",
        (topic["id"],),
    )
    if not rows:
        return None
    try:
        return decode_image(as_bytes(rows[0][0], "payload"), topic["name"])["encoding"]
    except (BagError, struct.error):
        return None


def classify_image_topic(connection: sqlite3.Connection, topic: Topic) -> str | None:
    """Classify an image stream without treating one recording's names as special.

    "depth" wins so names such as aligned_depth_to_color stay depth.
    Otherwise color/rgb in the name, then the encoding of the first frame.
    """
    name = topic["name"].lower()
    if "depth" in name:
        return "depth"
    if "color" in name or "rgb" in name:
        return "rgb"
    encoding = peek_image_encoding(connection, topic)
    if encoding in COLOR_ENCODINGS:
        return "rgb"
    if encoding in DEPTH_ENCODINGS:
        return "depth"
    return None


def classify_imu_topic(topic: Topic) -> str | None:
    name = topic["name"].lower()
    if "gyro" in name:
        return "gyro"
    if "accel" in name or "accelerometer" in name:
        return "accel"
    return None


def choose_image_topic(connection: sqlite3.Connection, topics: list[Topic], role: str) -> Topic:
    candidates = [topic for topic in topics if topic["type"] == IMAGE_TYPE and topic["count"] > 0]
    matched = [topic for topic in candidates if classify_image_topic(connection, topic) == role]
    return select_one(matched, f"{role} image", candidates)


def choose_imu_topic(topics: list[Topic], role: str) -> Topic:
    candidates = [topic for topic in topics if topic["type"] == IMU_TYPE and topic["count"] > 0]
    matched = [topic for topic in candidates if classify_imu_topic(topic) == role]
    return select_one(matched, role, candidates)


def stream_prefix(topic_name: str) -> str:
    for suffix in ("/image/data", "/imu/data", "/data"):
        if topic_name.endswith(suffix):
            return topic_name[: -len(suffix)]
    return topic_name


def companion_metadata(topics: list[Topic], data_topic: str) -> tuple[Topic | None, str | None]:
    """Return (topic, warning). Missing metadata is optional and only warns."""
    if not data_topic.endswith("/data"):
        return None, f"{data_topic} has no /data suffix, so no metadata topic was sought"
    name = data_topic[: -len("data")] + "metadata"
    match = next((topic for topic in topics if topic["name"] == name), None)
    if match is None:
        return None, f"no metadata topic {name}; global timestamps will be empty"
    if match["type"] != STRING_TYPE:
        return None, (
            f"metadata topic {name} has type {match['type']}, not {STRING_TYPE}; ignoring it"
        )
    if match["count"] == 0:
        return None, f"metadata topic {name} has no messages; global timestamps will be empty"
    return match, None


def related_static(values: dict[str, StaticValue], prefix: str) -> dict[str, StaticValue]:
    """Stream calibration plus that sensor's option values.

    RealSense puts Depth_Units and similar settings on the sensor
    (/device_0/sensor_0/option/...), not on the stream
    (/device_0/sensor_0/Depth_0/...).
    """
    sensor = prefix.rsplit("/", 1)[0]
    related: dict[str, StaticValue] = {}
    for name, payload in values.items():
        under_stream = name == prefix or name.startswith(prefix + "/")
        option_value = name.startswith(sensor + "/option/") and name.endswith("/value")
        if under_stream or option_value:
            related[name] = payload
    return related


def depth_units_value(values: dict[str, StaticValue], depth_topic: str) -> str | None:
    sensor = stream_prefix(depth_topic).rsplit("/", 1)[0]
    payload = values.get(sensor + "/option/Depth_Units/value")
    if payload is None:
        matches = [name for name in values if name.endswith("/Depth_Units/value")]
        if len(matches) != 1:
            return None
        payload = values[matches[0]]
    value = payload.get("value")
    return value if isinstance(value, str) else None
