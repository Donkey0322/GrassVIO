"""Sync diagnostics, metadata.json, and the extraction summary."""

from __future__ import annotations

import json
from pathlib import Path

from extract.types import (
    ExtractionMetadata,
    StaticValue,
    StreamSummary,
    SyncReport,
    Topic,
    TopicListing,
)


def median(values: list[int]) -> int | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[len(ordered) // 2]


def deltas(timestamps: list[int]) -> list[int]:
    return [timestamps[i + 1] - timestamps[i] for i in range(len(timestamps) - 1)]


def nearest_indices(reference: list[int], other: list[int]) -> list[int]:
    """Index into other of the nearest sample for each reference timestamp.

    Both lists must be sorted. This is a diagnostic only. It does not drop,
    reorder, or resample either stream. Ties keep the later sample.
    """
    if not reference or not other:
        return []
    result: list[int] = []
    j = 0
    for timestamp in reference:
        while j + 1 < len(other) and abs(other[j + 1] - timestamp) <= abs(other[j] - timestamp):
            j += 1
        result.append(j)
    return result


def parsed_ns(values: list[str]) -> list[int] | None:
    if not values or any(not value for value in values):
        return None
    return [int(value) for value in values]


def compare_nearest(reference: list[int], other: list[int]) -> int | None:
    indices = nearest_indices(reference, other)
    if not indices:
        return None
    offsets = [other[j] - reference[i] for i, j in enumerate(indices)]
    return median(offsets)


def strictly_increasing(values: list[int]) -> bool:
    return all(values[i] < values[i + 1] for i in range(len(values) - 1))


def device_record(static_values: dict[str, StaticValue]) -> StaticValue | None:
    preferred = static_values.get("/device_0/info")
    if preferred is not None:
        return preferred
    for payload in static_values.values():
        fields = payload.get("fields") or {}
        if "Serial Number" in fields and "Name" in fields:
            return payload
    return None


def rate_hz(summary: StreamSummary) -> float | None:
    count = summary["count"]
    t_min = summary["timestamp_ns_min"]
    t_max = summary["timestamp_ns_max"]
    if count < 2 or t_min is None or t_max is None or t_max == t_min:
        return None
    return (count - 1) / ((t_max - t_min) / 1_000_000_000)


def build_metadata(
    bag_path: Path,
    topics: list[Topic],
    static_values: dict[str, StaticValue],
    streams: dict[str, StreamSummary],
    sync: dict[str, SyncReport],
    warnings: list[str],
    metadata_yaml_present: bool,
) -> ExtractionMetadata:
    return {
        "source": {
            "path": str(bag_path.resolve()),
            "format": "rosbag2_sqlite3",
            "metadata_yaml_present": metadata_yaml_present,
            "reader": "sqlite3 + CDR little-endian decode (ROS 2 is not required)",
            "topic_count": len(topics),
            "message_count": sum(topic["count"] for topic in topics),
            "replaced_on_rerun": [
                "rgb/<digits>.png",
                "depth/<digits>.png",
                "rgb_timestamps.csv",
                "depth_timestamps.csv",
                "gyro.csv",
                "accel.csv",
                "metadata.json",
                "preview.mp4",
            ],
        },
        "time": {
            "timestamp_ns": (
                "rosbag2 messages.timestamp, integer nanoseconds on the bag clock. "
                "This is not Unix time. It is copied unchanged and is not resampled."
            ),
            "header_stamp_ns": (
                "sensor_msgs/Header stamp as sec*1e9 + nanosec. "
                "On this recorder it matches timestamp_ns when header_stamp_mismatch_count is 0."
            ),
            "global_timestamp": (
                "RealSense metadata field 'timestamp', original millisecond text from the "
                "timestamp_domain recorded for that stream. Do not parse it with binary float."
            ),
            "global_timestamp_ns": (
                "global_timestamp converted with exact decimal arithmetic to integer nanoseconds. "
                "When present, use this to align RGB, depth, gyro, and accel."
            ),
            "system_time": "RealSense metadata field 'system_time', original host-clock text.",
            "frame_timestamp": (
                "RealSense metadata field 'Frame Timestamp', kept inside the metadata column. "
                "Device clock in microseconds for the same capture events as global_timestamp."
            ),
            "resampled": False,
            "frames_paired": False,
            "sync_report": sync,
            "sync_note": (
                "Nearest-timestamp deltas are diagnostics. Filename index is not a sync key. "
                "No samples were dropped, reordered, or interpolated."
            ),
        },
        "warnings": warnings,
        "device": device_record(static_values),
        "streams": streams,
        "static_topics": static_values,
        "topics": [_topic_listing(topic) for topic in topics],
    }


def _topic_listing(topic: Topic) -> TopicListing:
    return {
        "name": topic["name"],
        "type": topic["type"],
        "count": topic["count"],
        "timestamp_ns_min": topic["t_min"],
        "timestamp_ns_max": topic["t_max"],
    }


def write_metadata(path: Path, metadata: ExtractionMetadata) -> None:
    path.write_text(json.dumps(metadata, indent=2) + "\n")


def print_summary(metadata: ExtractionMetadata, output: Path, preview: Path | None) -> None:
    source = metadata["source"]
    print()
    print(f"Source: {source['path']}")
    print(f"Format: {source['format']}")
    print(f"metadata.yaml present: {source['metadata_yaml_present']}")
    print(f"Topics: {source['topic_count']}    Messages: {source['message_count']}")
    print(f"Output: {output.resolve()}")
    print()
    header = (
        f"{'stream':<8} {'count':>6} {'rate_hz':>8} {'duration_s':>10} "
        f"{'t_min_ns':>14} {'t_max_ns':>14}  topic"
    )
    print(header)
    for name, stream in metadata["streams"].items():
        rate = rate_hz(stream)
        rate_text = f"{rate:.2f}" if rate is not None else "-"
        t_min = stream["timestamp_ns_min"]
        t_max = stream["timestamp_ns_max"]
        duration = 0.0 if t_min is None or t_max is None else (t_max - t_min) / 1e9
        shape = ""
        if (
            "width" in stream
            and "height" in stream
            and "source_encoding" in stream
            and "saved_encoding" in stream
        ):
            shape = (
                f"  {stream['width']}x{stream['height']} "
                f"{stream['source_encoding']} -> {stream['saved_encoding']} png"
            )
        elif "units" in stream:
            shape = f"  {stream['units']}"
        print(
            f"{name:<8} {stream['count']:6d} {rate_text:>8} {duration:10.3f} "
            f"{stream['timestamp_ns_min']:14d} {stream['timestamp_ns_max']:14d}  "
            f"{stream['topic']}{shape}"
        )
    sync = metadata["time"]["sync_report"]
    print()
    for label, sync_report in sync.items():
        bag_delta = sync_report["nearest_bag_timestamp_delta_ns"]
        global_delta = sync_report["nearest_global_timestamp_delta_ns"]
        bag_text = "n/a" if bag_delta is None else f"{bag_delta} ns ({bag_delta / 1e6:.3f} ms)"
        if global_delta is None:
            global_text = "n/a"
        else:
            global_text = f"{global_delta} ns ({global_delta / 1e6:.3f} ms)"
        print(f"Nearest {label} minus RGB on bag clock: {bag_text}")
        print(f"Nearest {label} minus RGB on RealSense global clock: {global_text}")
    print("Nearest-timestamp figures are diagnostics. Frames were not paired or resampled.")
    print(
        "timestamp_ns is the bag/header clock. "
        "Align sensors with global_timestamp_ns when it is present."
    )
    mismatches = [
        f"{name}={stream['header_stamp_mismatch_count']}"
        for name, stream in metadata["streams"].items()
    ]
    print("Header stamp vs bag timestamp mismatches: " + ", ".join(mismatches))
    if preview is not None:
        print(f"Preview (inspection only, not for analysis): {preview}")
    else:
        print("Preview: not written (pass --preview and install ffmpeg to create preview.mp4)")
    print()
    warnings = metadata["warnings"]
    if warnings:
        print("Validation warnings:")
        for warning in warnings:
            print(f"  - {warning}")
    else:
        print("Validation warnings: none")
