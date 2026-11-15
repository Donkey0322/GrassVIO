"""Write gyroscope and accelerometer CSV files."""

from __future__ import annotations

import csv
import sqlite3
from pathlib import Path

from extract.bag import load_messages
from extract.cdr import BagError, decode_imu, header_stamp_ns
from extract.metadata import metadata_by_timestamp, metadata_fields
from extract.report import deltas, median
from extract.types import StreamSummary, Topic


def write_imu_stream(
    connection: sqlite3.Connection,
    topic: Topic,
    meta_topic: Topic | None,
    csv_path: Path,
    kind: str,
) -> tuple[StreamSummary, list[int], list[str]]:
    messages = load_messages(connection, topic["id"])
    meta, meta_duplicates, meta_skipped = metadata_by_timestamp(connection, meta_topic)
    value_names = (
        ("angular_velocity_x", "angular_velocity_y", "angular_velocity_z")
        if kind == "gyro"
        else ("linear_acceleration_x", "linear_acceleration_y", "linear_acceleration_z")
    )
    timestamps: list[int] = []
    global_ns: list[str] = []
    header_mismatches = 0
    covariance_0: float | None = None
    frame_id: str | None = None
    metadata_missing = 0
    global_unparsed = 0

    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "timestamp_ns",
                "header_stamp_ns",
                *value_names,
                "global_timestamp",
                "global_timestamp_ns",
                "system_time",
                "frame_number",
                "metadata",
            ],
        )
        writer.writeheader()
        for timestamp, blob in messages:
            imu = decode_imu(blob, topic["name"])
            stamp_ns = header_stamp_ns(imu["sec"], imu["nanosec"])
            if stamp_ns != int(timestamp):
                header_mismatches += 1
            if covariance_0 is None:
                covariance_0 = imu["orientation_covariance_0"]
                frame_id = imu["frame_id"]
            vector = imu["angular_velocity"] if kind == "gyro" else imu["linear_acceleration"]
            raw_meta = meta.get(int(timestamp), "")
            if meta_topic is not None and not raw_meta:
                metadata_missing += 1
            fields = metadata_fields(raw_meta)
            if raw_meta and fields["global_timestamp"] and not fields["global_timestamp_ns"]:
                global_unparsed += 1
            writer.writerow(
                {
                    "timestamp_ns": int(timestamp),
                    "header_stamp_ns": stamp_ns,
                    value_names[0]: format(vector[0], ".17g"),
                    value_names[1]: format(vector[1], ".17g"),
                    value_names[2]: format(vector[2], ".17g"),
                    **fields,
                }
            )
            timestamps.append(int(timestamp))
            global_ns.append(fields["global_timestamp_ns"])

    if len(messages) != topic["count"]:
        raise BagError(
            f"{topic['name']} wrote {len(messages)} samples but the bag count is {topic['count']}."
        )
    parsed_global = [int(value) for value in global_ns if value]
    summary: StreamSummary = {
        "role": kind,
        "topic": topic["name"],
        "message_type": topic["type"],
        "frame_id": frame_id,
        "count": len(messages),
        "units": "rad/s" if kind == "gyro" else "m/s^2",
        "timestamp_ns_min": timestamps[0] if timestamps else None,
        "timestamp_ns_max": timestamps[-1] if timestamps else None,
        "median_dt_ns": median(deltas(timestamps)),
        "header_stamp_mismatch_count": header_mismatches,
        "orientation_covariance_0": covariance_0,
        "metadata_topic": meta_topic["name"] if meta_topic else None,
        "metadata_missing_count": metadata_missing,
        "metadata_unmatched_count": len(set(meta) - set(timestamps)),
        "metadata_duplicate_timestamps": meta_duplicates,
        "metadata_decode_skipped": meta_skipped,
        "global_timestamp_unparsed_count": global_unparsed,
        "global_timestamp_ns_min": min(parsed_global) if parsed_global else None,
        "global_timestamp_ns_max": max(parsed_global) if parsed_global else None,
        "csv": csv_path.name,
    }
    return summary, timestamps, global_ns
