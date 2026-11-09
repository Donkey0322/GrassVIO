"""Command-line entry for bag extraction."""

from __future__ import annotations

import argparse
import struct
import sys
from dataclasses import dataclass
from pathlib import Path

from .bag import STRING_TYPE, UINT32_TYPE, load_topics, open_bag, static_topic_value
from .cdr import BagError
from .images import write_image_stream, write_preview
from .imu import write_imu_stream
from .report import (
    build_metadata,
    compare_nearest,
    nearest_indices,
    parsed_ns,
    print_summary,
    rate_hz,
    strictly_increasing,
    write_metadata,
)
from .topics import (
    choose_image_topic,
    choose_imu_topic,
    companion_metadata,
    depth_units_value,
    related_static,
    stream_prefix,
)
from .types import StaticValue, StreamSummary, SyncReport, Topic

_REPO = Path(__file__).resolve().parents[2]


def extract(bag_path: Path, output: Path, preview: bool) -> None:
    metadata_yaml = bag_path.with_name("metadata.yaml")
    connection = open_bag(bag_path)
    try:
        topics = load_topics(connection)
        rgb_topic = choose_image_topic(connection, topics, "rgb")
        depth_topic = choose_image_topic(connection, topics, "depth")
        gyro_topic = choose_imu_topic(topics, "gyro")
        accel_topic = choose_imu_topic(topics, "accel")

        output.mkdir(parents=True, exist_ok=True)
        print(f"Extracting {bag_path} -> {output}")
        print(
            "Replacing numeric pngs in rgb/ and depth/, the timestamp CSVs, "
            "metadata.json, and preview.mp4. Other files in the output directory stay."
        )
        stale_preview = output / "preview.mp4"
        if stale_preview.exists():
            stale_preview.unlink()
            print("Removed previous preview.mp4")
        warnings: list[str] = []
        series: dict[str, tuple[list[int], list[str]]] = {}
        streams: dict[str, StreamSummary] = {}
        image_jobs: tuple[tuple[str, Topic, Path, Path], ...] = (
            ("rgb", rgb_topic, output / "rgb", output / "rgb_timestamps.csv"),
            ("depth", depth_topic, output / "depth", output / "depth_timestamps.csv"),
        )
        for role, topic, directory, csv_path in image_jobs:
            meta_topic, meta_warning = companion_metadata(topics, topic["name"])
            if meta_warning:
                warnings.append(f"{role}: {meta_warning}")
            summary, bag_ts, global_ts = write_image_stream(
                connection, topic, meta_topic, directory, csv_path, role
            )
            streams[role] = summary
            series[role] = (bag_ts, global_ts)

        imu_jobs: tuple[tuple[str, Topic, Path], ...] = (
            ("gyro", gyro_topic, output / "gyro.csv"),
            ("accel", accel_topic, output / "accel.csv"),
        )
        for role, topic, csv_path in imu_jobs:
            meta_topic, meta_warning = companion_metadata(topics, topic["name"])
            if meta_warning:
                warnings.append(f"{role}: {meta_warning}")
            summary, bag_ts, global_ts = write_imu_stream(
                connection, topic, meta_topic, csv_path, role
            )
            streams[role] = summary
            series[role] = (bag_ts, global_ts)

        static_values: dict[str, StaticValue] = {}
        for topic in topics:
            if topic["type"] in (STRING_TYPE, UINT32_TYPE) and topic["count"] == 1:
                try:
                    static_values[topic["name"]] = static_topic_value(connection, topic)
                except (BagError, struct.error) as exc:
                    warnings.append(f"skipped static topic {topic['name']}: {exc}")

        for role, topic in (
            ("rgb", rgb_topic),
            ("depth", depth_topic),
            ("gyro", gyro_topic),
            ("accel", accel_topic),
        ):
            prefix = stream_prefix(topic["name"])
            streams[role]["static_topics"] = related_static(static_values, prefix)
            bag_ts, global_ts = series[role]
            if not strictly_increasing(bag_ts):
                warnings.append(f"{role}: bag timestamps are not strictly increasing")
            global_ints = parsed_ns(global_ts)
            if global_ints is not None and not strictly_increasing(global_ints):
                warnings.append(f"{role}: RealSense global timestamps are not strictly increasing")
            if streams[role]["header_stamp_mismatch_count"]:
                warnings.append(
                    f"{role}: {streams[role]['header_stamp_mismatch_count']} header stamps "
                    "differ from the bag timestamp. Both values are stored."
                )
            if streams[role]["metadata_missing_count"]:
                warnings.append(
                    f"{role}: {streams[role]['metadata_missing_count']} samples have no metadata "
                    "at the bag timestamp"
                )
            if streams[role]["metadata_duplicate_timestamps"]:
                warnings.append(
                    f"{role}: metadata topic has "
                    f"{streams[role]['metadata_duplicate_timestamps']} duplicate timestamps"
                )
            if streams[role]["metadata_decode_skipped"]:
                warnings.append(
                    f"{role}: skipped {streams[role]['metadata_decode_skipped']} "
                    "undecodable metadata messages"
                )
            if streams[role]["global_timestamp_unparsed_count"]:
                warnings.append(
                    f"{role}: {streams[role]['global_timestamp_unparsed_count']} "
                    "global timestamps could not be converted to integer nanoseconds"
                )
        depth_units = depth_units_value(static_values, depth_topic["name"])
        streams["depth"]["depth_units"] = depth_units
        streams["depth"]["depth_units_note"] = (
            "meters = mono16_pixel * depth_units. Pixels are saved without scaling."
        )
        if depth_units is None:
            warnings.append("depth units were not found; depth pixels are still unscaled")

        sync: dict[str, SyncReport] = {}
        for role in ("depth", "gyro", "accel"):
            reference_bag, reference_global = series["rgb"]
            other_bag, other_global = series[role]
            bag_delta = compare_nearest(reference_bag, other_bag)
            reference_global_ns = parsed_ns(reference_global)
            other_global_ns = parsed_ns(other_global)
            global_delta = None
            disagreements = None
            if reference_global_ns is not None and other_global_ns is not None:
                global_delta = compare_nearest(reference_global_ns, other_global_ns)
                bag_partners = nearest_indices(reference_bag, other_bag)
                global_partners = nearest_indices(reference_global_ns, other_global_ns)
                disagreements = sum(
                    a != b for a, b in zip(bag_partners, global_partners, strict=True)
                )
            sync[role] = {
                "nearest_bag_timestamp_delta_ns": bag_delta,
                "nearest_global_timestamp_delta_ns": global_delta,
                "nearest_partner_disagreements": disagreements,
                "reference": "rgb",
            }
            if disagreements:
                warnings.append(
                    f"{role}: for {disagreements}/{len(reference_bag)} RGB frames, the nearest "
                    "sample on the bag clock is not the nearest sample on RealSense global time. "
                    "timestamp_ns was not changed. Align with global_timestamp_ns."
                )
            elif (
                bag_delta is not None
                and global_delta is not None
                and abs(bag_delta - global_delta) > 1_000_000
            ):
                warnings.append(
                    f"{role}: nearest-sample offset is {bag_delta} ns on the bag clock and "
                    f"{global_delta} ns on RealSense global time. The selected partner matches, "
                    "but the bag clock is biased. Align with global_timestamp_ns."
                )

        metadata = build_metadata(
            bag_path,
            topics,
            static_values,
            streams,
            sync,
            warnings,
            metadata_yaml.is_file(),
        )
        write_metadata(output / "metadata.json", metadata)

        preview_path: Path | None = None
        if preview:
            nominal: float | None = None
            rgb_stream = streams["rgb"]
            info = rgb_stream["static_topics"] if "static_topics" in rgb_stream else {}
            for payload in info.values():
                fields = payload.get("fields") or {}
                if "fps" in fields:
                    nominal = float(fields["fps"])
                    break
            fps = nominal if nominal else (rate_hz(streams["rgb"]) or 30.0)
            preview_path = output / "preview.mp4"
            digits = max(6, len(str(streams["rgb"]["count"] - 1)))
            write_preview(output / "rgb", preview_path, fps, digits)

        print_summary(metadata, output, preview_path)
    finally:
        connection.close()


@dataclass(frozen=True)
class ExtractArgs:
    bag: Path
    output: Path | None
    preview: bool


def parse_args(argv: list[str]) -> ExtractArgs:
    parser = argparse.ArgumentParser(
        description=(
            "Extract RGB, depth, gyro, and accel streams from a RealSense rosbag2 .db3 file. "
            "Timestamps are copied as recorded. Nothing is resampled or interpolated."
        )
    )
    parser.add_argument("bag", type=Path, help="Path to a rosbag2 .db3 file, e.g. data/<id>.db3")
    parser.add_argument(
        "--output",
        type=Path,
        help="Output directory (default: out/source/<bag stem> in the repo). "
        "Existing frames, timestamp CSVs, and metadata there are replaced.",
    )
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Also write preview.mp4 with ffmpeg. The video is for inspection only.",
    )
    namespace = parser.parse_args(argv)
    bag = namespace.bag
    output = namespace.output
    preview_flag = namespace.preview
    if not isinstance(bag, Path) or not isinstance(preview_flag, bool):
        raise BagError("invalid command-line arguments")
    if output is not None and not isinstance(output, Path):
        raise BagError("invalid output path")
    return ExtractArgs(bag, output, preview_flag)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    output = args.output if args.output is not None else default_output(args.bag)
    try:
        extract(args.bag, output, args.preview)
    except BagError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"extract: {output}")
    return 0


def default_output(bag: Path) -> Path:
    return _REPO / "out" / "source" / bag.stem
