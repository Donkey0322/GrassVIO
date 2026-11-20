"""Typed records shared by the extractor."""

from __future__ import annotations

from typing import TypedDict

try:
    from typing import NotRequired  # pyright: ignore[reportAssignmentType]
except ImportError:
    # ROS 2 Humble runs Python 3.10, where NotRequired is not in typing.
    class NotRequired:
        def __class_getitem__(cls, item: object) -> object:
            return item


class Topic(TypedDict):
    id: int
    name: str
    type: str
    count: int
    t_min: int | None
    t_max: int | None


class ImageFrame(TypedDict):
    sec: int
    nanosec: int
    frame_id: str
    height: int
    width: int
    encoding: str
    is_bigendian: int
    step: int
    data: bytes


class ImuSample(TypedDict):
    sec: int
    nanosec: int
    frame_id: str
    orientation: tuple[float, float, float, float]
    orientation_covariance_0: float
    angular_velocity: tuple[float, float, float]
    angular_velocity_covariance_0: float
    linear_acceleration: tuple[float, float, float]
    linear_acceleration_covariance_0: float


class StaticValue(TypedDict):
    timestamp_ns: int
    value: str | int | None
    fields: dict[str, str] | None


class MetadataFields(TypedDict):
    global_timestamp: str
    global_timestamp_ns: str
    system_time: str
    frame_number: str
    metadata: str


class StreamSummary(TypedDict):
    role: str
    topic: str
    message_type: str
    frame_id: str | None
    count: int
    timestamp_ns_min: int | None
    timestamp_ns_max: int | None
    median_dt_ns: int | None
    header_stamp_mismatch_count: int
    metadata_topic: str | None
    metadata_missing_count: int
    metadata_unmatched_count: int
    metadata_duplicate_timestamps: int
    metadata_decode_skipped: int
    global_timestamp_unparsed_count: int
    global_timestamp_ns_min: int | None
    global_timestamp_ns_max: int | None
    width: NotRequired[int]
    height: NotRequired[int]
    source_encoding: NotRequired[str]
    saved_encoding: NotRequired[str]
    saved_format: NotRequired[str]
    directory: NotRequired[str]
    units: NotRequired[str]
    csv: NotRequired[str]
    orientation_covariance_0: NotRequired[float | None]
    static_topics: NotRequired[dict[str, StaticValue]]
    depth_units: NotRequired[str | None]
    depth_units_note: NotRequired[str]


class SyncReport(TypedDict):
    nearest_bag_timestamp_delta_ns: int | None
    nearest_global_timestamp_delta_ns: int | None
    nearest_partner_disagreements: int | None
    reference: str


class TopicListing(TypedDict):
    name: str
    type: str
    count: int
    timestamp_ns_min: int | None
    timestamp_ns_max: int | None


class SourceInfo(TypedDict):
    path: str
    format: str
    metadata_yaml_present: bool
    reader: str
    topic_count: int
    message_count: int
    replaced_on_rerun: list[str]


class TimeInfo(TypedDict):
    timestamp_ns: str
    header_stamp_ns: str
    global_timestamp: str
    global_timestamp_ns: str
    system_time: str
    frame_timestamp: str
    resampled: bool
    frames_paired: bool
    sync_report: dict[str, SyncReport]
    sync_note: str


class ExtractionMetadata(TypedDict):
    source: SourceInfo
    time: TimeInfo
    warnings: list[str]
    device: StaticValue | None
    streams: dict[str, StreamSummary]
    static_topics: dict[str, StaticValue]
    topics: list[TopicListing]
