"""RealSense per-frame metadata strings and the global-time clock."""

from __future__ import annotations

import sqlite3
import struct
from decimal import ROUND_HALF_EVEN, Decimal, InvalidOperation

from extract.bag import load_messages
from extract.cdr import BagError, decode_string_message
from extract.types import MetadataFields, Topic


def milliseconds_to_ns(text: str) -> str:
    """Convert a RealSense millisecond string to integer nanoseconds.

    The text is kept exact with Decimal. Binary float cannot represent these
    values, so callers should use this integer rather than float(text) * 1e6.
    """
    if not text:
        return ""
    try:
        scaled = Decimal(text) * Decimal(1_000_000)
    except InvalidOperation:
        return ""
    if scaled != scaled.to_integral_value():
        scaled = scaled.to_integral_value(rounding=ROUND_HALF_EVEN)
    return str(int(scaled))


def parse_kv(text: str) -> dict[str, str] | None:
    if "=" not in text:
        return None
    fields: dict[str, str] = {}
    for part in text.split(";"):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            return None
        key, value = part.split("=", 1)
        fields[key.strip()] = value.strip()
    return fields


def metadata_by_timestamp(
    connection: sqlite3.Connection, topic: Topic | None
) -> tuple[dict[int, str], int, int]:
    """Return timestamp map, duplicate-timestamp count, and undecodable-message count."""
    if topic is None:
        return {}, 0, 0
    decoded: dict[int, str] = {}
    duplicates = 0
    skipped = 0
    for timestamp, blob in load_messages(connection, topic["id"]):
        try:
            text = decode_string_message(blob, topic["name"])
        except (BagError, struct.error):
            skipped += 1
            continue
        key = int(timestamp)
        if key in decoded:
            duplicates += 1
        decoded[key] = text
    return decoded, duplicates, skipped


def metadata_fields(raw: str) -> MetadataFields:
    fields: MetadataFields = {
        "global_timestamp": "",
        "global_timestamp_ns": "",
        "system_time": "",
        "frame_number": "",
        "metadata": raw or "",
    }
    parsed = parse_kv(raw) if raw else None
    if not parsed:
        return fields
    global_text = parsed.get("timestamp", "")
    fields["global_timestamp"] = global_text
    fields["global_timestamp_ns"] = milliseconds_to_ns(global_text)
    fields["system_time"] = parsed.get("system_time", "")
    fields["frame_number"] = parsed.get("Frame number", parsed.get("Frame Counter", ""))
    return fields
