"""Read a rosbag2 SQLite database. ROS 2 is not required."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import cast

from extract.cdr import (
    STRING_TYPE,
    UINT32_TYPE,
    BagError,
    decode_string_message,
    decode_uint32_message,
)
from extract.types import StaticValue, Topic

IMAGE_TYPE = "sensor_msgs/msg/Image"
IMU_TYPE = "sensor_msgs/msg/Imu"


def open_bag(path: Path) -> sqlite3.Connection:
    if not path.is_file():
        raise BagError(f"Bag file not found: {path}")
    uri = path.resolve().as_uri() + "?mode=ro"
    try:
        connection = sqlite3.connect(uri, uri=True)
    except sqlite3.DatabaseError as exc:
        raise BagError(f"{path} is not a readable SQLite database: {exc}") from exc
    tables = {
        as_str(row[0], "table name")
        for row in fetch_rows(connection, "SELECT name FROM sqlite_master WHERE type='table'")
    }
    if "topics" not in tables or "messages" not in tables:
        raise BagError(
            f"{path} is SQLite but not a rosbag2 database (missing topics/messages tables)."
        )
    return connection


def as_int(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise BagError(f"expected an integer {label}, got {type(value).__name__}")
    return value


def as_optional_int(value: object, label: str) -> int | None:
    if value is None:
        return None
    return as_int(value, label)


def as_str(value: object, label: str) -> str:
    if not isinstance(value, str):
        raise BagError(f"expected a string {label}, got {type(value).__name__}")
    return value


def as_bytes(value: object, label: str) -> bytes:
    if not isinstance(value, bytes):
        raise BagError(f"expected bytes {label}, got {type(value).__name__}")
    return value


def fetch_rows(
    connection: sqlite3.Connection,
    sql: str,
    params: tuple[object, ...] = (),
) -> list[tuple[object, ...]]:
    """Read SQL rows as object tuples.

    sqlite3's stubs type each cell as Any. The cast is the boundary where
    those cells become object, and as_int/as_str/as_bytes check them.
    """
    fetched = connection.execute(sql, params).fetchall()
    rows: list[tuple[object, ...]] = []
    for item in fetched:
        if not isinstance(item, tuple):
            raise BagError("expected a SQL row tuple")
        rows.append(cast("tuple[object, ...]", item))
    return rows


def sql_row(row: tuple[object, ...], width: int) -> tuple[object, ...]:
    if len(row) != width:
        raise BagError(f"expected a SQL row with {width} columns")
    return row


def load_topics(connection: sqlite3.Connection) -> list[Topic]:
    rows = fetch_rows(
        connection,
        """
        SELECT t.id, t.name, t.type, t.serialization_format,
               COUNT(m.id), MIN(m.timestamp), MAX(m.timestamp)
        FROM topics t
        LEFT JOIN messages m ON m.topic_id = t.id
        GROUP BY t.id
        ORDER BY t.id
        """,
    )
    topics: list[Topic] = []
    for raw in rows:
        topic_id, name, msg_type, serialization, count, t_min, t_max = sql_row(raw, 7)
        topic_name = as_str(name, "topic name")
        serialization_name = as_str(serialization, "serialization")
        if serialization_name != "cdr":
            raise BagError(
                f"Topic {topic_name} uses serialization {serialization_name!r}, not 'cdr'."
            )
        topics.append(
            {
                "id": as_int(topic_id, "topic id"),
                "name": topic_name,
                "type": as_str(msg_type, "message type"),
                "count": as_int(count, "message count"),
                "t_min": as_optional_int(t_min, "minimum timestamp"),
                "t_max": as_optional_int(t_max, "maximum timestamp"),
            }
        )
    return topics


def load_messages(connection: sqlite3.Connection, topic_id: int) -> list[tuple[int, bytes]]:
    rows = fetch_rows(
        connection,
        "SELECT timestamp, data FROM messages WHERE topic_id=? ORDER BY timestamp, id",
        (topic_id,),
    )
    messages: list[tuple[int, bytes]] = []
    for raw in rows:
        timestamp, blob = sql_row(raw, 2)
        messages.append((as_int(timestamp, "timestamp"), as_bytes(blob, "payload")))
    return messages


def static_topic_value(connection: sqlite3.Connection, topic: Topic) -> StaticValue:
    from extract.metadata import parse_kv

    rows = fetch_rows(
        connection,
        "SELECT timestamp, data FROM messages WHERE topic_id=? ORDER BY timestamp, id LIMIT 1",
        (topic["id"],),
    )
    if not rows:
        raise BagError(f"{topic['name']} has no messages")
    timestamp, blob = sql_row(rows[0], 2)
    payload = as_bytes(blob, "payload")
    if topic["type"] == STRING_TYPE:
        value: str | int | None = decode_string_message(payload, topic["name"])
    elif topic["type"] == UINT32_TYPE:
        value = decode_uint32_message(payload, topic["name"])
    else:
        value = None
    return {
        "timestamp_ns": as_int(timestamp, "timestamp"),
        "value": value,
        "fields": parse_kv(value) if isinstance(value, str) else None,
    }
