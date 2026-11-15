"""Write lossless RGB and depth PNG frames."""

from __future__ import annotations

import csv
import re
import shutil
import sqlite3
import struct
import subprocess
import zlib
from pathlib import Path

from extract.bag import load_messages
from extract.cdr import BagError, decode_image, header_stamp_ns
from extract.metadata import metadata_by_timestamp, metadata_fields
from extract.report import deltas, median
from extract.types import ImageFrame, StreamSummary, Topic

EXTRACTED_PNG = re.compile(r"^\d+\.png$")


def write_png(
    path: Path,
    width: int,
    height: int,
    rows: list[bytes],
    color_type: int,
    bit_depth: int,
) -> None:
    """Write a lossless PNG. color_type 2 is RGB, color_type 0 is grayscale."""

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    ihdr = struct.pack(">IIBBBBB", width, height, bit_depth, color_type, 0, 0, 0)
    compressor = zlib.compressobj(6)
    compressed = [compressor.compress(b"\x00" + row) for row in rows]
    compressed.append(compressor.flush())
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", b"".join(compressed))
        + chunk(b"IEND", b"")
    )
    path.write_bytes(png)


def rgb_rows(image: ImageFrame) -> list[bytes]:
    encoding = image["encoding"]
    width = image["width"]
    height = image["height"]
    step = image["step"]
    data = image["data"]
    channels = 3
    if encoding not in ("rgb8", "bgr8"):
        raise BagError(f"Unsupported color encoding {encoding!r}. Expected rgb8 or bgr8.")
    rows: list[bytes] = []
    for y in range(height):
        row = data[y * step : y * step + width * channels]
        if len(row) != width * channels:
            raise BagError("Color row is shorter than width*3.")
        if encoding == "bgr8":
            swapped = bytearray(row)
            swapped[0::3], swapped[2::3] = swapped[2::3], swapped[0::3]
            row = bytes(swapped)
        rows.append(row)
    return rows


def depth_rows(image: ImageFrame) -> list[bytes]:
    encoding = image["encoding"]
    if encoding not in ("mono16", "16UC1"):
        raise BagError(f"Unsupported depth encoding {encoding!r}. Expected mono16 or 16UC1.")
    width = image["width"]
    height = image["height"]
    step = image["step"]
    data = image["data"]
    little_endian = image["is_bigendian"] == 0
    rows: list[bytes] = []
    for y in range(height):
        row = bytearray(data[y * step : y * step + width * 2])
        if len(row) != width * 2:
            raise BagError("Depth row is shorter than width*2.")
        if little_endian:
            row[0::2], row[1::2] = row[1::2], row[0::2]
        rows.append(bytes(row))
    return rows


def clear_extracted_pngs(directory: Path) -> int:
    """Remove only frames this extractor writes. Other files in the folder stay."""
    if not directory.exists():
        return 0
    removed = 0
    for path in directory.iterdir():
        if path.is_file() and EXTRACTED_PNG.match(path.name):
            path.unlink()
            removed += 1
    return removed


def write_image_stream(
    connection: sqlite3.Connection,
    topic: Topic,
    meta_topic: Topic | None,
    directory: Path,
    csv_path: Path,
    kind: str,
) -> tuple[StreamSummary, list[int], list[str]]:
    directory.mkdir(parents=True, exist_ok=True)
    removed = clear_extracted_pngs(directory)
    if removed:
        print(f"  {kind}: removed {removed} previous frame pngs")
    messages = load_messages(connection, topic["id"])
    meta, meta_duplicates, meta_skipped = metadata_by_timestamp(connection, meta_topic)
    digits = max(6, len(str(max(len(messages) - 1, 0))))
    header_mismatches = 0
    timestamps: list[int] = []
    global_ns: list[str] = []
    geometry: tuple[int, int, str, str] | None = None
    saved_encoding = "rgb8" if kind == "rgb" else "mono16"
    metadata_missing = 0
    global_unparsed = 0

    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "index",
                "filename",
                "timestamp_ns",
                "header_stamp_ns",
                "global_timestamp",
                "global_timestamp_ns",
                "system_time",
                "frame_number",
                "metadata",
            ],
        )
        writer.writeheader()
        for index, (timestamp, blob) in enumerate(messages):
            image = decode_image(blob, topic["name"])
            stamp_ns = header_stamp_ns(image["sec"], image["nanosec"])
            if stamp_ns != int(timestamp):
                header_mismatches += 1
            if geometry is None:
                geometry = (image["width"], image["height"], image["encoding"], image["frame_id"])
            elif (image["width"], image["height"], image["encoding"]) != geometry[:3]:
                raise BagError(
                    f"{topic['name']} changed shape or encoding at frame {index}: "
                    f"{image['width']}x{image['height']} {image['encoding']}"
                )
            filename = f"{index:0{digits}d}.png"
            if kind == "rgb":
                rows = rgb_rows(image)
                write_png(directory / filename, image["width"], image["height"], rows, 2, 8)
            else:
                rows = depth_rows(image)
                write_png(directory / filename, image["width"], image["height"], rows, 0, 16)
            raw_meta = meta.get(int(timestamp), "")
            if meta_topic is not None and not raw_meta:
                metadata_missing += 1
            fields = metadata_fields(raw_meta)
            if raw_meta and fields["global_timestamp"] and not fields["global_timestamp_ns"]:
                global_unparsed += 1
            writer.writerow(
                {
                    "index": index,
                    "filename": filename,
                    "timestamp_ns": int(timestamp),
                    "header_stamp_ns": stamp_ns,
                    **fields,
                }
            )
            timestamps.append(int(timestamp))
            global_ns.append(fields["global_timestamp_ns"])
            if index and index % 50 == 0:
                print(f"  {kind}: wrote {index}/{len(messages)} frames", flush=True)

    if len(messages) != topic["count"]:
        raise BagError(
            f"{topic['name']} wrote {len(messages)} frames but the bag count is {topic['count']}."
        )
    if geometry is None:
        raise BagError(f"{topic['name']} produced no frames.")
    unmatched = sorted(set(meta) - set(timestamps))
    width, height, encoding, frame_id = geometry
    parsed_global = [int(value) for value in global_ns if value]
    summary: StreamSummary = {
        "role": kind,
        "topic": topic["name"],
        "message_type": topic["type"],
        "frame_id": frame_id,
        "count": len(messages),
        "width": width,
        "height": height,
        "source_encoding": encoding,
        "saved_encoding": saved_encoding,
        "saved_format": "png",
        "timestamp_ns_min": timestamps[0] if timestamps else None,
        "timestamp_ns_max": timestamps[-1] if timestamps else None,
        "median_dt_ns": median(deltas(timestamps)),
        "header_stamp_mismatch_count": header_mismatches,
        "metadata_topic": meta_topic["name"] if meta_topic else None,
        "metadata_missing_count": metadata_missing,
        "metadata_unmatched_count": len(unmatched),
        "metadata_duplicate_timestamps": meta_duplicates,
        "metadata_decode_skipped": meta_skipped,
        "global_timestamp_unparsed_count": global_unparsed,
        "global_timestamp_ns_min": min(parsed_global) if parsed_global else None,
        "global_timestamp_ns_max": max(parsed_global) if parsed_global else None,
        "directory": directory.name,
    }
    return summary, timestamps, global_ns


def write_preview(
    rgb_dir: Path,
    output: Path,
    fps: float,
    digits: int,
    *,
    start_number: int = 0,
    frame_count: int | None = None,
) -> None:
    """Write an inspection video. ``start_number`` and ``frame_count`` select original frame names.

    The default reads every numbered frame from 0, which is the full extract preview.
    """
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise BagError("ffmpeg was not found on PATH. Omit --preview, or install ffmpeg.")
    pattern = str(rgb_dir / f"%0{digits}d.png")
    command = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-framerate",
        f"{fps:.6f}",
        "-start_number",
        str(start_number),
        "-i",
        pattern,
    ]
    if frame_count is not None:
        command.extend(["-frames:v", str(frame_count)])
    command.extend(["-pix_fmt", "yuv420p", str(output)])
    result = subprocess.run(command, check=False)
    if result.returncode != 0:
        raise BagError(f"ffmpeg failed while writing {output}")
