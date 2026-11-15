"""CDR little-endian decoders for the ROS 2 messages stored in the bag."""

from __future__ import annotations

import struct

from extract.types import ImageFrame, ImuSample

CDR_LE = 0x01
STRING_TYPE = "std_msgs/msg/String"
UINT32_TYPE = "std_msgs/msg/UInt32"


class BagError(Exception):
    """The recording cannot be extracted as expected."""


def align(offset: int, boundary: int, base: int = 4) -> int:
    """Align a buffer offset to a CDR boundary.

    ROS 2 CDR alignment is relative to the payload, which starts after the
    4-byte encapsulation header. 8-byte fields are therefore not aligned to
    the start of the raw blob.
    """
    relative = offset - base
    padding = (boundary - (relative % boundary)) % boundary
    return offset + padding


def need(buf: bytes, offset: int, size: int, topic: str) -> None:
    if offset < 0 or size < 0 or offset + size > len(buf):
        raise BagError(
            f"{topic} CDR message is truncated at offset {offset} "
            f"(need {size} bytes, message is {len(buf)} bytes)."
        )


def unpack_ints(fmt: str, buf: bytes, offset: int, count: int) -> tuple[int, ...]:
    values = struct.unpack_from(fmt, buf, offset)
    numbers: list[int] = []
    for item in values:
        if isinstance(item, bool) or not isinstance(item, int):
            raise BagError(f"{fmt} did not decode as integers")
        numbers.append(item)
    if len(numbers) != count:
        raise BagError(f"{fmt} decoded {len(numbers)} integers, expected {count}")
    return tuple(numbers)


def unpack_floats(fmt: str, buf: bytes, offset: int, count: int) -> tuple[float, ...]:
    values = struct.unpack_from(fmt, buf, offset)
    numbers: list[float] = []
    for item in values:
        if not isinstance(item, float):
            raise BagError(f"{fmt} did not decode as floats")
        numbers.append(item)
    if len(numbers) != count:
        raise BagError(f"{fmt} decoded {len(numbers)} floats, expected {count}")
    return tuple(numbers)


def read_string(buf: bytes, offset: int, topic: str) -> tuple[str, int]:
    offset = align(offset, 4)
    need(buf, offset, 4, topic)
    (length,) = unpack_ints("<I", buf, offset, 1)
    offset += 4
    need(buf, offset, length, topic)
    raw = buf[offset : offset + length]
    offset += length
    if length and raw.endswith(b"\x00"):
        raw = raw[:-1]
    return raw.decode("utf-8", errors="replace"), offset


def check_encapsulation(buf: bytes, topic: str) -> None:
    if len(buf) < 4 or buf[1] != CDR_LE:
        kind = buf[1] if len(buf) > 1 else None
        raise BagError(
            f"{topic} is not CDR little-endian (encapsulation byte={kind}). "
            "This extractor only decodes CDR LE messages."
        )


def decode_string_message(buf: bytes, topic: str) -> str:
    check_encapsulation(buf, topic)
    text, _ = read_string(buf, 4, topic)
    return text


def decode_uint32_message(buf: bytes, topic: str) -> int:
    check_encapsulation(buf, topic)
    need(buf, 4, 4, topic)
    (value,) = unpack_ints("<I", buf, 4, 1)
    return value


def decode_image(buf: bytes, topic: str) -> ImageFrame:
    check_encapsulation(buf, topic)
    offset = 4
    need(buf, offset, 8, topic)
    sec, nanosec = unpack_ints("<iI", buf, offset, 2)
    offset += 8
    frame_id, offset = read_string(buf, offset, topic)
    offset = align(offset, 4)
    need(buf, offset, 8, topic)
    height, width = unpack_ints("<II", buf, offset, 2)
    offset += 8
    encoding, offset = read_string(buf, offset, topic)
    need(buf, offset, 1, topic)
    is_bigendian = buf[offset]
    offset += 1
    offset = align(offset, 4)
    need(buf, offset, 8, topic)
    (step,) = unpack_ints("<I", buf, offset, 1)
    offset += 4
    (data_len,) = unpack_ints("<I", buf, offset, 1)
    offset += 4
    need(buf, offset, data_len, topic)
    payload = buf[offset : offset + data_len]
    if len(payload) != data_len:
        raise BagError(
            f"{topic} image payload is truncated: expected {data_len} bytes, got {len(payload)}."
        )
    if height == 0 or width == 0 or step == 0:
        raise BagError(f"{topic} has empty image dimensions {width}x{height} step={step}.")
    if data_len < height * step:
        raise BagError(
            f"{topic} image data is smaller than height*step ({data_len} < {height * step})."
        )
    return {
        "sec": sec,
        "nanosec": nanosec,
        "frame_id": frame_id,
        "height": height,
        "width": width,
        "encoding": encoding,
        "is_bigendian": is_bigendian,
        "step": step,
        "data": payload,
    }


def decode_imu(buf: bytes, topic: str) -> ImuSample:
    check_encapsulation(buf, topic)
    offset = 4
    need(buf, offset, 8, topic)
    sec, nanosec = unpack_ints("<iI", buf, offset, 2)
    offset += 8
    frame_id, offset = read_string(buf, offset, topic)
    offset = align(offset, 8)
    need(buf, offset, 32 + 72 + 24 + 72 + 24 + 72, topic)
    ox, oy, oz, ow = unpack_floats("<4d", buf, offset, 4)
    offset += 32
    orientation_covariance = unpack_floats("<9d", buf, offset, 9)
    offset += 72
    wx, wy, wz = unpack_floats("<3d", buf, offset, 3)
    offset += 24
    angular_velocity_covariance = unpack_floats("<9d", buf, offset, 9)
    offset += 72
    ax, ay, az = unpack_floats("<3d", buf, offset, 3)
    offset += 24
    linear_acceleration_covariance = unpack_floats("<9d", buf, offset, 9)
    offset += 72
    if offset != len(buf):
        raise BagError(
            f"{topic} IMU message size is {len(buf)} bytes; decoded {offset}. "
            "The layout does not match sensor_msgs/msg/Imu."
        )
    return {
        "sec": sec,
        "nanosec": nanosec,
        "frame_id": frame_id,
        "orientation": (ox, oy, oz, ow),
        "orientation_covariance_0": orientation_covariance[0],
        "angular_velocity": (wx, wy, wz),
        "angular_velocity_covariance_0": angular_velocity_covariance[0],
        "linear_acceleration": (ax, ay, az),
        "linear_acceleration_covariance_0": linear_acceleration_covariance[0],
    }


def header_stamp_ns(sec: int, nanosec: int) -> int:
    return int(sec) * 1_000_000_000 + int(nanosec)
