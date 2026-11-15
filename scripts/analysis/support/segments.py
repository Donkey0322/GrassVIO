"""Reviewed segment table and the IMU reference policy shared by reports.

Loop drift and the walking comparison both read ``segments.csv``. The policy
lives here so neither report imports the other.
"""

from __future__ import annotations

import csv
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from channels.imu.types import ImuReading
from channels.rgbd.method.errors import FeatureError


@dataclass(frozen=True)
class SegmentRow:
    recording: str
    start_frame: int
    end_frame: int
    camera_motion: str
    camera_detail: str
    wind: str
    lighting: str
    review_state: str


@dataclass(frozen=True)
class ReferencePolicy:
    calibrated: bool
    stationary_start: int | None
    stationary_end: int | None
    translation: bool
    gyro_reason: str
    translation_reason: str


def read_segments(path: Path) -> list[SegmentRow]:
    if not path.is_file():
        raise FeatureError(f"segment table not found: {path}")
    rows: list[SegmentRow] = []
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        expected = (
            "recording",
            "start_frame",
            "end_frame",
            "camera_motion",
            "camera_detail",
            "wind",
            "lighting",
            "review_state",
        )
        missing = [name for name in expected if name not in (reader.fieldnames or [])]
        if missing:
            raise FeatureError(f"{path} is missing columns: {', '.join(missing)}")
        for row in reader:
            rows.append(
                SegmentRow(
                    row["recording"],
                    int(row["start_frame"]),
                    int(row["end_frame"]),
                    row["camera_motion"],
                    row["camera_detail"],
                    row["wind"],
                    row["lighting"],
                    row["review_state"],
                )
            )
    return rows


def reference_policy(
    rows: Sequence[SegmentRow], recording: str, start_frame: int
) -> ReferencePolicy:
    """Use a reviewed stationary interval when one precedes the clip. Do not invent one."""
    same = [row for row in rows if row.recording == recording and row.end_frame < start_frame]
    stationary = [
        row for row in same if row.camera_motion == "stationary" and row.review_state == "reviewed"
    ]
    if stationary:
        chosen = max(stationary, key=lambda row: row.end_frame)
        return ReferencePolicy(
            True,
            chosen.start_frame,
            chosen.end_frame,
            True,
            (
                f"Gyro bias is estimated on reviewed stationary frames "
                f"{chosen.start_frame}-{chosen.end_frame} and then held for the evaluated clip."
            ),
            (
                "Translation integrates from rest at reviewed stationary frame "
                f"{chosen.start_frame}. "
                "Velocity is carried into the clip and then expressed in the clip-start frame."
            ),
        )
    gyro_reason = (
        "Uncalibrated gyroscope reference: this recording has no reviewed stationary interval "
        "before the evaluated start, so the bias is 0."
    )
    parts = ["No reviewed stationary start, so translation differences are unavailable."]
    slow = [
        row
        for row in same
        if row.camera_detail == "handheld_slow" and row.review_state == "reviewed"
    ]
    if slow:
        spans = ", ".join(f"{row.start_frame}-{row.end_frame}" for row in slow)
        parts.append(
            f"Frames {spans} are handheld and nearly still (camera_motion=moving) and are "
            "not treated as a known zero velocity."
        )
    if any(row.camera_motion == "moving" and row.review_state == "reviewed" for row in same):
        parts.append(
            "The camera was already moving before the evaluated clip, so velocity is not "
            "reset at the clip start."
        )
    else:
        parts.append("There is no other explainable initial-velocity source.")
    return ReferencePolicy(False, None, None, False, gyro_reason, " ".join(parts))


def position_initialization(
    rows: Sequence[SegmentRow],
    recording: str,
    start_frame: int,
    gyro: Sequence[ImuReading] | None,
    first_rgb_ns: int | None,
) -> tuple[bool, str]:
    """Decide whether an IMU position path has a documented initial velocity.

    A reviewed ``camera_motion=stationary`` interval before the clip is the only
    source used here. Samples before the first RGB frame are reported, but a
    low rate or a handheld nearly-still label is not treated as rest.
    """
    policy = reference_policy(rows, recording, start_frame)
    if policy.translation:
        return (
            True,
            "position_overlay_available = true. "
            f"{policy.translation_reason} "
            "The IMU position is integrated from that rest, carried through later frames, "
            "and expressed in the first evaluated camera frame. "
            "No transform or scale is fit to the RGB-D path.",
        )
    return (
        False,
        "position_overlay_available = false. "
        f"{policy.translation_reason} {_imu_lead_text(gyro, first_rgb_ns)} "
        f"{_opening_text(rows, recording, start_frame)} "
        "A low gyroscope reading is not a zero-velocity start. "
        "Velocity is not set to zero at an already-moving clip, "
        "and the RGB-D VO path is not used to initialize an IMU position.",
    )


def _imu_lead_text(gyro: Sequence[ImuReading] | None, first_rgb_ns: int | None) -> str:
    if gyro is None or first_rgb_ns is None or len(gyro) < 2:
        return "Gyroscope timestamps were not available before the first RGB frame."
    before = [row for row in gyro if row["timestamp_ns"] < first_rgb_ns]
    if not before:
        delta_ms = (gyro[0]["timestamp_ns"] - first_rgb_ns) / 1e6
        return (
            "No gyroscope sample exists before the first RGB frame. "
            f"The first gyro sample is {delta_ms:.1f} ms after that frame."
        )
    span_ms = (first_rgb_ns - before[0]["timestamp_ns"]) / 1e6
    return (
        f"{len(before)} gyroscope samples span {span_ms:.1f} ms before the first RGB frame. "
        "They are not a reviewed stationary interval, so they are not a zero-velocity start."
    )


def _opening_text(rows: Sequence[SegmentRow], recording: str, start_frame: int) -> str:
    covering = [
        row
        for row in rows
        if row.recording == recording and row.start_frame <= start_frame <= row.end_frame
    ]
    if not covering:
        return f"No segment covers frame {start_frame}."
    row = covering[0]
    return (
        f"The segment covering frame {start_frame} is camera_motion={row.camera_motion}, "
        f"camera_detail={row.camera_detail}, review_state={row.review_state}."
    )
