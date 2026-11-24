# JSON experiment documents are typed at the boundary.
# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false
# pyright: reportUnknownVariableType=false
"""Resolve CLI recording and texture-frame overrides before a search schedule.

Historical experiment JSON stays unchanged. An override changes the in-memory
config and the schedule fingerprint. Display names never enter that fingerprint.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import cv2

from channels.rgbd.method.errors import FeatureError
from extract.repo import repo_root


def apply_source_override(
    config: dict[str, Any],
    *,
    recordings: list[str] | None,
    sources: list[str] | None,
    demo_recording: str | None,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Return a copied config and a source fingerprint, or the original config."""
    if recordings and sources:
        raise FeatureError("--recordings and --source are mutually exclusive")
    if not recordings and not sources and not demo_recording:
        return config, None
    resolved = json.loads(json.dumps(config))
    fingerprint: dict[str, Any] = {"mode": "historical"}
    selected = _profile_recordings(resolved)
    if recordings:
        missing = [name for name in recordings if name not in selected]
        if missing:
            raise FeatureError(
                f"recordings {missing} are not in the source manifest. Available: {selected}"
            )
        selected = _dedupe(recordings)
        _replace_recordings(resolved, selected)
        fingerprint = {"mode": "subset", "recordings": selected}
    if sources:
        parsed = _parse_sources(sources)
        selected = _dedupe([name for name, _frame in parsed])
        _replace_recordings(resolved, selected)
        fingerprint = {"mode": "source-frames", "sources": _source_hashes(parsed)}
    if demo_recording:
        if demo_recording not in selected:
            raise FeatureError(f"demo recording {demo_recording} is not in {selected}")
        resolved["demo_recording"] = demo_recording
        fingerprint["demo_recording"] = demo_recording
    if len(selected) < 1:
        raise FeatureError("the resolved source list is empty")
    return resolved, fingerprint


def resolve_execution_sources(
    sources: list[dict[str, Any]], extract_root: Path
) -> list[dict[str, object]]:
    """Load the requested frames. A missing depth or metadata file is an error."""
    rows: list[dict[str, object]] = []
    for item in sources:
        recording = str(item["recording"])
        frame = int(item["source_frame"])
        expected = str(item["sha256"])
        directory = extract_root / recording
        rgb = directory / "rgb" / f"{frame:06d}.png"
        depth = directory / "depth" / f"{frame:06d}.png"
        if not rgb.is_file():
            raise FeatureError(f"source image is missing: {rgb}")
        digest = hashlib.sha256(rgb.read_bytes()).hexdigest()
        if digest != expected:
            raise FeatureError(
                f"source image hash for {recording} frame {frame} does not match the request"
            )
        if not depth.is_file() or depth.stat().st_size == 0:
            raise FeatureError(f"source depth is missing: {depth}")
        depth_image = cv2.imread(str(depth), cv2.IMREAD_UNCHANGED)
        if depth_image is None or int(depth_image.size) == 0:
            raise FeatureError(f"source depth is unreadable: {depth}")
        metadata_path = directory / "metadata.json"
        if not metadata_path.is_file():
            raise FeatureError(f"source metadata is missing: {metadata_path}")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        origin = metadata.get("source")
        stem = ""
        if isinstance(origin, dict) and origin.get("path"):
            stem = Path(str(origin["path"])).stem
        if stem != recording:
            raise FeatureError(f"metadata source {stem!r} does not match recording {recording}")
        if not _timestamp_has_index(directory / "rgb_timestamps.csv", frame):
            raise FeatureError(f"rgb timestamps have no frame {frame} for {recording}")
        if not _timestamp_has_index(directory / "depth_timestamps.csv", frame):
            raise FeatureError(f"depth timestamps have no frame {frame} for {recording}")
        rows.append(
            {
                "recording": recording,
                "frame": frame,
                "role": "development",
                "path": str(rgb),
                "depth": str(depth),
                "sha256": digest,
                "missing": "no",
            }
        )
    if not rows:
        raise FeatureError("the requested source list is empty")
    return rows


def remember_execution_sources(
    config: dict[str, Any], sources: list[dict[str, object]], *, bind: bool
) -> None:
    """Store the rows that sequence generation and the pose cache will use."""
    config["execution_sources"] = {
        str(row["recording"]): {
            "frame": _required_int(row["frame"]),
            "sha256": str(row["sha256"]),
            "path": str(row["path"]),
            "bind": bind,
        }
        for row in sources
    }


def cache_identity(config: dict[str, Any], recording: str) -> dict[str, Any]:
    """Pose-cache fields for one recording. Historical tasks leave the hash unset."""
    rows = config.get("execution_sources")
    row = rows.get(recording, {}) if isinstance(rows, dict) else {}
    bind = bool(row.get("bind"))
    sha = row.get("sha256")
    return {
        "source_frame": row.get("frame"),
        "source_sha256": None if not bind else sha,
        "bind_source_cache": bind,
    }


def parse_wind_segment(text: str) -> tuple[int, int]:
    """Parse ``START:END`` as an inclusive frame interval."""
    left, separator, right = text.partition(":")
    if separator != ":" or not left.lstrip("-").isdigit() or not right.lstrip("-").isdigit():
        raise FeatureError(f"wind segment {text!r} must be START:END")
    start, end = int(left), int(right)
    if end < start:
        raise FeatureError(f"wind segment {start}:{end} is reversed")
    return start, end


def _profile_recordings(config: dict[str, Any]) -> list[str]:
    names: list[str] = []
    profiles = config.get("profiles")
    if isinstance(profiles, dict):
        for profile in profiles.values():
            if isinstance(profile, dict):
                names.extend(str(item) for item in profile.get("recordings", []))
    return _dedupe(names)


def _replace_recordings(config: dict[str, Any], recordings: list[str]) -> None:
    profiles = config.get("profiles")
    if not isinstance(profiles, dict):
        raise FeatureError("the experiment config has no profiles")
    for profile in profiles.values():
        if isinstance(profile, dict) and "recordings" in profile:
            profile["recordings"] = list(recordings)


def _parse_sources(sources: list[str]) -> list[tuple[str, int]]:
    parsed: list[tuple[str, int]] = []
    for item in sources:
        recording, separator, frame = item.partition(":")
        if separator != ":" or not frame.isdigit() or not recording:
            raise FeatureError(f"source {item!r} must be RECORDING:FRAME")
        parsed.append((recording, int(frame)))
    deduped: list[tuple[str, int]] = []
    for pair in parsed:
        if pair not in deduped:
            deduped.append(pair)
    return deduped


def _source_hashes(sources: list[tuple[str, int]]) -> list[dict[str, Any]]:
    rows = []
    for recording, frame in sources:
        path = repo_root() / "out" / "extract" / recording / "rgb" / f"{frame:06d}.png"
        if not path.is_file():
            raise FeatureError(f"source image is missing: {path}")
        rows.append(
            {
                "recording": recording,
                "source_frame": frame,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
    return rows


def _required_int(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise FeatureError(f"source frame {value!r} must be an integer")
    return value


def _timestamp_has_index(path: Path, frame: int) -> bool:
    if not path.is_file():
        return False
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("index") == str(frame):
                return True
    return False


def _dedupe(names: list[str]) -> list[str]:
    ordered: list[str] = []
    for name in names:
        if name not in ordered:
            ordered.append(name)
    return ordered
