"""Tracked experiment settings: which recording and frame each synthetic check uses."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from channels.rgbd.method.errors import FeatureError
from extract.repo import repo_root

_REPO = repo_root()
MANIFEST = _REPO / "data" / "experiments" / "sources.csv"
_FIELDS = ("experiment", "recording", "frame", "role")


@dataclass(frozen=True)
class SourceAssignment:
    """One manifest row. The manifest, not a second list, decides membership."""

    experiment: str
    recording: str
    frame: int
    role: str
    line: int


def source_assignments(experiment: str, path: Path = MANIFEST) -> tuple[SourceAssignment, ...]:
    """Manifest rows for one experiment, with roles and duplicate checks."""
    if not path.is_file():
        raise FeatureError(
            f"Experiment manifest not found: {path}. "
            "It lists the recording and frame for each synthetic source."
        )
    rows: list[SourceAssignment] = []
    seen: dict[tuple[str, int], SourceAssignment] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        missing = [name for name in _FIELDS if name not in (reader.fieldnames or [])]
        if missing:
            raise FeatureError(f"{path} is missing columns: {', '.join(missing)}")
        for line, row in enumerate(reader, start=2):
            if row.get("experiment") != experiment:
                continue
            recording = (row.get("recording") or "").strip()
            frame_text = (row.get("frame") or "").strip()
            role = (row.get("role") or "").strip()
            if not recording or not frame_text or not role:
                raise FeatureError(f"{path}:{line} needs a recording, frame, and role.")
            try:
                frame = int(frame_text)
            except ValueError as exc:
                raise FeatureError(
                    f"{path}:{line} frame {frame_text!r} is not an integer."
                ) from exc
            if frame < 0:
                raise FeatureError(f"{path}:{line} frame must be >= 0.")
            assignment = SourceAssignment(experiment, recording, frame, role, line)
            key = (recording, frame)
            previous = seen.get(key)
            if previous is not None and previous.role != role:
                raise FeatureError(
                    f"{path}:{line} conflicts with line {previous.line} "
                    f"for {recording} frame {frame}"
                )
            if previous is not None:
                raise FeatureError(f"{path}:{line} repeats {recording} frame {frame}")
            seen[key] = assignment
            rows.append(assignment)
    if not rows:
        raise FeatureError(f"{path} has no rows for experiment {experiment!r}.")
    development = {row.recording for row in rows if row.role == "development"}
    confirmation = {row.recording for row in rows if row.role == "confirmation"}
    overlap = sorted(development & confirmation)
    if overlap:
        raise FeatureError(f"{path} uses {', '.join(overlap)} as both development and confirmation")
    return tuple(rows)


def source_rows(experiment: str, path: Path = MANIFEST) -> list[tuple[str, int]]:
    """Recording id and frame index for one experiment, in file order."""
    return [(row.recording, row.frame) for row in source_assignments(experiment, path)]
