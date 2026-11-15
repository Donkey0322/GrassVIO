"""Tracked experiment settings: which recording and frame each synthetic check uses."""

from __future__ import annotations

import csv
from pathlib import Path

from channels.rgbd.method.errors import FeatureError
from extract.repo import repo_root

_REPO = repo_root()
MANIFEST = _REPO / "data" / "experiments" / "sources.csv"
_FIELDS = ("experiment", "recording", "frame", "role")


def source_rows(experiment: str, path: Path = MANIFEST) -> list[tuple[str, int]]:
    """Recording id and frame index for one experiment, in file order."""
    if not path.is_file():
        raise FeatureError(
            f"Experiment manifest not found: {path}. "
            "It lists the recording and frame for each synthetic source."
        )
    rows: list[tuple[str, int]] = []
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
            if not recording or not frame_text:
                raise FeatureError(f"{path}:{line} needs a recording and a frame.")
            try:
                frame = int(frame_text)
            except ValueError as exc:
                raise FeatureError(
                    f"{path}:{line} frame {frame_text!r} is not an integer."
                ) from exc
            if frame < 0:
                raise FeatureError(f"{path}:{line} frame must be >= 0.")
            rows.append((recording, frame))
    if not rows:
        raise FeatureError(f"{path} has no rows for experiment {experiment!r}.")
    return rows
