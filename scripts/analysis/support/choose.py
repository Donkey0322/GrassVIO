"""Choose which labeled recordings an experiment runs."""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TextIO

from channels.rgbd.method.errors import FeatureError


def resolved_output(default: Path, explicit: Path | None, partial: bool) -> Path:
    """A partial selection writes under ``selected/`` unless ``--out`` was given."""
    if explicit is not None:
        return explicit
    if partial:
        return default / "selected"
    return default


def choose_recordings(
    eligible: Sequence[str],
    bags: Sequence[str] | None,
    run_all: bool,
    stdin: TextIO | None = None,
) -> list[str] | None:
    """Return the selected ids, or None when a non-interactive run gave no selection."""
    if run_all and bags:
        raise FeatureError("Use either --all or --bag, not both.")
    if not eligible:
        raise FeatureError("The label table has no eligible recordings.")
    if run_all:
        return list(eligible)
    if bags:
        unknown = [bag for bag in bags if bag not in eligible]
        if unknown:
            raise FeatureError(
                "Not an eligible recording: "
                + ", ".join(unknown)
                + ". Run --list to see the eligible recordings."
            )
        chosen = set(bags)
        return [item for item in eligible if item in chosen]
    stream = sys.stdin if stdin is None else stdin
    if stream.isatty():
        return _menu(eligible, stream)
    return None


def selection_help(command: str) -> str:
    return (
        "No recording selected. This terminal is not interactive, so nothing was started.\n"
        f"  {command} --list\n"
        f"  {command} --bag <recording_id>   (repeat for more than one)\n"
        f"  {command} --all\n"
    )


def _menu(eligible: Sequence[str], stdin: TextIO) -> list[str]:
    print("Eligible recordings:")
    for index, recording in enumerate(eligible, start=1):
        print(f"  {index}. {recording}")
    print("Enter numbers separated by spaces, or 'all':")
    raw = stdin.readline()
    if not raw:
        raise FeatureError("No selection was entered.")
    text = raw.strip().lower()
    if text == "all":
        return list(eligible)
    picked: list[str] = []
    for piece in text.split():
        if not piece.isdigit() or not 1 <= int(piece) <= len(eligible):
            raise FeatureError(
                f"'{piece}' is not a number from 1 to {len(eligible)}. Nothing was started."
            )
        recording = eligible[int(piece) - 1]
        if recording not in picked:
            picked.append(recording)
    if not picked:
        raise FeatureError("No selection was entered. Nothing was started.")
    return picked
