"""Extract a recording when the experiment has a bag and no frames yet."""

from __future__ import annotations

from pathlib import Path

from extract_bag.cdr import BagError
from extract_bag.main import extract

from .errors import FeatureError


def ensure_extract(recording: str, source_root: Path, data_root: Path) -> Path:
    """Return ``source_root/recording``, extracting ``data_root/recording.db3`` when needed."""
    dataset = source_root / recording
    if (dataset / "rgb_timestamps.csv").is_file():
        return dataset
    bag = data_root / f"{recording}.db3"
    if not bag.is_file():
        raise FeatureError(
            f"No extract at {dataset} and no bag at {bag}. "
            f"Put the recording at data/{recording}.db3 and rerun."
        )
    try:
        extract(bag, dataset, False)
    except BagError as exc:
        raise FeatureError(f"Extracting {bag} failed: {exc}") from exc
    return dataset
