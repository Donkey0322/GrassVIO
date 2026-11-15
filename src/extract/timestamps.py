"""Pair RGB frames with depth and IMU rows by timestamp, not by file order."""

from __future__ import annotations

import bisect
import csv
import statistics
from collections.abc import Sequence

MAX_DEPTH_GAP_NS = 40_000_000


def nearest_stamp(stamps: Sequence[int], stamp: int, max_gap_ns: int) -> int | None:
    """Index of the closest stamp, or None when every stamp is farther than ``max_gap_ns``."""
    if max_gap_ns < 0:
        raise ValueError("max_gap_ns must be >= 0")
    if not stamps:
        return None
    index = bisect.bisect_left(stamps, stamp)
    choices = [item for item in (index - 1, index) if 0 <= item < len(stamps)]
    best = min(choices, key=lambda item: abs(stamps[item] - stamp))
    if abs(stamps[best] - stamp) > max_gap_ns:
        return None
    return best


from pathlib import Path  # noqa: E402


def load_stamp_table(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def stamp_ns(row: dict[str, str], column: str = "global_timestamp_ns") -> int:
    return int(row[column])


def same_index_gaps_ns(left: Sequence[int], right: Sequence[int]) -> list[int]:
    """Absolute gaps when row ``i`` of each table is treated as the same instant."""
    count = min(len(left), len(right))
    return [abs(left[index] - right[index]) for index in range(count)]


def nearest_gaps_ns(
    queries: Sequence[int],
    candidates: Sequence[int],
    max_gap_ns: int | None = None,
) -> list[int | None]:
    """Gap to the nearest candidate. None when ``max_gap_ns`` rejects every candidate."""
    limit = 10**18 if max_gap_ns is None else max_gap_ns
    gaps: list[int | None] = []
    for query in queries:
        found = nearest_stamp(candidates, query, limit)
        if found is None:
            gaps.append(None)
            continue
        gaps.append(abs(candidates[found] - query))
    return gaps


def depth_pairing_summary(
    rgb_rows: Sequence[dict[str, str]],
    depth_rows: Sequence[dict[str, str]],
    max_gap_ns: int = MAX_DEPTH_GAP_NS,
) -> dict[str, float | int]:
    """Same-index versus nearest-timestamp depth gaps, in milliseconds."""
    rgb = [stamp_ns(row) for row in rgb_rows]
    depth = [stamp_ns(row) for row in depth_rows]
    same = same_index_gaps_ns(rgb, depth)
    nearest = nearest_gaps_ns(rgb, depth, None)
    bounded = nearest_gaps_ns(rgb, depth, max_gap_ns)
    nearest_ms = [gap / 1e6 for gap in nearest if gap is not None]
    return {
        "rgb_frames": len(rgb),
        "depth_frames": len(depth),
        "same_index_pairs": len(same),
        "same_index_median_ms": statistics.median(same) / 1e6 if same else float("nan"),
        "nearest_median_ms": statistics.median(nearest_ms) if nearest_ms else float("nan"),
        "nearest_within_max_gap": sum(gap is not None for gap in bounded),
        "max_gap_ms": max_gap_ns / 1e6,
    }


def depth_row_for_rgb(
    depth_rows: Sequence[dict[str, str]],
    rgb_stamp_ns: int,
    max_gap_ns: int = MAX_DEPTH_GAP_NS,
) -> tuple[dict[str, str], int] | None:
    """Depth row nearest to one RGB timestamp, and the absolute gap in nanoseconds."""
    stamps = [stamp_ns(row) for row in depth_rows]
    found = nearest_stamp(stamps, rgb_stamp_ns, max_gap_ns)
    if found is None:
        return None
    return depth_rows[found], abs(stamps[found] - rgb_stamp_ns)


def imu_rows_by_interval(
    rows: Sequence[dict[str, str]],
) -> dict[tuple[int, int], dict[str, str]]:
    """Index ``imu_motion.csv`` by ``(t0_ns, t1_ns)`` rather than by row number."""
    indexed: dict[tuple[int, int], dict[str, str]] = {}
    for row in rows:
        indexed[(int(row["t0_ns"]), int(row["t1_ns"]))] = row
    return indexed
