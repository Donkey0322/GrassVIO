"""Score every consecutive color pair in one extracted clip."""

from __future__ import annotations

import csv
import sys
from dataclasses import dataclass
from pathlib import Path

from channels.rgbd.method.consistency import agree_on_shift, median
from channels.rgbd.method.errors import FeatureError
from channels.rgbd.method.registry import match_method
from extract.frames import gray_of, list_frames


@dataclass(frozen=True)
class PairScore:
    index_a: int
    index_b: int
    gap_ns: int
    points_a: int
    points_b: int
    matches: int
    followed: int
    jumped: int
    dx: float
    dy: float


@dataclass(frozen=True)
class SequenceSummary:
    pairs: int
    median_matches: float
    median_followed: float
    median_jumped: float
    median_followed_fraction: float
    median_dx: float
    median_dy: float


def score_sequence(dataset: Path, method: str) -> list[PairScore]:
    """Match each frame to the next one and count pairs that share one shift."""
    frames = list_frames(dataset)
    if len(frames) < 2:
        raise FeatureError(f"{dataset} has fewer than two color frames")
    scores: list[PairScore] = []
    previous = gray_of(dataset, frames[0])
    total = len(frames) - 1
    for index, frame in enumerate(frames[1:], start=1):
        current = gray_of(dataset, frame)
        result = match_method(method, previous, current)
        agreement = agree_on_shift(result["matches"])
        earlier = frames[index - 1]
        scores.append(
            PairScore(
                index_a=earlier.index,
                index_b=frame.index,
                gap_ns=frame.global_timestamp_ns - earlier.global_timestamp_ns,
                points_a=len(result["points_a"]),
                points_b=len(result["points_b"]),
                matches=len(result["matches"]),
                followed=len(agreement.followed),
                jumped=len(agreement.jumped),
                dx=agreement.dx,
                dy=agreement.dy,
            )
        )
        previous = current
        if index == 1 or index == total or index % 25 == 0:
            print(f"scored {index}/{total}", file=sys.stderr)
    return scores


def summarize(scores: list[PairScore]) -> SequenceSummary:
    if not scores:
        return SequenceSummary(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    fractions = [score.followed / score.matches if score.matches else 0.0 for score in scores]
    return SequenceSummary(
        pairs=len(scores),
        median_matches=median([float(score.matches) for score in scores]),
        median_followed=median([float(score.followed) for score in scores]),
        median_jumped=median([float(score.jumped) for score in scores]),
        median_followed_fraction=median(fractions),
        median_dx=median([score.dx for score in scores]),
        median_dy=median([score.dy for score in scores]),
    )


def write_scores(path: Path, method: str, scores: list[PairScore]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "method",
                "index_a",
                "index_b",
                "gap_ms",
                "points_a",
                "points_b",
                "matches",
                "followed",
                "jumped",
                "dx_px",
                "dy_px",
            ]
        )
        for score in scores:
            writer.writerow(
                [
                    method,
                    score.index_a,
                    score.index_b,
                    f"{score.gap_ns / 1_000_000:.3f}",
                    score.points_a,
                    score.points_b,
                    score.matches,
                    score.followed,
                    score.jumped,
                    f"{score.dx:.2f}",
                    f"{score.dy:.2f}",
                ]
            )
