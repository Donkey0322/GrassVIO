"""Load two extracted frames, match one feature method, and save a preview."""

# drawMatches, imread, and cvtColor are not fully typed in the OpenCV stubs.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportCallIssue=false, reportArgumentType=false

from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .errors import FeatureError
from .registry import MATCHERS, match_method
from .types import MatchResult


@dataclass(frozen=True)
class Frame:
    index: int
    filename: str
    global_timestamp_ns: int


@dataclass(frozen=True)
class MatchPreview:
    points_a: int
    points_b: int
    match_count: int
    gap_ns: int
    preview: Path


def load_frame(dataset: Path, index: int) -> tuple[Frame, np.ndarray]:
    frame = _frame_record(dataset / "rgb_timestamps.csv", index)
    path = dataset / "rgb" / frame.filename
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FeatureError(f"could not read {path}")
    return frame, image


def preview_matches(dataset: Path, method: str, index_a: int, index_b: int) -> MatchPreview:
    frame_a, image_a = load_frame(dataset, index_a)
    frame_b, image_b = load_frame(dataset, index_b)
    result = match_method(method, _gray(image_a), _gray(image_b))
    stem_a = Path(frame_a.filename).stem
    stem_b = Path(frame_b.filename).stem
    preview = dataset / "features" / f"{method}_{stem_a}_{stem_b}.png"
    preview.parent.mkdir(parents=True, exist_ok=True)
    drawn = _draw(image_a, image_b, result)
    if not cv2.imwrite(str(preview), drawn):
        raise FeatureError(f"could not write {preview}")
    return MatchPreview(
        points_a=len(result["points_a"]),
        points_b=len(result["points_b"]),
        match_count=len(result["matches"]),
        gap_ns=frame_b.global_timestamp_ns - frame_a.global_timestamp_ns,
        preview=preview,
    )


def _frame_record(csv_path: Path, index: int) -> Frame:
    if not csv_path.is_file():
        raise FeatureError(f"timestamp table not found: {csv_path}")
    with csv_path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("index") != str(index):
                continue
            filename = row.get("filename") or ""
            stamp = row.get("global_timestamp_ns") or ""
            if not filename or not stamp:
                raise FeatureError(f"frame {index} in {csv_path} has no filename or global time")
            return Frame(index, filename, int(stamp))
    raise FeatureError(f"frame {index} is not in {csv_path}")


def _gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def _draw(image_a: np.ndarray, image_b: np.ndarray, result: MatchResult) -> np.ndarray:
    points_a = tuple(cv2.KeyPoint(point["x"], point["y"], 1) for point in result["points_a"])
    points_b = tuple(cv2.KeyPoint(point["x"], point["y"], 1) for point in result["points_b"])
    pairs = tuple(cv2.DMatch(pair["index_a"], pair["index_b"], 0) for pair in result["matches"])
    drawn = cv2.drawMatches(image_a, points_a, image_b, points_b, pairs, None)
    if drawn is None:
        raise FeatureError("OpenCV did not draw the match preview")
    return drawn


@dataclass(frozen=True)
class PreviewArgs:
    dataset: Path
    method: str
    index_a: int
    index_b: int


def parse_args(argv: list[str]) -> PreviewArgs:
    parser = argparse.ArgumentParser(
        description="Draw point pairs between two extracted color frames."
    )
    parser.add_argument("dataset", type=Path, help="Extracted dataset directory")
    parser.add_argument(
        "--method",
        default="orb",
        choices=sorted(MATCHERS),
        help="Feature method (default: orb). Register others in src/features/registry.py.",
    )
    parser.add_argument("--a", type=int, required=True, help="Index of the first color frame")
    parser.add_argument("--b", type=int, required=True, help="Index of the second color frame")
    namespace = parser.parse_args(argv)
    dataset = namespace.dataset
    method = namespace.method
    index_a = namespace.a
    index_b = namespace.b
    if (
        not isinstance(dataset, Path)
        or not isinstance(method, str)
        or not isinstance(index_a, int)
        or not isinstance(index_b, int)
    ):
        raise FeatureError("invalid command-line arguments")
    return PreviewArgs(dataset, method, index_a, index_b)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    try:
        preview = preview_matches(args.dataset, args.method, args.index_a, args.index_b)
    except FeatureError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    gap_ms = preview.gap_ns / 1_000_000
    print(f"method: {args.method}")
    print(f"frame {args.index_a}: {preview.points_a} points")
    print(f"frame {args.index_b}: {preview.points_b} points")
    print(f"matches: {preview.match_count}")
    print(f"global time gap: {gap_ms:.3f} ms")
    print(f"preview: {preview.preview}")
    return 0
