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

from .consistency import ShiftAgreement, agree_on_shift
from .errors import FeatureError
from .registry import MATCHERS, match_method
from .types import MatchResult

_REPO = Path(__file__).resolve().parents[2]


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
    agreement: ShiftAgreement
    preview: Path
    followed_preview: Path


def list_frames(dataset: Path) -> list[Frame]:
    """Every color frame, in the order stored in ``rgb_timestamps.csv``."""
    csv_path = dataset / "rgb_timestamps.csv"
    if not csv_path.is_file():
        raise FeatureError(f"timestamp table not found: {csv_path}")
    frames: list[Frame] = []
    with csv_path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            index = row.get("index") or ""
            filename = row.get("filename") or ""
            stamp = row.get("global_timestamp_ns") or ""
            if not index or not filename or not stamp:
                raise FeatureError(f"{csv_path} has a row without index, filename, or global time")
            frames.append(Frame(int(index), filename, int(stamp)))
    if not frames:
        raise FeatureError(f"no frames in {csv_path}")
    return frames


def gray_of(dataset: Path, frame: Frame) -> np.ndarray:
    return read_gray(dataset / "rgb" / frame.filename)


def load_frame(dataset: Path, index: int) -> tuple[Frame, np.ndarray]:
    for frame in list_frames(dataset):
        if frame.index != index:
            continue
        path = dataset / "rgb" / frame.filename
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise FeatureError(f"could not read {path}")
        return frame, image
    raise FeatureError(f"frame {index} is not in {dataset / 'rgb_timestamps.csv'}")


def read_gray(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FeatureError(f"could not read {path}")
    return image


def as_gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def default_output(dataset: Path) -> Path:
    return _REPO / "out" / "feature" / "match" / dataset.resolve().name


def preview_matches(
    dataset: Path, method: str, index_a: int, index_b: int, output: Path | None = None
) -> MatchPreview:
    frame_a, image_a = load_frame(dataset, index_a)
    frame_b, image_b = load_frame(dataset, index_b)
    result = match_method(method, as_gray(image_a), as_gray(image_b))
    stem_a = Path(frame_a.filename).stem
    stem_b = Path(frame_b.filename).stem
    folder = output if output is not None else default_output(dataset)
    preview = folder / f"{method}_{stem_a}_{stem_b}.png"
    followed_preview = folder / f"{method}_{stem_a}_{stem_b}_followed.png"
    preview.parent.mkdir(parents=True, exist_ok=True)
    agreement = agree_on_shift(result["matches"])
    followed = {
        "points_a": result["points_a"],
        "points_b": result["points_b"],
        "matches": list(agreement.followed),
    }
    if not cv2.imwrite(str(preview), _draw(image_a, image_b, result)):
        raise FeatureError(f"could not write {preview}")
    if not cv2.imwrite(str(followed_preview), _draw(image_a, image_b, followed)):
        raise FeatureError(f"could not write {followed_preview}")
    return MatchPreview(
        points_a=len(result["points_a"]),
        points_b=len(result["points_b"]),
        match_count=len(result["matches"]),
        gap_ns=frame_b.global_timestamp_ns - frame_a.global_timestamp_ns,
        agreement=agreement,
        preview=preview,
        followed_preview=followed_preview,
    )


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
    index_a: int | None
    index_b: int | None
    sequence: bool
    output: Path | None


def parse_args(argv: list[str]) -> PreviewArgs:
    parser = argparse.ArgumentParser(
        description="Draw point pairs between two extracted color frames."
    )
    parser.add_argument(
        "dataset", type=Path, help="Extracted recording directory, e.g. out/source/<bag>"
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Folder for previews and tables (default: out/feature/match/<dataset name>)",
    )
    parser.add_argument(
        "--method",
        default="orb",
        choices=sorted(MATCHERS),
        help="Feature method (default: orb). Register others in src/features/registry.py.",
    )
    parser.add_argument("--a", type=int, help="Index of the first color frame")
    parser.add_argument("--b", type=int, help="Index of the second color frame")
    parser.add_argument(
        "--sequence",
        action="store_true",
        help="Score every consecutive pair and write a table. Does not draw each pair.",
    )
    namespace = parser.parse_args(argv)
    dataset = namespace.dataset
    method = namespace.method
    index_a = namespace.a
    index_b = namespace.b
    sequence = namespace.sequence
    output = namespace.output
    if (
        not isinstance(dataset, Path)
        or not isinstance(method, str)
        or not isinstance(sequence, bool)
        or (output is not None and not isinstance(output, Path))
        or (index_a is not None and not isinstance(index_a, int))
        or (index_b is not None and not isinstance(index_b, int))
    ):
        raise FeatureError("invalid command-line arguments")
    if not sequence and (index_a is None or index_b is None):
        raise FeatureError("pass --a and --b, or pass --sequence")
    return PreviewArgs(dataset, method, index_a, index_b, sequence, output)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    if args.sequence:
        return _report_sequence(args)
    if args.index_a is None or args.index_b is None:
        print("error: pass --a and --b, or pass --sequence", file=sys.stderr)
        return 1
    try:
        preview = preview_matches(
            args.dataset, args.method, args.index_a, args.index_b, args.output
        )
    except FeatureError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    gap_ms = preview.gap_ns / 1_000_000
    agreement = preview.agreement
    print(f"method: {args.method}")
    print(f"frame {args.index_a}: {preview.points_a} points")
    print(f"frame {args.index_b}: {preview.points_b} points")
    print(f"matches: {preview.match_count}")
    print(
        f"followed the shift: {len(agreement.followed)}"
        f"  (dx={agreement.dx:.2f} px, dy={agreement.dy:.2f} px,"
        f" tolerance={agreement.tolerance_px:.0f} px)"
    )
    print(f"jumped: {len(agreement.jumped)}")
    print(f"global time gap: {gap_ms:.3f} ms")
    print(f"preview: {preview.preview}")
    print(f"followed preview: {preview.followed_preview}")
    return 0


def _report_sequence(args: PreviewArgs) -> int:
    from .sequence import score_sequence, summarize, write_scores

    try:
        scores = score_sequence(args.dataset, args.method)
        folder = args.output if args.output is not None else default_output(args.dataset)
        table = folder / f"{args.method}_shift.csv"
        write_scores(table, args.method, scores)
    except FeatureError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    summary = summarize(scores)
    print(f"method: {args.method}")
    print(f"consecutive pairs: {summary.pairs}")
    print(f"median matches: {summary.median_matches:.0f}")
    print(f"median followed: {summary.median_followed:.0f}")
    print(f"median jumped: {summary.median_jumped:.0f}")
    print(f"median followed fraction: {summary.median_followed_fraction:.3f}")
    print(f"median shift: dx={summary.median_dx:.2f} px, dy={summary.median_dy:.2f} px")
    print(f"table: {table}")
    return 0
