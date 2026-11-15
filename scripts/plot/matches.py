# Third-party stubs type OpenCV, NumPy, Matplotlib, or SciPy values as Unknown.
# pyright: reportUnknownMemberType=false
"""Draw saved match coordinates on the RGB frames.

Reads a matches CSV. Does not extract, match, estimate a pose, or integrate.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Draw saved matches on the RGB frames. Inliers are marked when present."
    )
    parser.add_argument(
        "--input", type=Path, required=True, help="A matches CSV, or its directory."
    )
    parser.add_argument("--out", type=Path, default=None, help="Directory for the drawings.")
    parser.add_argument("--pair", type=int, default=None, help="Draw only this source frame.")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    table = _find(args.input)
    if table is None:
        print(f"error: no matches CSV in {args.input}", file=sys.stderr)
        return 1
    destination = args.out or table.parent / "figures"
    try:
        written = draw_table(table, destination, args.pair)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if not written:
        print(f"error: {table} has no drawable pairs", file=sys.stderr)
        return 1
    for path in written:
        print(f"wrote {path}")
    return 0


def draw_table(table: Path, destination: Path, pair: int | None) -> list[Path]:
    with table.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    grouped: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        if pair is not None and int(row["source_frame"]) != pair:
            continue
        key = (row.get("method", ""), row["source_frame"], row["target_frame"])
        grouped[key].append(row)
    destination.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for (method, source, target), matches in grouped.items():
        image_a = _image(matches[0]["image_a"])
        image_b = _image(matches[0]["image_b"])
        if image_a is None or image_b is None:
            raise ValueError(f"could not read RGB for frames {source} and {target}")
        drawn = _draw(image_a, image_b, matches)
        name = f"{method + '_' if method else ''}{source}_{target}.png"
        path = destination / name
        if not cv2.imwrite(str(path), drawn):
            raise OSError(f"could not write {path}")
        written.append(path)
    return written


def _find(path: Path) -> Path | None:
    if path.is_file():
        return path
    for name in ("matches.csv",):
        candidate = path / name
        if candidate.is_file():
            return candidate
    found = sorted(path.glob("*_matches.csv"))
    return found[0] if found else None


def _image(text: str) -> np.ndarray | None:
    if not text:
        return None
    raw = cv2.imread(text, cv2.IMREAD_COLOR)
    if raw is None:
        return None
    return np.asarray(raw)


def _draw(image_a: np.ndarray, image_b: np.ndarray, rows: list[dict[str, str]]) -> np.ndarray:
    left = np.asarray(image_a)
    right = np.asarray(image_b)
    if len(left.shape) == 2:
        left = cv2.cvtColor(left, cv2.COLOR_GRAY2BGR)
    if len(right.shape) == 2:
        right = cv2.cvtColor(right, cv2.COLOR_GRAY2BGR)
    canvas = np.hstack([left, right])
    shift = left.shape[1]
    has_inlier = any(row.get("inlier") in {"0", "1"} for row in rows)
    for row in rows:
        x_a = int(round(float(row["x_a"])))
        y_a = int(round(float(row["y_a"])))
        x_b = int(round(float(row["x_b"]))) + shift
        y_b = int(round(float(row["y_b"])))
        inlier = row.get("inlier") == "1"
        color = (40, 180, 60) if inlier else (180, 180, 180)
        if has_inlier and not inlier:
            color = (160, 160, 160)
        cv2.line(canvas, (x_a, y_a), (x_b, y_b), color, 1, cv2.LINE_AA)
        cv2.circle(canvas, (x_a, y_a), 3, color, -1, cv2.LINE_AA)
        cv2.circle(canvas, (x_b, y_b), 3, color, -1, cv2.LINE_AA)
    note = "green: inliers" if has_inlier else "inlier column was empty; every saved match is drawn"
    cv2.putText(canvas, note, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (20, 20, 20), 1, cv2.LINE_AA)
    return canvas


if __name__ == "__main__":
    raise SystemExit(main())
