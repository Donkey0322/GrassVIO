# Third-party stubs type OpenCV, NumPy, Matplotlib, or SciPy values as Unknown.
# pyright: reportUnknownMemberType=false
"""Redraw reliability scores from a saved table.

Reads the CSV and, when asked, the RGB frames named by the rows. Does not
extract, match, estimate a pose, score points, or integrate.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Redraw reliability figures from a saved score table."
    )
    parser.add_argument(
        "--input", type=Path, required=True, help="A score CSV or a directory containing one."
    )
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument(
        "--rgb",
        type=Path,
        default=None,
        help="RGB directory. Used only to draw an overlay. Frame files are not recomputed.",
    )
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    table = _find(args.input)
    if table is None:
        print(f"error: no score table in {args.input}", file=sys.stderr)
        return 1
    destination = args.out or table.parent
    written = plot_table(table, destination, args.rgb)
    for path in written:
        print(f"wrote {path}")
    return 0 if written else 1


def plot_table(table: Path, destination: Path, rgb: Path | None) -> list[Path]:
    with table.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        print(f"error: {table} has no rows", file=sys.stderr)
        return []
    destination.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    score_name = _score_column(rows[0])
    if score_name is None:
        print(f"error: {table} has no reliability or score column", file=sys.stderr)
        return []
    figure = destination / "reliability_scores.png"
    _scatter(rows, score_name, figure)
    written.append(figure)
    if rgb is not None and "x" in rows[0] and "y" in rows[0] and "frame" in rows[0]:
        overlay = destination / "reliability_overlay.png"
        if _overlay(rows, score_name, rgb, overlay):
            written.append(overlay)
        else:
            print(f"error: no RGB frame in {rgb} matched the score table", file=sys.stderr)
            return []
    return written


def _find(path: Path) -> Path | None:
    if path.is_file():
        return path
    for name in ("scores.csv", "real_points.csv", "simulation_points.csv"):
        candidate = path / name
        if candidate.is_file():
            return candidate
    return None


def _score_column(row: dict[str, str]) -> str | None:
    for name in ("reliability", "score", "residual_only"):
        if name in row:
            return name
    return None


def _values(rows: list[dict[str, str]], name: str) -> list[float]:
    values: list[float] = []
    for row in rows:
        text = row.get(name, "")
        if text == "":
            continue
        values.append(float(text))
    return values


def _scatter(rows: list[dict[str, str]], score_name: str, path: Path) -> None:
    scores = _values(rows, score_name)
    residual = _values(rows, "residual_px") if "residual_px" in rows[0] else []
    fig, axis = plt.subplots(figsize=(7.2, 4.4))
    if residual and len(residual) == len(scores):
        axis.scatter(residual, scores, s=12, c="#1d4ed8")
        axis.set_xlabel("residual (px)")
    else:
        axis.plot(range(len(scores)), scores, ".", color="#1d4ed8")
        axis.set_xlabel("row")
    axis.set_ylabel(score_name)
    axis.set_title(f"Saved {score_name} values ({len(scores)} rows)")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _overlay(rows: list[dict[str, str]], score_name: str, rgb: Path, path: Path) -> bool:
    import cv2

    frame = rows[0]["frame"]
    image_path = _frame_file(rgb, frame)
    if image_path is None:
        return False
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        return False
    canvas = np.array(image, copy=True)
    for row in rows:
        if row.get("frame") != frame or row.get("x") == "" or row.get("y") == "":
            continue
        score = row.get(score_name, "")
        color = (40, 140, 40) if score and float(score) >= 0.5 else (40, 40, 180)
        center = (int(round(float(row["x"]))), int(round(float(row["y"]))))
        cv2.circle(canvas, center, 4, color, -1, cv2.LINE_AA)
    return bool(cv2.imwrite(str(path), canvas))


def _frame_file(rgb: Path, frame: str) -> Path | None:
    index = int(frame)
    for digits in range(4, 9):
        candidate = rgb / f"{index:0{digits}d}.png"
        if candidate.is_file():
            return candidate
    return None


if __name__ == "__main__":
    raise SystemExit(main())
