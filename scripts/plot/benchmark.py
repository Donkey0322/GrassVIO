"""Redraw benchmark charts from summary tables a benchmark run already wrote.

Importing this module does not extract a recording, simulate motion, or score a descriptor.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

from channels.rgbd.method.registry import METHOD_COLORS, METHOD_NAMES


def _number(text: str) -> float | None:
    if text == "":
        return None
    value = float(text)
    if value != value:
        return None
    return value


def _svg(
    path: Path,
    title: str,
    groups: list[str],
    values: dict[str, list[float | None]],
) -> None:
    left, top, plot_h = 72, 48, 280
    group_w = 28 * max(1, len(METHOD_NAMES))
    width = left + 24 + group_w * max(1, len(groups))
    height = top + plot_h + 64
    peak = max(
        (item for series in values.values() for item in series if item is not None),
        default=1.0,
    )
    y_max = peak if peak > 0 else 1.0
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
        f'<text x="{left}" y="28" font-family="sans-serif" font-size="16">{title}</text>',
    ]
    for index, group in enumerate(groups):
        origin = left + index * group_w
        parts.append(
            f'<text x="{origin + 8}" y="{top + plot_h + 28}" font-family="sans-serif" '
            f'font-size="12">{group}</text>'
        )
        for method_index, method in enumerate(METHOD_NAMES):
            value = values[method][index]
            if value is None:
                continue
            bar_h = plot_h * value / y_max
            x = origin + 6 + method_index * 22
            y = top + plot_h - bar_h
            color = METHOD_COLORS[method]
            parts.append(
                f'<rect x="{x}" y="{y:.1f}" width="16" height="{bar_h:.1f}" fill="{color}"/>'
            )
    parts.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def _grouped(
    rows: list[dict[str, str]], group_field: str, value_field: str
) -> tuple[list[str], dict[str, list[float | None]]]:
    groups: list[str] = []
    for row in rows:
        label = row[group_field]
        if label not in groups:
            groups.append(label)
    values: dict[str, list[float | None]] = {
        method: [None for _ in groups] for method in METHOD_NAMES
    }
    for row in rows:
        method = row.get("method", "")
        if method not in values:
            continue
        values[method][groups.index(row[group_field])] = _number(row.get(value_field, ""))
    return groups, values


def redraw(source: Path, output: Path) -> list[Path]:
    """Write SVG charts under ``output`` from summary CSV files under ``source``."""
    written: list[Path] = []
    axis = source / "axis" / "axis_summary.csv"
    if axis.is_file():
        with axis.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        field = "mean_precision" if rows and "mean_precision" in rows[0] else "precision"
        label = "axis"
        groups, values = _grouped(
            [
                {**row, "group": f"{row.get(label, '')} {row.get('level', '')}".strip()}
                for row in rows
            ],
            "group",
            field,
        )
        path = output / "precision_by_axis.svg"
        _svg(path, "Correct-match fraction by motion axis", groups, values)
        written.append(path)
    combined = source / "combined" / "recordings_summary.csv"
    if combined.is_file():
        with combined.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        field = "mean_precision" if rows and "mean_precision" in rows[0] else ""
        group = "recording" if rows and "recording" in rows[0] else ""
        if field and group:
            groups, values = _grouped(rows, group, field)
            path = output / "precision_by_recording.svg"
            _svg(path, "Correct-match fraction by recording", groups, values)
            written.append(path)
    if not written:
        raise FileNotFoundError(
            f"{source} has no axis/axis_summary.csv or combined/recordings_summary.csv"
        )
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Redraw benchmark charts from saved summary tables."
    )
    parser.add_argument("--input", type=Path, required=True, help="Benchmark analysis directory")
    parser.add_argument(
        "--out", type=Path, required=True, help="Directory for the redrawn SVG files"
    )
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    source = args.input
    output = args.out
    if not isinstance(source, Path) or not isinstance(output, Path):
        print("error: invalid arguments", file=sys.stderr)
        return 1
    try:
        written = redraw(source, output)
    except (FileNotFoundError, KeyError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    for path in written:
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
