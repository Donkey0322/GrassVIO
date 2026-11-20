"""Draw closed-route reliability figures from saved tables.

This module reads CSV files only. It does not render, match, score, or solve.
"""

# Third-party stubs type Matplotlib values as Unknown.
# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false
# pyright: reportUnknownVariableType=false

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SERIES = (
    ("ground_truth", "Ground truth", "black", "--", "o"),
    ("unfiltered", "RGB-D VO — Unfiltered", "#2563eb", "-", "s"),
    ("filtered", "RGB-D VO — Reliability filtered", "#ea580c", "-", "^"),
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Redraw closed-route reliability figures.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--case", help="Draw one case id.")
    parser.add_argument("--all-cases", action="store_true")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    try:
        cases = _read(args.input / "cases.csv")
        chosen = select_case_ids(cases, args, _selection(args.input))
        if args.case and not chosen:
            raise ValueError(f"case {args.case} is not in cases.csv")
        if args.list:
            for case_id in chosen:
                print(case_id)
            return 0
        destination = args.out or _default_out(args.input)
        written = plot_directory(
            args.input,
            destination,
            chosen,
            _read(args.input / "pairs.csv"),
            _read(args.input / "trajectories.csv"),
            cases,
        )
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    for path in written:
        print(f"wrote {path}")
    return 0


def select_case_ids(
    cases: list[dict[str, str]],
    args: argparse.Namespace,
    selection: dict[str, object] | None = None,
) -> list[str]:
    """Choose the gallery, one explicit case, or every saved case."""
    if args.case:
        return [row["case_id"] for row in cases if row["case_id"] == args.case]
    if args.all_cases:
        return [row["case_id"] for row in cases]
    return [row["case_id"] for row in gallery_cases(cases, selection)]


def gallery_cases(
    cases: list[dict[str, str]],
    selection: dict[str, object] | None = None,
) -> list[dict[str, str]]:
    """Reference, typical, and declared best or worst cases.

    Typical cases follow the median unfiltered position RMSE. Best and worst
    follow the filtered position RMSE and are labeled as post-evaluation choices.
    """
    display = _display_policy(cases, selection)
    pool = [
        row
        for row in cases
        if row["policy_id"] == display and row["route"] in {"primary", "primary_3lap"}
    ]
    if not pool:
        pool = [row for row in cases if row["policy_id"] == display]
    chosen: list[dict[str, str]] = []
    none = [row for row in pool if row["wind"] == "none"]
    if none:
        chosen.append(none[0])
    for prefix in ("local", "coherent"):
        group = [row for row in pool if row["wind"].startswith(prefix)]
        typical = _median_row(group, "unfiltered_position_rmse_m")
        if typical is not None:
            chosen.append(typical)
    finite = [row for row in pool if _optional(row.get("position_rmse_m")) is not None]
    if finite:
        ordered = sorted(finite, key=lambda row: _optional(row["position_rmse_m"]) or 0.0)
        chosen.append(ordered[0])
        if ordered[-1]["case_id"] != ordered[0]["case_id"]:
            chosen.append(ordered[-1])
    unique: dict[str, dict[str, str]] = {}
    for row in chosen:
        unique.setdefault(row["case_id"], row)
    return list(unique.values())


def plot_directory(
    source: Path,
    destination: Path,
    case_ids: list[str],
    pairs: list[dict[str, str]],
    trajectories: list[dict[str, str]],
    cases: list[dict[str, str]],
) -> list[Path]:
    destination.mkdir(parents=True, exist_ok=True)
    by_id = {row["case_id"]: row for row in cases}
    written: list[Path] = []
    index = [
        "# Closed-route reliability figures",
        "",
        "Each comparison has Ground truth, RGB-D VO — Unfiltered, and",
        "RGB-D VO — Reliability filtered. The filtered name in the title is the",
        "policy drawn in that folder. Best and worst folders are chosen after",
        "evaluation by filtered position RMSE. Typical folders use the median",
        "unfiltered position RMSE.",
        "",
    ]
    for case_id in case_ids:
        case_pairs = [row for row in pairs if row["case_id"] == case_id]
        case_frames = [row for row in trajectories if row["case_id"] == case_id]
        if not case_pairs or not case_frames:
            raise ValueError(f"{case_id} is missing pair or trajectory rows")
        folder = destination / "cases" / _readable(by_id.get(case_id, case_pairs[0]))
        folder.mkdir(parents=True, exist_ok=True)
        written.extend(
            _draw_motion(case_pairs, by_id.get(case_id, {}), folder / "motion_comparison")
        )
        written.extend(
            _draw_trajectory(case_frames, by_id.get(case_id, {}), folder / "trajectory_comparison")
        )
        index.append(f"- [{folder.name}](cases/{folder.name}/motion_comparison.png)")
    (destination / "index.md").write_text("\n".join(index) + "\n", encoding="utf-8")
    written.append(destination / "index.md")
    return written


def _draw_motion(rows: list[dict[str, str]], case: dict[str, str], stem: Path) -> list[Path]:
    figure, axes = plt.subplots(1, 2, figsize=(11.4, 4.8))
    for method, label, color, linestyle, marker in SERIES:
        method_rows = sorted(
            (row for row in rows if row["method"] == method),
            key=lambda row: int(row["pair_index"]),
        )
        times = [float(row["time_s"]) for row in method_rows]
        rotation = [_value(row, "rotation_magnitude_deg") for row in method_rows]
        displacement = [_value(row, "displacement_mm") for row in method_rows]
        _plot(axes[0], times, rotation, label, color, linestyle, marker)
        _plot(axes[1], times, displacement, label, color, linestyle, marker)
    axes[0].set_ylabel("rotation magnitude (deg)")
    axes[1].set_ylabel("camera-center displacement (mm)")
    for axis in axes:
        axis.set_xlabel("time (s)")
        axis.set_ylim(bottom=0.0)
        axis.grid(True, alpha=0.3)
        axis.legend(fontsize=8, loc="upper left", bbox_to_anchor=(0.0, 1.18))
    figure.suptitle(_title(rows[0], case), fontsize=10)
    figure.tight_layout()
    return _save(figure, stem)


def _draw_trajectory(rows: list[dict[str, str]], case: dict[str, str], stem: Path) -> list[Path]:
    figure, axes = plt.subplots(1, 2, figsize=(11.4, 5.2))
    for method, label, color, linestyle, marker in SERIES:
        method_rows = sorted(
            (row for row in rows if row["method"] == method),
            key=lambda row: int(row["frame"]),
        )
        xs = [_value(row, "x_m") for row in method_rows]
        ys = [_value(row, "y_m") for row in method_rows]
        zs = [_value(row, "z_m") for row in method_rows]
        _plot(axes[0], xs, ys, label, color, linestyle, marker)
        _plot(axes[1], xs, zs, label, color, linestyle, marker)
        _arrows(axes[0], xs, ys, color)
    axes[0].set_xlabel("camera x (m)")
    axes[0].set_ylabel("camera y (m)")
    axes[0].set_title("x-y in the first camera frame")
    axes[1].set_xlabel("camera x (m)")
    axes[1].set_ylabel("camera z (m)")
    axes[1].set_title("x-z in the first camera frame")
    axes[1].text(
        0.02,
        0.02,
        "World camera height is constant.",
        transform=axes[1].transAxes,
        fontsize=8,
    )
    for axis in axes:
        axis.set_aspect("equal", adjustable="box")
        axis.grid(True, alpha=0.3)
        axis.legend(fontsize=8)
    note = ""
    if case.get("route") == "square":
        note = "\nTrue rotation is zero. Side displacement is piecewise constant."
    figure.suptitle(_title(rows[0], case) + note, fontsize=10)
    figure.tight_layout()
    return _save(figure, stem)


def _plot(
    axis: Any,
    xs: Sequence[float | None],
    ys: Sequence[float | None],
    label: str,
    color: str,
    linestyle: str,
    marker: str,
) -> None:
    plotted_x: list[float] = []
    plotted_y: list[float] = []
    for x_value, y_value in zip(xs, ys, strict=True):
        if x_value is None or y_value is None:
            plotted_x.append(math.nan)
            plotted_y.append(math.nan)
            continue
        plotted_x.append(x_value)
        plotted_y.append(y_value)
    axis.plot(
        plotted_x,
        plotted_y,
        label=label,
        color=color,
        linestyle=linestyle,
        marker=marker,
        markevery=max(1, len(plotted_x) // 8),
        linewidth=1.8,
        markersize=5,
        alpha=0.9,
    )


def _arrows(axis: Any, xs: Sequence[float | None], ys: Sequence[float | None], color: str) -> None:
    finite = [
        (x_value, y_value)
        for x_value, y_value in zip(xs, ys, strict=True)
        if x_value is not None and y_value is not None
    ]
    if len(finite) < 2:
        return
    axis.scatter([finite[0][0]], [finite[0][1]], s=36, facecolors="none", edgecolors=color)
    axis.scatter([finite[-1][0]], [finite[-1][1]], marker="x", s=36, c=color)
    for fraction in (0.25, 0.5, 0.75):
        index = min(len(finite) - 2, int(fraction * (len(finite) - 1)))
        start, end = finite[index], finite[index + 1]
        axis.annotate(
            "",
            xy=end,
            xytext=start,
            arrowprops={"arrowstyle": "->", "color": color, "lw": 1.0},
        )


def _title(row: dict[str, str], case: dict[str, str]) -> str:
    policy = case.get("policy_id", row.get("policy_id", ""))
    if policy.startswith("ranked-"):
        policy = f"retain {float(policy.split('-', 1)[1]):.0%}"
    elif policy.startswith("score-"):
        policy = f"score >= {float(policy.split('-', 1)[1]):.2f}"
    route = case.get("route", row.get("route", ""))
    wind = case.get("wind", row.get("wind", ""))
    bias = case.get("bias_deg", row.get("bias_deg", ""))
    note = ""
    if case.get("selection_status") == "no_supported_filtering_policy":
        note = " | reference, not a recommended policy"
    return f"{_route_name(route)} | {wind} | prior {float(bias):.1f} deg | {policy}{note}"


def _route_name(route: str) -> str:
    names = {
        "primary": "Smooth closed loop",
        "primary_3lap": "Three-lap smooth loop",
        "square": "Square control",
        "exact": "Exact square control",
        "near": "Near return",
        "open": "Open route",
    }
    return names.get(route, route)


def _readable(row: dict[str, str]) -> str:
    bias = float(row.get("bias_deg", "0") or 0.0)
    policy = row.get("policy_id", "policy").replace(".", "p")
    return (
        f"{row.get('recording', 'source')}_{row.get('route', 'route')}_"
        f"{row.get('wind', 'wind')}_b{bias:.1f}_{policy}"
    )


def _display_policy(cases: list[dict[str, str]], selection: dict[str, object] | None) -> str:
    kinds = {row["policy_id"] for row in cases}
    if selection is not None:
        status = str(selection.get("selection_status", ""))
        chosen = str(selection.get("selected_policy_id", ""))
        if status == "selected" and chosen in kinds and chosen != "unfiltered":
            return chosen
        for row in cases:
            row["selection_status"] = status
    if "ranked-0.90" in kinds:
        return "ranked-0.90"
    ranked = sorted(policy for policy in kinds if policy.startswith("ranked-"))
    if ranked:
        return ranked[0]
    return "unfiltered"


def _selection(path: Path) -> dict[str, object] | None:
    file = path / "policy_selection.json"
    if not file.is_file():
        return None
    loaded: object = json.loads(file.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        return None
    return loaded


def _median_row(rows: list[dict[str, str]], column: str) -> dict[str, str] | None:
    usable = [(_optional(row.get(column)), row) for row in rows]
    finite = [(value, row) for value, row in usable if value is not None]
    if not finite:
        return None
    finite.sort(key=lambda item: item[0])
    return finite[len(finite) // 2][1]


def _value(row: dict[str, str], column: str) -> float | None:
    if row.get("success") == "no" or row.get("reached") == "no":
        return None
    return _optional(row.get(column))


def _optional(value: str | None) -> float | None:
    if value is None or value == "":
        return None
    parsed = float(value)
    if not math.isfinite(parsed):
        return None
    return parsed


def _read(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise ValueError(f"missing table {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _save(figure: Any, stem: Path) -> list[Path]:
    png = stem.with_suffix(".png")
    svg = stem.with_suffix(".svg")
    figure.savefig(png, dpi=140)
    figure.savefig(svg)
    plt.close(figure)
    return [png, svg]


def _default_out(source: Path) -> Path:
    from extract.repo import repo_root

    return repo_root() / "out" / "plots" / "reliability_loop" / source.name


if __name__ == "__main__":
    raise SystemExit(main())
