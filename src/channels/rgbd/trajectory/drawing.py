# Third-party stubs type OpenCV, NumPy, Matplotlib, or SciPy values as Unknown.
# pyright: reportUnknownMemberType=false
"""SVG trajectory figures. Importing this module does not read a recording or estimate a pose."""

from __future__ import annotations

import html
import math
from collections.abc import Callable, Sequence
from enum import Enum
from pathlib import Path

import numpy as np

from channels.rgbd.trajectory.model import PlotMark, PlotSeries, TimeSeries, TrajectoryNode

_FONT = 'font-family="Helvetica, Arial, sans-serif"'


class SpatialFrame(Enum):
    REFERENCE_CAMERA = (
        ("Reference-camera XZ", 2),
        ("Reference-camera XY", 1),
    )
    GRASSVIO_WORLD = (
        ("GrassVIO world · Top view (XY)", 1),
        ("GrassVIO world · Side view (XZ)", 2),
    )
    SIMULATION_WORLD = (
        ("Simulation world · Top view (XY)", 1),
        ("Simulation world · Side view (XZ)", 2),
    )


def write_trajectory_plot(
    path: Path,
    nodes: Sequence[TrajectoryNode],
    bridged: Sequence[bool],
    title: str,
    marks: Sequence[PlotMark] = (),
    extra: Sequence[PlotSeries] = (),
    *,
    frame: SpatialFrame = SpatialFrame.REFERENCE_CAMERA,
) -> None:
    """Two equal-aspect projections of position data expressed in the supplied frame.

    ``marks`` that name a frame without a pose are listed in the legend only.
    ``extra`` lines share the same axes. An empty extra list draws no second trajectory.
    """
    if len(bridged) != max(0, len(nodes) - 1):
        raise ValueError("bridged flags must match the steps between nodes")
    for series in extra:
        _check_breaks(series.positions, series.breaks, series.name)
    width, height = 1180, 760 if extra else 720
    parts = _svg_header(width, height, title)
    positions = np.vstack([node.position for node in nodes])
    for left, (label, y_axis) in zip((80, 680), frame.value, strict=True):
        _draw_panel(
            parts, positions, bridged, nodes, left, 56, 480, 460, label, 0, y_axis, marks, extra
        )
    _draw_legend(parts, 80, 620, extra)
    if marks:
        _draw_mark_legend(parts, marks, {node.index for node in nodes}, 80, 700 if extra else 655)
    parts.append("</svg>")
    path.write_text("\n".join(parts) + "\n")


def write_series_plot(
    path: Path,
    series: Sequence[PlotSeries],
    title: str,
    *,
    origin: np.ndarray | None = None,
    end: np.ndarray | None = None,
    end_label: str = "",
    frame: SpatialFrame = SpatialFrame.REFERENCE_CAMERA,
) -> None:
    """Project named polylines expressed in the supplied frame, in meters."""
    if not series:
        raise ValueError("a spatial plot needs at least one series")
    for item in series:
        _check_breaks(item.positions, item.breaks, item.name)
    width, height = 1180, 720
    parts = _svg_header(width, height, title)
    for left, (label, y_axis) in zip((80, 680), frame.value, strict=True):
        _draw_series_panel(
            parts, series, left, 56, 480, 460, label, 0, y_axis, origin, end, end_label
        )
    _draw_series_legend(parts, series, 80, 640, origin is not None, end is not None)
    parts.append("</svg>")
    path.write_text("\n".join(parts) + "\n")


def write_orientation_plot(
    path: Path,
    series: Sequence[TimeSeries],
    title: str,
    marks: Sequence[tuple[float, str, str]] = (),
) -> None:
    """Rotation from the shared start, in degrees, against time in seconds."""
    if not series:
        raise ValueError("an orientation plot needs at least one series")
    for item in series:
        _check_breaks(item.values, item.breaks, item.name)
        if len(item.times_s) != len(item.values):
            raise ValueError(f"{item.name} times and values have different lengths")
    width, height = 1100, 640
    parts = _svg_header(width, height, title)
    _draw_time_panel(parts, series, marks, 90, 56, 960, 480)
    _draw_series_legend(parts, series, 90, 590, False, False)
    parts.append("</svg>")
    path.write_text("\n".join(parts) + "\n")


def _svg_header(width: int, height: int, title: str) -> list[str]:
    return [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" xml:lang="en">',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="{width / 2:.1f}" y="32" text-anchor="middle" {_FONT} font-size="18">'
        f"{html.escape(title)}</text>",
    ]


def _check_breaks(values: np.ndarray, breaks: tuple[bool, ...], name: str) -> None:
    if len(values) == 0:
        raise ValueError(f"{name} has no points")
    if breaks and len(breaks) != len(values) - 1:
        raise ValueError(f"{name} breaks must match the segments between points")


def _draw_panel(
    parts: list[str],
    positions: np.ndarray,
    bridged: Sequence[bool],
    nodes: Sequence[TrajectoryNode],
    left: float,
    top: float,
    plot_w: float,
    plot_h: float,
    label: str,
    x_axis: int,
    y_axis: int,
    marks: Sequence[PlotMark] = (),
    extra: Sequence[PlotSeries] = (),
) -> None:
    clouds = [positions[:, x_axis]]
    other = [positions[:, y_axis]]
    for series in extra:
        clouds.append(series.positions[:, x_axis])
        other.append(series.positions[:, y_axis])
    x_low, x_high, y_low, y_high = _equal_aspect(
        np.concatenate(clouds), np.concatenate(other), plot_w, plot_h
    )
    font = _FONT

    def sx(value: float) -> float:
        return left + (value - x_low) / (x_high - x_low) * plot_w

    def sy(value: float) -> float:
        return top + (y_high - value) / (y_high - y_low) * plot_h

    parts.append(
        f'<rect x="{left:.1f}" y="{top:.1f}" width="{plot_w:.1f}" height="{plot_h:.1f}" '
        'fill="#f8fafc" stroke="#cbd5e1"/>'
    )
    for tick in _ticks(x_low, x_high):
        x = sx(tick)
        parts.append(
            f'<line x1="{x:.1f}" y1="{top:.1f}" x2="{x:.1f}" y2="{top + plot_h:.1f}" '
            'stroke="#e2e8f0"/>'
        )
        parts.append(
            f'<text x="{x:.1f}" y="{top + plot_h + 18:.1f}" text-anchor="middle" {font} '
            f'font-size="12" fill="#334155">{_tick_label(tick, x_high - x_low)}</text>'
        )
    for tick in _ticks(y_low, y_high):
        y = sy(tick)
        parts.append(
            f'<line x1="{left:.1f}" y1="{y:.1f}" x2="{left + plot_w:.1f}" y2="{y:.1f}" '
            'stroke="#e2e8f0"/>'
        )
        parts.append(
            f'<text x="{left - 8:.1f}" y="{y + 4:.1f}" text-anchor="end" {font} '
            f'font-size="12" fill="#334155">{_tick_label(tick, y_high - y_low)}</text>'
        )
    names = ("x (m)", "y (m)", "z (m)")
    parts.append(
        f'<text x="{left + plot_w / 2:.1f}" y="{top + plot_h + 40:.1f}" text-anchor="middle" '
        f'{font} font-size="14">{names[x_axis]}</text>'
    )
    parts.append(
        f'<text x="{left - 52:.1f}" y="{top + plot_h / 2:.1f}" text-anchor="middle" {font} '
        f'font-size="14" transform="rotate(-90 {left - 52:.1f} {top + plot_h / 2:.1f})">'
        f"{names[y_axis]}</text>"
    )
    parts.append(
        f'<text x="{left + 12:.1f}" y="{top + 22:.1f}" {font} font-size="14" fill="#0f172a">'
        f"{html.escape(label)}</text>"
    )
    for index, is_bridged in enumerate(bridged):
        x1, y1 = float(positions[index, x_axis]), float(positions[index, y_axis])
        x2, y2 = float(positions[index + 1, x_axis]), float(positions[index + 1, y_axis])
        color = "#d97706" if is_bridged else "#1d4ed8"
        dash = ' stroke-dasharray="7 4"' if is_bridged else ""
        parts.append(
            f'<line x1="{sx(x1):.1f}" y1="{sy(y1):.1f}" x2="{sx(x2):.1f}" y2="{sy(y2):.1f}" '
            f'stroke="{color}" stroke-width="2"{dash}/>'
        )
    for series in extra:
        _append_polyline(
            parts,
            series.positions[:, x_axis],
            series.positions[:, y_axis],
            series.breaks,
            series.color,
            sx,
            sy,
        )
    start_x = float(positions[0, x_axis])
    start_y = float(positions[0, y_axis])
    end_x = float(positions[-1, x_axis])
    end_y = float(positions[-1, y_axis])
    parts.append(
        f'<circle cx="{sx(start_x):.1f}" cy="{sy(start_y):.1f}" r="6" '
        'fill="#15803d" stroke="#ffffff"/>'
    )
    parts.append(
        f'<rect x="{sx(end_x) - 5:.1f}" y="{sy(end_y) - 5:.1f}" width="10" height="10" '
        'fill="#b91c1c" stroke="#ffffff"/>'
    )
    parts.append(
        f'<text x="{sx(end_x) + 8:.1f}" y="{sy(end_y) - 8:.1f}" {font} '
        'font-size="12" fill="#7f1d1d">'
        f"frame {nodes[-1].index}</text>"
    )
    row_of = {node.index: row for row, node in enumerate(nodes)}
    for offset, mark in enumerate(marks):
        row = row_of.get(mark.index)
        if row is None:
            continue
        x = sx(float(positions[row, x_axis]))
        y = sy(float(positions[row, y_axis]))
        parts.append(
            f'<polygon points="{x:.1f},{y - 8:.1f} {x + 8:.1f},{y:.1f} {x:.1f},{y + 8:.1f} '
            f'{x - 8:.1f},{y:.1f}" fill="none" stroke="{mark.color}" stroke-width="2.5"/>'
        )
        parts.append(
            f'<text x="{x + 10:.1f}" y="{y + 16 + 14 * offset:.1f}" {font} '
            f'font-size="12" fill="{mark.color}">{html.escape(mark.label)}</text>'
        )


def _draw_mark_legend(
    parts: list[str],
    marks: Sequence[PlotMark],
    located: set[int],
    left: float,
    top: float,
) -> None:
    font = _FONT
    x = left
    for mark in marks:
        text = mark.label if mark.index in located else f"{mark.label} (not localized)"
        parts.append(
            f'<polygon points="{x + 14:.1f},{top - 7:.1f} {x + 21:.1f},{top:.1f} '
            f'{x + 14:.1f},{top + 7:.1f} {x + 7:.1f},{top:.1f}" fill="none" '
            f'stroke="{mark.color}" stroke-width="2.5"/>'
        )
        parts.append(
            f'<text x="{x + 34:.1f}" y="{top + 4:.1f}" {font} font-size="13">'
            f"{html.escape(text)}</text>"
        )
        x += 34 + 14 * len(text) + 30


def _draw_legend(
    parts: list[str], left: float, top: float, extra: Sequence[PlotSeries] = ()
) -> None:
    font = _FONT
    entries = [
        ("#1d4ed8", "RGB-D VO", False),
        ("#d97706", "Bridged gap", True),
        ("#15803d", "Start", False),
        ("#b91c1c", "Last localized frame", False),
    ]
    x = left
    for color, label, dashed in entries:
        dash = ' stroke-dasharray="7 4"' if dashed else ""
        parts.append(
            f'<line x1="{x:.1f}" y1="{top:.1f}" x2="{x + 28:.1f}" y2="{top:.1f}" '
            f'stroke="{color}" stroke-width="3"{dash}/>'
        )
        parts.append(
            f'<text x="{x + 34:.1f}" y="{top + 4:.1f}" {font} font-size="13">'
            f"{html.escape(label)}</text>"
        )
        x += 180
    x = left
    y = top + 28
    for series in extra:
        parts.append(
            f'<line x1="{x:.1f}" y1="{y:.1f}" x2="{x + 28:.1f}" y2="{y:.1f}" '
            f'stroke="{series.color}" stroke-width="3"/>'
        )
        parts.append(
            f'<text x="{x + 34:.1f}" y="{y + 4:.1f}" {font} font-size="13">'
            f"{html.escape(series.name)}</text>"
        )
        x += 36 + 7 * len(series.name)


def _append_polyline(
    parts: list[str],
    x_values: np.ndarray,
    y_values: np.ndarray,
    breaks: tuple[bool, ...],
    color: str,
    sx: Callable[[float], float],
    sy: Callable[[float], float],
) -> None:
    for index in range(len(x_values) - 1):
        if breaks and breaks[index]:
            continue
        parts.append(
            f'<line x1="{sx(float(x_values[index])):.1f}" y1="{sy(float(y_values[index])):.1f}" '
            f'x2="{sx(float(x_values[index + 1])):.1f}" y2="{sy(float(y_values[index + 1])):.1f}" '
            f'stroke="{color}" stroke-width="2.5"/>'
        )


def _draw_series_panel(
    parts: list[str],
    series: Sequence[PlotSeries],
    left: float,
    top: float,
    plot_w: float,
    plot_h: float,
    label: str,
    x_axis: int,
    y_axis: int,
    origin: np.ndarray | None,
    end: np.ndarray | None,
    end_label: str,
) -> None:
    x_low, x_high, y_low, y_high = _equal_aspect(
        np.concatenate([item.positions[:, x_axis] for item in series]),
        np.concatenate([item.positions[:, y_axis] for item in series]),
        plot_w,
        plot_h,
    )
    sx, sy = _mappers(left, top, plot_w, plot_h, x_low, x_high, y_low, y_high)
    _draw_axes(
        parts,
        left,
        top,
        plot_w,
        plot_h,
        label,
        x_axis,
        y_axis,
        x_low,
        x_high,
        y_low,
        y_high,
        sx,
        sy,
    )
    for item in series:
        _append_polyline(
            parts,
            item.positions[:, x_axis],
            item.positions[:, y_axis],
            item.breaks,
            item.color,
            sx,
            sy,
        )
    if origin is not None:
        parts.append(
            f'<circle cx="{sx(float(origin[x_axis])):.1f}" cy="{sy(float(origin[y_axis])):.1f}" '
            'r="6" fill="#15803d" stroke="#ffffff"/>'
        )
    if end is not None:
        x = sx(float(end[x_axis]))
        y = sy(float(end[y_axis]))
        parts.append(
            f'<rect x="{x - 5:.1f}" y="{y - 5:.1f}" width="10" height="10" '
            'fill="#b91c1c" stroke="#ffffff"/>'
        )
        if end_label:
            parts.append(
                f'<text x="{x + 8:.1f}" y="{y - 8:.1f}" {_FONT} font-size="12" fill="#7f1d1d">'
                f"{html.escape(end_label)}</text>"
            )


def _draw_time_panel(
    parts: list[str],
    series: Sequence[TimeSeries],
    marks: Sequence[tuple[float, str, str]],
    left: float,
    top: float,
    plot_w: float,
    plot_h: float,
) -> None:
    times = np.concatenate([item.times_s for item in series])
    values = np.concatenate([item.values for item in series])
    x_low, x_high, y_low, y_high = _loose_limits(times, values)
    sx, sy = _mappers(left, top, plot_w, plot_h, x_low, x_high, y_low, y_high)
    parts.append(
        f'<rect x="{left:.1f}" y="{top:.1f}" width="{plot_w:.1f}" height="{plot_h:.1f}" '
        'fill="#f8fafc" stroke="#cbd5e1"/>'
    )
    for tick in _ticks(x_low, x_high):
        x = sx(tick)
        parts.append(
            f'<line x1="{x:.1f}" y1="{top:.1f}" x2="{x:.1f}" y2="{top + plot_h:.1f}" '
            'stroke="#e2e8f0"/>'
        )
        parts.append(
            f'<text x="{x:.1f}" y="{top + plot_h + 18:.1f}" text-anchor="middle" {_FONT} '
            f'font-size="12" fill="#334155">{_tick_label(tick, x_high - x_low)}</text>'
        )
    for tick in _ticks(y_low, y_high):
        y = sy(tick)
        parts.append(
            f'<line x1="{left:.1f}" y1="{y:.1f}" x2="{left + plot_w:.1f}" y2="{y:.1f}" '
            'stroke="#e2e8f0"/>'
        )
        parts.append(
            f'<text x="{left - 8:.1f}" y="{y + 4:.1f}" text-anchor="end" {_FONT} '
            f'font-size="12" fill="#334155">{_tick_label(tick, y_high - y_low)}</text>'
        )
    parts.append(
        f'<text x="{left + plot_w / 2:.1f}" y="{top + plot_h + 40:.1f}" text-anchor="middle" '
        f'{_FONT} font-size="14">Time from start (s)</text>'
    )
    parts.append(
        f'<text x="{left - 58:.1f}" y="{top + plot_h / 2:.1f}" text-anchor="middle" {_FONT} '
        f'font-size="14" transform="rotate(-90 {left - 58:.1f} {top + plot_h / 2:.1f})">'
        "Rotation from start (deg)</text>"
    )
    for time_s, mark_label, color in marks:
        x = sx(time_s)
        parts.append(
            f'<line x1="{x:.1f}" y1="{top:.1f}" x2="{x:.1f}" y2="{top + plot_h:.1f}" '
            f'stroke="{color}" stroke-dasharray="4 4"/>'
        )
        parts.append(
            f'<text x="{x + 4:.1f}" y="{top + 16:.1f}" {_FONT} font-size="12" fill="{color}">'
            f"{html.escape(mark_label)}</text>"
        )
    for item in series:
        _append_polyline(parts, item.times_s, item.values, item.breaks, item.color, sx, sy)


def _draw_series_legend(
    parts: list[str],
    series: Sequence[PlotSeries | TimeSeries],
    left: float,
    top: float,
    show_start: bool,
    show_end: bool,
) -> None:
    x = left
    entries: list[tuple[str, str]] = [(item.color, item.name) for item in series]
    if show_start:
        entries.append(("#15803d", "Start"))
    if show_end:
        entries.append(("#b91c1c", "Last frame"))
    for color, label in entries:
        parts.append(
            f'<line x1="{x:.1f}" y1="{top:.1f}" x2="{x + 28:.1f}" y2="{top:.1f}" '
            f'stroke="{color}" stroke-width="3"/>'
        )
        parts.append(
            f'<text x="{x + 34:.1f}" y="{top + 4:.1f}" {_FONT} font-size="13">'
            f"{html.escape(label)}</text>"
        )
        x += 36 + 8 * len(label) + 28


def _mappers(
    left: float,
    top: float,
    plot_w: float,
    plot_h: float,
    x_low: float,
    x_high: float,
    y_low: float,
    y_high: float,
) -> tuple[Callable[[float], float], Callable[[float], float]]:
    def sx(value: float) -> float:
        return left + (value - x_low) / (x_high - x_low) * plot_w

    def sy(value: float) -> float:
        return top + (y_high - value) / (y_high - y_low) * plot_h

    return sx, sy


def _draw_axes(
    parts: list[str],
    left: float,
    top: float,
    plot_w: float,
    plot_h: float,
    label: str,
    x_axis: int,
    y_axis: int,
    x_low: float,
    x_high: float,
    y_low: float,
    y_high: float,
    sx: Callable[[float], float],
    sy: Callable[[float], float],
) -> None:
    parts.append(
        f'<rect x="{left:.1f}" y="{top:.1f}" width="{plot_w:.1f}" height="{plot_h:.1f}" '
        'fill="#f8fafc" stroke="#cbd5e1"/>'
    )
    for tick in _ticks(x_low, x_high):
        x = sx(tick)
        parts.append(
            f'<line x1="{x:.1f}" y1="{top:.1f}" x2="{x:.1f}" y2="{top + plot_h:.1f}" '
            'stroke="#e2e8f0"/>'
        )
        parts.append(
            f'<text x="{x:.1f}" y="{top + plot_h + 18:.1f}" text-anchor="middle" {_FONT} '
            f'font-size="12" fill="#334155">{_tick_label(tick, x_high - x_low)}</text>'
        )
    for tick in _ticks(y_low, y_high):
        y = sy(tick)
        parts.append(
            f'<line x1="{left:.1f}" y1="{y:.1f}" x2="{left + plot_w:.1f}" y2="{y:.1f}" '
            'stroke="#e2e8f0"/>'
        )
        parts.append(
            f'<text x="{left - 8:.1f}" y="{y + 4:.1f}" text-anchor="end" {_FONT} '
            f'font-size="12" fill="#334155">{_tick_label(tick, y_high - y_low)}</text>'
        )
    names = ("x (m)", "y (m)", "z (m)")
    parts.append(
        f'<text x="{left + plot_w / 2:.1f}" y="{top + plot_h + 40:.1f}" text-anchor="middle" '
        f'{_FONT} font-size="14">{names[x_axis]}</text>'
    )
    parts.append(
        f'<text x="{left - 52:.1f}" y="{top + plot_h / 2:.1f}" text-anchor="middle" {_FONT} '
        f'font-size="14" transform="rotate(-90 {left - 52:.1f} {top + plot_h / 2:.1f})">'
        f"{names[y_axis]}</text>"
    )
    parts.append(
        f'<text x="{left + 12:.1f}" y="{top + 22:.1f}" {_FONT} font-size="14" fill="#0f172a">'
        f"{html.escape(label)}</text>"
    )


def _loose_limits(x_values: np.ndarray, y_values: np.ndarray) -> tuple[float, float, float, float]:
    x_low, x_high = _padded(x_values)
    y_low, y_high = _padded(y_values)
    return x_low, x_high, y_low, y_high


def _equal_aspect(
    x_values: np.ndarray,
    y_values: np.ndarray,
    plot_w: float,
    plot_h: float,
) -> tuple[float, float, float, float]:
    x_low, x_high = _padded(x_values)
    y_low, y_high = _padded(y_values)
    data_w = x_high - x_low
    data_h = y_high - y_low
    panel_aspect = plot_w / plot_h
    data_aspect = data_w / data_h
    if data_aspect > panel_aspect:
        extra = data_w / panel_aspect - data_h
        y_low -= extra / 2
        y_high += extra / 2
    else:
        extra = data_h * panel_aspect - data_w
        x_low -= extra / 2
        x_high += extra / 2
    return x_low, x_high, y_low, y_high


def _padded(values: np.ndarray) -> tuple[float, float]:
    low = float(np.min(values))
    high = float(np.max(values))
    if high - low < 1e-6:
        mid = (low + high) / 2
        return mid - 0.5, mid + 0.5
    pad = 0.08 * (high - low)
    return low - pad, high + pad


def _ticks(low: float, high: float) -> list[float]:
    span = high - low
    if span <= 0:
        return [low]
    raw = span / 4
    magnitude = 10 ** math.floor(math.log10(raw))
    step = magnitude
    for factor in (1, 2, 2.5, 5, 10):
        step = factor * magnitude
        if span / step <= 6:
            break
    start = math.ceil(low / step - 1e-9) * step
    ticks: list[float] = []
    value = start
    while value <= high + step * 1e-6:
        if value >= low - step * 1e-6:
            ticks.append(value)
        value += step
    return ticks or [low, high]


def _tick_label(value: float, span: float) -> str:
    if span >= 5:
        return f"{value:.1f}"
    if span >= 0.5:
        return f"{value:.2f}"
    return f"{value:.3f}"
