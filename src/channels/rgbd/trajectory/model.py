"""Trajectory and plot records shared by RGB-D odometry and figure redraws."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TrajectoryNode:
    """Camera pose of one frame expressed in the first frame."""

    index: int
    timestamp_ns: int
    source_index: int | None
    rotation: np.ndarray
    translation: np.ndarray
    position: np.ndarray


@dataclass(frozen=True)
class PlotMark:
    """An extra labelled frame on the trajectory plot, drawn as a diamond."""

    index: int
    label: str
    color: str


@dataclass(frozen=True)
class PlotSeries:
    """One polyline in the first camera frame. ``breaks[i]`` skips the segment into point i+1."""

    name: str
    color: str
    positions: np.ndarray
    breaks: tuple[bool, ...] = ()


@dataclass(frozen=True)
class TimeSeries:
    """One orientation-versus-time line. ``breaks[i]`` skips the segment into sample i+1."""

    name: str
    color: str
    times_s: np.ndarray
    values: np.ndarray
    breaks: tuple[bool, ...] = ()
