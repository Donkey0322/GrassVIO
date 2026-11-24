"""Known closed camera routes for the reliability-loop benchmark.

The legacy exact, near, and open routes stay in ``loop_route``. This module
adds the smooth return and the 30-step square without changing those constants.
"""

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false

from __future__ import annotations

import math

import numpy as np

from channels.calibration import COLOR, DEPTH_SCALE
from channels.geometry import camera_center, camera_pose_world, relative_transform
from channels.rgbd.pose.backprojection import MIN_DEPTH_M, backproject, bilinear_depth
from channels.rgbd.pose.depth_alignment import align_depth_to_color
from channels.rgbd.simulation.loop_route import (
    HEIGHT_M,
    CameraView,
    exact_return_route,
    near_return_route,
    open_route,
    render_unaligned_depth_mm,
)

PRIMARY_STEPS = 120
PRIMARY_RADIUS_M = 0.10
PRIMARY_ROLL_DEG = 1.5
PRIMARY_PITCH_DEG = 1.0
PRIMARY_YAW_DEG = 12.0
SQUARE_SIDE_M = 0.12
SQUARE_STEPS_PER_SIDE = 30


def smooth_progress(index: int, steps: int) -> float:
    """Quintic step on one lap. The derivative is zero at both endpoints."""
    if steps <= 0:
        raise ValueError("a lap needs at least one step")
    if index < 0:
        raise ValueError("frame index must be >= 0")
    lap_index = index % steps
    if index > 0 and lap_index == 0:
        fraction = 1.0
    else:
        fraction = lap_index / steps
    return 10.0 * fraction**3 - 15.0 * fraction**4 + 6.0 * fraction**5


def smooth_closed_views(
    laps: int = 1,
    steps_per_lap: int = PRIMARY_STEPS,
    radius_m: float = PRIMARY_RADIUS_M,
    roll_deg: float = PRIMARY_ROLL_DEG,
    pitch_deg: float = PRIMARY_PITCH_DEG,
    yaw_deg: float = PRIMARY_YAW_DEG,
) -> tuple[CameraView, ...]:
    """Closed circle with changing orientation. Later laps do not reset the index."""
    if laps < 1:
        raise ValueError("laps must be >= 1")
    if radius_m <= 0.0:
        raise ValueError("radius must be positive")
    total = laps * steps_per_lap
    views: list[CameraView] = []
    for index in range(total + 1):
        progress = smooth_progress(index, steps_per_lap)
        theta = 2.0 * math.pi * progress
        center = (
            radius_m * math.sin(theta),
            radius_m * (1.0 - math.cos(theta)),
            HEIGHT_M,
        )
        rpy = (
            roll_deg * math.sin(2.0 * theta),
            pitch_deg * math.sin(theta),
            yaw_deg * math.sin(theta),
        )
        world, rotation = camera_pose_world(center, rpy)
        views.append(CameraView(index, world, rpy, rotation))
    return tuple(views)


def square_control_views(
    side_m: float = SQUARE_SIDE_M,
    steps_per_side: int = SQUARE_STEPS_PER_SIDE,
) -> tuple[CameraView, ...]:
    """Axis-aligned square with fixed camera orientation and exact return.

    Each side has ``steps_per_side`` equal steps. The path direction changes at
    the corners. The camera Euler angles stay zero, so true rotation is zero.
    """
    if side_m <= 0.0 or steps_per_side < 1:
        raise ValueError("square side and step count must be positive")
    corners = (
        (0.0, 0.0),
        (side_m, 0.0),
        (side_m, side_m),
        (0.0, side_m),
        (0.0, 0.0),
    )
    samples: list[tuple[float, float]] = []
    for start, end in zip(corners, corners[1:], strict=False):
        for step in range(steps_per_side):
            fraction = step / steps_per_side
            samples.append(
                (
                    start[0] + (end[0] - start[0]) * fraction,
                    start[1] + (end[1] - start[1]) * fraction,
                )
            )
    samples.append(corners[-1])
    views: list[CameraView] = []
    for index, (x_m, y_m) in enumerate(samples):
        world, rotation = camera_pose_world((x_m, y_m, HEIGHT_M), (0.0, 0.0, 0.0))
        views.append(CameraView(index, world, (0.0, 0.0, 0.0), rotation))
    return tuple(views)


def legacy_control_views(name: str) -> tuple[CameraView, ...]:
    """Exact, near, and open controls. Their constants stay in ``loop_route``."""
    routes = {
        "exact": exact_return_route,
        "near": near_return_route,
        "open": open_route,
    }
    builder = routes.get(name)
    if builder is None:
        known = ", ".join(routes)
        raise ValueError(f"unknown legacy route {name!r}. Known routes: {known}")
    return builder().views


def endpoint_residual(views: tuple[CameraView, ...]) -> tuple[float, float]:
    """Center distance and rotation angle from the first view to the last."""
    start = views[0]
    end = views[-1]
    rotation, _translation = relative_transform(start.center, start.r_wc, end.center, end.r_wc)
    center = camera_center(rotation, _translation)
    angle = _angle_deg(rotation)
    return float(np.linalg.norm(center)), angle


def path_length_m(views: tuple[CameraView, ...]) -> float:
    total = 0.0
    for previous, current in zip(views, views[1:], strict=False):
        total += float(np.linalg.norm(current.center - previous.center))
    return total


def color_plane_error_m(view: CameraView, stride: int = 40) -> float:
    """Median world-Z error after one depth-to-color alignment.

    Raw depth is depth-camera optical-axis millimeters. The check backprojects
    the aligned color-camera depth and transforms it into world coordinates.
    """
    mask = np.ones((COLOR.height, COLOR.width), dtype=bool)
    aligned = align_depth_to_color(render_unaligned_depth_mm(view.center, view.r_wc, mask))
    columns = np.arange(stride // 2, COLOR.width, stride, dtype=np.float64)
    rows = np.arange(stride // 2, COLOR.height, stride, dtype=np.float64)
    grid_x, grid_y = np.meshgrid(columns, rows)
    pixels = np.stack([grid_x.ravel(), grid_y.ravel()], axis=1)
    depth_m = bilinear_depth(aligned * DEPTH_SCALE, pixels)
    valid = np.isfinite(depth_m) & (depth_m > MIN_DEPTH_M)
    if int(np.count_nonzero(valid)) < 10:
        raise ValueError("aligned depth does not cover the color image")
    points = backproject(pixels[valid], depth_m[valid], COLOR.matrix())
    world = (view.r_wc @ points.T).T + np.asarray(view.center, dtype=np.float64).reshape(1, 3)
    return float(np.median(np.abs(world[:, 2])))


def _angle_deg(rotation: np.ndarray) -> float:
    cosine = (float(np.trace(np.asarray(rotation, dtype=np.float64))) - 1.0) / 2.0
    cosine = min(1.0, max(-1.0, cosine))
    return math.degrees(math.acos(cosine))
