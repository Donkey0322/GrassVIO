"""Static-plane routes with known color-camera poses.

Each frame is warped from one source texture and that frame's true pose.
Depth is stored like an extracted Depth_0 image: depth-camera optical-axis
millimeters, unaligned. ``scripts.analysis.rgbd.trajectory.odometry`` and
``scripts.analysis.rgbd.trajectory.revisit_pose`` then align it with
``align_depth_to_color``.

World axes are X right, Y forward, Z up, with the ground at Z=0. The camera
uses OpenCV axes, x right, y down, z forward. A zero angle looks straight
down. Relative pose uses ``P_b = R_ba @ P_a + t_ba``.
"""

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from channels.calibration import COLOR, DEPTH, DEPTH_SCALE, DEPTH_TO_COLOR
from channels.geometry import camera_pose_world, relative_transform
from channels.rgbd.pose.depth_alignment import COLOR_DISTORTION
from channels.rgbd.simulation.files import filename, write_image, write_timestamps
from channels.rgbd.simulation.render import plane_depth_m, warp_coverage_mask, warp_planar

HEIGHT_M = 1.0
SIDE_M = 0.12
STEPS_PER_SIDE = 15
OPEN_DISTANCE_M = 0.40
OPEN_STEPS = 60
NEAR_OFFSET_M = (0.02, 0.0)
NEAR_YAW_DEG = 2.0
TEXTURE_PATH = Path("out/extract/20260926_102608b/rgb/000020.png")

# At 1 m the color footprint is about 1.66 m by 1.25 m. A 0.12 m square keeps
# the far corner near 84% source coverage, and each of 15 steps per side is
# 8 mm. The open route moves 0.40 m along world +X and still leaves roughly
# three quarters of the first view overlapping the last view.
ROUTE_REASON = (
    "At a camera height of 1 m, the color view covers about 1.66 m by 1.25 m of ground. "
    "The square side is 0.12 m, and about 84% of pixels at the far corner still land in the "
    "source texture. Each side has 15 steps of 8 mm. "
    "The open route moves 0.40 m along world +X. The first and last views still overlap, "
    "so a successful registration is separate from returning to the start."
)


@dataclass(frozen=True)
class CameraView:
    """One downward-looking color camera pose on the ground plane."""

    index: int
    center: np.ndarray
    rpy_degrees: tuple[float, float, float]
    r_wc: np.ndarray


@dataclass(frozen=True)
class LoopRoute:
    name: str
    kind: str
    views: tuple[CameraView, ...]

    @property
    def steps(self) -> int:
        return len(self.views) - 1


def exact_return_route() -> LoopRoute:
    """Square of small steps that ends on the initial pose."""
    return _square("exact", (0.0, 0.0), 0.0)


def near_return_route() -> LoopRoute:
    """Same square, ending 2 cm and 2 degrees away from the start."""
    return _square("near", NEAR_OFFSET_M, NEAR_YAW_DEG)


def open_route() -> LoopRoute:
    """Straight move along world +X. The endpoint is not the start."""
    centers = [(OPEN_DISTANCE_M * step / OPEN_STEPS, 0.0) for step in range(OPEN_STEPS + 1)]
    return LoopRoute("open", "open", _views(centers, [0.0] * len(centers)))


def endpoint_pose(route: LoopRoute) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(R_ba, t_ba, camera_center_m)`` from the first view to the last.

    ``camera_center_m`` is the last camera origin in the first camera frame,
    ``R_wc0.T @ (C_last - C_0)``, which equals ``-R_ba.T @ t_ba``.
    """
    start = route.views[0]
    end = route.views[-1]
    rotation, translation = relative_transform(start.center, start.r_wc, end.center, end.r_wc)
    center = start.r_wc.T @ (end.center - start.center)
    return rotation, translation, center


def render_unaligned_depth_mm(
    center: np.ndarray,
    r_wc: np.ndarray,
    valid_color: np.ndarray,
) -> np.ndarray:
    """Depth-camera millimeters. Pixels that miss ``valid_color`` stay 0."""
    depth_center, depth_rotation = _depth_pose(center, r_wc)
    depth_m = plane_depth_m(
        DEPTH.matrix(),
        depth_center,
        depth_rotation,
        (DEPTH.height, DEPTH.width),
    )
    raw = np.zeros((DEPTH.height, DEPTH.width), dtype=np.uint16)
    rows, columns = np.nonzero(np.isfinite(depth_m) & (depth_m > 0.05))
    if len(columns) == 0:
        return raw
    z_depth = depth_m[rows, columns].astype(np.float64)
    color_rows, color_columns, keep = _color_pixels(columns, rows, z_depth)
    mask = np.asarray(valid_color, dtype=bool)
    inside = keep & mask[color_rows, color_columns]
    counts = np.rint(z_depth[inside] / DEPTH_SCALE)
    raw[rows[inside], columns[inside]] = np.clip(counts, 0, 65535).astype(np.uint16)
    return raw


def write_sequence(
    texture: np.ndarray,
    route: LoopRoute,
    dataset: Path,
    truth: Path,
    *,
    texture_source: str,
) -> dict[str, float]:
    """Write a recording directory and a separate truth directory.

    ``dataset`` is what ``scripts.analysis.rgbd.trajectory.odometry`` and
    ``scripts.analysis.rgbd.trajectory.revisit_pose`` read.
    It has RGB, unaligned depth, valid masks, timestamps, and metadata.
    ``truth`` has the poses and is not an estimator input.
    """
    if texture.shape[0] != COLOR.height or texture.shape[1] != COLOR.width:
        raise ValueError(
            f"texture must be {COLOR.width}x{COLOR.height}, "
            f"got {texture.shape[1]}x{texture.shape[0]}"
        )
    rgb = dataset / "rgb"
    depth = dataset / "depth"
    valid = dataset / "valid"
    for path in (rgb, depth, valid):
        path.mkdir(parents=True, exist_ok=True)
    truth.mkdir(parents=True, exist_ok=True)
    reference = route.views[0]
    camera = COLOR.matrix()
    shape = (COLOR.height, COLOR.width)
    coverages: list[float] = []
    pose_rows: list[dict[str, str]] = []
    for view in route.views:
        if _same_pose(view, reference):
            image = texture.copy()
            mask = np.ones(shape, dtype=bool)
            coverage = 1.0
        else:
            image, homography = warp_planar(
                texture,
                camera,
                reference.center,
                reference.r_wc,
                view.center,
                view.r_wc,
            )
            mask = warp_coverage_mask(shape, homography)
            coverage = float(mask.mean())
        coverages.append(coverage)
        name = filename(view.index, 6)
        write_image(rgb / name, image)
        write_image(depth / name, render_unaligned_depth_mm(view.center, view.r_wc, mask))
        write_image(valid / name, np.where(mask, 255, 0).astype(np.uint8))
        pose_rows.append(_pose_row(route, view))
    count = len(route.views)
    write_timestamps(dataset / "rgb_timestamps.csv", count, 6)
    write_timestamps(dataset / "depth_timestamps.csv", count, 6)
    (dataset / "metadata.json").write_text(
        json.dumps(_metadata(texture_source), indent=2) + "\n",
        encoding="utf-8",
    )
    _write_pose_table(truth / "poses.csv", pose_rows)
    rotation, translation, center = endpoint_pose(route)
    endpoint = {
        "scene": "static_plane",
        "route": route.name,
        "kind": route.kind,
        "frames": count,
        "steps": route.steps,
        "distance_m": float(np.linalg.norm(center)),
        "rotation_deg": _rotation_deg(rotation),
        "rotation": rotation.tolist(),
        "translation_m": translation.reshape(3).tolist(),
        "camera_center_m": center.reshape(3).tolist(),
        "pose_direction": "P_b = R_ba @ P_a + t_ba",
        "camera_center_direction": "-R_ba.T @ t_ba",
    }
    (truth / "endpoint.json").write_text(json.dumps(endpoint, indent=2) + "\n", encoding="utf-8")
    (truth / "route.json").write_text(
        json.dumps(_route_document(texture_source, route, coverages), indent=2) + "\n",
        encoding="utf-8",
    )
    return {"min_coverage": min(coverages), "end_coverage": coverages[-1]}


def _square(kind: str, final_xy: tuple[float, float], final_yaw: float) -> LoopRoute:
    corners = (
        (0.0, 0.0),
        (SIDE_M, 0.0),
        (SIDE_M, SIDE_M),
        (0.0, SIDE_M),
        (0.0, 0.0),
    )
    centers: list[tuple[float, float]] = []
    for start, stop in zip(corners[:-1], corners[1:], strict=True):
        for step in range(STEPS_PER_SIDE):
            weight = step / STEPS_PER_SIDE
            centers.append(
                (
                    start[0] + (stop[0] - start[0]) * weight,
                    start[1] + (stop[1] - start[1]) * weight,
                )
            )
    centers.append(final_xy)
    yaws = [0.0] * (len(centers) - 1) + [final_yaw]
    return LoopRoute(kind, kind, _views(centers, yaws))


def _views(centers: list[tuple[float, float]], yaws: list[float]) -> tuple[CameraView, ...]:
    views: list[CameraView] = []
    for index, (xy, yaw) in enumerate(zip(centers, yaws, strict=True)):
        rpy = (0.0, 0.0, yaw)
        center, rotation = camera_pose_world((xy[0], xy[1], HEIGHT_M), rpy)
        views.append(CameraView(index, center, rpy, rotation))
    return tuple(views)


def _depth_pose(center: np.ndarray, r_wc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rotation = DEPTH_TO_COLOR[:3, :3]
    translation = DEPTH_TO_COLOR[:3, 3]
    return center + r_wc @ translation, r_wc @ rotation


def _color_pixels(
    columns: np.ndarray,
    rows: np.ndarray,
    z_depth: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Same depth-to-color projection as ``align_depth_to_color``."""
    points = np.column_stack(
        (
            (columns - DEPTH.cx) / DEPTH.fx * z_depth,
            (rows - DEPTH.cy) / DEPTH.fy * z_depth,
            z_depth,
        )
    )
    color_points = points @ DEPTH_TO_COLOR[:3, :3].T + DEPTH_TO_COLOR[:3, 3]
    z_color = color_points[:, 2]
    keep = z_color > 0.05
    color_points = color_points[keep]
    z_color = z_color[keep]
    x = color_points[:, 0] / z_color
    y = color_points[:, 1] / z_color
    radius2 = x * x + y * y
    k1, k2, p1, p2, k3 = COLOR_DISTORTION
    radial = 1.0 + k1 * radius2 + k2 * radius2 * radius2 + k3 * radius2 * radius2 * radius2
    x = x * radial + 2.0 * p1 * x * y + p2 * (radius2 + 2.0 * x * x)
    y = y * radial + 2.0 * p2 * x * y + p1 * (radius2 + 2.0 * y * y)
    color_columns = np.rint(COLOR.fx * x + COLOR.cx).astype(np.int32)
    color_rows = np.rint(COLOR.fy * y + COLOR.cy).astype(np.int32)
    inside = (
        (color_columns >= 0)
        & (color_columns < COLOR.width)
        & (color_rows >= 0)
        & (color_rows < COLOR.height)
    )
    full_rows = np.zeros(len(columns), dtype=np.int32)
    full_columns = np.zeros(len(columns), dtype=np.int32)
    full_keep = np.zeros(len(columns), dtype=bool)
    chosen = np.flatnonzero(keep)[inside]
    full_rows[chosen] = color_rows[inside]
    full_columns[chosen] = color_columns[inside]
    full_keep[chosen] = True
    return full_rows, full_columns, full_keep


def _same_pose(view: CameraView, reference: CameraView) -> bool:
    return bool(
        np.allclose(view.center, reference.center)
        and np.allclose(view.rpy_degrees, reference.rpy_degrees)
    )


def _pose_row(route: LoopRoute, view: CameraView) -> dict[str, str]:
    start = route.views[0]
    rotation, translation = relative_transform(start.center, start.r_wc, view.center, view.r_wc)
    center = start.r_wc.T @ (view.center - start.center)
    row = {
        "frame": str(view.index),
        "cx_m": f"{view.center[0]:.8f}",
        "cy_m": f"{view.center[1]:.8f}",
        "cz_m": f"{view.center[2]:.8f}",
        "roll_deg": f"{view.rpy_degrees[0]:.8f}",
        "pitch_deg": f"{view.rpy_degrees[1]:.8f}",
        "yaw_deg": f"{view.rpy_degrees[2]:.8f}",
        "center_x_m": f"{center[0]:.8f}",
        "center_y_m": f"{center[1]:.8f}",
        "center_z_m": f"{center[2]:.8f}",
        "tx_m": f"{translation[0]:.8f}",
        "ty_m": f"{translation[1]:.8f}",
        "tz_m": f"{translation[2]:.8f}",
    }
    for r in range(3):
        for c in range(3):
            row[f"r{r}{c}"] = f"{float(rotation[r, c]):.8f}"
    return row


def _write_pose_table(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _metadata(texture_source: str) -> dict[str, object]:
    return {
        "scene": "static_plane",
        "texture": texture_source,
        "note": (
            "Static plane. Depth is unaligned Depth_0 in depth-camera optical-axis millimeters. "
            "depth_units 0.001 means meters per count. The estimator aligns it to the color camera."
        ),
        "streams": {"depth": {"depth_units": "0.001000", "camera": "depth"}},
    }


def _route_document(
    texture_source: str,
    route: LoopRoute,
    coverages: list[float],
) -> dict[str, object]:
    return {
        "scene": "static_plane",
        "route": route.name,
        "kind": route.kind,
        "texture": texture_source,
        "resolution": [COLOR.width, COLOR.height],
        "intrinsics": {
            "camera": "simulate.camera.COLOR",
            "fx": COLOR.fx,
            "fy": COLOR.fy,
            "cx": COLOR.cx,
            "cy": COLOR.cy,
        },
        "height_m": HEIGHT_M,
        "side_m": SIDE_M,
        "open_distance_m": OPEN_DISTANCE_M,
        "near_offset_m": list(NEAR_OFFSET_M),
        "near_yaw_deg": NEAR_YAW_DEG,
        "steps": route.steps,
        "min_coverage": min(coverages),
        "end_coverage": coverages[-1],
        "convention": (
            "World axes: X right, Y forward, Z up, ground Z=0. "
            "The color camera uses OpenCV axes, x right, y down, z forward, and zero angle looks "
            "straight down. P_b = R_ba @ P_a + t_ba, in meters. "
            "The target camera center in source coordinates is -R_ba.T @ t_ba."
        ),
        "reason": ROUTE_REASON,
        "depth": (
            "Stored depth is the depth-camera optical-axis depth in millimeters, unaligned. "
            "Depth outside the valid RGB mask is 0."
        ),
    }


def _rotation_deg(rotation: np.ndarray) -> float:
    cosine = (float(np.trace(rotation)) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))


def load_texture(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"could not read {path}")
    return np.asarray(image)
