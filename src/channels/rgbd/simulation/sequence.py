"""Render and reload a known open camera sequence with simulated wind.

``gentle_arc`` is an open path. Its pose is not a constant per-frame
increment, so it is built here instead of being added to ``MOTION_PROFILES``.
The four existing profiles keep their original meanings.
"""

# OpenCV and NumPy stubs leave image arrays partially unknown.
# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false, reportUnknownVariableType=false

from __future__ import annotations

import hashlib
import json
import math
import shutil
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from channels.calibration import COLOR, DEPTH_SCALE
from channels.geometry import camera_pose_world, format_float64, relative_transform
from channels.rgbd.method.errors import FeatureError
from channels.rgbd.simulation.files import (
    FRAME_INTERVAL_NS,
    filename,
    write_image,
    write_timestamps,
)
from channels.rgbd.simulation.loop_route import CameraView, render_unaligned_depth_mm
from channels.rgbd.simulation.wind_motion import (
    BORDER_PX,
    MOTION_PROFILES,
    PERIOD_FRAMES,
    WIND_PROFILES,
    WindField,
    realize_field,
    render_view,
    sequence_views,
    view_homography,
)

GENERATOR_VERSION = "reliability-trajectory-sequence-1"
LOOP_GENERATOR_VERSION = "reliability-loop-sequence-1"


@dataclass(frozen=True)
class ArcSpec:
    """Open horizontal arc. ``arc_deg`` is the total turn, not a per-frame step."""

    radius_m: float = 0.25
    arc_deg: float = 45.0
    yaw_deg: float = 8.0

    def __post_init__(self) -> None:
        if self.radius_m <= 0.0 or self.arc_deg <= 0.0 or self.yaw_deg < 0.0:
            raise FeatureError("gentle_arc radius and arc must be positive")


def gentle_arc_views(count: int, arc: ArcSpec | None = None) -> tuple[CameraView, ...]:
    """Open arc from the texture camera. The last frame is not the first frame."""
    if count < 2:
        raise FeatureError("a sequence needs at least two frames")
    spec = ArcSpec() if arc is None else arc
    views: list[CameraView] = []
    for index in range(count):
        progress = index / (count - 1)
        theta = progress * math.radians(spec.arc_deg)
        center = (
            spec.radius_m * math.sin(theta),
            spec.radius_m * (1.0 - math.cos(theta)),
            1.0,
        )
        world_center, rotation = camera_pose_world(center, (0.0, 0.0, spec.yaw_deg * progress))
        views.append(
            CameraView(
                index=index,
                center=world_center,
                rpy_degrees=(0.0, 0.0, spec.yaw_deg * progress),
                r_wc=rotation,
            )
        )
    return tuple(views)


def profile_views(
    name: str,
    count: int,
    arc: ArcSpec | None = None,
) -> tuple[CameraView, ...]:
    """Dispatch a named motion without changing the constant-increment profiles."""
    if name == "gentle_arc":
        return gentle_arc_views(count, arc)
    profile = MOTION_PROFILES.get(name)
    if profile is None:
        known = ", ".join([*MOTION_PROFILES, "gentle_arc"])
        raise FeatureError(f"unknown motion profile {name!r}. Known profiles: {known}")
    try:
        return sequence_views(profile, count)
    except ValueError as exc:
        raise FeatureError(str(exc)) from exc


def sequence_id(
    recording: str,
    frame: int,
    motion: str,
    wind: str,
    simulation_seed: int,
    frames: int,
) -> str:
    return f"{recording}_f{frame:06d}_{motion}_{wind}_s{simulation_seed}_n{frames}"


@dataclass(frozen=True)
class RenderedSequence:
    path: Path
    views: tuple[CameraView, ...]
    field: WindField
    homographies: tuple[np.ndarray, ...]
    minimum_valid_fraction: float
    input_hash: str


def render_sequence(
    *,
    texture_bgr: np.ndarray,
    recording: str,
    source_frame: int,
    motion: str,
    wind: str,
    simulation_seed: int,
    frames: int,
    destination: Path,
    arc: ArcSpec | None = None,
    border_px: int = BORDER_PX,
    minimum_valid_fraction: float = 0.60,
    interval_ns: int = FRAME_INTERVAL_NS,
    texture_hash: str,
    force: bool = False,
) -> RenderedSequence:
    """Write one open sequence. Coverage below the floor is an error."""
    if interval_ns != FRAME_INTERVAL_NS:
        raise FeatureError(
            f"frame interval {interval_ns} does not match the writer interval {FRAME_INTERVAL_NS}"
        )
    wind_profile = WIND_PROFILES.get(wind)
    if wind_profile is None:
        known = ", ".join(WIND_PROFILES)
        raise FeatureError(f"unknown wind profile {wind!r}. Known profiles: {known}")
    views = profile_views(motion, frames, arc)
    field = realize_field(wind_profile, simulation_seed, (COLOR.height, COLOR.width))
    identity = _input_identity(
        texture_hash=texture_hash,
        recording=recording,
        source_frame=source_frame,
        motion=motion,
        wind=wind,
        simulation_seed=simulation_seed,
        frames=frames,
        arc=arc,
        border_px=border_px,
        interval_ns=interval_ns,
    )
    marker = destination / "input.json"
    if marker.is_file() and not force:
        saved = json.loads(marker.read_text(encoding="utf-8"))
        if (
            saved.get("input_hash") == identity
            and saved.get("generator_version") == GENERATOR_VERSION
        ):
            loaded = load_sequence(destination)
            _require_coverage(loaded.minimum_valid_fraction, minimum_valid_fraction, destination)
            return loaded
        raise FeatureError(f"refusing to replace a different sequence at {destination}")
    if destination.exists() and any(destination.iterdir()) and not force:
        raise FeatureError(f"refusing to replace a different sequence at {destination}")
    if destination.exists():
        shutil.rmtree(destination)
    destination.mkdir(parents=True)
    try:
        coverage, homographies = _write_frames(texture_bgr, views, field, destination, border_px)
        _write_truth(views, field, destination, coverage, homographies)
        minimum = min(coverage) if coverage else 0.0
        _require_coverage(minimum, minimum_valid_fraction, destination)
        _write_json(
            marker,
            {
                "schema_version": 1,
                "generator_version": GENERATOR_VERSION,
                "input_hash": identity,
                "recording": recording,
                "source_frame": source_frame,
                "motion": motion,
                "wind": wind,
                "simulation_seed": simulation_seed,
                "frames": frames,
                "border_px": border_px,
                "interval_ns": interval_ns,
                "minimum_valid_fraction": minimum,
                "texture_hash": texture_hash,
            },
        )
    except Exception:
        shutil.rmtree(destination, ignore_errors=True)
        raise
    return RenderedSequence(destination, views, field, tuple(homographies), minimum, identity)


def render_known_sequence(
    *,
    texture_bgr: np.ndarray,
    recording: str,
    source_frame: int,
    route_name: str,
    views: tuple[CameraView, ...],
    field: WindField,
    destination: Path,
    texture_hash: str,
    border_px: int = BORDER_PX,
    minimum_valid_fraction: float = 0.60,
    interval_ns: int = FRAME_INTERVAL_NS,
    force: bool = False,
) -> RenderedSequence:
    """Render an explicit route. Coverage below the floor deletes the directory."""
    if len(views) < 2:
        raise FeatureError("a route needs at least two frames")
    if interval_ns != FRAME_INTERVAL_NS:
        raise FeatureError(
            f"frame interval {interval_ns} does not match the writer interval {FRAME_INTERVAL_NS}"
        )
    identity = _known_identity(
        texture_hash=texture_hash,
        recording=recording,
        source_frame=source_frame,
        route_name=route_name,
        views=views,
        field=field,
        border_px=border_px,
        interval_ns=interval_ns,
    )
    marker = destination / "input.json"
    if marker.is_file() and not force:
        saved = json.loads(marker.read_text(encoding="utf-8"))
        if (
            saved.get("input_hash") == identity
            and saved.get("generator_version") == LOOP_GENERATOR_VERSION
        ):
            loaded = load_known_sequence(destination)
            _require_coverage(loaded.minimum_valid_fraction, minimum_valid_fraction, destination)
            return loaded
        raise FeatureError(f"refusing to replace a different sequence at {destination}")
    if destination.exists() and any(destination.iterdir()) and not force:
        raise FeatureError(f"refusing to replace a different sequence at {destination}")
    if destination.exists():
        shutil.rmtree(destination)
    destination.mkdir(parents=True)
    try:
        coverage, homographies = _write_frames(texture_bgr, views, field, destination, border_px)
        _write_truth(views, field, destination, coverage, homographies)
        minimum = min(coverage) if coverage else 0.0
        _require_coverage(minimum, minimum_valid_fraction, destination)
        _write_json(
            marker,
            {
                "schema_version": 1,
                "generator_version": LOOP_GENERATOR_VERSION,
                "input_hash": identity,
                "recording": recording,
                "source_frame": source_frame,
                "route": route_name,
                "frames": len(views),
                "border_px": border_px,
                "interval_ns": interval_ns,
                "minimum_valid_fraction": minimum,
                "texture_hash": texture_hash,
            },
        )
    except Exception:
        shutil.rmtree(destination, ignore_errors=True)
        raise
    return RenderedSequence(destination, views, field, tuple(homographies), minimum, identity)


def load_known_sequence(path: Path) -> RenderedSequence:
    """Reload a sequence written by ``render_known_sequence``."""
    document = json.loads((path / "input.json").read_text(encoding="utf-8"))
    if document.get("generator_version") != LOOP_GENERATOR_VERSION:
        raise FeatureError(f"unsupported closed-route sequence at {path}")
    views = load_views(path / "truth" / "poses.csv")
    field = load_field(path / "truth" / "field.json")
    homographies = load_homographies(path / "truth" / "homographies.npz", len(views))
    coverage = [float(row["valid_fraction"]) for row in _rows(path / "truth" / "coverage.csv")]
    minimum = min(coverage) if coverage else 0.0
    return RenderedSequence(path, views, field, homographies, minimum, str(document["input_hash"]))


def load_sequence(path: Path) -> RenderedSequence:
    """Reload poses, homographies, and the wind field written by ``render_sequence``."""
    document = json.loads((path / "input.json").read_text(encoding="utf-8"))
    if document.get("generator_version") != GENERATOR_VERSION:
        raise FeatureError(f"unsupported sequence at {path}")
    views = load_views(path / "truth" / "poses.csv")
    field = load_field(path / "truth" / "field.json")
    homographies = load_homographies(path / "truth" / "homographies.npz", len(views))
    coverage = [float(row["valid_fraction"]) for row in _rows(path / "truth" / "coverage.csv")]
    minimum = min(coverage) if coverage else 0.0
    return RenderedSequence(path, views, field, homographies, minimum, str(document["input_hash"]))


def load_views(path: Path) -> tuple[CameraView, ...]:
    views: list[CameraView] = []
    for row in _rows(path):
        center = (
            float(row["x_m"]),
            float(row["y_m"]),
            float(row["z_m"]),
        )
        rpy = (float(row["roll_deg"]), float(row["pitch_deg"]), float(row["yaw_deg"]))
        world_center, rotation = camera_pose_world(center, rpy)
        views.append(
            CameraView(index=int(row["frame"]), center=world_center, rpy_degrees=rpy, r_wc=rotation)
        )
    return tuple(views)


def load_field(path: Path) -> WindField:
    document = json.loads(path.read_text(encoding="utf-8"))
    return WindField(
        str(document["profile"]),
        float(document["amplitude_px"]),
        float(document["wavelength_px"]),
        float(document["area_fraction"]),
        bool(document["coherent"]),
        (float(document["center_x"]), float(document["center_y"])),
        float(document["direction_rad"]),
        float(document["phase"]),
        float(document["radius_px"]),
        period_frames=int(document["period_frames"]),
        interior_radius_px=float(document["interior_radius_px"]),
        period_s=None if document.get("period_s") is None else float(str(document["period_s"])),
        temporal_phase=float(str(document.get("temporal_phase", 0.0))),
        frame_interval_ns=int(str(document.get("frame_interval_ns", FRAME_INTERVAL_NS))),
    )


def load_homographies(path: Path, count: int) -> tuple[np.ndarray, ...]:
    with np.load(path) as archive:
        matrices = [
            np.asarray(archive[f"h_{index:06d}"], dtype=np.float64).reshape(3, 3)
            for index in range(count)
        ]
    return tuple(matrices)


def texture_hash(image: np.ndarray) -> str:
    array = np.asarray(image)
    payload = f"{array.shape}:{array.dtype}:".encode() + array.tobytes()
    return hashlib.sha256(payload).hexdigest()


def read_color(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FeatureError(f"unreadable image {path}")
    return image


def _write_frames(
    texture_bgr: np.ndarray,
    views: tuple[CameraView, ...],
    field: WindField,
    destination: Path,
    border_px: int,
) -> tuple[list[float], list[np.ndarray]]:
    rgb = destination / "dataset" / "rgb"
    depth = destination / "dataset" / "depth"
    valid = destination / "dataset" / "valid"
    for folder in (rgb, depth, valid, destination / "truth"):
        folder.mkdir(parents=True, exist_ok=True)
    reference = views[0]
    camera = COLOR.matrix()
    homographies: list[np.ndarray] = []
    coverage: list[float] = []
    for view in views:
        rendered = render_view(texture_bgr, reference, view, field, border_px=border_px)
        name = filename(view.index, 6)
        write_image(rgb / name, rendered.image)
        raw = render_unaligned_depth_mm(view.center, view.r_wc, rendered.visible)
        write_image(depth / name, raw)
        write_image(valid / name, rendered.visible.astype(np.uint8) * 255)
        homographies.append(np.asarray(view_homography(reference, view, camera), dtype=np.float64))
        coverage.append(float(np.mean(rendered.visible)))
    write_timestamps(destination / "dataset" / "timestamps.csv", len(views), 6)
    _write_json(
        destination / "dataset" / "metadata.json",
        {
            "depth_units": DEPTH_SCALE,
            "depth_camera": "depth",
            "color_width": COLOR.width,
            "color_height": COLOR.height,
            "interval_ns": FRAME_INTERVAL_NS,
            "note": "Depth is unaligned depth-camera millimeters. Align it once before PnP.",
        },
    )
    return coverage, homographies


def _write_truth(
    views: tuple[CameraView, ...],
    field: WindField,
    destination: Path,
    coverage: list[float],
    homographies: list[np.ndarray],
) -> None:
    truth = destination / "truth"
    truth.mkdir(parents=True, exist_ok=True)
    pose_lines = ["frame,x_m,y_m,z_m,roll_deg,pitch_deg,yaw_deg"]
    relative_lines = ["frame_a,frame_b,r00,r01,r02,r10,r11,r12,r20,r21,r22,tx_m,ty_m,tz_m"]
    origin = views[0]
    for view in views:
        x_m, y_m, z_m = (
            format_float64(float(value)) for value in np.asarray(view.center).reshape(3)
        )
        roll, pitch, yaw = (format_float64(float(value)) for value in view.rpy_degrees)
        pose_lines.append(f"{view.index},{x_m},{y_m},{z_m},{roll},{pitch},{yaw}")
        rotation, translation = relative_transform(
            origin.center, origin.r_wc, view.center, view.r_wc
        )
        relative_lines.append(f"0,{view.index}," + ",".join(_matrix_values(rotation, translation)))
    for previous, view in zip(views, views[1:], strict=False):
        rotation, translation = relative_transform(
            previous.center, previous.r_wc, view.center, view.r_wc
        )
        relative_lines.append(
            f"{previous.index},{view.index}," + ",".join(_matrix_values(rotation, translation))
        )
    (truth / "poses.csv").write_text("\n".join(pose_lines) + "\n", encoding="utf-8")
    (truth / "relative_poses.csv").write_text("\n".join(relative_lines) + "\n", encoding="utf-8")
    coverage_lines = ["frame,valid_fraction"]
    coverage_lines.extend(
        f"{index},{format_float64(value)}" for index, value in enumerate(coverage)
    )
    (truth / "coverage.csv").write_text("\n".join(coverage_lines) + "\n", encoding="utf-8")
    _write_json(
        truth / "field.json",
        {
            "profile": field.profile,
            "amplitude_px": field.amplitude_px,
            "wavelength_px": field.wavelength_px,
            "area_fraction": field.area_fraction,
            "coherent": field.coherent,
            "center_x": field.center_xy[0],
            "center_y": field.center_xy[1],
            "direction_rad": field.direction_rad,
            "phase": field.phase,
            "radius_px": field.radius_px,
            "interior_radius_px": field.interior_radius_px,
            "period_frames": field.period_frames or PERIOD_FRAMES,
            "period_s": field.period_s,
            "temporal_phase": field.temporal_phase,
            "frame_interval_ns": field.frame_interval_ns,
            "timed_field": field.period_s is not None,
        },
    )
    _save_arrays(
        truth / "homographies.npz",
        {f"h_{index:06d}": matrix for index, matrix in enumerate(homographies)},
    )


def _require_coverage(minimum: float, floor: float, path: Path) -> None:
    if minimum < floor:
        raise FeatureError(f"valid coverage {minimum:.4f} is below {floor:.2f} at {path}")


def _known_identity(
    *,
    texture_hash: str,
    recording: str,
    source_frame: int,
    route_name: str,
    views: tuple[CameraView, ...],
    field: WindField,
    border_px: int,
    interval_ns: int,
) -> str:
    view_text = ";".join(
        ",".join(
            [
                str(view.index),
                format_float64(float(np.asarray(view.center).reshape(3)[0])),
                format_float64(float(np.asarray(view.center).reshape(3)[1])),
                format_float64(float(np.asarray(view.center).reshape(3)[2])),
                format_float64(view.rpy_degrees[0]),
                format_float64(view.rpy_degrees[1]),
                format_float64(view.rpy_degrees[2]),
            ]
        )
        for view in views
    )
    period = "legacy" if field.period_s is None else format_float64(field.period_s)
    payload = "|".join(
        [
            LOOP_GENERATOR_VERSION,
            texture_hash,
            recording,
            str(source_frame),
            route_name,
            view_text,
            field.profile,
            format_float64(field.amplitude_px),
            format_float64(field.wavelength_px),
            format_float64(field.area_fraction),
            str(field.coherent),
            format_float64(field.center_xy[0]),
            format_float64(field.center_xy[1]),
            format_float64(field.direction_rad),
            format_float64(field.phase),
            format_float64(field.radius_px),
            format_float64(field.interior_radius_px),
            period,
            format_float64(field.temporal_phase),
            str(field.frame_interval_ns),
            str(border_px),
            str(interval_ns),
            str(COLOR.width),
            str(COLOR.height),
            format_float64(DEPTH_SCALE),
        ]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _input_identity(
    *,
    texture_hash: str,
    recording: str,
    source_frame: int,
    motion: str,
    wind: str,
    simulation_seed: int,
    frames: int,
    arc: ArcSpec | None,
    border_px: int,
    interval_ns: int,
) -> str:
    spec = ArcSpec() if arc is None else arc
    payload = "|".join(
        [
            GENERATOR_VERSION,
            texture_hash,
            recording,
            str(source_frame),
            motion,
            wind,
            str(simulation_seed),
            str(frames),
            format_float64(spec.radius_m),
            format_float64(spec.arc_deg),
            format_float64(spec.yaw_deg),
            str(border_px),
            str(interval_ns),
            str(COLOR.width),
            str(COLOR.height),
            format_float64(DEPTH_SCALE),
        ]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _matrix_values(rotation: np.ndarray, translation: np.ndarray) -> list[str]:
    values = [float(item) for item in np.asarray(rotation, dtype=np.float64).reshape(-1)]
    values.extend(float(item) for item in np.asarray(translation, dtype=np.float64).reshape(-1))
    return [format_float64(value) for value in values]


def _rows(path: Path) -> list[dict[str, str]]:
    import csv

    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _write_json(path: Path, document: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _save_arrays(path: Path, payload: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / f".{path.name}.partial.npz"
    np.savez_compressed(temporary, **payload)  # pyright: ignore[reportArgumentType]
    temporary.replace(path)
