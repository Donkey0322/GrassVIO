"""Known camera motion plus local material deformation on the ground plane.

Deformation is defined in the reference texture, before the camera homography,
so the same material region stays put while the camera moves. The sampler is
``F(y) = y - d(y)`` and ``W = F^-1``. Points that leave the image, the border,
or the inverse's support are marked invalid.
"""

# remap and warp are partially typed in the OpenCV stubs.
# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from channels.calibration import COLOR
from channels.geometry import (
    camera_pose_world,
    plane_homography,
    plane_in_camera,
    relative_transform,
)
from channels.rgbd.simulation.deformation import (
    compact_support_mask,
    field_displacement,
    support_radius_px,
)
from channels.rgbd.simulation.loop_route import HEIGHT_M, CameraView

PERIOD_FRAMES = 8
BORDER_PX = 8
COHERENT_RIM_PX = 64.0


@dataclass(frozen=True)
class MotionProfile:
    """Per-frame world translation and camera Euler increments."""

    name: str
    translation_m: tuple[float, float, float]
    euler_deg: tuple[float, float, float]


@dataclass(frozen=True)
class WindProfile:
    """Local tangential motion on the reference texture."""

    name: str
    amplitude_px: float
    wavelength_px: float
    area_fraction: float
    coherent: bool

    def __post_init__(self) -> None:
        if self.amplitude_px < 0.0:
            raise ValueError("amplitude must be >= 0")


@dataclass(frozen=True)
class WindField:
    """One realized deformation. The exterior of the disk is exactly static."""

    profile: str
    amplitude_px: float
    wavelength_px: float
    area_fraction: float
    coherent: bool
    center_xy: tuple[float, float]
    direction_rad: float
    phase: float
    radius_px: float
    period_frames: int = PERIOD_FRAMES
    interior_radius_px: float = 0.0

    def envelope(self, frame: int) -> float:
        """Signed sine. A negative half-cycle moves the field the other way."""
        return math.sin(2.0 * math.pi * frame / self.period_frames)

    def displacement(
        self, x: np.ndarray, y: np.ndarray, frame: int
    ) -> tuple[np.ndarray, np.ndarray]:
        plateau = self.interior_radius_px if self.coherent else 0.0
        mask = compact_support_mask(
            x,
            y,
            self.center_xy[0],
            self.center_xy[1],
            self.radius_px,
            plateau_px=plateau,
        )
        return field_displacement(
            x,
            y,
            amplitude_px=self.amplitude_px * self.envelope(frame),
            wavelength_px=self.wavelength_px,
            phase=self.phase,
            direction_rad=self.direction_rad,
            mask=mask,
            coherent=self.coherent,
        )


@dataclass(frozen=True)
class RenderedView:
    image: np.ndarray
    homography: np.ndarray
    visible: np.ndarray


MOTION_PROFILES: dict[str, MotionProfile] = {
    "stationary": MotionProfile("stationary", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
    "translation": MotionProfile("translation", (0.008, 0.0, 0.0), (0.0, 0.0, 0.0)),
    "rotation": MotionProfile("rotation", (0.0, 0.0, 0.0), (0.2, 0.1, 0.3)),
    "combined": MotionProfile("combined", (0.008, -0.004, 0.0), (0.2, 0.1, 0.3)),
}

WIND_PROFILES: dict[str, WindProfile] = {
    "none": WindProfile("none", 0.0, 96.0, 0.0, False),
    "mild": WindProfile("mild", 1.5, 96.0, 0.35, False),
    "strong": WindProfile("strong", 6.0, 64.0, 0.50, False),
    "coherent": WindProfile("coherent", 6.0, 0.0, 0.60, True),
}


def sequence_views(profile: MotionProfile, count: int) -> tuple[CameraView, ...]:
    """Absolute poses. Frame 0 is the texture camera at height 1 m."""
    if count < 2:
        raise ValueError("a sequence needs at least two frames")
    views: list[CameraView] = []
    for index in range(count):
        center = (
            profile.translation_m[0] * index,
            profile.translation_m[1] * index,
            HEIGHT_M + profile.translation_m[2] * index,
        )
        rpy = (
            profile.euler_deg[0] * index,
            profile.euler_deg[1] * index,
            profile.euler_deg[2] * index,
        )
        world, rotation = camera_pose_world(center, rpy)
        views.append(CameraView(index, world, rpy, rotation))
    return tuple(views)


def coherent_interior_radius(radius_px: float) -> float:
    """Flat coherent interior. The outer ``COHERENT_RIM_PX`` is the only decay."""
    if radius_px <= COHERENT_RIM_PX:
        return 0.0
    return radius_px - COHERENT_RIM_PX


def realize_field(profile: WindProfile, seed: int, shape: tuple[int, int]) -> WindField:
    """Place the moving disk from ``seed``. A zero profile stays identically static."""
    height, width = shape
    radius = support_radius_px(width, height, profile.area_fraction)
    if radius <= 0.0 or profile.amplitude_px == 0.0:
        return WindField(
            profile.name,
            0.0,
            profile.wavelength_px,
            0.0,
            False,
            (width / 2, height / 2),
            0.0,
            0.0,
            0.0,
        )
    rng = np.random.default_rng(seed)
    margin = min(radius, width / 2 - 1.0, height / 2 - 1.0)
    center_x = float(rng.uniform(margin, width - margin))
    center_y = float(rng.uniform(margin, height - margin))
    direction = float(rng.uniform(0.0, 2.0 * math.pi))
    phase = float(rng.uniform(0.0, 2.0 * math.pi))
    interior = coherent_interior_radius(radius) if profile.coherent else 0.0
    return WindField(
        profile.name,
        profile.amplitude_px,
        profile.wavelength_px,
        profile.area_fraction,
        profile.coherent,
        (center_x, center_y),
        direction,
        phase,
        radius,
        interior_radius_px=interior,
    )


def view_homography(reference: CameraView, view: CameraView, camera: np.ndarray) -> np.ndarray:
    """Map reference-texture pixels into ``view``. The matrix is unnormalized."""
    normal, offset = plane_in_camera(reference.center, reference.r_wc)
    rotation, translation = relative_transform(
        reference.center, reference.r_wc, view.center, view.r_wc
    )
    return plane_homography(camera, camera, rotation, translation, normal, offset)


def render_view(
    texture: np.ndarray,
    reference: CameraView,
    view: CameraView,
    field: WindField,
    *,
    border_px: int = BORDER_PX,
) -> RenderedView:
    """Render one camera frame. Deformation is applied in texture coordinates."""
    camera = COLOR.matrix()
    homography = view_homography(reference, view, camera)
    height, width = texture.shape[:2]
    columns, rows = np.meshgrid(
        np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64)
    )
    texture_x, texture_y, finite = _texture_coordinates(homography, columns, rows)
    sample_x = texture_x.copy()
    sample_y = texture_y.copy()
    present = finite
    if field.amplitude_px > 0.0 and field.radius_px > 0.0:
        dx, dy = field.displacement(texture_x, texture_y, view.index)
        sample_x = np.where(finite, texture_x - dx, -1.0)
        sample_y = np.where(finite, texture_y - dy, -1.0)
    image = cv2.remap(
        texture,
        sample_x.astype(np.float32),
        sample_y.astype(np.float32),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    visible = present & _inside(sample_x, sample_y, width, height, border_px)
    visible &= _inside(columns, rows, width, height, border_px)
    return RenderedView(np.asarray(image), homography, visible)


def inverse_material(
    field: WindField,
    frame: int,
    x: float,
    y: float,
) -> tuple[float, float] | None:
    """``W(q)``, the texture coordinate where material ``(x, y)`` appears.

    Returns ``None`` when the fixed-point iteration does not converge.
    """
    px, py = float(x), float(y)
    for _ in range(80):
        dx, dy = _sample_displacement(field, frame, px, py)
        nx = x + dx
        ny = y + dy
        if abs(nx - px) < 1e-6 and abs(ny - py) < 1e-6:
            return nx, ny
        px, py = nx, ny
    return None


def material_coordinate(
    field: WindField,
    frame: int,
    texture_x: float,
    texture_y: float,
) -> tuple[float, float]:
    """``F(y) = y - d(y)`` at one texture pixel."""
    dx, dy = _sample_displacement(field, frame, texture_x, texture_y)
    return texture_x - dx, texture_y - dy


def camera_only_pixel(
    homography_a: np.ndarray,
    homography_b: np.ndarray,
    x: float,
    y: float,
    *,
    width: int,
    height: int,
    border_px: int = BORDER_PX,
) -> tuple[float, float] | None:
    """Where ``(x, y)`` lands when the material does not move."""
    texture = _apply_inverse(homography_a, x, y)
    if texture is None or not _scalar_inside(texture[0], texture[1], width, height, 0):
        return None
    pixel = _apply(homography_b, texture[0], texture[1])
    if pixel is None or not _scalar_inside(pixel[0], pixel[1], width, height, border_px):
        return None
    return pixel


def material_shift_px(
    homography_a: np.ndarray,
    homography_b: np.ndarray,
    field: WindField,
    frame_a: int,
    frame_b: int,
    x: float,
    y: float,
    *,
    width: int,
    height: int,
    border_px: int = BORDER_PX,
) -> tuple[float | None, bool]:
    """Shift of the true destination from the camera-only destination.

    The second value is False when either destination is outside the image.
    """
    true = expected_pixel(
        homography_a,
        homography_b,
        field,
        frame_a,
        frame_b,
        x,
        y,
        width=width,
        height=height,
        border_px=border_px,
    )
    static = camera_only_pixel(
        homography_a,
        homography_b,
        x,
        y,
        width=width,
        height=height,
        border_px=border_px,
    )
    if true is None or static is None:
        return None, False
    return math.hypot(true[0] - static[0], true[1] - static[1]), True


def expected_pixel(
    homography_a: np.ndarray,
    homography_b: np.ndarray,
    field: WindField,
    frame_a: int,
    frame_b: int,
    x: float,
    y: float,
    *,
    width: int,
    height: int,
    border_px: int = BORDER_PX,
) -> tuple[float, float] | None:
    """Destination of camera pixel ``(x, y)``. ``None`` means it is not visible."""
    texture = _apply_inverse(homography_a, x, y)
    if texture is None:
        return None
    material_x, material_y = material_coordinate(field, frame_a, texture[0], texture[1])
    appeared = inverse_material(field, frame_b, material_x, material_y)
    if appeared is None:
        return None
    if not _scalar_inside(appeared[0], appeared[1], width, height, 0):
        return None
    pixel = _apply(homography_b, appeared[0], appeared[1])
    if pixel is None or not _scalar_inside(pixel[0], pixel[1], width, height, border_px):
        return None
    return pixel


def prediction_motion(
    rotation: np.ndarray,
    translation: np.ndarray,
    bias_deg: float,
    axis: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """``R_pred = DeltaR @ R_true`` and ``t_pred = t_true``.

    Translation error is fixed at zero in this experiment.
    """
    delta = _rodrigues(axis, math.radians(bias_deg))
    predicted_rotation = delta @ np.asarray(rotation, dtype=np.float64)
    predicted_translation = np.asarray(translation, dtype=np.float64).reshape(3).copy()
    return predicted_rotation, predicted_translation


def bias_axis(seed: int, bias_deg: float) -> np.ndarray:
    """A unit axis, fixed for one condition. Zero bias keeps the x axis."""
    if bias_deg == 0.0:
        return np.array([1.0, 0.0, 0.0])
    direction = np.random.default_rng(seed).normal(size=3)
    length = float(np.linalg.norm(direction))
    if length == 0.0:
        return np.array([1.0, 0.0, 0.0])
    return direction / length


def _texture_coordinates(
    homography: np.ndarray,
    columns: np.ndarray,
    rows: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    inverse = np.linalg.inv(homography)
    ones = np.ones(columns.shape, dtype=np.float64)
    pixels = np.stack([columns, rows, ones], axis=0).reshape(3, -1)
    mapped = inverse @ pixels
    scale = mapped[2]
    finite = np.isfinite(scale) & (np.abs(scale) > 1e-12)
    x = np.full(scale.shape, np.nan)
    y = np.full(scale.shape, np.nan)
    x[finite] = mapped[0, finite] / scale[finite]
    y[finite] = mapped[1, finite] / scale[finite]
    return x.reshape(columns.shape), y.reshape(columns.shape), finite.reshape(columns.shape)


def _apply(homography: np.ndarray, x: float, y: float) -> tuple[float, float] | None:
    mapped = homography @ np.array([x, y, 1.0])
    if not math.isfinite(float(mapped[2])) or abs(float(mapped[2])) < 1e-12:
        return None
    return float(mapped[0] / mapped[2]), float(mapped[1] / mapped[2])


def _apply_inverse(homography: np.ndarray, x: float, y: float) -> tuple[float, float] | None:
    return _apply(np.linalg.inv(homography), x, y)


def _inside(x: np.ndarray, y: np.ndarray, width: int, height: int, border: int) -> np.ndarray:
    return (
        (x >= border)
        & (y >= border)
        & (x < width - border)
        & (y < height - border)
        & np.isfinite(x)
        & np.isfinite(y)
    )


def _scalar_inside(x: float, y: float, width: int, height: int, border: int) -> bool:
    return (
        math.isfinite(x)
        and math.isfinite(y)
        and border <= x < width - border
        and border <= y < height - border
    )


def _sample_displacement(field: WindField, frame: int, x: float, y: float) -> tuple[float, float]:
    dx, dy = field.displacement(
        np.array([x], dtype=np.float64),
        np.array([y], dtype=np.float64),
        frame,
    )
    return float(dx[0]), float(dy[0])


def _rodrigues(axis: np.ndarray, angle: float) -> np.ndarray:
    direction = np.asarray(axis, dtype=np.float64).reshape(3)
    length = float(np.linalg.norm(direction))
    if length == 0.0:
        raise ValueError("rotation axis must be nonzero")
    direction = direction / length
    skew = np.array(
        [
            [0.0, -direction[2], direction[1]],
            [direction[2], 0.0, -direction[0]],
            [-direction[1], direction[0], 0.0],
        ]
    )
    return np.eye(3) + math.sin(angle) * skew + (1.0 - math.cos(angle)) * (skew @ skew)
