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
    # ``period_s`` is the closed-route clock. ``None`` keeps the legacy frame sine.
    period_s: float | None = None
    temporal_phase: float = 0.0
    frame_interval_ns: int = 33_333_333

    def envelope(self, frame: int) -> float:
        """Signed sine. A negative half-cycle moves the field the other way.

        The legacy clock is ``sin(2*pi*frame/period_frames)`` with zero phase.
        A set ``period_s`` uses the saved timestamp and an independent phase.
        ``phase`` on this object stays the spatial field phase.
        """
        if self.period_s is None:
            return math.sin(2.0 * math.pi * frame / self.period_frames)
        if self.period_s <= 0.0:
            raise ValueError("period_s must be positive")
        seconds = frame * self.frame_interval_ns * 1e-9
        return math.sin(2.0 * math.pi * seconds / self.period_s + self.temporal_phase)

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


@dataclass(frozen=True)
class CorrespondenceTruth:
    """Diagnostic label. Selectors other than the oracle must not read it."""

    category: str
    dynamic: bool
    correspondence_correct: bool
    static_correct: bool
    mismatched: bool
    invisible: bool
    unavailable: bool
    error_px: float | None
    within_sensitivity: bool


def classify_correspondence(
    homography_a: np.ndarray,
    homography_b: np.ndarray,
    field: WindField,
    frame_a: int,
    frame_b: int,
    x: float,
    y: float,
    observed_x: float,
    observed_y: float,
    *,
    width: int,
    height: int,
    border_px: int = BORDER_PX,
    dynamic_px: float = 0.5,
    correct_px: float = 1.0,
    sensitivity_px: float = 3.0,
) -> CorrespondenceTruth:
    """Label one candidate. The observed match is compared with the material target."""
    target = expected_pixel(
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
    if target is None:
        texture = _apply_inverse(homography_a, x, y)
        unavailable = texture is None
        return CorrespondenceTruth(
            "unavailable" if unavailable else "invisible",
            False,
            False,
            False,
            False,
            not unavailable,
            unavailable,
            None,
            False,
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
    error = math.hypot(observed_x - target[0], observed_y - target[1])
    correct = error <= correct_px
    shift = None if static is None else math.hypot(target[0] - static[0], target[1] - static[1])
    dynamic = shift is not None and shift > dynamic_px
    mismatched = not correct
    category = "mismatched"
    if correct and not dynamic:
        category = "static-correct"
    elif correct and dynamic:
        category = "dynamic-correct"
    elif dynamic:
        category = "dynamic"
    return CorrespondenceTruth(
        category,
        dynamic,
        correct,
        correct and not dynamic,
        mismatched,
        False,
        False,
        error,
        error <= sensitivity_px,
    )


PRIOR_VERSION = "center-preserving-rotation-bias-1"
TIMED_FIELD_VERSION = "timed-wind-clock-1"


def temporal_clock(seed: int, low_s: float = 0.29, high_s: float = 0.73) -> tuple[float, float]:
    """Period and temporal phase from ``seed``. This stream is not ``realize_field``."""
    if high_s <= low_s:
        raise ValueError("wind period range must be increasing")
    entropy = np.random.SeedSequence([int(seed), 0x710E])
    generator = np.random.default_rng(entropy)
    period_s = float(generator.uniform(low_s, high_s))
    temporal_phase = float(generator.uniform(0.0, 2.0 * math.pi))
    return period_s, temporal_phase


def realize_timed_field(
    profile: WindProfile,
    seed: int,
    shape: tuple[int, int],
    *,
    interval_ns: int = 33_333_333,
    low_s: float = 0.29,
    high_s: float = 0.73,
) -> WindField:
    """Same placement as ``realize_field``, plus an unsynchronized time clock."""
    spatial = realize_field(profile, seed, shape)
    period_s, temporal_phase = temporal_clock(seed, low_s, high_s)
    return WindField(
        spatial.profile,
        spatial.amplitude_px,
        spatial.wavelength_px,
        spatial.area_fraction,
        spatial.coherent,
        spatial.center_xy,
        spatial.direction_rad,
        spatial.phase,
        spatial.radius_px,
        spatial.period_frames,
        interior_radius_px=spatial.interior_radius_px,
        period_s=period_s,
        temporal_phase=temporal_phase,
        frame_interval_ns=interval_ns,
    )


def center_preserving_prior(
    rotation: np.ndarray,
    translation: np.ndarray,
    bias_deg: float,
    axis: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Rotation-biased prior that keeps the true camera-center step.

    ``R_pred = DeltaR @ R_gt`` and ``t_pred = -R_pred @ dC_gt``. This is not
    ``prediction_motion``, which sets ``t_pred = t_gt``.
    """
    true_rotation = np.asarray(rotation, dtype=np.float64)
    true_translation = np.asarray(translation, dtype=np.float64).reshape(3)
    delta = _rodrigues(axis, math.radians(bias_deg))
    predicted_rotation = delta @ true_rotation
    center_step = -true_rotation.T @ true_translation
    predicted_translation = -predicted_rotation @ center_step
    return predicted_rotation, predicted_translation.reshape(3)


def deformation_sample(
    field: WindField,
    frame: int,
    points: tuple[tuple[float, float], ...] | list[tuple[float, float]],
    *,
    step_px: float = 0.5,
) -> tuple[bool, float | None, int]:
    """Return whether a sample folds, the worst inverse error, and unsupported points.

    The map is ``F(y) = y - d(y)``. A nonpositive Jacobian determinant is a fold.
    Inverse error is ``|W(F(p)) - p|`` in pixels. Unsupported points are counted
    separately and are not part of the inverse-error maximum.
    """
    folded = False
    worst: float | None = None
    unsupported = 0
    for x_value, y_value in points:
        jacobian = _displacement_jacobian(field, frame, x_value, y_value, step_px)
        determinant = (1.0 - jacobian[0][0]) * (1.0 - jacobian[1][1]) - (
            jacobian[0][1] * jacobian[1][0]
        )
        if determinant <= 0.0:
            folded = True
        material_x, material_y = material_coordinate(field, frame, x_value, y_value)
        appeared = inverse_material(field, frame, material_x, material_y)
        if appeared is None:
            unsupported += 1
            continue
        error = math.hypot(appeared[0] - x_value, appeared[1] - y_value)
        worst = error if worst is None else max(worst, error)
    return folded, worst, unsupported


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


def _displacement_jacobian(
    field: WindField,
    frame: int,
    x_value: float,
    y_value: float,
    step_px: float,
) -> tuple[tuple[float, float], tuple[float, float]]:
    dx_x, dy_x = _sample_displacement(field, frame, x_value + step_px, y_value)
    dx_x0, dy_x0 = _sample_displacement(field, frame, x_value - step_px, y_value)
    dx_y, dy_y = _sample_displacement(field, frame, x_value, y_value + step_px)
    dx_y0, dy_y0 = _sample_displacement(field, frame, x_value, y_value - step_px)
    span = 2.0 * step_px
    return (
        ((dx_x - dx_x0) / span, (dx_y - dx_y0) / span),
        ((dy_x - dy_x0) / span, (dy_y - dy_y0) / span),
    )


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
