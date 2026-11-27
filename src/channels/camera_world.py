"""Convert GrassVIO camera-frame points into the gravity-aligned world frame.

The conventions follow ``docs/world_camera_frames.md``:

* camera frames use the OpenCV convention (x right, y down, z forward);
* gravity points down in camera-frame coordinates;
* world z points up, world x follows the frame-0 horizontal heading, and
  world y completes the right-handed frame;
* the world origin is on the ground directly below the frame-0 camera.

Rotations map column vectors between frames. For row-stacked points, the
camera-to-world conversion is therefore ``points @ rotation.T + translation``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

OPTICAL_AXIS_CAMERA = np.array([0.0, 0.0, 1.0])
DEFAULT_GRASS_HEIGHT_M = 0.1

_SINGULARITY_EPS = 1e-6

VectorLike = Sequence[float] | np.ndarray
DepthLike = Sequence[float] | np.ndarray
PointLike = Sequence[float] | Sequence[Sequence[float]] | np.ndarray


def _unit_vector(value: VectorLike, name: str) -> np.ndarray:
    vector = np.asarray(value, dtype=np.float64)
    if vector.shape != (3,):
        raise ValueError(f"{name} must have shape (3,), got {vector.shape}")
    if not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} must contain only finite values")
    norm = float(np.linalg.norm(vector))
    if norm < _SINGULARITY_EPS:
        raise ValueError(f"{name} must have non-zero magnitude")
    return vector / norm


def _points(value: PointLike, name: str) -> np.ndarray:
    points = np.asarray(value, dtype=np.float64)
    valid_shape = points.shape == (3,) or (points.ndim == 2 and points.shape[1] == 3)
    if not valid_shape:
        raise ValueError(f"{name} must have shape (3,) or (N, 3), got {points.shape}")
    if not np.all(np.isfinite(points)):
        raise ValueError(f"{name} must contain only finite values")
    return points


def _rotation(value: PointLike, name: str) -> np.ndarray:
    rotation = np.asarray(value, dtype=np.float64)
    if rotation.shape != (3, 3):
        raise ValueError(f"{name} must have shape (3, 3), got {rotation.shape}")
    if not np.all(np.isfinite(rotation)):
        raise ValueError(f"{name} must contain only finite values")
    if not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-6):
        raise ValueError(f"{name} must be orthonormal")
    if not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-6):
        raise ValueError(f"{name} must have determinant +1")
    return rotation


def convert_camera_pose_to_world(
    converter: CameraToWorldConverter,
    position_source_world_m: PointLike,
    rotation_source_world_from_camera: PointLike,
    *,
    reference_position_source_world_m: PointLike,
    reference_rotation_source_world_from_camera: PointLike,
) -> tuple[np.ndarray, np.ndarray]:
    """Move one camera pose from a gravity-aligned source world to this world.

    The source pose is a camera center plus a rotation mapping camera axes
    into the source world. The reference pose corresponds to the camera frame
    used by ``converter``. The conversion is rigid: it preserves distances and
    rotates the source world so the reference camera gets the world axes and
    origin specified by the converter.
    """
    position = _points(position_source_world_m, "position_source_world_m")
    if position.shape != (3,):
        raise ValueError("position_source_world_m must have shape (3,)")
    rotation = _rotation(
        rotation_source_world_from_camera,
        "rotation_source_world_from_camera",
    )

    reference_position = _points(
        reference_position_source_world_m,
        "reference_position_source_world_m",
    )
    if reference_position.shape != (3,):
        raise ValueError("reference_position_source_world_m must have shape (3,)")
    reference_rotation = _rotation(
        reference_rotation_source_world_from_camera,
        "reference_rotation_source_world_from_camera",
    )

    source_world_to_world = converter.rotation_world_from_camera @ reference_rotation.T
    world_position = (
        source_world_to_world @ (position - reference_position)
        + converter.translation_world_from_camera
    )
    world_rotation = source_world_to_world @ rotation
    return world_position, world_rotation


def world_axes_from_gravity(
    gravity_camera: VectorLike,
    eps: float = _SINGULARITY_EPS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return frame-0 world axes expressed in camera coordinates.

    ``gravity_camera`` must point down. The returned axes ``(x_w, y_w, z_w)``
    follow Eq. (2.15). A nadir view is rejected because equation (2.15b) has
    no unique horizontal heading for that configuration.
    """
    if not np.isfinite(eps) or eps <= 0.0:
        raise ValueError("eps must be finite and strictly positive")

    gravity = np.asarray(gravity_camera, dtype=np.float64)
    if gravity.shape != (3,):
        raise ValueError(f"gravity_camera must have shape (3,), got {gravity.shape}")
    if not np.all(np.isfinite(gravity)):
        raise ValueError("gravity_camera must contain only finite values")
    norm = float(np.linalg.norm(gravity))
    if norm < eps:
        raise ValueError("gravity_camera must have non-zero magnitude")
    gravity = gravity / norm

    z_world = -gravity
    y_world = np.cross(z_world, OPTICAL_AXIS_CAMERA)
    horizontal_norm = float(np.linalg.norm(y_world))
    if horizontal_norm < eps:
        raise ValueError(
            "the optical axis is parallel to gravity (nadir view); "
            "the frame-0 world heading is undefined"
        )
    y_world = y_world / horizontal_norm
    x_world = np.cross(y_world, z_world)
    return x_world, y_world, z_world


def estimate_grass_depth_m(feature_depths_m: DepthLike) -> float:
    """Estimate grass-top depth as the mean feature depth (Eq. 2.18)."""
    depths = np.asarray(feature_depths_m, dtype=np.float64)
    if depths.ndim != 1 or depths.size == 0:
        raise ValueError("feature_depths_m must be a non-empty one-dimensional sequence")
    if not np.all(np.isfinite(depths)):
        raise ValueError("feature_depths_m must contain only finite values")
    if np.any(depths <= 0.0):
        raise ValueError("feature_depths_m must contain strictly positive depths")
    return float(np.mean(depths))


@dataclass(frozen=True, init=False)
class CameraToWorldConverter:
    """Point converter for the camera-0 world frame.

    Parameters are expressed in the camera-0 frame. ``grass_depth_m`` is the
    depth along the optical axis where it meets the grass-top plane, while
    ``grass_height_m`` is the height of that plane above the ground.
    """

    gravity_camera: np.ndarray
    grass_depth_m: float
    grass_height_m: float

    def __init__(
        self,
        gravity_camera: VectorLike,
        grass_depth_m: float,
        grass_height_m: float = DEFAULT_GRASS_HEIGHT_M,
    ) -> None:
        gravity = _unit_vector(gravity_camera, "gravity_camera")
        # Validate the singularity at construction rather than on first use.
        world_axes_from_gravity(gravity)

        grass_depth = float(grass_depth_m)
        if not np.isfinite(grass_depth) or grass_depth <= 0.0:
            raise ValueError("grass_depth_m must be finite and strictly positive")

        grass_height = float(grass_height_m)
        if not np.isfinite(grass_height) or grass_height < 0.0:
            raise ValueError("grass_height_m must be finite and non-negative")

        object.__setattr__(self, "gravity_camera", gravity)
        object.__setattr__(self, "grass_depth_m", grass_depth)
        object.__setattr__(self, "grass_height_m", grass_height)

    @classmethod
    def from_feature_depths(
        cls,
        gravity_camera: VectorLike,
        feature_depths_m: DepthLike,
        *,
        grass_height_m: float = DEFAULT_GRASS_HEIGHT_M,
    ) -> CameraToWorldConverter:
        """Build a converter using the mean depth approximation in Eq. (2.18)."""
        return cls(
            gravity_camera=gravity_camera,
            grass_depth_m=estimate_grass_depth_m(feature_depths_m),
            grass_height_m=grass_height_m,
        )

    @property
    def rotation_world_from_camera(self) -> np.ndarray:
        """3x3 rotation whose rows are the world axes in camera coordinates."""
        x_world, y_world, z_world = world_axes_from_gravity(self.gravity_camera)
        return np.vstack((x_world, y_world, z_world))

    @property
    def translation_world_from_camera(self) -> np.ndarray:
        """Camera-0 center in world coordinates (Eq. 2.17b)."""
        gravity = np.asarray(self.gravity_camera, dtype=np.float64)
        camera_height = float(self.grass_depth_m * np.dot(OPTICAL_AXIS_CAMERA, gravity))
        return np.array([0.0, 0.0, camera_height + self.grass_height_m])

    @property
    def camera_height_above_grass_m(self) -> float:
        """Vertical distance from the frame-0 camera to the grass-top plane."""
        gravity = np.asarray(self.gravity_camera, dtype=np.float64)
        return float(self.grass_depth_m * np.dot(OPTICAL_AXIS_CAMERA, gravity))

    @property
    def camera_center_world_m(self) -> np.ndarray:
        """Frame-0 camera center in world coordinates."""
        return self.translation_world_from_camera.copy()

    @property
    def transform_camera_to_world(self) -> np.ndarray:
        """Homogeneous 4x4 transform ``T_wc``."""
        transform = np.eye(4, dtype=np.float64)
        transform[:3, :3] = self.rotation_world_from_camera
        transform[:3, 3] = self.translation_world_from_camera
        return transform

    @property
    def transform_world_to_camera(self) -> np.ndarray:
        """Homogeneous 4x4 transform ``T_cw = inv(T_wc)``."""
        rotation = self.rotation_world_from_camera
        translation = self.translation_world_from_camera
        transform = np.eye(4, dtype=np.float64)
        transform[:3, :3] = rotation.T
        transform[:3, 3] = -rotation.T @ translation
        return transform

    def camera_to_world(self, points_camera: PointLike) -> np.ndarray:
        """Convert one ``(3,)`` point or an ``(N, 3)`` array to world coordinates."""
        points = _points(points_camera, "points_camera")
        return points @ self.rotation_world_from_camera.T + self.translation_world_from_camera

    def world_to_camera(self, points_world: PointLike) -> np.ndarray:
        """Convert one ``(3,)`` point or an ``(N, 3)`` array to camera coordinates."""
        points = _points(points_world, "points_world")
        return (points - self.translation_world_from_camera) @ (self.rotation_world_from_camera)


__all__ = [
    "CameraToWorldConverter",
    "DEFAULT_GRASS_HEIGHT_M",
    "OPTICAL_AXIS_CAMERA",
    "convert_camera_pose_to_world",
    "estimate_grass_depth_m",
    "world_axes_from_gravity",
]
