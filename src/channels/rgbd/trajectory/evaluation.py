# NumPy's linalg overloads are typed as partially unknown.
# pyright: reportUnknownMemberType=false
"""Step and accumulated metrics for a known open camera path.

Frame 0 is the identity. Later frames are chained only through successful
adjacent pairs. A failed pair stops the accumulated path and leaves every
later frame unreached. Ground truth comes from the absolute views.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from channels.geometry import (
    camera_center,
    compose_pose,
    relative_transform,
    rotation_angle_deg,
)
from channels.rgbd.simulation.loop_route import CameraView

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class RelativeStep:
    ok: bool
    rotation: FloatArray | None
    translation: FloatArray | None


@dataclass(frozen=True)
class AccumulatedFrame:
    index: int
    reached: bool
    rotation: FloatArray | None
    translation: FloatArray | None
    center: FloatArray | None


def truth_relative(previous: CameraView, current: CameraView) -> RelativeStep:
    rotation, translation = relative_transform(
        previous.center,
        previous.r_wc,
        current.center,
        current.r_wc,
    )
    return RelativeStep(True, rotation, translation)


def assert_truth_consistent(views: tuple[CameraView, ...], tolerance_m: float = 1e-8) -> None:
    """Absolute-view truth and chained truth describe the same path."""
    absolute = truth_trajectory(views)
    chained = composed_truth(views)
    if len(absolute) != len(chained):
        raise ValueError("truth trajectories have different lengths")
    for left, right in zip(absolute, chained, strict=True):
        if (
            left.center is None
            or right.center is None
            or left.rotation is None
            or right.rotation is None
        ):
            raise ValueError("truth frame is missing a pose")
        if float(np.linalg.norm(left.center - right.center)) > tolerance_m:
            raise ValueError("chained camera center disagrees with the absolute view")
        if rotation_angle_deg(left.rotation @ right.rotation.T) > 1e-6:
            raise ValueError("chained rotation disagrees with the absolute view")


def composed_truth(views: tuple[CameraView, ...]) -> tuple[AccumulatedFrame, ...]:
    """Chain adjacent truth steps. This checks ``truth_trajectory``; it is not a replacement."""
    steps = [
        truth_relative(previous, current)
        for previous, current in zip(views, views[1:], strict=False)
    ]
    return accumulate(steps)


def truth_trajectory(views: tuple[CameraView, ...]) -> tuple[AccumulatedFrame, ...]:
    """Absolute views expressed in the first camera. Independent of any estimate."""
    origin = views[0]
    frames: list[AccumulatedFrame] = []
    for view in views:
        rotation, translation = relative_transform(
            origin.center,
            origin.r_wc,
            view.center,
            view.r_wc,
        )
        frames.append(
            AccumulatedFrame(
                index=view.index,
                reached=True,
                rotation=rotation,
                translation=translation,
                center=camera_center(rotation, translation),
            )
        )
    return tuple(frames)


def accumulate(
    steps: tuple[RelativeStep, ...] | list[RelativeStep],
) -> tuple[AccumulatedFrame, ...]:
    """Chain adjacent steps. The first failure, and everything after it, is unreached."""
    frames = [
        AccumulatedFrame(
            index=0,
            reached=True,
            rotation=np.eye(3, dtype=np.float64),
            translation=np.zeros(3, dtype=np.float64),
            center=np.zeros(3, dtype=np.float64),
        )
    ]
    reached = True
    rotation = np.eye(3, dtype=np.float64)
    translation = np.zeros(3, dtype=np.float64)
    for index, step in enumerate(steps, start=1):
        if not reached or not step.ok or step.rotation is None or step.translation is None:
            reached = False
            frames.append(AccumulatedFrame(index, False, None, None, None))
            continue
        rotation, translation = compose_pose(step.rotation, step.translation, rotation, translation)
        frames.append(
            AccumulatedFrame(
                index=index,
                reached=True,
                rotation=rotation.copy(),
                translation=translation.copy(),
                center=camera_center(rotation, translation),
            )
        )
    return tuple(frames)


def step_displacement(step: RelativeStep) -> FloatArray | None:
    """Camera-center displacement of one pair, in the source-camera frame."""
    if not step.ok or step.rotation is None or step.translation is None:
        return None
    return camera_center(step.rotation, step.translation)


def rotation_magnitude_deg(step: RelativeStep) -> float | None:
    if not step.ok or step.rotation is None:
        return None
    return rotation_angle_deg(step.rotation)


def displacement_mm(step: RelativeStep) -> float | None:
    vector = step_displacement(step)
    if vector is None:
        return None
    return float(np.linalg.norm(vector) * 1000.0)


def pair_errors(estimate: RelativeStep, truth: RelativeStep) -> tuple[float | None, float | None]:
    """Matrix angle in degrees and camera-center error in meters."""
    estimated = step_displacement(estimate)
    actual = step_displacement(truth)
    if estimated is None or actual is None or estimate.rotation is None or truth.rotation is None:
        return None, None
    angle = rotation_angle_deg(estimate.rotation @ truth.rotation.T)
    return angle, float(np.linalg.norm(estimated - actual))


def frame_errors(
    estimate: AccumulatedFrame,
    truth: AccumulatedFrame,
) -> tuple[float | None, float | None]:
    if (
        not estimate.reached
        or estimate.rotation is None
        or estimate.center is None
        or truth.rotation is None
        or truth.center is None
    ):
        return None, None
    angle = rotation_angle_deg(estimate.rotation @ truth.rotation.T)
    return float(np.linalg.norm(estimate.center - truth.center)), angle


def common_prefix(left: tuple[AccumulatedFrame, ...], right: tuple[AccumulatedFrame, ...]) -> int:
    """Last frame index reached by both paths. Frame 0 always counts."""
    limit = min(len(left), len(right))
    last = 0
    for index in range(limit):
        if not left[index].reached or not right[index].reached:
            break
        last = index
    return last


def completed(frames: tuple[AccumulatedFrame, ...], scheduled: int) -> bool:
    return scheduled > 0 and len(frames) == scheduled and frames[-1].reached


def position_rmse(errors_m: list[float]) -> float | None:
    if not errors_m:
        return None
    return math.sqrt(sum(value * value for value in errors_m) / len(errors_m))


def quantile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = fraction * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight
