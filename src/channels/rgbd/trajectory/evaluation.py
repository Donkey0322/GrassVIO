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
from channels.rgbd.reliability.settings import EngineeringTolerances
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


def continuous_errors(
    estimate: tuple[AccumulatedFrame, ...],
    truth: tuple[AccumulatedFrame, ...],
) -> tuple[list[float], list[float]]:
    """Position and orientation errors after frame 0, until the first gap."""
    positions: list[float] = []
    angles: list[float] = []
    limit = min(len(estimate), len(truth))
    for index in range(1, limit):
        if not estimate[index].reached:
            break
        position, angle = frame_errors(estimate[index], truth[index])
        if position is None or angle is None:
            break
        positions.append(position)
        angles.append(angle)
    return positions, angles


def orientation_rms(errors_deg: list[float]) -> float | None:
    """Root mean square of orientation errors. This is not an endpoint angle."""
    return position_rmse(errors_deg)


def terminal_errors(
    estimate: tuple[AccumulatedFrame, ...],
    truth: tuple[AccumulatedFrame, ...],
) -> tuple[float | None, float | None]:
    """Endpoint errors. They are blank unless the scheduled last frame was reached."""
    if not completed(estimate, len(truth)):
        return None, None
    return frame_errors(estimate[-1], truth[-1])


def traveled_distance_m(frames: tuple[AccumulatedFrame, ...]) -> float | None:
    """Length of the continuous camera-center path. A gap ends the measurement."""
    if not frames or frames[0].center is None:
        return None
    total = 0.0
    previous = frames[0].center
    for frame in frames[1:]:
        if not frame.reached or frame.center is None:
            break
        total += float(np.linalg.norm(frame.center - previous))
        previous = frame.center
    return total


def window_errors(
    estimate: tuple[AccumulatedFrame, ...],
    truth: tuple[AccumulatedFrame, ...],
    window: int,
) -> tuple[list[float], list[float]]:
    """Full-matrix rotation and camera-center errors over a fixed frame window."""
    if window < 1:
        raise ValueError("window must be >= 1")
    angles: list[float] = []
    shifts: list[float] = []
    limit = min(len(estimate), len(truth)) - window
    for start in range(max(0, limit)):
        end = start + window
        if not _span_reached(estimate, start, end) or not _span_reached(truth, start, end):
            continue
        estimated = _relative_step(estimate[start], estimate[end])
        actual = _relative_step(truth[start], truth[end])
        angle, shift = pair_errors(estimated, actual)
        if angle is None or shift is None:
            continue
        angles.append(angle)
        shifts.append(shift)
    return angles, shifts


def return_errors(
    estimate: tuple[AccumulatedFrame, ...],
    truth: tuple[AccumulatedFrame, ...],
    frames: tuple[int, ...],
) -> dict[int, tuple[float | None, float | None]]:
    """Position and orientation error at selected frames, usually lap boundaries."""
    result: dict[int, tuple[float | None, float | None]] = {}
    for index in frames:
        if index < 0 or index >= len(estimate) or index >= len(truth):
            result[index] = (None, None)
            continue
        if not estimate[index].reached:
            result[index] = (None, None)
            continue
        result[index] = frame_errors(estimate[index], truth[index])
    return result


def within_engineering_tolerance(
    position_rmse_m: float | None,
    orientation_rms_deg: float | None,
    terminal_position_m: float | None,
    terminal_orientation_deg: float | None,
    complete: bool,
    *,
    tolerances: EngineeringTolerances | None = None,
    position_limit_m: float = 0.005,
    orientation_limit_deg: float = 0.1,
    terminal_position_limit_m: float = 0.005,
    terminal_orientation_limit_deg: float = 0.1,
) -> bool:
    """Declared synthetic tolerances. A close endpoint alone is not enough."""
    if tolerances is not None:
        position_limit_m = tolerances.position_rmse_m
        orientation_limit_deg = tolerances.orientation_rms_deg
        terminal_position_limit_m = tolerances.terminal_position_m
        terminal_orientation_limit_deg = tolerances.terminal_orientation_deg
    if not complete:
        return False
    values = (
        position_rmse_m,
        orientation_rms_deg,
        terminal_position_m,
        terminal_orientation_deg,
    )
    if any(value is None or not math.isfinite(value) for value in values):
        return False
    assert position_rmse_m is not None
    assert orientation_rms_deg is not None
    assert terminal_position_m is not None
    assert terminal_orientation_deg is not None
    return (
        position_rmse_m <= position_limit_m
        and orientation_rms_deg <= orientation_limit_deg
        and terminal_position_m <= terminal_position_limit_m
        and terminal_orientation_deg <= terminal_orientation_limit_deg
    )


def _span_reached(frames: tuple[AccumulatedFrame, ...], start: int, end: int) -> bool:
    return all(frames[index].reached for index in range(start, end + 1))


def _relative_step(start: AccumulatedFrame, end: AccumulatedFrame) -> RelativeStep:
    if (
        start.rotation is None
        or start.translation is None
        or end.rotation is None
        or end.translation is None
    ):
        return RelativeStep(False, None, None)
    rotation = end.rotation @ start.rotation.T
    translation = end.translation - rotation @ start.translation
    return RelativeStep(True, rotation, translation)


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
