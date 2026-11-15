"""Coverage contract for one IMU interval used to score or to evaluate.

Scoring needs at least one gyroscope sample and one accelerometer sample inside
the closed interval. A positive duration with no sample inside that interval is
not a motion: the basic integrator would otherwise hold the nearest outside
sample. Evaluation of rotation additionally requires the gyroscope span to
bracket both endpoints. Those two answers stay separate.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from channels.calibration import motion_imu_to_color
from channels.imu.method.registry import imu_motion_method
from channels.imu.types import ImuReading
from channels.rgbd.reliability.scoring import PredictedMotion


@dataclass(frozen=True)
class MotionContract:
    """Support for one ``[start_ns, end_ns]`` interval.

    ``scoring`` is what landmark ranking may use. ``evaluation_rotation`` is
    what an angular comparison may use. ``reason`` is empty when both are true.
    """

    scoring: bool
    evaluation_rotation: bool
    reason: str
    gyro_inside: int
    accel_inside: int
    rotation: np.ndarray | None = None
    translation: np.ndarray | None = None

    def prediction(self) -> PredictedMotion | None:
        """Motion for scoring, or None when this interval is not supported."""
        if not self.scoring or self.rotation is None or self.translation is None:
            return None
        return PredictedMotion(self.rotation, self.translation)


def assess_motion(
    gyro: Sequence[ImuReading],
    accel: Sequence[ImuReading],
    start_ns: int,
    end_ns: int,
) -> MotionContract:
    """Describe coverage, and integrate only when scoring is supported."""
    if end_ns <= start_ns:
        return MotionContract(False, False, "empty_interval", 0, 0)
    gyro_inside = _inside(gyro, start_ns, end_ns)
    accel_inside = _inside(accel, start_ns, end_ns)
    evaluation = _brackets(gyro, start_ns, end_ns)
    scoring = gyro_inside > 0 and accel_inside > 0
    if not scoring:
        return MotionContract(
            False,
            evaluation,
            _scoring_reason(gyro, accel, end_ns, gyro_inside, accel_inside),
            gyro_inside,
            accel_inside,
        )
    result = imu_motion_method("basic").estimate(gyro, accel, start_ns, end_ns)
    rotation, translation = motion_imu_to_color(
        np.asarray(result["r10"], dtype=np.float64),
        np.asarray(result["t10"], dtype=np.float64),
    )
    reason = "" if evaluation else "gyro_does_not_bracket_interval"
    return MotionContract(
        True,
        evaluation,
        reason,
        gyro_inside,
        accel_inside,
        rotation,
        translation,
    )


def _inside(readings: Sequence[ImuReading], start_ns: int, end_ns: int) -> int:
    return sum(1 for row in readings if start_ns <= row["timestamp_ns"] <= end_ns)


def _brackets(readings: Sequence[ImuReading], start_ns: int, end_ns: int) -> bool:
    if len(readings) < 2:
        return False
    stamps = [row["timestamp_ns"] for row in readings]
    return min(stamps) <= start_ns and max(stamps) >= end_ns


def _starts_after(readings: Sequence[ImuReading], end_ns: int) -> bool:
    if not readings:
        return False
    return min(row["timestamp_ns"] for row in readings) > end_ns


def _scoring_reason(
    gyro: Sequence[ImuReading],
    accel: Sequence[ImuReading],
    end_ns: int,
    gyro_inside: int,
    accel_inside: int,
) -> str:
    if not gyro:
        return "no_gyro"
    if not accel:
        return "no_accel"
    if _starts_after(gyro, end_ns) or _starts_after(accel, end_ns):
        return "before_imu"
    if gyro_inside == 0 and accel_inside == 0:
        return "no_imu_sample_inside_interval"
    if gyro_inside == 0:
        return "no_gyro_sample_inside_interval"
    return "no_accel_sample_inside_interval"
