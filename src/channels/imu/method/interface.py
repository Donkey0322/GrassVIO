"""The contract every IMU motion method implements."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

from channels.imu.types import ImuMotionResult, ImuReading


class ImuMotionMethod(ABC):
    """Estimate the IMU-relative motion between two frame timestamps.

    ``gyro`` and ``accel`` are sorted by ``timestamp_ns`` and should cover at
    least ``[t0_ns, t1_ns]``. Readings are expressed in the IMU body frame.
    Add a new method by subclassing this, putting the class in
    ``src/imu/<name>/``, and registering the class in ``registry.py``.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Short name used by ``--method``, for example ``basic``."""

    @abstractmethod
    def estimate(
        self,
        gyro: Sequence[ImuReading],
        accel: Sequence[ImuReading],
        t0_ns: int,
        t1_ns: int,
    ) -> ImuMotionResult:
        """Return the relative motion for the closed interval ``[t0_ns, t1_ns]``."""
