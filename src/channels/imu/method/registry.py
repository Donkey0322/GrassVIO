"""Registered IMU motion methods.

Add a method by subclassing ``ImuMotionMethod`` in ``src/imu/<name>/`` and
registering its class in ``METHODS``.
"""

from __future__ import annotations

from channels.imu.errors import ImuError
from channels.imu.method.basic import Basic
from channels.imu.method.interface import ImuMotionMethod

METHODS: dict[str, type[ImuMotionMethod]] = {"basic": Basic}


def imu_motion_method(name: str) -> ImuMotionMethod:
    """Create an estimator whose integration state belongs to its caller."""
    method = METHODS.get(name)
    if method is None:
        known = ", ".join(sorted(METHODS))
        raise ImuError(f"unknown method {name!r}. Available: {known}")
    return method()
