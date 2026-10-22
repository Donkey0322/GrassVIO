"""Registered IMU motion methods.

Add a method by subclassing ``ImuMotionMethod`` in ``src/imu/<name>/`` and
putting an instance in ``METHODS``.
"""

from __future__ import annotations

from .basic import Basic
from .errors import ImuError
from .interface import ImuMotionMethod

METHODS: dict[str, ImuMotionMethod] = {method.name: method for method in (Basic(),)}


def imu_motion_method(name: str) -> ImuMotionMethod:
    method = METHODS.get(name)
    if method is None:
        known = ", ".join(sorted(METHODS))
        raise ImuError(f"unknown method {name!r}. Available: {known}")
    return method

