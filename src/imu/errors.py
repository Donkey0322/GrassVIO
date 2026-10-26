"""Errors raised by the IMU motion estimators."""

from __future__ import annotations


class ImuError(Exception):
    """The IMU data cannot produce the requested motion estimate."""

