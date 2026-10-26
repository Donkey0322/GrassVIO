"""Estimate inter-frame motion from extracted IMU streams.

Each method is an ``ImuMotionMethod`` subclass in its own folder, registered
in ``registry.py``. Methods consume sorted gyro and accelerometer readings and
return the relative motion ``R10, t10`` in the vision convention
``P1 = R10 P0 + t10``.
"""

