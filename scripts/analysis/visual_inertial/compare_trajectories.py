"""Compare accumulated RGB-D and aligned IMU camera centers.

The RGB-D poses come from the same trajectory runner as the loop report. A matching
``vo_settings.json`` under the loop output is copied instead of estimated again.
Visual-inertial alignment then writes ``aligned_centers.csv``.
"""

from __future__ import annotations

from scripts.analysis.rgbd.trajectory.loop import main as loop_main


def main(argv: list[str] | None = None) -> int:
    return loop_main(argv, imu=True)


if __name__ == "__main__":
    raise SystemExit(main())
